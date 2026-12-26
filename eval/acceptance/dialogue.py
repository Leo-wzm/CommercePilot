"""Exercise frozen policy dialogues, restoring a clean account for every scenario."""

from __future__ import annotations

import asyncio
import sqlite3
from collections.abc import Iterator
from contextlib import closing, contextmanager
from pathlib import Path
from unittest.mock import patch

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider
from app.retrieval import snapshots
from eval.acceptance.commerce import coverage, fixture, usage
from eval.knowledge import policy_dialogue as study


@contextmanager
def initial_publication(docs: Path) -> Iterator[str]:
    """Seed the one immutable publication in each isolated dialogue database.

    A random version in search_knowledge would change the very next request
    on resume. The dedicated evaluation process runs just one suite at a time.
    The scope wraps the whole group, not individual overlapping workers.
    """
    key = "kb_" + study.corpus(docs, ".md")[:32]
    original = snapshots.new_id

    def allocate(prefix: str = "") -> str:
        return key if prefix == "kb_" else original(prefix)

    with patch.object(snapshots, "new_id", allocate):
        yield key


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    from eval.acceptance.meter import case, receipts

    inputs = study.cases()

    async def evaluate(batch: list[dict]) -> list[dict]:
        rows = []
        async with fixture(provider, cfg, out, aftersale=False) as (app, path):
            if not app.snapshots:
                raise RuntimeError("Missing dialogue fixture snapshot")
            snap = await app.snapshots.current()
            if snap.version_id != publication or app.snapshots.settings.qdrant_url:
                raise RuntimeError("Expected the isolated dialogue publication")
            docs = {chunk.document_id.rsplit("_", 1)[0] for chunk in snap.chunks}
            required = {doc for row in inputs for doc in row["target"].get("documents", [])}
            if not required <= docs:
                raise ValueError("Policy dialogue references missing from the index")
            await app.engine.dispose()
            with (
                closing(sqlite3.connect(path, isolation_level=None)) as db,
                closing(sqlite3.connect(":memory:")) as seed,
            ):
                study.seed_signature(db)
                db.backup(seed)
                for item in batch:
                    with case("dialogue", item["id"]):
                        # The oracle snapshots the database at entry to run_dialogues.
                        # Restore our original seed before each single-case invocation.
                        await app.engine.dispose()
                        seed.backup(db)
                        (record,) = await study.run_dialogues(app, db, [item])
                        rows.append({**record, **await usage(app, receipts())})
        return rows

    workers = 1 if cfg.local_embedding_force else min(4, len(inputs))
    with initial_publication(study.ROOT / "knowledge") as publication:
        async with asyncio.TaskGroup() as group:
            tasks = [group.create_task(evaluate(inputs[i::workers])) for i in range(workers)]
    rows = sorted((row for task in tasks for row in task.result()), key=lambda row: row["id"])
    summary = study.aggregate(rows)
    summary.update(
        publication=publication,
        n=len(rows),
        embedding="bge" if cfg.local_embedding_force else "hash",
        reranker="cross-encoder"
        if cfg.local_embedding_force and cfg.cross_encoder_force
        else "lexical",
        passed=summary["overall"]["pass"],
        turns=sum(len(row["turns"]) for row in rows),
        **coverage(rows),
    )
    for row in rows:
        turns = row.pop("turns")
        row["first_citation"] = turns[-1].get("first_citation")
        row["changes"] = {str(i): t["changed"] for i, t in enumerate(turns, 1) if t["changed"]}
        row["errors"] = {str(i): t["error"] for i, t in enumerate(turns, 1) if t.get("error")}
    return {"summary": summary, "rows": rows}
