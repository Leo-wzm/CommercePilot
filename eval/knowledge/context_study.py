"""Compare conversational query representations on one immutable knowledge snapshot.

The customer turns are synthetic. A null label requires clarification; abstaining
on a known subject is a miss. This is a retrieval diagnostic, not answer grading.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from statistics import mean

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import get_settings
from app.core.enums import RetrievalStrategy
from app.memory.focus import focus_for_turn
from app.memory.subjects import BY_KEY
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.retrieval.snapshots import pin_snapshot
from app.retrieval.vector import QdrantVectorStore
from app.services.container import build_container
from eval.runner import _doc_stem

ROOT = Path(__file__).resolve().parents[1]
ARMS = (
    "latest",
    "previous",
    "all",
    "idle0",
    "idle1",
    "idle2",
    "idle4",
    "front",
    "append",
    "policy",
    "gate_only",
    "gate_previous",
    "gate_all",
    "category_only",
)


def questions(split):
    file = ROOT / "dataset" / f"topic_{split}.jsonl"
    rows = [json.loads(line) for line in file.read_text("utf-8").splitlines() if line]
    assert len(set(row["id"] for row in rows)) == len(rows)
    return rows, hashlib.sha256(file.read_bytes()).hexdigest()


async def variants(db, turns, settings):
    # The generator cannot see labels, case ids or reference document names.
    arms = {"latest": turns[-1], "previous": " ".join(turns[-2:]), "all": " ".join(turns)}
    decisions = {}
    for limit in (0, 1, 2, 4):
        config = settings.model_copy(update={"focus_idle_turns": limit})
        task = {}
        for idx, q in enumerate(turns, 1):
            task, resolved, ask = await focus_for_turn(
                db,
                uid="topic-study",
                sid="topic-study",
                query=q,
                previous=task,
                revision=idx,
                settings=config,
            )
        key = f"idle{limit}"
        arms[key] = None if ask else resolved
        decisions[key] = {
            "category": task.get("subject", {}).get("key"),
            "use": task.get("subject_use"),
            "ask": ask,
            "query": resolved,
        }
    focus = decisions["idle2"]
    anchor = BY_KEY.get(focus["category"]) if focus["use"] == "followup" else None
    arms["front"] = arms["idle2"]
    arms["append"] = f"{turns[-1]}（咨询主题：{anchor}）" if anchor else arms["idle2"]
    arms["gate_only"] = turns[-1] if arms["idle2"] is not None else None
    arms["gate_previous"] = arms["previous"] if arms["idle2"] is not None else None
    arms["gate_all"] = arms["all"] if arms["idle2"] is not None else None
    arms["category_only"] = anchor or arms["gate_only"]
    arms["policy"] = arms["idle2"]
    return arms, decisions


def aggregate(rows):
    positives = [r for r in rows if r["target"]]
    negatives = [r for r in rows if not r["target"]]
    summary = {}
    for a in ARMS:
        top1 = sum(r["arms"][a]["docs"][:1] == [r["target"]] for r in positives)
        top3 = sum(r["target"] in r["arms"][a]["docs"][:3] for r in positives)
        clarify = sum(r["arms"][a]["query"] is None for r in negatives)
        summary[a] = {
            "known": len(positives),
            "top1": top1,
            "top3": top3,
            "unknown": len(negatives),
            "clarify": clarify,
            "correct": top1 + clarify,
            "n": len(rows),
            "searches": sum(r["arms"][a]["query"] is not None for r in rows),
            "mean_query_chars": round(mean(len(r["arms"][a]["query"] or "") for r in rows), 2),
        }
    return summary


async def run(split):
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.knowledge_auto_bootstrap
        or "@pg:5432/cs" not in str(settings.database_url)
        or settings.qdrant_url != "http://qdrant:6333"
    ):
        raise RuntimeError("Use compose.verify.yaml only")
    app = await build_container(settings)
    try:
        assert app.snapshots and isinstance(app.snapshots.embedder, BgeM3EmbeddingProvider)
        snap = await app.snapshots.current()
        assert isinstance(snap.store, QdrantVectorStore) and snap.store.count() == len(snap.chunks)
        engine = app.chat_service._loop
        if not snap.followup:
            # Only used to evaluate a copied, old image with an older metadata version.
            # Write to a dedicated study namespace, never to the service's live head.
            from app.retrieval.snapshots import SnapshotManager

            manager = SnapshotManager(
                settings.model_copy(update={"qdrant_collection": "cp_topic_eval"}),
                app.session_factory,
                app.snapshots.embedder,
                app.snapshots.cache,
            )
            await manager.sync()
            snap = await manager.current()
            assert snap.followup
        else:
            manager = None
        assert engine._reranker._provider.available
        cases, digest = questions(split)
        valid = {_doc_stem(h.document_id) for h in snap.chunks}
        invalid = {r["target"] for r in cases if r["target"] and r["target"] not in valid}
        if invalid:
            raise ValueError(f"Unknown policy ids {invalid}")
        rows = []
        memo = {(None, False): []}
        snap.followup._cache = None
        snap.retriever._cache = None
        with pin_snapshot(snap):
            async with app.session_factory() as db:
                for row in cases:
                    queries, decisions = await variants(db, row["turns"], settings)
                    arms = {}
                    for arm, q in queries.items():
                        scoped = bool(
                            q and arm == "policy" and decisions["idle2"]["use"] == "followup"
                        )
                        key = (q, scoped)
                        if key not in memo:
                            result = await retrieval_node(
                                {
                                    "user_query": row["turns"][-1],
                                    "resolved_query": q,
                                    "strategy": RetrievalStrategy.SINGLE,
                                    "task_context": {"subject_use": "followup"} if scoped else {},
                                },
                                retriever=snap.retriever,
                                reranker=engine._reranker,
                                rewriter=engine._rewriter,
                                self_rag=engine._self_rag,
                                settings=settings,
                            )
                            memo[key] = [
                                _doc_stem(h.document_id) for h in result["retrieved_chunks"]
                            ]
                            assert result["rewritten_queries"] == [q]
                            if not memo[key]:
                                print(
                                    "empty evidence counted as miss", row["id"], arm, q, flush=True
                                )
                        docs = memo[key]
                        arms[arm] = {"query": q, "docs": docs}
                    rows.append({**row, "arms": arms, "decision": decisions["idle2"]})
                    if len(rows) % 10 == 0:
                        print("complete", len(rows), flush=True)
        if manager:
            await manager.aclose()
        return {
            "split": split,
            "sha256": digest,
            "snapshot": snap.version_id,
            "chunks": len(snap.chunks),
            "selector_sha256": hashlib.sha256(
                (ROOT.parent / "app/memory/subjects.py").read_bytes()
            ).hexdigest(),
            "metric": "Top1 / hit in first three chunks for known policy. Clarify for null. Synthetic turns, same single-query retrieval, no answer generation.",
            "unique_searches": len(memo) - 1,
            "summary": aggregate(rows),
            "rows": rows,
        }
    finally:
        await app.aclose()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", required=True, choices=("dev", "challenge", "final"))
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    report = asyncio.run(run(args.split))
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    print(report["summary"])


if __name__ == "__main__":
    main()
