"""Paired, local policy retrieval. No LLM calls. Emit rank data before scoring."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import get_settings
from app.core.enums import RetrievalStrategy
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.retrieval.snapshots import _validated_hit, pin_snapshot
from app.retrieval.vector import QdrantVectorStore
from app.services.container import build_container
from eval.baselines.facets import partition

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "reports/persistent"
FIT = ("answer", "reserve", "gap", "external")


def questions(split):
    if split == "hidden":
        from eval.knowledge.retail_clauses_hidden import inputs

        return inputs()
    items = []
    for name in FIT:
        for line in (ROOT / "llm-study" / f"{name}-input.jsonl").read_text("utf8").splitlines():
            item = json.loads(line)
            if item["arm"] == "policy":
                items.append({k: item[k] for k in ("id", "query")})
    return items


def stamp(x):
    return hashlib.sha256(
        json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()
    ).hexdigest()


def dur(t):
    return round((perf_counter() - t) * 1000, 3)


async def prepare(target, split):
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
    items = questions(split)
    if len(items) != (72 if split == "hidden" else 255) or len({x["id"] for x in items}) != len(
        items
    ):
        raise ValueError("missing/duplicate queries")
    if target.exists():
        raise FileExistsError(target)
    app = await build_container(settings)
    manager = None
    try:
        assert app.snapshots and isinstance(app.snapshots.embedder, BgeM3EmbeddingProvider)
        from app.retrieval.snapshots import SnapshotManager

        manager = SnapshotManager(
            settings.model_copy(update={"qdrant_collection": "cp_coverage_eval"}),
            app.session_factory,
            app.snapshots.embedder,
            app.snapshots.cache,
        )
        await manager.sync()
        snap = await manager.current()
        assert isinstance(snap.store, QdrantVectorStore) and snap.store.count() == len(snap.chunks)
        engine = app.chat_service._loop
        assert engine._reranker._provider.available and snap.followup
        snap.retriever._cache = None
        snap.followup._cache = None
        docs = {c.chunk_id: c for c in snap.chunks}
        # Store the shared pinned corpus once. External data in scores are ranks only.
        bank = [c.model_dump(mode="json") for c in docs.values()]

        def encode(pool):
            if len(pool) != len({r.chunk_id for r in pool}):
                raise ValueError("repeated hit")
            if not all(_validated_hit(r, docs, headings=True) for r in pool):
                raise ValueError("untrusted policy result")
            return [
                [c.chunk_id, round(c.score, 9), c.title != docs[c.chunk_id].title, c.source]
                for c in pool
            ]

        with pin_snapshot(snap):
            counts = []
            provider = engine._reranker._provider
            original = provider.rerank

            async def counted(q, documents, *, top_n):
                counts.append(len(documents))
                return await original(q, documents, top_n=top_n)

            provider.rerank = counted

            async def primary(question):
                counts.clear()
                t = perf_counter()
                baseline = await retrieval_node(
                    {"user_query": question, "strategy": RetrievalStrategy.SINGLE},
                    retriever=snap.retriever,
                    reranker=engine._reranker,
                    rewriter=engine._rewriter,
                    self_rag=engine._self_rag,
                    settings=settings,
                )
                if baseline["rewritten_queries"] != [question]:
                    raise ValueError("offline mode required")
                return dict(pool=encode(baseline["retrieved_chunks"]), pairs=sum(counts), ms=dur(t))

            async def additional(text, n):
                t = perf_counter()
                docs = await snap.followup.retrieve(text, top_k=n)
                if not docs:
                    raise ValueError("empty candidate list")
                hits = await engine._reranker.rerank(text, docs, top_n=n)
                return dict(pool=encode(hits), pairs=len(docs), ms=dur(t))

            await primary("包邮标准是怎样的？")
            await additional("退货有条件吗？", 8)
            rows = []
            print("running", len(items), len(bank), flush=True)
            for i, item in enumerate(items):
                q = item["query"]
                checks = partition(q)
                record = {"id": item["id"], "question_sha": stamp(q), "parts": len(checks)}
                # Interleave the two primary workloads; time each path independently.
                for name in ("primary", "full") if i % 2 == 0 else ("full", "primary"):
                    record[name] = await primary(q) if name == "primary" else await additional(q, 8)
                record["slices"] = [await additional(part, 4) for part in checks]
                rows.append(record)
                if (i + 1) % 15 == 0:
                    print(i + 1, flush=True)
            packed = {
                "split": split,
                "inputs_sha": stamp(items),
                "bank": bank,
                "version": snap.version_id,
                "engine": settings.cross_encoder_model,
                "rows": rows,
            }
            target.write_text(
                json.dumps(packed, ensure_ascii=False, separators=(",", ":")) + "\n",
                encoding="utf8",
            )
            print(target.name, stamp(packed), len(rows), flush=True)
    finally:
        if manager:
            await manager.aclose()
        await app.aclose()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--split", choices=("fit", "hidden"), default="fit")
    args = p.parse_args()
    asyncio.run(prepare(args.output, args.split))


if __name__ == "__main__":
    main()
