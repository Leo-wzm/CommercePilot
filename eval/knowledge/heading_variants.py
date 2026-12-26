"""Same-store paired ablation of human headings vs file-name-only indexes.

No mutable service or customer state is used for the index experiment. Both arms
re-embed the pinned corpus and search their own in-process cosine indexes.
"""

import argparse
import asyncio
import json
import os
import re
from pathlib import Path
from time import perf_counter

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import get_settings
from app.core.enums import RetrievalStrategy
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.evidence import policy_depth
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.retrieval.vector import InMemoryVectorStore, VectorRetriever, build_records
from app.services.container import build_container
from eval.knowledge.context_study import questions, variants
from eval.knowledge.retrieval_study import compare, score, summarize


async def build(name, snapshot, emb, settings):
    t0 = perf_counter()
    chunks = []
    titles = {}
    for original in sorted(snapshot.chunks, key=lambda h: h.chunk_id):
        stem = Path(original.metadata["source"]).stem
        if name == "stem":
            title = stem
        else:
            if stem not in titles:
                raw = (Path(settings.knowledge_dir) / original.metadata["source"]).read_text("utf8")
                hit = re.search(r"(?m)^#\s+(.{1,80})$", raw)
                titles[stem] = hit[1].strip() if hit else stem
            title = titles[stem] if name == "title" else stem + " " + titles[stem]
        chunks.append(original.model_copy(update={"title": title}))
    store = InMemoryVectorStore()
    vectors = await emb.embed([h.index_text for h in chunks])
    store.upsert(build_records(chunks, vectors))
    hybrid = HybridRetriever(
        BM25Retriever(chunks), VectorRetriever(store, emb), rrf_k=settings.rrf_k
    )
    return KnowledgeSnapshot(snapshot.version_id, chunks, hybrid, store), {
        "index_chars": sum(len(h.index_text) for h in chunks),
        "reindex_seconds": round(perf_counter() - t0, 3),
    }


async def run():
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
        engine = app.chat_service._loop
        assert engine._reranker._provider.available
        indexes = {}
        costs = {}
        for name in ("stem", "title"):
            indexes[name], costs[name] = await build(name, snap, app.snapshots.embedder, settings)
        sets = {}
        original = indexes["stem"]
        titled = indexes["title"]
        for name in ("lex", "ce", "lex_ce"):

            class View:
                def __init__(self, name):
                    self.name = name
                    self.tt = {h.chunk_id: h.title for h in titled.chunks}
                    self.retriever = HybridRetriever(
                        titled.retriever._bm25 if "lex" in name else original.retriever._bm25,
                        original.retriever._vector,
                        rrf_k=settings.rrf_k,
                    )

                async def retrieve(self, q, *, top_k):
                    items = await self.retriever.retrieve(q, top_k=top_k)
                    return [
                        h.model_copy(
                            update={
                                "title": self.tt[h.chunk_id]
                                if "ce" in self.name
                                else Path(h.metadata["source"]).stem
                            }
                        )
                        for h in items
                    ]

            indexes[name] = KnowledgeSnapshot(
                original.version_id, titled.chunks, View(name), original.store
            )

        topic = []
        async with app.session_factory() as db:
            for case in questions("dev")[0]:
                qs, _ = await variants(db, case["turns"], settings)
                if case["target"] and qs["front"]:
                    topic.append(
                        dict(
                            id=case["id"],
                            group="document",
                            query=qs["front"],
                            required=[case["target"]],
                        )
                    )
        sets["followup"] = topic
        output = {
            "version_id": snap.version_id,
            "store": "in-memory cosine",
            "costs": costs,
            "results": {},
        }
        for label, cases in sets.items():
            rows = []
            for idx, row in enumerate(cases):
                q = row["query"]
                depth = policy_depth(
                    q,
                    simple=settings.retrieval_top_k_simple,
                    expanded=settings.retrieval_top_k_complex,
                )
                arms = {}
                keys = list(indexes)
                for name in keys[idx % len(keys) :] + keys[: idx % len(keys)]:
                    sub = indexes[name]
                    with pin_snapshot(sub):
                        started = perf_counter()
                        result = await retrieval_node(
                            {"user_query": q, "strategy": RetrievalStrategy.SINGLE},
                            retriever=sub.retriever,
                            reranker=engine._reranker,
                            rewriter=engine._rewriter,
                            self_rag=engine._self_rag,
                            settings=settings,
                        )
                        hits = result["retrieved_chunks"]
                        arms[name] = score(row, hits, (perf_counter() - started) * 1000, depth)
                rows.append(
                    {
                        "id": row["id"],
                        "arms": arms,
                        "required": row["required"],
                        "distractor": row.get("distractor"),
                    }
                )
                if len(rows) % 20 == 0:
                    print(label, len(rows), flush=True)
            output["results"][label] = {
                "summary": summarize(rows),
                "comparisons": {
                    k: compare(rows, "stem", k) for k in ("title", "lex", "ce", "lex_ce")
                },
                "rows": rows,
            }
            print(
                label,
                {k: (a["p1"], a["complete"], a["mrr"]) for k, a in summarize(rows).items()},
                flush=True,
            )
        return output
    finally:
        await app.aclose()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.write_text(
        json.dumps(asyncio.run(run()), ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
