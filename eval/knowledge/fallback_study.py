"""Single-hop outage study using the same providers as eval/frontend/serve_e2e.py.

Pre-change control is preserved. No DB, live service or external API. The two
later groups are untouched during candidate selection but not unseen globally.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
from collections import Counter
from pathlib import Path
from time import perf_counter

from pydantic import SecretStr

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import RetrievalCache
from app.retrieval.evidence import policy_bundle
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.self_rag import SelfRAGLoop
from app.retrieval.snapshots import (
    HeadingRetriever,
    KnowledgeSnapshot,
    SnapshotVector,
    pin_snapshot,
)
from app.retrieval.vector import InMemoryVectorStore, build_records
from eval import evidence_transfer as study
from eval.evidence_transfer import Hits, Row

BASE = study.ROOT / "eval/reports/persistent/fallback-before.json"
PRE_NODE_HASH = "1e8cba2d22aa24c8997502646f867a29159968c8939bc0ebbcf1f7662c1764a9"
PROBE = {
    "id": "web",
    "split": "browser",
    "group": "smoke",
    "query": "普通商品退货政策是什么",
    "required": ["return_policy#7 天无理由退货"],
    "answerable": True,
    "lure": "return_electronics#拆封贴",
}


def scenarios(chunks: Hits) -> list[Row]:
    rows = study.replay_cases(chunks)
    for split, flag in (("confirmation", {"confirmation": True}), ("final", {"final": True})):
        rows.extend(dict(r, split=split) for r in study.load_cases(chunks, **flag))
    if len({r["id"] for r in rows}) != 313:
        raise ValueError("Unexpected frozen questions")
    return [*rows, PROBE]


def models() -> Row:
    chunks = study.corpus()
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        embedding_dim=512,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        local_embedding_force=False,
        cross_encoder_force=False,
        verify_policy_depth=True,
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        unstructured_enabled=False,
        retrieval_top_k_simple=3,
        retrieval_top_k_complex=8,
        rrf_k=60,
        rerank_top_n=5,
    )
    return {"chunks": chunks, "settings": settings}


def rank_terms(query: str, pool: Hits) -> Hits:
    chars = set(query.lower())
    tokens = study.terms(query)

    def overlap(hit):
        a = len(chars & set(hit.index_text.lower())) / max(1, len(chars))
        b = len(tokens & study.terms(hit.index_text)) / max(1, len(tokens))
        return (a + b) / 2

    return sorted(pool, key=overlap, reverse=True)


async def trial(
    query: str, heading: HeadingRetriever, raw: BM25Retriever, ranker: DocumentReranker
) -> dict[str, tuple[Hits, int]]:
    pools = {}
    for tag, bm in (("stem", raw), ("heading", heading._bm25)):
        hits = [
            c
            for c in bm.search(query, top_k=16)
            if c.score > 0 and not study.VERSION.fullmatch(c.content)
        ][:8]
        pools[tag + "_bm25"] = (policy_bundle(query, hits[:5]), len(hits))
        ranked = await ranker.rerank(query, hits, top_n=5)
        pools[tag + "_chars"] = (policy_bundle(query, ranked), len(hits))
        if tag == "heading":
            pools["heading_grams"] = (policy_bundle(query, rank_terms(query, hits)[:5]), len(hits))
    return pools


def summarize(rows: list[Row]) -> Row:
    def part(subset):
        out = {}
        for tag in subset[0]["arms"]:
            vals = [x["arms"][tag] for x in subset]
            known = [v for v in vals if "first" in v]
            unknown = [v for v in vals if "first" not in v]
            timings = sorted(v["ms"] for v in vals)
            out[tag] = {
                "n": len(vals),
                "answerable": len(known),
                "unknown": len(unknown),
                "lure1_unknown": sum(v["lure1"] for v in unknown),
                "first": sum(v["first"] for v in known),
                "complete3": sum(v["complete3"] for v in known),
                "first_losses": [
                    q["id"]
                    for q in subset
                    if q["answerable"]
                    and q["arms"]["current"]["first"]
                    and not q["arms"][tag]["first"]
                ],
                **study.paired(subset, "current", tag),
                # Built-in float summation varies across Python versions at
                # half-microsecond boundaries. Keep frozen latency reports stable.
                "mean_ms": round(math.fsum(timings) / len(timings), 3) if any(timings) else None,
                "p95_ms": timings[math.ceil(0.95 * len(timings)) - 1] if any(timings) else None,
            }
        return out

    sel = {
        "dev_clauses": {"transfer", "policy_dev", "policy_holdout"},
        "document": {"rag_eval"},
        "validation": {"confirmation", "final"},
        "browser": {"browser"},
    }
    sel.update(
        {s: {s} for s in ("transfer", "policy_dev", "policy_holdout", "confirmation", "final")}
    )
    return {k: part([r for r in rows if r["split"] in names]) for k, names in sel.items()}


async def measure(mode: str) -> Row:
    setup = models()
    chunks = setup["chunks"]
    settings = setup["settings"]
    cases = scenarios(chunks)
    node_hash = study.digest((study.ROOT / "app/agents/nodes/retrieval.py").read_text("utf8"))
    before = json.loads(BASE.read_text("utf-8")) if mode == "after" else None
    if before is None and node_hash != PRE_NODE_HASH:
        raise ValueError("Use the frozen old node for the before run")
    if before and (
        before["node_hash"] != PRE_NODE_HASH
        or before["mode"] != "before"
        or before["corpus"] != study.SOURCE_SHA
        or len(before["rows"]) != len(cases)
    ):
        raise ValueError("Control file differs")
    lookup = {c.chunk_id: c for c in chunks}
    embedder = HashEmbeddingProvider(512)
    store = InMemoryVectorStore()
    store.upsert(build_records(chunks, await embedder.embed([c.index_text for c in chunks])))
    vector = SnapshotVector(store, embedder, lookup)
    bm = BM25Retriever(chunks)
    regular = HybridRetriever(bm, vector, rrf_k=60)
    heading = HeadingRetriever(chunks, vector, rrf_k=60, cache=RetrievalCache())
    snap = KnowledgeSnapshot(study.SOURCE_SHA, chunks, regular, store, heading)
    llm = OfflineLLMProvider()
    writer = QueryRewriter(llm)
    reranker = DocumentReranker(CrossEncoderRerankProvider(settings))
    loop = SelfRAGLoop(regular, reranker, writer, llm, settings)
    rows = []
    with pin_snapshot(snap):
        for i, case in enumerate(cases):
            query = case["query"]
            started = perf_counter()
            actual = await retrieval_node(
                {"user_query": query, "strategy": RetrievalStrategy.SINGLE},
                retriever=regular,
                reranker=reranker,
                rewriter=writer,
                self_rag=loop,
                settings=settings,
            )
            elapsed = study.milliseconds(started)
            out = actual["retrieved_chunks"]
            if actual["rewritten_queries"] != [query]:
                raise ValueError("Unexpected query rewrite")

            def metrics(hits: Hits, time_ms=0.0, row=case):
                labels = study.replay_score(row, [lookup[c.chunk_id] for c in hits], len(hits))
                labels.pop("pairs")
                labels["ms"] = round(time_ms, 3)
                return labels

            if before is None:
                arms = {"current": metrics(out, elapsed)}
                if case["split"] not in {"confirmation", "final"}:
                    for name, (hits, n) in (await trial(query, heading, bm, reranker)).items():
                        arms[name] = {**metrics(hits), "candidates": n}
            else:
                old = before["rows"][i]
                if any(
                    old[k] != case[k] for k in ("id", "query", "split", "required", "answerable")
                ):
                    raise ValueError("Comparison input differs")
                arms = {"current": old["arms"]["current"], "candidate": metrics(out, elapsed)}
            rows.append({**case, "arms": arms, "first_source": out[0].source if out else None})
    return {
        "mode": mode,
        "node_hash": node_hash,
        "corpus": study.SOURCE_SHA,
        "control_sha": study.file_sha(BASE) if before else None,
        "script_sha": study.digest(Path(__file__).read_text("utf8")),
        "sources": dict(Counter(r["first_source"] or "empty" for r in rows)),
        "summary": summarize(rows),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["before", "after", "verify"])
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "verify":
        before = json.loads(BASE.read_text("utf8"))
        after = json.loads(BASE.with_name("fallback-after.json").read_text("utf8"))
        if after["control_sha"] != study.file_sha(BASE):
            raise ValueError("Invalid control")
        for record in (before, after):
            if summarize(record["rows"]) != record["summary"]:
                raise ValueError("Aggregate mismatch")
        for left, right in zip(before["rows"], after["rows"], strict=True):
            if left["id"] != right["id"] or left["arms"]["current"] != right["arms"]["current"]:
                raise ValueError("Mismatched questions")
        print("Verified paired 313 + one citation probe")
        return
    result = asyncio.run(measure(args.mode))
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2, allow_nan=False)
            stream.write("\n")
    for split in ("dev_clauses", "document", "validation", "browser"):
        if args.mode == "before" and split == "validation":
            continue
        print(
            split,
            [(tag, v["first"], v["complete3"]) for tag, v in result["summary"][split].items()],
        )


if __name__ == "__main__":
    main()
