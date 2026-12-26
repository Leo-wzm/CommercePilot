"""Paired policy retrieval study, restricted to the local read-only verify stack.

Use --split dev to choose a policy, --split legacy to check the original
document-level metric, then --split holdout once the policy is frozen.
All scorers operate on identical candidates for a given query and depth.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.config.settings import get_settings
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.retrieval.evidence import policy_bundle, policy_depth
from app.retrieval.fusion import reciprocal_rank_fusion
from app.retrieval.reranker import DocumentReranker
from app.retrieval.snapshots import KnowledgeSnapshot, current_snapshot, pin_snapshot
from app.retrieval.vector import QdrantVectorStore
from app.schemas.retrieval import RetrievedChunk
from app.services.container import build_container
from eval.metrics import mrr, percentile
from eval.runner import RAG_PATH, _doc_stem, _unique_stems, load_jsonl

SPLITS = {
    "legacy": RAG_PATH,
    "dev": RAG_PATH.with_name("policy_dev.jsonl"),
    "holdout": RAG_PATH.with_name("policy_holdout.jsonl"),
}
Rows = list[dict]
Hits = list[RetrievedChunk]


def clause(hit: RetrievedChunk) -> str:
    return f"{_doc_stem(hit.document_id)}#{hit.section}"


def read_cases(split: str) -> Rows:
    rows = load_jsonl(SPLITS[split])
    for row in rows:
        if split == "legacy":
            row.update(required=row["relevant_doc_ids"], group="document")
    return rows


def validate_cases(rows: Rows, chunks: Hits) -> None:
    known = {clause(c) for c in chunks} | set(_unique_stems(chunks))
    for row in rows:
        gold = set(row["required"])
        if not gold or len(gold) != len(row["required"]) or gold - known:
            raise ValueError(f"Invalid reference for {row['id']}: {gold - known}")
        negative = row.get("distractor")
        if negative and (negative not in known or negative in gold):
            raise ValueError(f"Invalid distractor for {row['id']}: {negative}")


def score(row: dict, hits: Hits, ms: float, pairs: int) -> dict:
    """Legacy counts unique documents. New splits count actual three evidence slots."""
    labels = [clause(c) for c in hits]
    rank = _unique_stems(hits) if row["group"] == "document" else labels
    gold = set(row["required"])
    missing = gold.difference(rank[:3])
    return {
        "evidence": labels,
        "scores": [round(c.score, 6) for c in hits],
        "insertions": [clause(c) for c in hits if c.source == "ingest"],
        "p1": int(bool(rank) and rank[0] in gold),
        "r3": 1 - len(missing) / len(gold),
        "complete3": int(not missing),
        "missing3": sorted(missing),
        "mrr": mrr(gold, rank),
        "distractor1": int(bool(rank) and rank[0] == row.get("distractor")),
        "ms": round(ms, 4),
        "ce_pairs": pairs,
        "evidence_chars": sum(len(c.index_text) for c in hits[:3]),
    }


def summarize(rows: Rows) -> dict:
    scores = {}
    for name in rows[0]["arms"]:
        items = [r["arms"][name] for r in rows]
        times = [i["ms"] for i in items]
        multi = [r["arms"][name] for r in rows if len(r["required"]) > 1]
        scores[name] = {
            key: round(mean(i[key] for i in items), 6)
            for key in ("p1", "r3", "complete3", "mrr", "ce_pairs", "evidence_chars")
        }
        scores[name].update(
            count=len(rows),
            complete=sum(i["complete3"] for i in items),
            multi_count=len(multi),
            multi_complete=sum(i["complete3"] for i in multi),
            distractors=sum(bool(r.get("distractor")) for r in rows),
            distractor_first=sum(i["distractor1"] for i in items),
            mean_ms=round(mean(times), 3),
            p50_ms=round(percentile(times, 50), 3),
            p95_ms=round(percentile(times, 95), 3),
        )
    return scores


def compare(rows: Rows, before: str, after: str) -> dict:
    """Paired changes preserve regressions as well as aggregate scores."""
    result = {}
    for metric in ("p1", "complete3", "r3"):
        a = [r["id"] for r in rows if r["arms"][after][metric] > r["arms"][before][metric]]
        b = [r["id"] for r in rows if r["arms"][after][metric] < r["arms"][before][metric]]
        result[metric] = {"better": a, "worse": b, "tied": len(rows) - len(a) - len(b)}
    return result


# Frozen copy of the predecessor for a paired, same-snapshot comparison.
def old_bundle(query: str, ranked: list[RetrievedChunk]) -> list[RetrievedChunk]:
    # Keep published IDs stable, but do not present a version label as the rule itself.
    if "版本" not in query:
        ranked = [
            c
            for c in ranked
            if not re.fullmatch(r"\s*(?:政策|规则|文档)?版本\s*[:：]\s*[\w.\-]+\s*", c.content)
        ]
    snap = current_snapshot()
    if not snap:
        return ranked[:6]
    # Terms like NEW10 occur only in a heading. Do not replace a general
    # rule by an exception for a different sale or customer tier.
    codes = set(re.findall(r"(?<![a-zA-Z])[A-Z]+[0-9]+(?![a-zA-Z0-9])", query.upper()))
    sections = [c for c in snap.chunks if c.section]
    direct = [
        c
        for c in sections
        if codes.intersection(re.findall(r"[A-Z]+\d+", (c.section or "").upper()))
    ]
    if not direct:
        if (
            re.search("退货|退换货|无理由", query)
            and re.search("普通商品|一般商品|非定制|无理由", query)
            and not re.search("质量|过期|时效外|损坏|破损|开封|已拆", query)
        ):
            general = [
                c for c in sections if "无理由退货" in (c.section or "") and "签收" in c.content
            ]
            if general:
                ranked = list({c.chunk_id: c for c in [*general, *ranked]}.values())
        return ranked[:6]
    if "定制" in query:
        direct.extend(
            c for c in sections if "定制" in c.content and any(code in c.content for code in codes)
        )
    if re.search("一起|同用|同时|叠加|同单", query):
        direct.extend(
            c
            for c in sections
            if c.document_id == direct[0].document_id
            and ("叠加" in (c.section or "") or "包邮券" in query and "包邮券" in (c.section or ""))
        )
    ordered = {c.chunk_id: c for c in [*direct, *ranked]}
    return list(ordered.values())[:6]


def one_per_document(query: str, hits: Hits) -> Hits:
    """A common deduplication ablation. May evict complementary clauses."""
    seen: set[str] = set()
    chosen = []
    for hit in hits:
        if hit.document_id not in seen:
            seen.add(hit.document_id)
            chosen.append(hit)
    return chosen


def elapsed(start: float) -> float:
    return (perf_counter() - start) * 1000


async def measure(row: dict, snap: KnowledgeSnapshot, rerank: DocumentReranker, k: int) -> dict:
    query = row["query"]
    arms: dict[str, dict] = {}
    stages: dict[str, float] = {}
    for depth in (3, 8):
        start = perf_counter()
        lexical = snap.retriever._bm25.search(query, top_k=depth)
        bm = elapsed(start)
        start = perf_counter()
        dense = await snap.retriever._vector.search(query, top_k=depth)
        vec = elapsed(start)
        if len(dense) != depth or len(lexical) != depth:
            raise RuntimeError("Missing channel, refusing to score a degraded retrieval")
        start = perf_counter()
        fused = reciprocal_rank_fusion([lexical, dense], k=k)[:depth]
        fusion = elapsed(start)
        start = perf_counter()
        hits = await rerank.rerank(query, fused, top_n=5)
        ce = elapsed(start)
        full = bm + vec + fusion + ce
        for component, cost in zip(
            ("bm25", "dense", "fusion", "ce"), (bm, vec, fusion, ce), strict=True
        ):
            stages[f"{component}_{depth}"] = round(cost, 4)
        if depth == 8:
            arms["bm25"] = score(row, lexical[:5], bm, 0)
            arms["dense"] = score(row, dense[:5], vec, 0)
            arms["rrf"] = score(row, fused[:5], bm + vec + fusion, 0)
        start = perf_counter()
        selected = policy_bundle(query, fused[:5])
        select_ms = elapsed(start)
        stages[f"rrf_selector_{depth}"] = round(select_ms, 4)
        arms[f"rrf_selected_{depth}"] = score(row, selected, bm + vec + fusion + select_ms, 0)
        arms[f"ce_{depth}"] = score(row, hits, full, depth)
        selectors: dict[str, Callable[[str, Hits], Hits]] = {
            "prior": old_bundle,
            "selected": policy_bundle,
        }
        if depth == 8:
            selectors["document_cap"] = one_per_document
        for name, selector in selectors.items():
            start = perf_counter()
            selection = selector(query, hits)
            cost = elapsed(start)
            stages[f"{name}_{depth}"] = round(cost, 4)
            arms[f"{name}_{depth}"] = score(row, selection, full + cost, depth)
    depth = policy_depth(query, simple=3, expanded=8)
    arms["adaptive"] = arms[f"selected_{depth}"]
    arms["adaptive_rrf"] = arms[f"rrf_selected_{depth}"]
    return {**row, "adaptive_depth": depth, "stages_ms": stages, "arms": arms}


async def run(split: str) -> dict:
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or settings.app_env != "production"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.knowledge_auto_bootstrap
        or "@pg:5432/cs" not in str(settings.database_url)
        or settings.qdrant_url != "http://qdrant:6333"
    ):
        raise RuntimeError("Use compose.verify.yaml with ISOLATED_BENCHMARK=1 only")
    app = await build_container(settings)
    try:
        if not app.snapshots or not isinstance(app.snapshots.embedder, BgeM3EmbeddingProvider):
            raise RuntimeError("Local BGE is required")
        snap = await app.snapshots.current()
        if not isinstance(snap.store, QdrantVectorStore) or snap.store.count() != len(snap.chunks):
            raise RuntimeError("Published Qdrant collection is missing or incomplete")
        cases = read_cases(split)
        validate_cases(cases, snap.chunks)
        provider = CrossEncoderRerankProvider(settings)
        if not provider.available:
            raise RuntimeError(provider.load_error)
        reranker = DocumentReranker(provider)
        with pin_snapshot(snap):
            await measure(
                {"query": "请问怎么查售后规则", "group": "warmup", "required": ["warmup"]},
                snap,
                reranker,
                settings.rrf_k,
            )
            rows = [await measure(case, snap, reranker, settings.rrf_k) for case in cases]
        return {
            "split": split,
            "utc": datetime.now(UTC).isoformat(),
            "dataset_sha256": hashlib.sha256(SPLITS[split].read_bytes()).hexdigest(),
            "selector_sha256": hashlib.sha256(
                (Path(__file__).resolve().parents[2] / "app/retrieval/evidence.py").read_bytes()
            ).hexdigest(),
            "snapshot": snap.version_id,
            "clause_ids": {clause(c): c.chunk_id for c in snap.chunks},
            "evaluator_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "docs": len(_unique_stems(snap.chunks)),
            "chunks": len(snap.chunks),
            "embedding": settings.local_embedding_model,
            "store": "Qdrant",
            "reranker": settings.cross_encoder_model,
            "rrf_k": settings.rrf_k,
            "omp_num_threads": os.getenv("OMP_NUM_THREADS"),
            "notes": "Single query, uncached. Paired costs sum shared measured stages, not end-to-end. One warmup excluded. No LLM calls. Raw scores use separate scales (0 for inserted snapshot clauses).",
            "summary": summarize(rows),
            "by_group": {
                g: summarize([r for r in rows if r["group"] == g])
                for g in sorted({r["group"] for r in rows})
            }
            if split != "legacy"
            else {},
            "paired": {
                f"{a}_vs_{b}": compare(rows, a, b)
                for a, b in [
                    ("bm25", "ce_8"),
                    ("ce_8", "document_cap_8"),
                    ("prior_3", "selected_3"),
                    ("prior_8", "selected_8"),
                    ("selected_3", "selected_8"),
                    ("prior_3", "adaptive"),
                    ("ce_3", "adaptive"),
                    ("selected_3", "adaptive"),
                    ("adaptive_rrf", "adaptive"),
                ]
            },
            "rows": rows,
        }
    finally:
        await app.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", required=True, choices=SPLITS)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    data = asyncio.run(run(args.split))
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(json.dumps(data["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
