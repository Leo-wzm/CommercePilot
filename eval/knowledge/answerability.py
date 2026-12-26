"""Selective answering *probe* on the frozen retrieval questions.

No chat, prompt, production service, network or customer records.  Tune cutoffs
on answerable transfer examples only, never on either 60-question check.
The corpus-level "insufficient" label is distinct from a retriever miss.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import re
import sys
import unicodedata
from collections import Counter
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter

from eval import evidence_transfer as study
from eval.evidence_transfer import Hits, Row

ARCHIVE = study.ROOT / "eval/reports/persistent/evidence-transfer-switch.json"
ARCHIVE_HASH = "61fdcaac8ef707f254e3279943e44e4fc036bca62316910bb5cb1e804a86bf69"
DEV = ("transfer",)
VALID = ("confirmation", "final")
CONTROL = ("rag_eval", "policy_dev", "policy_holdout")
# Low values mean "review". Each component uses only the question and retrieved evidence.
CANDIDATES = ("top_ce", "ce_gap", "returned_score", "lexical", "qualifiers", "minimum")
# Entity/field typing is intentionally generic and incomplete. A supporting field
# somewhere in three snippets cannot establish that it refers to the right event.
_NUM = r"(?:\d+(?:\.\d+)?|[零一二三四五六七八九十百千万两]+)\s*"
_FIELDS = {
    "duration": (
        r"多久|多长时间|几(?:个)?(?:工作日|小时|天|分钟|个月|周|年)|多少(?:个)?(?:工作日|天|小时|分钟|月|年)",
        _NUM
        + r"(?:个)?(?:工作日|小时|天|日|分钟|个月|月|年|周)|即时|实时|当日|当天|次日|立即|随时",
    ),
    "clock": (r"几点|几时|几点钟", r"\d{1,2}\s*[:：时点]|全天|24\s*小时"),
    "amount": (
        r"多少钱|几块|多少元|多少块|多贵|金额是多少|收费多少|多少费用|什么价格",
        _NUM + r"(?:块|元)|免费|免收|不收费|实付|原价|金额",
    ),
    "ratio": (r"百分之几|比例多少|几折|多少折|多少个百分点", _NUM + r"(?:%|折|成)|百分之"),
    "count": (
        r"几(?:人|名|位|件|次|张)|多少(?:人|名|位|件|次|张)",
        _NUM + r"(?:位|人|件|次|张|名)",
    ),
    "price_unit": (
        r"(?:每|一)(?:米|公斤|千克|克|斤|公里|小时|件)(?:收|要|付|多少|几|的费)",
        r"(?:每|元/)(?:米|公斤|千克|克|斤|公里|小时|件)",
    ),
}
_PERIOD = re.compile(
    r"20[0-9]{2}年|(?:明|去|前|后)年|上(?:个)?月|下(?:个)?月|旧版|老版|历史版本|上次|下次"
)
_CODE = re.compile(r"(?<![a-z0-9_])[a-z]+(?:_\w+|\d+)(?![a-z0-9_])", re.ASCII)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).lower()


def conditions(query: str, selected: Hits) -> tuple[list[str], list[str]]:
    q = normalize(query)
    body = normalize("\n".join((c.section or "") + "\n" + c.content for c in selected[:3]))
    fields = {
        kind: bool(re.search(value, body))
        for kind, (ask, value) in _FIELDS.items()
        if re.search(ask, q)
    }
    for kind, rule in (("period", _PERIOD), ("code", _CODE)):
        for entity in rule.findall(q):
            fields[kind + "=" + entity] = entity in body
    return sorted(fields), sorted(k for k, v in fields.items() if not v)


def observe(query: str, ranked: Hits, selected: Hits) -> Row:
    """No gold IDs, answerability, group or split are accepted by this function."""
    if len(ranked) < 2 or not selected or any(c.source != "rerank" for c in ranked):
        raise ValueError("An actual CE ranking and nonempty final evidence are required")
    scores = [float(c.score) for c in ranked]
    if not all(map(math.isfinite, scores)) or scores != sorted(scores, reverse=True):
        raise ValueError("Nonfinite or unordered CE scores")
    fields, missing = conditions(query, selected)
    # Exclude English filenames. Count Chinese bigrams and Latin identifiers
    # in the same three sections given to the evidence consumer.
    tokens = study.terms(query)
    active: set[str] = set().union(
        *(study.terms((c.section or "") + "\n" + c.content) for c in selected[:3])
    )
    values = {
        "top_ce": scores[0],
        "ce_gap": scores[0] - scores[1],
        "returned_score": float(selected[0].score),
        "lexical": len(tokens & active) / len(tokens) if tokens else 0.0,
        "qualifiers": 1.0 - len(missing) / len(fields) if fields else 1.0,
    }
    if not all(map(math.isfinite, values.values())):
        raise ValueError("Nonfinite features")
    return {
        "features": values,
        "fields": fields,
        "missing": missing,
        "prior_probe": study.review(query, selected),
        "ce_scores": scores,
        "returned_source": selected[0].source,
        "same_top": selected[0].chunk_id == ranked[0].chunk_id,
    }


def cut(scores: list[float], budget: int) -> float:
    """Strict comparison below the next order statistic conservatively handles ties."""
    if not scores or not 0 <= budget < 100 or not all(map(math.isfinite, scores)):
        raise ValueError("Bad calibration sample or budget")
    return sorted(scores)[len(scores) * budget // 100]


def percentiles(features: dict[str, float], ref: dict[str, list[float]]) -> float:
    # Minimum of empirical CDFs, each estimated on DEVELOPMENT positives only.
    return min(sum(z <= features[name] for z in xs) / len(xs) for name, xs in ref.items())


def signals(features: dict[str, float], ref: dict[str, list[float]]) -> dict[str, float]:
    return {**features, "minimum": percentiles(features, ref)}


def calibrate(dev: list[Row]) -> Row:
    if any(r["split"] not in DEV for r in dev):
        raise ValueError("Only transfer development rows may set a cutoff")
    positives = [r["features"] for r in dev if r["answerable"]]
    ref = {
        key: sorted(x[key] for x in positives)
        for key in ("top_ce", "ce_gap", "lexical", "qualifiers")
    }
    directional = [signals(x, ref) for x in positives]
    return {
        "n_positive": len(positives),
        "reference": ref,
        "cutoffs": {
            f"{name}_{budget}": cut([v[name] for v in directional], budget)
            for budget in (5, 10)
            for name in CANDIDATES
        },
    }


def decisions(features: dict[str, float], prior: bool, missing: bool, fit: Row) -> dict[str, bool]:
    """True means suggest verification, never a production rejection."""
    values = signals(features, fit["reference"])
    ready = {
        label: values[label.rsplit("_", 1)[0]] < threshold
        for label, threshold in fit["cutoffs"].items()
    }
    return {
        "always_answer": False,
        "always_review": True,
        "prior_probe": prior,
        "missing_scope": missing,
        **ready,
    }


def proportion(k: int, n: int) -> float | None:
    return round(k / n, 6) if n else None


def rejection(rows: list[Row], name: str) -> Row:
    """Corpus answerability is primary. Do not count an operational miss as unanswerable."""
    good = [r for r in rows if r["answerable"]]
    unknown = [r for r in rows if not r["answerable"]]
    tp = sum(bool(r["decisions"][name]) for r in unknown)
    fp = sum(bool(r["decisions"][name]) for r in good)
    # A second view isolates clause labels from looser legacy document-only labels.
    detail = [r for r in rows if r["split"] != "rag_eval"]
    incomplete = [r for r in detail if r["answerable"] and not r["full"]]
    sufficient = [r for r in detail if r["full"]]
    served = [r for r in detail if not r["decisions"][name]]
    versions = [r for r in unknown if r["group"] == "unknown_version"]
    specifics = [r for r in unknown if r["group"] == "unknown_detail"]
    return {
        "available": len(good),
        "unknown": len(unknown),
        "blocked_unknown": tp,
        "blocked_version": sum(r["decisions"][name] for r in versions),
        "blocked_detail": sum(r["decisions"][name] for r in specifics),
        "false_reject": fp,
        "unknown_served": len(unknown) - tp,
        "unknown_recall": proportion(tp, len(unknown)),
        "false_reject_rate": proportion(fp, len(good)),
        "review_precision": proportion(tp, tp + fp),
        "coverage": proportion(len(rows) - tp - fp, len(rows)),
        "clause_only": {
            "n": len(detail),
            "complete": len(sufficient),
            "blocked_complete": sum(r["decisions"][name] for r in sufficient),
            "incomplete": len(incomplete),
            "blocked_incomplete": sum(r["decisions"][name] for r in incomplete),
            "evidence_gap_among_served": proportion(
                sum(not r["full"] for r in served), len(served)
            ),
        },
    }


def auc(rows: list[Row], name: str) -> float | None:
    pos = [r["signals"][name] for r in rows if r["answerable"]]
    neg = [r["signals"][name] for r in rows if not r["answerable"]]
    if not pos or not neg:
        return None
    return round(
        sum(1.0 if a > b else 0.5 if a == b else 0.0 for a in pos for b in neg)
        / (len(pos) * len(neg)),
        6,
    )


def analyze(observed: list[Row]) -> Row:
    if len({r["id"] for r in observed}) != len(observed):
        raise ValueError("Duplicate question")
    dev = [r for r in observed if r["split"] in DEV]
    fit = calibrate(dev)
    result = []
    for row in observed:
        result.append(
            {
                **row,
                "signals": signals(row["features"], fit["reference"]),
                "decisions": decisions(
                    row["features"], bool(row["prior_probe"]), bool(row["missing"]), fit
                ),
            }
        )
    splits = {
        "dev": DEV,
        "confirmation": VALID[:1],
        "final": VALID[1:],
        "checks": VALID,
        "positive_controls": CONTROL,
        "all": DEV + VALID + CONTROL,
    }
    if Counter(r["split"] for r in observed) != Counter(
        transfer=64, confirmation=60, final=60, rag_eval=65, policy_dev=32, policy_holdout=32
    ):
        raise ValueError("Expected 313 questions from six frozen files")
    summary = {}
    for label, names in splits.items():
        batch = [r for r in result if r["split"] in names]
        summary[label] = {
            "n": len(batch),
            "non_ce_first": sum(r["returned_source"] != "rerank" for r in batch),
            "changed_first": sum(not r["same_top"] for r in batch),
            "auc": {k: auc(batch, k) for k in CANDIDATES},
            "metrics": {s: rejection(batch, s) for s in result[0]["decisions"]},
        }
    return {"calibration": fit, "summary": summary, "rows": result}


def archive() -> Row:
    if study.file_sha(ARCHIVE) != ARCHIVE_HASH:
        raise ValueError("Wrong frozen retrieval archive")
    old = json.loads(ARCHIVE.read_text(encoding="utf-8"))
    for path, sha in {
        **old["app_sha256_lf"],
        "retrieval/verification.py": old["switch_sha256_lf"],
    }.items():
        if study.digest((study.ROOT / "app" / path).read_text(encoding="utf-8")) != sha:
            raise ValueError(f"Expected the frozen retrieval path ({path})")
    if study.digest(Path(study.__file__).read_text(encoding="utf-8")) != old["script_sha256_lf"]:
        raise ValueError("Changed retrieval study")
    return old


async def measure() -> Row:
    study.assert_offline()
    import torch
    from qdrant_client import QdrantClient

    from app.agents.nodes.retrieval import retrieval_node
    from app.config.settings import Settings
    from app.core.enums import RetrievalStrategy
    from app.providers.embeddings import BgeM3EmbeddingProvider
    from app.providers.fake import OfflineLLMProvider
    from app.providers.reranker import CrossEncoderRerankProvider
    from app.retrieval import snapshots
    from app.retrieval.bm25 import BM25Retriever
    from app.retrieval.cache import RetrievalCache
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.query_rewrite import QueryRewriter
    from app.retrieval.reranker import DocumentReranker
    from app.retrieval.self_rag import SelfRAGLoop
    from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
    from app.retrieval.vector import QdrantVectorStore, build_records

    frozen = archive()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    for tag, hashes in frozen["models"].items():
        folder = study.MODEL_DIR / tag
        if not folder.is_dir() or any(folder.rglob("*.py")):
            raise ValueError("Expected the original read-only numeric models")
        present = {
            p.relative_to(folder).as_posix(): study.file_sha(p)
            for p in folder.rglob("*")
            if p.suffix in {".json", ".safetensors", ".model", ".txt"}
        }
        if present != hashes:
            raise ValueError("Unexpected model data")
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="production",
        unstructured_enabled=False,
        knowledge_auto_bootstrap=False,
        local_embedding_model=str(study.MODEL_DIR / "bge-small-zh-v1.5"),
        cross_encoder_model=str(study.MODEL_DIR / "bge-reranker-base"),
        local_embedding_device="cpu",
        cross_encoder_device="cpu",
        mcp_enabled=False,
        verify_policy_depth=True,
    )
    if settings.llm_configured or settings.embedding_configured:
        raise RuntimeError("Paid APIs are forbidden")
    for name, value in frozen["settings"].items():
        if getattr(settings, name) != value:
            raise ValueError("Retrieval config differs")
    embedder = BgeM3EmbeddingProvider(settings)
    provider = CrossEncoderRerankProvider(settings)
    if not embedder.available or not provider.available or provider.backend != "cross-encoder":
        raise RuntimeError("Degraded models refused")
    chunks = study.corpus()
    lookup = {c.chunk_id: c for c in chunks}
    features = await embedder.embed([c.index_text for c in chunks])
    store = QdrantVectorStore(":memory:", "answerability", embedder.dim)
    store._client = QdrantClient(":memory:")  # type: ignore[assignment]
    try:
        store.upsert(build_records(chunks, features))
        if store.count() != len(chunks):
            raise RuntimeError("Qdrant insert failed")
        vector = snapshots.SnapshotVector(store, embedder, lookup)
        regular = HybridRetriever(BM25Retriever(chunks), vector, rrf_k=settings.rrf_k)
        headed = snapshots.HeadingRetriever(
            chunks, vector, rrf_k=settings.rrf_k, cache=RetrievalCache()
        )
        snap = KnowledgeSnapshot(study.SOURCE_SHA, chunks, regular, store, headed)
        llm = OfflineLLMProvider()
        writer = QueryRewriter(llm)
        ranked: Hits = []
        candidates: list[str] = []

        class Capture(DocumentReranker):
            async def rerank(self, query: str, chunks: Hits, *, top_n: int) -> Hits:
                candidates.extend(study.key(lookup[c.chunk_id]) for c in chunks)
                result = await super().rerank(query, chunks, top_n=top_n)
                ranked.extend(result)
                return result

        reranker = Capture(provider)
        loop = SelfRAGLoop(regular, reranker, writer, llm, settings)
        observed = []
        with pin_snapshot(snap):
            for index, case in enumerate(frozen["rows"], 1):
                query = case["query"]
                ranked.clear()
                candidates.clear()
                out = await retrieval_node(
                    {"user_query": query, "strategy": RetrievalStrategy.SINGLE},
                    retriever=regular,
                    reranker=reranker,
                    rewriter=writer,
                    self_rag=loop,
                    settings=settings,
                )
                selected = out["retrieved_chunks"]
                before = perf_counter()
                sample = observe(query, ranked, selected)
                micros = round((perf_counter() - before) * 1e6, 2)
                # Do not expose the annotation or prior ranking to any model.
                old = case["arms"]["candidate"]
                if (
                    out["rewritten_queries"] != [query]
                    or candidates != case["candidates"]["candidate"]
                    or [study.key(lookup[c.chunk_id]) for c in selected] != old["hits"]
                    or sample["prior_probe"] != old["review"]
                ):
                    raise ValueError("Retrieval drift from the frozen experiment")
                observed.append(
                    {
                        **sample,
                        "extra_features_us": micros,
                        "id": case["id"],
                        "split": case["split"],
                        "group": case["group"],
                        "answerable": case["answerable"],
                        "full": old.get("complete3", False),
                        "ranked": [study.key(lookup[c.chunk_id]) for c in ranked],
                        "returned": old["hits"],
                    }
                )
                if index % 20 == 0:
                    print(
                        "answerability",
                        index,
                        "of",
                        len(frozen["rows"]),
                        file=sys.stderr,
                        flush=True,
                    )
        return {
            "utc": datetime.now(UTC).isoformat(),
            "frozen_input_sha256": ARCHIVE_HASH,
            "script_sha256_lf": study.digest(Path(__file__).read_text("utf8")),
            "scope": "Corpus gap. Earlier labels used for retrieval design. Thresholds fit only on transfer positives.",
            "model": "bge-reranker-base via CrossEncoderRerankProvider.rerank",
            "ce_pairs": sum(x["arms"]["candidate"]["pairs"] for x in frozen["rows"]),
            "mean_feature_us": round(mean(x["extra_features_us"] for x in observed), 2),
            **analyze(observed),
        }
    finally:
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--verify", type=Path, help="Check archived scoring without loading a model"
    )
    args = parser.parse_args()
    if args.verify:
        report = json.loads(args.verify.read_text(encoding="utf-8"))
        if report["frozen_input_sha256"] != study.file_sha(ARCHIVE):
            raise ValueError("Different input")
        expected = analyze(report["rows"])
        if any(report[k] != v for k, v in expected.items()):
            raise ValueError("Scoring discrepancy")
        print("Verified 313 rows, cutoffs and metrics.")
        return
    print(json.dumps(asyncio.run(measure()), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
