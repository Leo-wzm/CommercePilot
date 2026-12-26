"""Reproduce single-hop evidence selection in isolated, offline Docker images.

No controller, customer data, paid LLM, external vector DB or shared cache. The
source and current images each run their installed retrieval_node. Extra arms
consume one fixed pool of eight identical RRF candidates per query. The gold
side of the file is accessed after all rankers receive only the query.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import re
import sys
import unicodedata
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from app.retrieval.chunking import chunk_markdown
from app.retrieval.cleaning import dedupe_chunks
from app.retrieval.ingest import category_for_stem
from app.schemas.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval/dataset/evidence_transfer.jsonl"
DATA_SHA = "03cf1e19f1f0a06ce5e79118a74cfce11f9f2309b325870b1bc37fb5ab37064a"
SOURCE_SHA = "e0214170c387e5996d312765eec01bf7a2aae9b47334b7e87a022252687ab476"
MODEL_DIR = Path("/app/data/models/local")
Row = dict[str, Any]
Hits = list[RetrievedChunk]
VERSION = re.compile(r"\s*(?:政策|规则|文档)?版本\s*[:：]\s*[\w.\-]+\s*")
SKIP = re.compile(r"不是(?:来)?问|并非|别(?:再)?(?:说|拿|解释)|不问|不是要求|没要求|不想问|不是")
SPLIT = re.compile(r"[。？！?!；;，,]+")
SPAN = re.compile(r"[一-龥]+|[a-z0-9_]+")


def digest(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def key(chunk: RetrievedChunk) -> str:
    return f"{chunk.title}#{chunk.section}"


def corpus() -> Hits:
    chunks: Hits = []
    checksum = hashlib.sha256()
    for path in sorted((ROOT / "knowledge").glob("*.md")):
        text = path.read_text(encoding="utf-8")
        checksum.update((path.name + "\0" + text + "\0").encode())
        doc = f"{path.stem}_{digest(json.dumps(path.name))[:12]}"
        revision = digest(text)
        parts = chunk_markdown(
            text,
            document_id=doc,
            title=path.stem,
            category=category_for_stem(path.stem),
            source=path.name,
            policy_version=revision,
        )
        heading = text.strip().splitlines()[0].removeprefix("# ").strip()
        for index, chunk in enumerate(dedupe_chunks(parts)):
            chunk.chunk_id = f"{doc}_{revision[:12]}_{index:04d}"
            chunk.knowledge_version = SOURCE_SHA
            chunk.metadata["heading"] = heading
            chunks.append(chunk)
    if checksum.hexdigest() != SOURCE_SHA:
        raise ValueError("Frozen policy library changed")
    if len({key(c) for c in chunks}) != len(chunks):
        raise ValueError("Multiple chunks per policy section require new annotations")
    return chunks


CONFIRM_SHA = "423ce220815f65c6bcf04896d22ab6cd84f43e749a56e03795b107a7cb26dba6"


FINAL_SHA = "4e6b8275479bf9eb4f069e65500532d2270b6c0a1e46376ef470af9dd156ce3a"


def load_cases(chunks: Hits, *, confirmation: bool = False, final: bool = False) -> list[Row]:
    if final and confirmation:
        raise ValueError("Use a single frozen split")
    path = DATA.with_name("evidence_transfer_confirmation.jsonl") if confirmation else DATA
    if final:
        path = DATA.with_name("evidence_transfer_final.jsonl")
    raw = path.read_text(encoding="utf-8")
    if digest(raw) != (FINAL_SHA if final else CONFIRM_SHA if confirmation else DATA_SHA):
        raise ValueError("Unexpected transfer set revision")
    rows = [json.loads(line) for line in raw.splitlines()]
    known = {key(c) for c in chunks if not VERSION.fullmatch(c.content)}
    for row in rows:
        required = set(row["required"])
        if not (
            row["answerable"] is bool(required)
            and len(required) == len(row["required"]) <= 3
            and required <= known
            and row["lure"] in known - required
            and row["reference"].strip()
        ):
            raise ValueError(f"Invalid clause annotation {row['id']}")
    if len({r["id"] for r in rows}) != len(rows) or len({r["query"] for r in rows}) != len(rows):
        raise ValueError("Duplicate case")
    return rows


def terms(text: str) -> set[str]:
    """Chinese bigrams and whole Latin identifiers, without a query-specific thesaurus."""
    words: set[str] = set()
    for span in SPAN.findall(unicodedata.normalize("NFKC", text).lower()):
        if span.isascii():
            words.add(span)
        else:
            words.update(span[i : i + 2] for i in range(len(span) - 1))
    return words


def focus(query: str) -> tuple[list[set[str]], set[str]]:
    """Set aside explicit topic corrections. Leave ordinary state negations intact."""
    parts = [x.strip() for x in SPLIT.split(query) if x.strip()]
    requests, excluded = [], set()
    for i, part in enumerate(parts):
        if i + 1 < len(parts) and SKIP.search(part) and "是不是" not in part:
            excluded.update(terms(part))
        elif words := terms(part):
            requests.append(words)
    active = set().union(*requests)
    return requests, excluded - active


def mmr(ranked: Hits, vectors: dict[str, list[float]]) -> Hits:
    """Diversity control. Lambda=0.7, normalized rank versus document cosine."""
    rest = list(enumerate(ranked))
    selected: Hits = []
    while rest:

        def value(entry: tuple[int, RetrievedChunk]) -> float:
            i, chunk = entry
            relevance = 1 - i / max(1, len(ranked) - 1)
            similarity = max(
                (
                    sum(
                        x * y
                        for x, y in zip(vectors[chunk.chunk_id], vectors[c.chunk_id], strict=True)
                    )
                    for c in selected
                ),
                default=0.0,
            )
            return 0.7 * relevance - 0.3 * similarity

        winner = max(rest, key=value)
        selected.append(winner[1])
        rest.remove(winner)
    return selected


def allocate(query: str, ranked: Hits, headings: dict[str, str], *, cover: bool) -> Hits:
    """Greedy residual question coverage, weighted by within-pool term rarity."""
    aspects, negative = focus(query)
    if not aspects:
        return ranked[:]
    features = [terms(headings[c.document_id] + "\n" + c.index_text) for c in ranked]
    counts = Counter(term for bag in features for term in bag)
    weights = {t: 1 + math.log((len(ranked) + 1) / (n + 1)) for t, n in counts.items()}

    def mass(bag: set[str]) -> float:
        return sum(weights[t] for t in sorted(bag) if t in weights)

    common = set().union(*aspects)
    remaining = list(range(len(ranked)))
    seen: set[str] = set()
    result: Hits = []
    while remaining:

        def merit(i: int) -> float:
            prior = 1 - i / max(1, len(ranked) - 1)
            active = features[i] & common
            topical = mass(active) / max(1, mass(common))
            excluded = mass(negative & features[i]) / max(1, mass(negative))
            relevance = 0.65 * prior + 0.35 * topical - 0.30 * excluded
            if not cover or not result:
                return relevance
            residual = max(mass((active - seen) & a) / max(1, mass(a)) for a in aspects)
            return 0.65 * relevance + 0.35 * residual

        best = max(remaining, key=merit)
        remaining.remove(best)
        result.append(ranked[best])
        seen.update(features[best])
    return result


_YEAR = re.compile(r"20[0-9]{2}年")
_CHANGED = re.compile(r"当年|那次|以前|当时|旧版|逐条对比|历史|老活动|原先|生效日|哪天开始变")
_EVENT = re.compile(r"明年|后年|下个月|下月|下一次|下次|上次|前年|去年|上个月")
_UNITS = (
    (r"每米|一米|每公斤|一公斤|每千克", r"每米|元/米|一米|每公斤|元/公斤|首重|续重"),
    (r"几个人|多少人", r"\d+\s*(位|人|名)"),
    (r"几小时|几天|几个工作日", r"\d+\s*(小时|天|日|分钟|工作日|个月)"),
    (r"几块|多少钱|多少元", r"\d+\s*元"),
)


def review(query: str, selected: Hits) -> list[str]:
    """Preflight signals only. Never treat the absence of a flag as entailment."""
    excerpt = "\n".join(c.content for c in selected[:3])
    reasons = []
    if (_YEAR.search(query) and _CHANGED.search(query)) or _EVENT.search(query):
        reasons.append("version")
    if any(re.search(ask, query) and not re.search(unit, excerpt) for ask, unit in _UNITS):
        reasons.append("missing_unit")
    return reasons


def score(row: Row, hits: Hits, ms: float, pairs: int) -> Row:
    labels = [key(c) for c in hits]
    prefix, gold = labels[:3], set(row["required"])
    item: Row = {
        "hits": labels,
        "pairs": pairs,
        "ms": round(ms, 3),
        "chars3": sum(len(c.index_text) for c in hits[:3]),
        "lure1": row["lure"] in labels[:1],
        "lure3": row["lure"] in prefix,
        "review": review(row["query"], hits),
    }
    if row["answerable"]:
        docs = {tag.partition("#")[0] for tag in gold}
        missing = gold - set(prefix)
        item.update(
            first=bool(gold.intersection(prefix[:1])),
            complete3=not missing,
            complete5=gold.issubset(labels[:5]),
            recall3=1 - len(missing) / len(gold),
            missing3=sorted(missing),
            documents3=docs.issubset(tag.partition("#")[0] for tag in prefix),
        )
    return item


def summarize(rows: list[Row]) -> Row:
    result = {}
    for name in rows[0]["arms"]:
        values = [r["arms"][name] for r in rows]
        known = [v for v in values if "complete3" in v]
        unknown = [v for v in values if "complete3" not in v]
        multi = [r["arms"][name] for r in rows if len(r["required"]) > 1]
        times = sorted(v["ms"] for v in values)
        result[name] = {
            "answerable": len(known),
            **{
                k: sum(v[k] for v in known)
                for k in ("first", "complete3", "complete5", "documents3", "lure1")
            },
            "document_only": sum(v["documents3"] and not v["complete3"] for v in known),
            "macro_recall3": round(mean(v["recall3"] for v in known), 5),
            "multi": len(multi),
            "multi_complete3": sum(v["complete3"] for v in multi),
            "by_group": {
                group: sum(r["arms"][name]["complete3"] for r in rows if r["group"] == group)
                for group in sorted({r["group"] for r in rows if r["answerable"]})
            },
            "unanswerable": len(unknown),
            "unknown_lure1": sum(v["lure1"] for v in unknown),
            "unknown_lure3": sum(v["lure3"] for v in unknown),
            "unknown_review": sum(bool(v["review"]) for v in unknown),
            "known_review": sum(bool(v["review"]) for v in known),
            "pairs_total": sum(v["pairs"] for v in values),
            "mean_chars3": round(mean(v["chars3"] for v in values), 1),
            "mean_ms": round(mean(times), 3),
            "p95_ms": times[math.ceil(0.95 * len(times)) - 1],
        }
    return result


def paired(rows: list[Row], first: str, second: str) -> Row:
    def delta(r: Row) -> int:
        return int(r["arms"][second]["complete3"]) - int(r["arms"][first]["complete3"])

    known = [r for r in rows if r["answerable"]]
    up = [r["id"] for r in known if delta(r) > 0]
    down = [r["id"] for r in known if delta(r) < 0]
    n = len(up) + len(down)
    p = 2 * sum(math.comb(n, i) for i in range(min(len(up), len(down)) + 1)) / (2**n)
    return {"gains": up, "losses": down, "ties": len(known) - n, "p_two_sided": min(1.0, p)}


def compare_runs(baseline: Row, current: Row) -> Row:
    for field in ("dataset_sha256_lf", "corpus_sha256_lf", "versions", "settings", "models"):
        if baseline[field] != current[field]:
            raise ValueError(f"Unpaired experiment: {field} differs")
    if baseline["label"] != "baseline" or current["label"] != "current":
        raise ValueError("Expected baseline and current nodes")
    rows = []
    for old, new in zip(baseline["rows"], current["rows"], strict=True):
        if any(old[k] != new[k] for k in ("query", "id", "required", "lure", "answerable")):
            raise ValueError("Mismatched cases")
        if old["depth"] == new["depth"] and old["node_candidates"] != new["node_candidates"]:
            raise ValueError("Different candidates at equal depth")
        rows.append({**new, "arms": {"baseline": old["arms"]["baseline"], **new["arms"]}})
    comparisons = [
        ("baseline", "current"),
        ("current", "ce8"),
        ("ce8", "mmr"),
        ("ce8", "heading"),
        ("ce8", "contrast"),
        ("contrast", "coverage"),
        ("ce8", "coverage"),
    ]
    return {
        "summary": summarize(rows),
        "paired": {f"{a}_to_{b}": paired(rows, a, b) for a, b in comparisons},
        "unknown_review": {
            group: {r["id"]: r["arms"]["current"]["review"] for r in rows if r["group"] == group}
            for group in ("unknown_version", "unknown_detail")
        },
        "shared_pool": {
            "depth": 8,
            "complete_ceiling": sum(
                set(r["required"]) <= set(r["pool"]) for r in rows if r["answerable"]
            ),
            "missed_any": [
                r["id"] for r in rows if r["answerable"] and set(r["required"]) - set(r["pool"])
            ],
        },
    }


def milliseconds(t: float) -> float:
    return (perf_counter() - t) * 1000


def file_sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def assert_offline() -> None:
    if (
        os.getenv("EVIDENCE_TRANSFER_OFFLINE") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or not Path("/.dockerenv").is_file()
        or {p.name for p in Path("/sys/class/net").iterdir()} != {"lo"}
        or os.getenv("DEEPSEEK_API_KEY")
        or os.getenv("EMBEDDING_API_KEY")
    ):
        raise RuntimeError("Use the documented offline Docker invocation without keys or network")


REPLAY = {
    "rag_eval": "2de6a3676428d57ecc45379889f4e79403a343711ba93bca11dda2d05534a3d9",
    "policy_dev": "0ea307866df450aa502677deb0a4eac1a63d6fceec2122c4fa391d7d1bdd6993",
    "policy_holdout": "33bff9cbed3a7f66994a58af966520667132bddd3bf9c60ad36eac1887be0e33",
}


def replay_cases(bank: Hits) -> list[Row]:
    known = {key(c) for c in bank}
    docs = {c.title for c in bank}
    rows = [dict(row, split="transfer") for row in load_cases(bank)]
    for stem, expected in REPLAY.items():
        raw = DATA.with_name(stem + ".jsonl").read_text(encoding="utf-8")
        if digest(raw) != expected:
            raise ValueError(f"Unexpected replay set revision {stem}")
        for line in raw.splitlines():
            if not line.startswith("{"):
                continue
            row = json.loads(line)
            legacy = stem == "rag_eval"
            gold = row["relevant_doc_ids"] if legacy else row["required"]
            if not gold or set(gold) - (docs if legacy else known):
                raise ValueError("Unknown clause or document")
            rows.append(
                dict(
                    split=stem,
                    id=row["id"],
                    query=row["query"],
                    group=row.get("group", "document"),
                    answerable=True,
                    required=gold,
                    lure=row.get("distractor"),
                )
            )
    return rows


def replay_score(row: Row, hits: Hits, pairs: int) -> Row:
    """Do not compare unique legacy document positions with clause-level positions."""
    stats = score(row, hits, 0.0, pairs)
    del stats["ms"]
    if row["split"] == "rag_eval":
        ranking = list(dict.fromkeys(c.title for c in hits))
        required = set(row["required"])
        missing = required - set(ranking[:3])
        stats.update(
            first=bool(ranking and ranking[0] in required),
            complete3=not missing,
            complete5=required.issubset(ranking[:5]),
            recall3=1 - len(missing) / len(required),
            missing3=sorted(missing),
            documents3=not missing,
        )
    return stats


def replay_summary(rows: list[Row]) -> Row:
    def summarize_split(part: list[Row]) -> Row:
        stats = {}
        for name in part[0]["arms"]:
            values = [row["arms"][name] for row in part]
            known = [v for v in values if "complete3" in v]
            stats[name] = {
                "answers": len(known),
                "first": sum(v["first"] for v in known),
                "complete3": sum(v["complete3"] for v in known),
                "macro_recall3": round(mean(v["recall3"] for v in known), 6),
                "pairs": sum(v["pairs"] for v in values),
                "first_losses": [
                    r["id"]
                    for r in part
                    if r["answerable"]
                    and r["arms"]["current"]["first"]
                    and not r["arms"][name]["first"]
                ],
                "lure1_unknown": sum(v["lure1"] for v in values if "complete3" not in v),
                **paired(part, "current", name),
            }
            real = sorted(row["actual_ms"][name] for row in part if name in row["actual_ms"])
            if len(real) == len(part):
                stats[name].update(
                    mean_ms=round(mean(real), 3), p95_ms=real[math.ceil(0.95 * len(real)) - 1]
                )
        return stats

    return {
        split: summarize_split([row for row in rows if row["split"] == split])
        for split in ("transfer", *REPLAY, "confirmation", "final")
        if any(r["split"] == split for r in rows)
    }


def needs_verification(query: str) -> bool:
    """Dialogue corrections or separate circumstances plus a check, no hard-coded KB terms."""
    parts = [s for s in SPLIT.split(query) if s.strip()]
    correction = re.search(r"不是(?!不是)|并非|别再|别拿|没要求|不问", query.replace("是不是", ""))
    questions = re.findall(r"[?？]|吗|么|能不能|可不可以|会不会|是否|是不是|怎么|多久", query)
    return bool(
        (len(parts) >= 3 and questions)
        or (len(parts) >= 2 and correction)
        or query.count("？") + query.count("?") >= 2
    )


def title_match(query: str, headings: dict[str, set[str]]) -> bool:
    """Frozen after transfer replay, before reading the confirmation split."""
    words = terms(query)
    return any(
        title in query or len(words & keys) >= 2 for title, keys in headings.items() if title
    )


def confirmation_route(query: str, headings: dict[str, set[str]], depth: int) -> tuple[str, int]:
    if title_match(query, headings):
        return "heading", depth
    if needs_verification(query):
        return "expanded", max(depth, 6)
    return "current", depth


class LocalPhrases:
    """Precompute per-section character bigrams over the pinned, non-version text."""

    def __init__(self, chunks: Hits):
        self.bank = {c.chunk_id: c for c in chunks if not VERSION.fullmatch(c.content)}
        self.body = {
            cid: terms((c.section or "") + "\n" + c.content) for cid, c in self.bank.items()
        }
        self.title = {cid: terms(c.metadata.get("heading", "")) for cid, c in self.bank.items()}
        counts = Counter(t for cid, words in self.body.items() for t in words | self.title[cid])
        self.w = {t: math.log((1 + len(self.bank)) / (1 + n)) for t, n in counts.items()}

    def candidates(
        self, query: str, ordinary: Hits, contextual: Hits, budget: int, *, siblings: bool
    ) -> Hits:
        """Preserve both leading candidates, then use lexical overlap and document context."""
        aspects, _ = focus(query)
        active = set().union(*aspects)
        scores: dict[str, float] = {}
        for cid, body in self.body.items():
            body_hit = active & body
            title_hit = active & self.title[cid]
            scores[cid] = sum(self.w[t] for t in sorted(body_hit)) + 0.6 * sum(
                self.w[t] for t in sorted(title_hit - body_hit)
            )
        scaled = max(max(scores.values()), 1.0)
        order: dict[str, float] = defaultdict(float)
        doc: dict[str, float] = defaultdict(float)
        for pool in (ordinary, contextual):
            for rank, hit in enumerate(pool):
                if hit.chunk_id in self.bank:
                    order[hit.chunk_id] += 1 / (rank + 1)
                    doc[hit.document_id] += 1 / (rank + 1)

        def priority(cid: str) -> float:
            nearby = min(doc[self.bank[cid].document_id], 2.0) / 2 if siblings else 0
            return 0.35 * order[cid] + scores[cid] / scaled + 0.4 * nearby

        seeds = [pool[0].chunk_id for pool in (ordinary, contextual) if pool]
        ids = dict.fromkeys([*seeds, *sorted(self.bank, key=priority, reverse=True)])
        return [self.bank[cid] for cid in ids if cid in self.bank][:budget]


class ReplayStudy:
    """Shared forward passes for exploratory variants, timed separately from actual runs."""

    def __init__(self, snap: Any, reranker: Any, headed: Any):
        self.snap = snap
        self.reranker = reranker
        self.headed = headed
        self.bank = {c.chunk_id: c for c in snap.chunks}
        self.phrases = LocalPhrases(snap.chunks)

    def bundle(self, query: str, ranked: Hits) -> Hits:
        from app.retrieval.evidence import policy_bundle

        return policy_bundle(query, [self.bank[c.chunk_id] for c in ranked[:5]])

    async def replay(self, query: str, depth: int, node: Hits, node_ms: float) -> tuple[Row, Row]:
        clock = perf_counter()
        titled = await self.headed.retrieve(query, top_k=depth)
        ranked = await self.reranker.rerank(query, titled, top_n=5)
        direct = self.bundle(query, ranked)
        heading_ms = milliseconds(clock)
        names: Row = {"current": (node, depth), "heading": (direct, depth)}
        info: Row = {
            "actual_ms": {"current": round(node_ms, 3), "heading": round(heading_ms, 3)},
            "verify": needs_verification(query),
        }
        if not info["verify"]:
            names.update(
                {
                    name: (node, depth)
                    for name in ("select_heading", "local", "expand", "siblings", "title_local")
                }
            )
            info["proposals"] = {}
            return info, names
        start = perf_counter()
        # Shared vectors, two lexical views. Each pool below is scored with the
        # current document title unless its explicit name starts with "title".
        ordinary = await self.snap.retriever.retrieve(query, top_k=depth)
        contextual = [self.bank[c.chunk_id] for c in titled]
        expanded = max(depth, 6)
        broad = (
            ordinary
            if depth == expanded
            else await self.snap.retriever.retrieve(query, top_k=expanded)
        )
        context_broad = (
            contextual
            if depth == expanded
            else [self.bank[c.chunk_id] for c in await self.headed.retrieve(query, top_k=expanded)]
        )
        pools = {
            "local": self.phrases.candidates(query, ordinary, contextual, depth, siblings=False),
            "expand": broad,
            "siblings": self.phrases.candidates(
                query, broad, context_broad, expanded, siblings=True
            ),
        }
        pools["title_local"] = [self.headed.titled(c) for c in pools["siblings"]]
        info["proposals"] = {
            name: [key(self.bank[c.chunk_id]) for c in hits] for name, hits in pools.items()
        }
        names["select_heading"] = (direct, depth)

        def pair(c: RetrievedChunk) -> tuple[str, str]:
            return c.chunk_id, c.title

        union = {pair(c): c for hits in pools.values() for c in hits}
        scores = await self.reranker.rerank(query, list(union.values()), top_n=len(union))
        lookup = {pair(c): c.score for c in scores}
        info["study_union"] = {"pairs": len(union), "ms": round(milliseconds(start), 3)}
        for name, hits in pools.items():
            order = sorted(hits, key=lambda c: lookup[pair(c)], reverse=True)
            names[name] = (self.bundle(query, order), len(hits))
        return info, names


async def measure(label: str) -> Row:
    assert_offline()
    import torch
    from qdrant_client import QdrantClient

    from app.agents.nodes.retrieval import retrieval_node
    from app.config.settings import Settings
    from app.core.enums import RetrievalStrategy
    from app.providers.embeddings import BgeM3EmbeddingProvider
    from app.providers.fake import OfflineLLMProvider
    from app.providers.reranker import CrossEncoderRerankProvider
    from app.retrieval import evidence, snapshots
    from app.retrieval.bm25 import BM25Retriever
    from app.retrieval.hybrid import HybridRetriever
    from app.retrieval.query_rewrite import QueryRewriter
    from app.retrieval.reranker import DocumentReranker
    from app.retrieval.self_rag import SelfRAGLoop
    from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
    from app.retrieval.vector import QdrantVectorStore, VectorRetriever, build_records

    if (label != "baseline") != hasattr(evidence, "policy_depth"):
        raise RuntimeError("Wrong source mounted for the requested node")
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    model_ids = ["bge-small-zh-v1.5", "bge-reranker-base"]
    paths = [MODEL_DIR / name for name in model_ids]
    # This mount contains data and local weights only. Do not import custom model code.
    if any(not p.is_dir() or any(p.rglob("*.py")) for p in paths):
        raise RuntimeError("Expected data-only model mount")
    models = {
        name: {
            p.relative_to(folder).as_posix(): file_sha(p)
            for p in sorted(folder.rglob("*"))
            if p.suffix in {".json", ".safetensors", ".model", ".txt"}
        }
        for name, folder in zip(model_ids, paths, strict=True)
    }
    settings = Settings(  # type: ignore[call-arg]  # pydantic-settings runtime option
        _env_file=None,
        app_env="production",
        unstructured_enabled=False,
        knowledge_auto_bootstrap=False,
        local_embedding_model=str(paths[0]),
        cross_encoder_model=str(paths[1]),
        local_embedding_device="cpu",
        cross_encoder_device="cpu",
        mcp_enabled=False,
    )
    if hasattr(settings, "verify_policy_depth"):
        settings = settings.model_copy(update={"verify_policy_depth": False})
    elif label == "switch":
        raise RuntimeError("The integrated verification switch is absent")
    if settings.llm_configured or settings.embedding_configured:
        raise RuntimeError("Keys are forbidden")
    config = {
        k: getattr(settings, k)
        for k in ("rrf_k", "retrieval_top_k_simple", "retrieval_top_k_complex", "rerank_top_n")
    }
    if list(config.values()) != [60, 3, 8, 5]:
        raise ValueError("Unexpected benchmark settings")
    chunks = corpus()
    annotations = (
        replay_cases(chunks) if label in {"replay", "confirm", "switch"} else load_cases(chunks)
    )
    if label in {"confirm", "switch"}:
        annotations.extend(
            dict(row, split="confirmation") for row in load_cases(chunks, confirmation=True)
        )
    if label == "switch":
        annotations.extend(dict(row, split="final") for row in load_cases(chunks, final=True))
    embedder = BgeM3EmbeddingProvider(settings)
    provider = CrossEncoderRerankProvider(settings)
    if not embedder.available or not provider.available:
        raise RuntimeError(str((embedder.load_error, provider.load_error)))
    features = await embedder.embed([c.index_text for c in chunks])
    vectors = {chunk.chunk_id: v for chunk, v in zip(chunks, features, strict=True)}
    headings = {c.document_id: c.metadata["heading"] for c in chunks}
    store = QdrantVectorStore(":memory:", "evidence_transfer", embedder.dim)
    # The regular QdrantVectorStore performs upsert/search. Inject only the private
    # local client because its default factory takes an HTTP URL.
    store._client = QdrantClient(":memory:")  # type: ignore[assignment]
    try:
        store.upsert(build_records(chunks, features))
        if store.count() != len(chunks):
            raise ValueError("Incomplete Qdrant collection")
        lexical = BM25Retriever(chunks)
        corpus_by_id = {c.chunk_id: c for c in chunks}
        vector = (
            snapshots.SnapshotVector(store, embedder, corpus_by_id)
            if label != "baseline"
            else VectorRetriever(store, embedder)
        )
        # Tap the actual channel results and reranker inputs. Refuse to score a
        # degraded run even if application fallback would otherwise serve it.
        log: Row = {}

        class CheckedRetriever(HybridRetriever):
            async def retrieve(self, query: str, *, top_k: int) -> Hits:
                log["depth"] = top_k
                log["heading"] = False
                log["channels"] = {}
                result = await super().retrieve(query, top_k=top_k)
                log["hits"] = [key(c) for c in result]
                if len(result) != top_k or log["channels"] != {"bm25": top_k, "dense": top_k}:
                    raise ValueError("Degraded hybrid retrieval")
                return result

        class LexicalTap(BM25Retriever):
            def __init__(self, backend: BM25Retriever = lexical) -> None:
                self.backend = backend

            def search(self, query: str, *, top_k: int) -> Hits:
                hits = self.backend.search(query, top_k=top_k)
                log["channels"]["bm25"] = len(hits)
                return hits

        class VectorTap(VectorRetriever):
            def __init__(self) -> None:
                pass

            async def search(self, query: str, *, top_k: int) -> Hits:
                hits = await vector.search(query, top_k=top_k)
                log["channels"]["dense"] = len(hits)
                return hits

        retriever = CheckedRetriever(LexicalTap(), VectorTap(), rrf_k=settings.rrf_k)
        snap = KnowledgeSnapshot(SOURCE_SHA, chunks, retriever, store)
        llm = OfflineLLMProvider()
        writer = QueryRewriter(llm)
        reranker = DocumentReranker(provider)
        loop = SelfRAGLoop(retriever, reranker, writer, llm, settings)
        trial = None
        if label in {"replay", "confirm", "switch"}:
            from app.retrieval.cache import RetrievalCache

            class CheckedHeading(snapshots.HeadingRetriever):
                async def retrieve(self, query: str, *, top_k: int) -> Hits:
                    log["channels"] = {}
                    log["heading"] = True
                    log["depth"] = top_k
                    result = await super().retrieve(query, top_k=top_k)
                    if len(result) != top_k or log["channels"] != {"bm25": top_k, "dense": top_k}:
                        raise ValueError("Degraded heading retrieval")
                    log["hits"] = [key(corpus_by_id[c.chunk_id]) for c in result]
                    return result

            headed = CheckedHeading(
                chunks, VectorTap(), rrf_k=settings.rrf_k, cache=RetrievalCache()
            )
            headed._bm25 = LexicalTap(headed._bm25)
            if label == "replay":
                trial = ReplayStudy(snap, reranker, headed)
            if label == "switch":
                snap.followup = headed

        titles = {s: terms(s) for s in set(headings.values())}
        increased = settings.model_copy(update={"retrieval_top_k_simple": 6})

        async def confirm(query: str) -> tuple[Row, Row]:
            def choose():
                depth = evidence.policy_depth(query, simple=3, expanded=8)
                return confirmation_route(query, titles, depth)

            async def once(mode: str) -> tuple[Hits, int, float]:
                started = perf_counter()
                route, depth = (
                    choose()
                    if mode == "candidate"
                    else ("current", evidence.policy_depth(query, simple=3, expanded=8))
                )
                chosen = headed if route == "heading" else retriever
                result = await retrieval_node(
                    {"user_query": query, "strategy": RetrievalStrategy.SINGLE},
                    retriever=chosen,
                    reranker=reranker,
                    rewriter=writer,
                    self_rag=loop,
                    settings=increased if route == "expanded" else settings,
                )
                duration = milliseconds(started)
                if result["rewritten_queries"] != [query]:
                    raise ValueError("Single-hop replay expected")
                if log["depth"] != depth:
                    raise ValueError("Candidate budget mismatch")
                return (
                    [corpus_by_id[c.chunk_id] for c in result["retrieved_chunks"]],
                    depth,
                    round(duration, 3),
                )

            order = ["current", "candidate"]
            if int(digest(query)[:4], 16) % 2:
                order.reverse()
            results = {name: await once(name) for name in order}
            route, depth = choose()
            observations = {
                "route": route,
                "depth": depth,
                "order": order,
                "actual_ms": {name: results[name][2] for name in order},
            }
            return observations, {name: results[name][:2] for name in ("current", "candidate")}

        enabled = settings.model_copy(update={"verify_policy_depth": True})

        async def checked_switch(query: str) -> tuple[Row, Row]:
            order = ["current", "candidate"]
            if int(digest(query)[:4], 16) % 2:
                order.reverse()
            observations: Row = {"actual_ms": {}, "candidates": {}, "order": order}
            results: Row = {}
            for name in order:
                log.clear()
                started = perf_counter()
                result = await retrieval_node(
                    {"user_query": query, "strategy": RetrievalStrategy.SINGLE},
                    retriever=retriever,
                    reranker=reranker,
                    rewriter=writer,
                    self_rag=loop,
                    settings=enabled if name == "candidate" else settings,
                )
                elapsed = milliseconds(started)
                observations["actual_ms"][name] = round(elapsed, 3)
                observations["candidates"][name] = log["hits"]
                if result["rewritten_queries"] != [query]:
                    raise ValueError("Single-hop replay expected")
                original = evidence.policy_depth(query, simple=3, expanded=8)
                route, expected = "current", original
                if name == "candidate":
                    if needs_verification(query):
                        route, expected = confirmation_route(query, titles, original)
                    observations.update(route=route, depth=expected)
                if log["depth"] != expected or log["heading"] != (route == "heading"):
                    raise ValueError("Application differs from the frozen switching contract")
                results[name] = (
                    [corpus_by_id[c.chunk_id] for c in result["retrieved_chunks"]],
                    log["depth"],
                )
            return observations, {name: results[name] for name in ("current", "candidate")}

        async def run_query(query: str) -> tuple[Row, Row]:
            if label == "switch":
                return await checked_switch(query)
            if label == "confirm":
                return await confirm(query)
            start = perf_counter()
            result = await retrieval_node(
                {"user_query": query, "strategy": RetrievalStrategy.SINGLE},
                retriever=retriever,
                reranker=reranker,
                rewriter=writer,
                self_rag=loop,
                settings=settings,
            )
            cost = milliseconds(start)
            if result["rewritten_queries"] != [query]:
                raise ValueError("Only the original single-hop query is allowed")
            metrics: Row = {"depth": log["depth"], "node_candidates": log["hits"]}
            if trial is not None:
                stats, samples = await trial.replay(
                    query, log["depth"], result["retrieved_chunks"], cost
                )
                return {**metrics, **stats}, samples
            arms: Row = {label: (result["retrieved_chunks"], cost, log["depth"])}
            if label == "baseline":
                return metrics, arms
            start = perf_counter()
            fixed = await retriever.retrieve(query, top_k=8)
            recall_ms = milliseconds(start)
            metrics["pool"] = [key(h) for h in fixed]
            if metrics["depth"] == 8 and metrics["pool"] != metrics["node_candidates"]:
                raise ValueError("Different shared pool at depth eight")
            start = perf_counter()
            raw = await reranker.rerank(query, fixed, top_n=8)
            ordered = [c for c in raw if not VERSION.fullmatch(c.content)]
            ce_ms = recall_ms + milliseconds(start)
            metrics["ce"] = [[key(c), round(c.score, 6)] for c in raw]
            arms["ce8"] = (ordered[:5], ce_ms, len(fixed))
            start = perf_counter()
            diverse = mmr(ordered, vectors)
            arms["mmr"] = (diverse[:5], ce_ms + milliseconds(start), len(fixed))
            for cover in (False, True):
                start = perf_counter()
                chosen = allocate(query, ordered, headings, cover=cover)
                arms["coverage" if cover else "contrast"] = (
                    chosen[:5],
                    ce_ms + milliseconds(start),
                    len(fixed),
                )
            start = perf_counter()
            contextual = [c.model_copy(update={"title": headings[c.document_id]}) for c in fixed]
            ranked = await reranker.rerank(query, contextual, top_n=8)
            titled = [corpus_by_id[h.chunk_id] for h in ranked if not VERSION.fullmatch(h.content)]
            arms["heading"] = (titled[:5], recall_ms + milliseconds(start), len(fixed))
            return metrics, arms

        rows = []
        with pin_snapshot(snap):
            await run_query("电商客服能不能帮我看看退换货流程？")
            for idx, row in enumerate(annotations):
                observations, arms = await run_query(row["query"])
                rows.append(
                    {
                        **row,
                        **observations,
                        "arms": {
                            name: replay_score(row, *sample)
                            if label in {"replay", "confirm", "switch"}
                            else score(row, *sample)
                            for name, sample in arms.items()
                        },
                    }
                )
                if (idx + 1) % 8 == 0:
                    print(label, idx + 1, "of", len(annotations), file=sys.stderr, flush=True)
        return {
            "label": label,
            "utc": datetime.now(UTC).isoformat(),
            "dataset_sha256_lf": DATA_SHA,
            "corpus_sha256_lf": SOURCE_SHA,
            "script_sha256_lf": digest(Path(__file__).read_text(encoding="utf-8")),
            "app_sha256_lf": {
                file: digest((ROOT / "app" / file).read_text(encoding="utf-8"))
                for file in (
                    "agents/nodes/retrieval.py",
                    "retrieval/evidence.py",
                    "retrieval/hybrid.py",
                    "retrieval/snapshots.py",
                    "retrieval/reranker.py",
                    "retrieval/fusion.py",
                    "retrieval/bm25.py",
                    "retrieval/vector.py",
                    "providers/reranker.py",
                    "providers/embeddings.py",
                )
            },
            "versions": {
                package: importlib.metadata.version(package)
                for package in (
                    "torch",
                    "qdrant-client",
                    "sentence-transformers",
                    "jieba",
                    "rank-bm25",
                )
            },
            "settings": config,
            "models": models,
            "runtime": {
                "transport": "Qdrant local :memory:",
                "cpu_threads": torch.get_num_threads(),
                "documents": len(headings),
                "chunks": len(chunks),
            },
            "summary": replay_summary(rows)
            if label in {"replay", "confirm", "switch"}
            else summarize(rows),
            "replay_inputs": REPLAY if label in {"replay", "confirm", "switch"} else {},
            "confirmation_sha256_lf": CONFIRM_SHA if label in {"confirm", "switch"} else None,
            "final_sha256_lf": FINAL_SHA if label == "switch" else None,
            "switch_sha256_lf": digest(
                (ROOT / "app/retrieval/verification.py").read_text(encoding="utf-8")
            )
            if label == "switch"
            else None,
            "feature_flags": {"verify_policy_depth": {"current": False, "candidate": True}}
            if label == "switch"
            else {},
            "rows": rows,
        }
    finally:
        store.close()


def posthoc(archive: Row) -> Row:
    """Counterfactual branch selection on frozen outputs. Never a fresh holdout."""
    if (
        archive.get("label") != "confirm"
        or archive.get("dataset_sha256_lf") != DATA_SHA
        or archive.get("confirmation_sha256_lf") != CONFIRM_SHA
        or archive.get("replay_inputs") != REPLAY
    ):
        raise ValueError("Expected the paired confirmation run")
    rows = []
    for r in archive["rows"]:
        verify = needs_verification(r["query"])
        choices = {
            "current": "current",
            "ungated": "candidate",
            "expand_only": "candidate" if r["route"] == "expanded" else "current",
            "heading_only": "candidate" if r["route"] == "heading" else "current",
            "gated": "candidate" if verify else "current",
        }
        rows.append(
            {
                "id": r["id"],
                "split": r["split"],
                "answerable": r["answerable"],
                "verify": verify,
                "selected": choices,
                "arms": {name: r["arms"][selected] for name, selected in choices.items()},
                "actual_ms": {name: r["actual_ms"][selected] for name, selected in choices.items()},
            }
        )
    return {
        "scope": "posthoc branch replay, no independent holdout or new timing",
        "summary": replay_summary(rows),
        "gated": {
            "selection": {r["id"]: r["selected"]["gated"] for r in rows},
            "all_first_losses": [
                r["id"]
                for r in rows
                if r["answerable"]
                and r["arms"]["current"]["first"]
                and not r["arms"]["gated"]["first"]
            ],
            "all_clause_deltas": paired(
                [r for r in rows if r["split"] != "rag_eval"], "current", "gated"
            ),
        },
        "totals": {
            name: {
                "pairs": sum(r["arms"][name]["pairs"] for r in rows),
                "sampled_mean_ms": round(mean(r["actual_ms"][name] for r in rows), 3),
                "sampled_p95_ms": sorted(r["actual_ms"][name] for r in rows)[
                    math.ceil(0.95 * len(rows)) - 1
                ],
            }
            for name in rows[0]["arms"]
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "mode", choices=["baseline", "current", "compare", "replay", "confirm", "posthoc", "switch"]
    )
    parser.add_argument("--baseline", type=Path)
    parser.add_argument("--current", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.mode == "posthoc":
        if not args.current:
            parser.error("--current must point at the confirmation run")
        payload = posthoc(json.loads(args.current.read_text(encoding="utf-8")))
        payload["source_sha256"] = file_sha(args.current)
    elif args.mode == "compare":
        if not args.baseline or not args.current:
            parser.error("compare requires --baseline and --current reports")
        payload = compare_runs(
            json.loads(args.baseline.read_text(encoding="utf-8")),
            json.loads(args.current.read_text(encoding="utf-8")),
        )
        payload["reports"] = {p.name: file_sha(p) for p in (args.baseline, args.current)}
    else:
        payload = asyncio.run(measure(args.mode))
    content = json.dumps(payload, ensure_ascii=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf-8", newline="\n") as out:
            out.write(content + "\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
