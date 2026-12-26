"""Offline retrieval ablations; run on a local BGE snapshot with no network.

Scores rank already scoped, synthetic records. Runtime hints use structured clues or a
restricted public profile lookup. Console prints a single JSON report; model logs go to stderr.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import sys
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from app.memory import recall
from app.memory.recall import (
    PRODUCTS,
    Candidate,
    bounded,
    choose,
    public_lookup,
    semantic_probe,
)

DATA = Path(__file__).resolve().parents[1] / "dataset"
MODEL = Path("/app/data/local/bge-small-zh-v1.5")
DENSE_THRESHOLD = 0.55
MARGIN = 0.04
WINDOW = 2
LIMIT = 32
SPLITS = ("dev", "holdout", "stress", "usage", "challenge", "open", "audit")
MIN_RELEVANCE = 0.58
MIN_GAP = 0.04

# This fixed dictionary is the entire dense search space. Vectors contain no
# order data, service notes, proof references or user-specific identifiers.
PROFILES = {
    "audio": "耳机 耳麦 耳朵上的降噪听歌设备 佩戴收听音乐",
    "cup": "杯子 马克杯 陶瓷饮具 用于喝水、喝咖啡和盛放茶水的容器",
    "apparel": "上衣 短袖 服装 穿在身上的衣服",
    "phone": "手机 日常打电话的智能移动通信设备",
    "laptop": "电脑 便携办公用的笔记本计算机 笔电",
    "tablet": "平板 触控大屏 阅读或看视频的平板设备",
    "shoes": "鞋子 跑鞋 脚上穿的运动鞋类",
    "watch": "手表 戴在手腕上查看时间的计时工具",
    "appliance": "洗衣机 清洗衣物床单的家用电器",
    "unavailable": "水瓶 手链 麦克风 音箱 袜子 咖啡机 电话卡",
}


def normalized(text: str) -> str:
    return re.sub(r"[^\u4e00-\u9fffA-Za-z0-9]", "", text.lower())


def grams(text: str) -> Counter[str]:
    compact = normalized(text)
    return Counter(
        [compact[i : i + 2] for i in range(len(compact) - 1)] + re.findall(r"\d{4}", compact)
    )


def bm25(text: str, pool: str | list[str], docs: dict[str, str]) -> dict[str, float]:
    """Local Chinese character bigram BM25, k1=1.2, b=.75, max-normalized."""
    words = grams(text)
    counts = {k: grams(docs[k]) for k in pool}
    length = {k: sum(d.values()) for k, d in counts.items()}
    avg = mean(length.values()) or 1
    scores = {k: 0.0 for k in pool}
    for token in words:
        df = sum(token in counts[k] for k in pool)
        if df:
            idf = math.log(1 + (len(pool) - df + 0.5) / (df + 0.5))
            for k in pool:
                tf = counts[k][token]
                scores[k] += idf * tf * 2.2 / (tf + 1.2 * (0.25 + 0.75 * length[k] / avg))
    scale = max(scores.values()) or 1
    return {k: s / scale for k, s in scores.items()}


def semantic_select(
    scores: dict[str, float], candidates: list[Candidate]
) -> tuple[list[Candidate], str | None]:
    if set(scores) != set(PROFILES) or not all(
        math.isfinite(s) and -1.001 <= s <= 1.001 for s in scores.values()
    ):
        return [], None
    winner, next_best = sorted(scores, key=lambda k: -scores[k])[:2]
    if (
        winner not in PRODUCTS
        or scores[winner] < MIN_RELEVANCE
        or scores[winner] - scores[next_best] < MIN_GAP
    ):
        return [], None
    # Score the entire public vocabulary BEFORE the scoped lookup; absence of the
    # winning family is not permission to substitute the nearest available order.
    return bounded([c for c in candidates if c.product == winner], candidates)


@dataclass(frozen=True)
class Record:
    card: Candidate
    age: int


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while part := f.read(1 << 20):
            h.update(part)
    return h.hexdigest()


def corpus(split: str) -> tuple[dict[str, Record], list[dict[str, str]]]:
    if split not in SPLITS:
        raise ValueError(split)
    records = {}
    for line in (DATA / "recall_catalog.jsonl").read_text(encoding="utf8").splitlines():
        fields = json.loads(line)
        key, age = fields.pop("key"), fields.pop("age")
        if key in records or len(key) != 1 or type(age) is not int or age < 0:
            raise ValueError("Invalid catalog")
        records[key] = Record(Candidate(**fields), age)
    rows = []
    for line in (DATA / f"recall_{split}.jsonl").read_text(encoding="utf8").splitlines():
        row = json.loads(line)
        if not set(row["gold"]) <= set(row["pool"]) <= records.keys():
            raise ValueError("Unknown case in " + row["id"])
        if (
            len(row["gold"]) > WINDOW
            or len(row["pool"]) != len(set(row["pool"]))
            or not 2 <= len(row["pool"]) <= LIMIT
        ):
            raise ValueError("Pool or label out of bounds")
        rows.append(row)
    if len(rows) != len({r["id"] for r in rows}) or len(rows) != len({r["query"] for r in rows}):
        raise ValueError("Duplicate query or case")
    return records, rows


def ordered(scores: dict[str, float]) -> list[str]:
    # A tie retains input order. It never counts as a clear winning margin.
    return sorted(scores, key=lambda k: -scores[k])


def rrf(left: dict[str, float], right: dict[str, float]) -> dict[str, float]:
    ranks = []
    for lane in (left, right):
        ranks.append(
            {
                k: (1 / (60 + 1 + sum(v > s for v in lane.values()))) if s > 0 else 0.0
                for k, s in lane.items()
            }
        )
    return {k: ranks[0][k] + ranks[1][k] for k in left}


def diversify(scores: dict[str, float], docs: dict[str, str]) -> list[str]:
    terms = {k: set(grams(docs[k])) for k in scores}
    result: list[str] = []
    left = list(scores)

    def mmr(key: str) -> float:
        similarity = max(
            (len(terms[key] & terms[k]) / max(1, len(terms[key] | terms[k])) for k in result),
            default=0.0,
        )
        return 0.7 * scores[key] - 0.3 * similarity

    while left:
        k = max(left, key=mmr)
        result.append(k)
        left.remove(k)
    return result


def distinct(ranking: list[str], records: dict[str, Record]) -> list[str]:
    result = []
    seen = set()
    for k in ranking:
        group = records[k].card.group
        if group not in seen:
            result.append(k)
            seen.add(group)
    return result


def offered(scores: dict[str, float], threshold: float, margin: float) -> list[str]:
    ranking = ordered(scores)
    winner = ranking[0]
    if scores[winner] < threshold or scores[winner] - scores[ranking[1]] < margin:
        return []
    return [winner]


def explain(
    row: dict[str, str], records: dict[str, Record], docs: dict[str, str], dense: dict[str, float]
) -> dict[str, Any]:
    text, pool = row["query"], row["pool"]
    lex = bm25(text, pool, docs)
    hybrid = {k: 0.7 * dense[k] + 0.3 * lex[k] for k in pool}
    decayed = {k: hybrid[k] * (2 ** (-records[k].age / 30)) for k in pool}
    # Selectors are evaluated separately from ranking. Empty means ask without suggesting.
    matches, warning = choose(text, [records[k].card for k in pool])
    keys = [k for k in pool if any(records[k].card is c for c in matches)]
    rule_matches, _ = public_lookup(text, [records[j].card for j in pool])
    strict = not recall.unknown_fragment(text, strict=True)
    rankings = {
        "latest": sorted(pool, key=lambda k: records[k].age),
        "bm25": ordered(lex),
        "bge": ordered(dense),
        "rrf": ordered(rrf(lex, dense)),
        "hybrid": ordered(hybrid),
        "hybrid_unique": distinct(ordered(hybrid), records),
        "hybrid_mmr": diversify(hybrid, docs),
        "hybrid_decay": ordered(decayed),
        "hybrid_mmr_decay": diversify(decayed, docs),
        "structured_first": keys + [k for k in ordered(hybrid) if k not in keys],
    }
    displays = {
        "ask_only": [],
        "latest_one": rankings["latest"][:1],
        "bm25_margin": offered(lex, 1.0, MARGIN),
        "bge_margin": offered(dense, DENSE_THRESHOLD, MARGIN),
        "hybrid_margin": offered(hybrid, DENSE_THRESHOLD, MARGIN),
        "hybrid_decay_margin": offered(decayed, DENSE_THRESHOLD, MARGIN),
        "structured_only": keys,
        "public_lookup": [k for k in pool if records[k].card in rule_matches],
        "strict_words": [k for k in pool if strict and records[k].card in rule_matches],
    }
    return {
        "id": row["id"],
        "group": row["group"],
        "gold": row["gold"],
        "ranking": {k: "".join(v) for k, v in rankings.items()},
        "offers": {k: "".join(v) for k, v in displays.items()},
        "ambiguity": warning,
        "bm25": {k: round(v, 6) for k, v in lex.items()},
        "cosine": {k: round(v, 6) for k, v in dense.items()},
    }


def scores(rows: list[dict[str, Any]]) -> dict[str, Any]:
    answerable = [r for r in rows if r["gold"]]
    unanswerable = [r for r in rows if not r["gold"]]
    rank_scores = {}
    for tag in rows[0]["ranking"]:
        ns = []
        for r in answerable:
            ids = r["ranking"][tag]
            hits = [idx for idx, key in enumerate(ids, 1) if key in r["gold"]]
            ns.append(
                (
                    int(1 in hits),
                    sum(i <= WINDOW for i in hits) / len(r["gold"]),
                    1 / min(hits) if hits else 0,
                )
            )
        rank_scores[tag] = {
            "hits_at_1": sum(x[0] for x in ns),
            "recall_at_2": round(mean(x[1] for x in ns), 5) if ns else None,
            "mrr": round(mean(x[2] for x in ns), 5) if ns else None,
        }
    offers = {}
    for tag in rows[0]["offers"]:
        accepted = [r for r in rows if r["offers"][tag]]
        errors = [r["id"] for r in rows if set(r["offers"][tag]) != set(r["gold"])]
        offers[tag] = {
            "exact": len(rows) - len(errors),
            "offered": len(accepted),
            "exact_when_answerable": sum(
                set(r["offers"][tag]) == set(r["gold"]) for r in answerable
            ),
            "wrong_or_extra": sum(not set(r["offers"][tag]) <= set(r["gold"]) for r in accepted),
            "offered_when_should_abstain": sum(bool(r["offers"][tag]) for r in unanswerable),
            "missed_all": sum(not r["offers"][tag] for r in answerable),
            "failed_ids": errors,
        }
    return {
        "n": len(rows),
        "answerable": len(answerable),
        "abstain": len(unanswerable),
        "rank": rank_scores,
        "offers": offers,
    }


def study(split: str, model: Path) -> dict[str, Any]:
    if not (model / "model.safetensors").is_file():
        raise RuntimeError("A local bge-small-zh-v1.5 snapshot is required. No fallback.")
    import sentence_transformers
    import torch
    from sentence_transformers import SentenceTransformer

    records, rows = corpus(split)
    docs = {
        k: record.card.description() + " 尾号" + record.card.tail for k, record in records.items()
    }
    torch.set_num_threads(2)
    start = perf_counter()
    encoder = SentenceTransformer(
        str(model), device="cpu", local_files_only=True, trust_remote_code=False
    )
    loaded = perf_counter()
    names = sorted(docs)
    queries = [r["query"] for r in rows]
    with torch.inference_mode():
        dv = encoder.encode(
            [docs[k] for k in names],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
        qv = encoder.encode(
            queries, batch_size=16, normalize_embeddings=True, show_progress_bar=False
        )
    profile_names = list(PROFILES)
    probes = {r["id"]: semantic_probe(r["query"]) for r in rows}
    active = {k: p for k, p in probes.items() if p}
    with torch.inference_mode():
        semantic_vectors = encoder.encode(
            [*PROFILES.values(), *active.values()],
            batch_size=16,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    profiles = semantic_vectors[: len(PROFILES)]
    probe_values = semantic_vectors[len(PROFILES) :] @ profiles.T
    matched = {
        k: dict(zip(profile_names, map(float, values), strict=True))
        for k, values in zip(active, probe_values, strict=True)
    }
    cosine = qv @ dv.T
    elapsed = perf_counter() - loaded
    if dv.shape[1] != 512 or any(not math.isfinite(float(val)) for val in cosine.flat):
        raise ValueError("Invalid BGE model output")
    results = []
    for row, values in zip(rows, cosine, strict=True):
        out = explain(row, records, docs, {k: float(values[names.index(k)]) for k in row["pool"]})
        selected = out["offers"]["structured_only"]
        pool = row["pool"]
        # Compare the chosen public-profile lookup against direct dense fallback,
        # direct hybrid fallback, and a cue-only word match on the same profiles.
        out["offers"].update(
            {
                "structured_then_profile": selected,
                "word_then_bge": selected,
                "profile_hybrid": selected,
                "structured_then_word": selected,
                "structured_then_bge": selected,
                "structured_then_hybrid": selected,
            }
        )
        if row["id"] in matched and not selected and not out["ambiguity"]:
            scores_for_probe = matched[row["id"]]
            entries = [records[k].card for k in pool]
            out["probe"] = probes[row["id"]]
            out["profiles"] = {k: round(v, 6) for k, v in scores_for_probe.items()}
            found, _ = semantic_select(scores_for_probe, entries)
            out["offers"]["structured_then_profile"] = "".join(
                k for k in pool if records[k].card in found
            )
            lexical_profile = bm25(out["probe"], profile_names, PROFILES)
            word_matches, _ = semantic_select(lexical_profile, entries)
            out["offers"]["structured_then_word"] = "".join(
                k for k in pool if records[k].card in word_matches
            )
            combined = {k: 0.7 * scores_for_probe[k] + 0.3 * lexical_profile[k] for k in PROFILES}
            mixed, _ = semantic_select(combined, entries)
            out["offers"]["profile_hybrid"] = "".join(k for k in pool if records[k].card in mixed)
            out["offers"]["word_then_bge"] = (
                out["offers"]["structured_then_word"]
                if max(lexical_profile.values()) > 0
                else out["offers"]["structured_then_profile"]
            )
            out["offers"]["structured_then_bge"] = out["offers"]["bge_margin"]
            out["offers"]["structured_then_hybrid"] = out["offers"]["hybrid_margin"]
        results.append(out)
    return {
        "split": split,
        "sha256": {
            f.name: digest(f)
            for f in [
                Path(__file__),
                Path(recall.__file__),
                DATA / "recall_catalog.jsonl",
                DATA / f"recall_{split}.jsonl",
                model / "model.safetensors",
                model / "config.json",
            ]
        },
        "model": "BAAI/bge-small-zh-v1.5",
        "sentence_transformers": sentence_transformers.__version__,
        "torch": torch.__version__,
        "device": "cpu",
        "dimensions": int(dv.shape[1]),
        "load_seconds": round(loaded - start, 4),
        "batch_encode_seconds": round(elapsed, 4),
        "conditions": {
            "dense_floor": DENSE_THRESHOLD,
            "profile_floor": MIN_RELEVANCE,
            "profile_margin": MIN_GAP,
            "top_margin": MARGIN,
            "lexical": "character bigram BM25 k1=1.2, b=.75; max normalized",
            "dense_weight": 0.7,
            "rrf_k": 60,
            "mmr_lambda": 0.7,
            "decay_half_life_days": 30,
        },
        "all": scores(results),
        "groups": {
            g: scores([r for r in results if r["group"] == g])
            for g in sorted({r["group"] for r in results})
        },
        "results": results,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=SPLITS, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    args = parser.parse_args()
    json.dump(study(args.split, args.model), sys.stdout, ensure_ascii=False, indent=2)
