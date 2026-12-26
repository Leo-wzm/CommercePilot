"""Offline routing diagnostics using synthetic prompts and labelled public tasks.

The classifier never receives the answer key. Domain anchors are separate from
the evaluation sets. Precomputed LLM responses are shared across all overlays.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import time
from collections import Counter
from pathlib import Path
from statistics import mean

from app.agents.nodes.intent import rule_based_intent
from app.agents.nodes.intent_examples import EXAMPLES
from app.agents.nodes.intent_overlay import (
    apply_intent_overlay,
    high_precision_intent,
    selective_intent,
)
from app.agents.nodes.intent_semantic import Evidence, decide
from app.config.settings import get_settings
from app.core.enums import IntentLabel
from app.core.exceptions import LLMOutputError
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.json_parser import extract_json_object
from app.schemas.agent import IntentResult

HERE = Path(__file__).resolve().parents[1]
LABELS = [x.value for x in IntentLabel]
ARMS = (
    "raw",
    "overlay",
    "old_parse_selective",
    "metadata",
    "selective",
    "keyword",
    "sparse",
    "dense",
    "centroid",
    "mixed",
    "fallback_mixed",
    "selective_vote",
    "selective_consensus",
    "cheap_router",
    "fast_lane",
    "local_vote",
    "fallback_only",
    "default_only",
)
CUT = 0.82
MARGIN = 0.065


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def clean(q):
    return re.sub(r"(?:ORD|SKU)[\-_\dA-Z]+", "编号", q.upper()).strip()


def sparse(q):
    q = clean(q)
    return Counter(q[i : i + k] for k in [1, 2] for i in range(len(q) - k + 1))


def cosine(a, b):
    dot = sum(w * b.get(k, 0) for k, w in a.items())
    return dot / max(1, (sum(x * x for x in a.values()) * sum(x * x for x in b.values())) ** 0.5)


def decision(q, item):
    try:
        payload = extract_json_object(item["raw"])
        payload.setdefault("prompt_version", "intent_v3")
        parsed = IntentResult.model_validate(payload).label
    except (ValueError, LLMOutputError):
        parsed = None
    fallback = rule_based_intent(q).label
    old = IntentLabel(item["safe"])
    rule = apply_intent_overlay(q, fallback)[0]
    model = parsed or fallback
    assert old == IntentLabel(item["parsed"] or fallback)
    return {
        "raw": old,
        "overlay": apply_intent_overlay(q, old)[0],
        "old_parse_selective": selective_intent(q, old)[0] if item["parsed"] else rule,
        "metadata": model,
        "selective": selective_intent(q, parsed)[0] if parsed else rule,
        "keyword": rule,
    }, parsed is not None


def scores(q, matrix, centroids, anchors, vector):
    values = matrix @ vector
    centers = centroids @ vector
    words = sparse(q)
    sparse_scores = [cosine(words, item) for item in anchors]
    width = len(anchors) // len(LABELS)

    def pool(xs):
        return {key: float(max(xs[i * width : (i + 1) * width])) for i, key in enumerate(LABELS)}

    lexical = pool(sparse_scores)
    dense = pool(values)
    center = dict(zip(LABELS, map(float, centers), strict=True))
    mixed = {k: 0.55 * dense[k] + 0.25 * center[k] + 0.20 * lexical[k] for k in LABELS}
    leaders = {
        k: max(s, key=s.get)
        for k, s in [("sparse", lexical), ("dense", dense), ("centroid", center), ("mixed", mixed)]
    }
    first, second = sorted(dense.values(), reverse=True)[:2]
    return leaders, first, first - second


def aggregate(rows):
    result = {}
    for name in ARMS:
        labels = [(r["gold"], r["labels"][name]) for r in rows]
        target_classes = sorted({g for g, _ in labels})
        fs = []
        for cls in target_classes:
            tp = sum(g == p == cls for g, p in labels)
            fs.append(2 * tp / sum((g == cls) + (p == cls) for g, p in labels))
        comparisons = Counter(
            "win"
            if r["gold"] == r["labels"][name]
            else "loss"
            if r["gold"] == r["labels"]["overlay"]
            else "tie"
            for r in rows
            if r["labels"][name] != r["labels"]["overlay"]
        )
        result[name] = {
            "correct": sum(g == p for g, p in labels),
            "n": len(labels),
            "macro_f1": round(mean(fs), 4),
            "win": comparisons["win"],
            "loss": comparisons["loss"],
            "false_action": sum(
                g not in {"return_exchange", "cancel_order", "refund"}
                and p in {"return_exchange", "cancel_order", "refund"}
                for g, p in labels
            ),
            "out_of_scope_miss": sum(g == "out_of_scope" and p != g for g, p in labels),
        }
    return result


async def evaluate(split, source):
    import numpy as np

    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or settings.llm_configured
        or settings.embedding_configured
    ):
        raise RuntimeError("Run under the isolated offline Compose benchmark")
    emb = BgeM3EmbeddingProvider(settings)
    assert set(EXAMPLES) == set(LABELS)
    anchors = [q for label in LABELS for q in EXAMPLES[label]]
    file = (
        Path("/benchmark/intent-queries.jsonl")
        if split == "public"
        else HERE / f"dataset/intent_{split}.jsonl"
    )
    cases = [json.loads(line) for line in file.read_text("utf8").splitlines() if line]
    response = json.loads(source.read_text("utf8"))
    assert digest(file) == response["sha256"]
    overlaps = sum(clean(c["query"]) in set(map(clean, anchors)) for c in cases)
    lex = [sparse(q) for q in anchors]
    t = time.perf_counter()
    matrix = np.array(await emb.embed(list(map(clean, anchors))), dtype=np.float32)
    assert emb.available
    centers = matrix.reshape(len(LABELS), -1, matrix.shape[1]).mean(axis=1)
    centers /= np.linalg.norm(centers, axis=1, keepdims=True)
    startup = time.perf_counter() - t
    rows = []
    for c, item in zip(cases, response["rows"], strict=True):
        assert c["id"] == item["id"] and item["gold"] == c["intent"]
        q = c["query"]
        t = time.perf_counter()
        base, parsed = decision(q, item)
        rule_ms = 1000 * (time.perf_counter() - t)
        t = time.perf_counter()
        vec = np.array((await emb.embed([clean(q)]))[0], dtype=np.float32)
        sem, first, gap = scores(q, matrix, centers, lex, vec)
        cost = 1000 * (time.perf_counter() - t)
        confident = (
            first >= CUT and gap >= MARGIN and sem["dense"] == sem["mixed"] == sem["centroid"]
        )
        broad = base["selective"] in {
            "faq_policy",
            "order_inquiry",
            "greeting",
            "chitchat",
            "product_consult",
        }
        votes = Counter(
            [
                base["selective"],
                base["selective"],
                base["keyword"],
                sem["sparse"],
                sem["dense"],
                sem["centroid"],
            ]
        )
        top_vote = votes.most_common(1)[0][0]
        use = confident and sem["dense"] not in {
            "out_of_scope",
            "human_handoff",
            "refund",
            "return_exchange",
            "cancel_order",
        }
        evidence = Evidence(
            *(IntentLabel(sem[k]) for k in ("dense", "centroid", "sparse")), first, gap
        )
        unknown = (
            high_precision_intent(q) is None and rule_based_intent(q).rationale == "default_faq"
        )
        local = decide(
            base["selective"], base["keyword"], evidence, offline=not parsed, unclassified=unknown
        )
        fallback = decide(
            base["keyword"], base["keyword"], evidence, offline=True, unclassified=unknown
        )
        labels = {
            **base,
            **sem,
            "local_vote": local,
            "fallback_only": fallback,
            "default_only": sem["centroid"] if unknown else base["keyword"],
            "fallback_mixed": sem["mixed"] if not parsed else base["selective"],
            "selective_vote": top_vote if broad else base["selective"],
            "selective_consensus": sem["dense"] if broad and confident else base["selective"],
            "cheap_router": sem["mixed"]
            if base["keyword"] == "faq_policy" and confident
            else base["keyword"],
            "fast_lane": sem["dense"] if use else base["selective"],
        }
        rows.append(
            {
                "id": item["id"],
                "gold": item["gold"],
                "labels": labels,
                "valid": parsed,
                "cost_ms": round(cost, 3),
                "combined_rule_ms": round(rule_ms, 3),
                "peak": round(first, 4),
                "gap": round(gap, 4),
                "skip_llm": use,
            }
        )
    return {
        "split": split,
        "questions": digest(file),
        "prototype_source": digest(HERE.parent / "app/agents/nodes/intent_examples.py"),
        "n_anchors": len(anchors),
        "anchor_exact_overlap": overlaps,
        "LLM": digest(source),
        "BGE": str(settings.local_embedding_model),
        "fast_lane": {
            "cut": CUT,
            "margin": MARGIN,
            "skips": sum(bool(r["skip_llm"]) for r in rows),
        },
        "startup_seconds": round(startup, 3),
        "mean_semantic_ms": round(mean(r["cost_ms"] for r in rows), 3),
        "mean_combined_rule_ms": round(mean(r["combined_rule_ms"] for r in rows), 4),
        "summary": aggregate(rows),
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=("100", "final", "public"), required=True)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = asyncio.run(evaluate(args.split, args.source))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(
        report["fast_lane"],
        report["anchor_exact_overlap"],
        report["mean_semantic_ms"],
        {k: v["correct"] for k, v in report["summary"].items()},
    )


if __name__ == "__main__":
    main()
