"""Replay frozen post-bundle pools through the production selector. No models or DB."""

from __future__ import annotations

import argparse
import json
import math
import platform
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from typing import Any

from app.agents.nodes.retrieval import select_evidence
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk
from eval.knowledge.coverage_prepare import ROOT, questions, stamp
from eval.knowledge.coverage_study import load
from eval.knowledge.retrieval_study import clause


def summarize(times: list[float]) -> dict[str, float]:
    return {
        "p50_us": round(median(times), 2),
        "p95_us": round(sorted(times)[math.ceil(0.95 * len(times)) - 1], 2),
    }


def profile(split: str, repeats: int) -> dict[str, Any]:
    folder = ROOT / "coverage" / split
    raw = load(folder / "ranks.json")
    pred = load(folder / "selected-predictions.json")
    inputs = questions(split)
    if raw["inputs_sha"] != stamp(inputs) or pred["source_sha"] != stamp(raw):
        raise ValueError("unexpected study input")
    bank = {c["chunk_id"]: RetrievedChunk.model_validate(c) for c in raw["bank"]}
    default = Settings(
        _env_file=None,
        app_env="testing",
        policy_answer_mode="synthesis",  # type: ignore[call-arg]
        policy_evidence_mode="current",
        rerank_top_n=5,
    )
    opts = {
        "current": default,
        "anchor": default.model_copy(update={"policy_evidence_mode": "anchor"}),
    }
    sets = []
    for q, row, locked in zip(inputs, raw["rows"], pred["rows"], strict=True):
        query = q["query"]
        if q["id"] != row["id"] or q["id"] != locked["id"] or stamp(query) != row["question_sha"]:
            raise ValueError("mismatched queries")
        pool: list[RetrievedChunk] = []
        for k, s, h, source in row["primary"]["pool"]:
            doc = bank[k]
            pool.append(
                doc.model_copy(
                    update={
                        "rank": len(pool) + 1,
                        "score": s,
                        "source": source,
                        "title": doc.metadata["heading"] if h else doc.title,
                    }
                )
            )
        state: AgentState = {
            "user_query": query,
            "knowledge_version": raw["version"],
            "strategy": RetrievalStrategy.SINGLE,
        }
        sets.append((query, state, pool, locked["coverage"]))
    cold = []
    for _ in range(repeats):
        snap = KnowledgeSnapshot(raw["version"], list(bank.values()), None, None)  # type: ignore[arg-type]
        t = perf_counter_ns()
        _index = snap.retail
        cold.append((perf_counter_ns() - t) / 1000)
    measures: dict[str, list[float]] = {k: [] for k in opts}
    lengths: dict[str, list[int]] = {k: [] for k in opts}
    with pin_snapshot(snap):
        for n in range(repeats + 1):
            for i, (q, context, hits, want) in enumerate(sets):
                for name in ("current", "anchor") if (i + n) % 2 == 0 else ("anchor", "current"):
                    start = perf_counter_ns()
                    label, chosen = select_evidence(context, q, [q], hits, snap, opts[name])
                    elapsed = (perf_counter_ns() - start) / 1000
                    if label != name or [clause(c) for c in chosen[:3]] != want[name]["rank"][:3]:
                        raise ValueError(f"{name} rank drift at {split} {i}")
                    if n:
                        measures[name].append(elapsed)
                    else:
                        lengths[name].append(len(chosen))
    return {
        "n": len(sets),
        "rank_agreements": 2 * len(sets),
        "source": stamp(raw),
        "scope_index": summarize(cold),
        "post_bundle": {
            k: {
                **summarize(v),
                "measurements": len(v),
                "returned": sum(lengths[k]),
                "max": max(lengths[k]),
            }
            for k, v in measures.items()
        },
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path)
    parser.add_argument("--repeats", type=int, default=5)
    args = parser.parse_args()
    if not 1 <= args.repeats <= 100:
        parser.error("use 1 to 100 repeats")
    summary = {
        "python": platform.python_version(),
        "system": platform.system(),
        "repeats": args.repeats,
        "scope": "selector only after shared policy_bundle. Warmup excluded. No search, LLM or DB.",
        "splits": {name: profile(name, args.repeats) for name in ("fit", "hidden")},
    }
    print(summary)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as out:
            json.dump(summary, out, indent=2)
            out.write("\n")


if __name__ == "__main__":
    main()
