"""Publish content-addressed, unlabelled answer panels before opening the key."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from app.providers.fake import OfflineLLMProvider
from app.retrieval.snapshots import pin_snapshot
from eval.answers.evidence_answers import evidence_key, key, rows, write
from eval.answers.section_scores import keyed
from eval.answers.section_study import digest
from eval.baselines.clauses import clause_answer
from eval.models.provider_study import ROOT, STUDY, evaluate, fresh, source

MODEL_ARMS = ("synthesis", "guided", "narrow")
STATIC_ARMS = ("same_doc", "linked", "scoped", "bounded")
ARMS = (*STATIC_ARMS, *MODEL_ARMS, *(x + "_first" for x in MODEL_ARMS))


def prompts(root: Path) -> None:
    items, snap = source(root)
    result = []
    for item in items:
        pool = fresh(item)["retrieved_chunks"]
        chosen = snap.retail.index.find(item["query"], pool, mode="linked")
        result.append(
            {
                "id": item["id"],
                "answer": item["query"],
                "passage": "\n".join(c.index_text for c in chosen),
                "split": "external",
            }
        )
    write(root / "external-prompts.jsonl", result)
    print("external judge input", len(result), digest(root / "external-prompts.jsonl"))


async def blind(root: Path, out: Path, archive: Path = STUDY) -> None:
    inputs, snap = source(root)
    run = {arm: keyed(rows(archive / (arm + ".jsonl")), "id") for arm in MODEL_ARMS}
    if any(set(s) != set(x["id"] for x in inputs) for s in run.values()):
        raise RuntimeError("incomplete runs")
    observed = []
    unique = {}
    with pin_snapshot(snap):
        for x in inputs:
            n = x["id"]
            for arm in ARMS:
                start = perf_counter()
                ms: float | None
                payload: dict[str, Any]
                calls = []
                window = []
                if arm == "same_doc":
                    p = clause_answer(fresh(x), "same_doc")
                    payload = {
                        "answer": p.answer,
                        "refused": p.refused,
                        "refs": p.citation_chunk_ids,
                        "reason": "same_doc",
                    }
                    ms = 1000 * (perf_counter() - start)
                elif arm in STATIC_ARMS:
                    data = await evaluate(x, arm, OfflineLLMProvider())
                    window = data["window"]
                    payload = data["final"]
                    ms = 1000 * (perf_counter() - start)
                else:
                    first = arm.endswith("_first")
                    rec = run[arm.removesuffix("_first")][n]
                    payload = rec["initial" if first else "final"]
                    window = rec["window"]
                    ms = None if first else rec["ms"]
                    calls = rec["calls"][:1] if first else rec["calls"]
                refs = payload["refs"]
                if len(set(refs)) != len(refs) or (window and not set(refs) <= set(window)):
                    raise RuntimeError("unscoped citation")
                bank = [snap.retail.by_id[c].model_dump() for c in refs]
                value = {
                    "query": x["query"],
                    "answer": payload["answer"],
                    "cited": [{k: r[k] for k in ("section", "title", "content")} for r in bank],
                }
                uid = key(["external-retail-v1", value])
                unique[uid] = {"key": uid, **value}
                observed.append(
                    {
                        "id": n,
                        "key": uid,
                        "arm": arm,
                        "refused": payload["refused"],
                        "refs": [evidence_key(r) for r in bank],
                        "window": [evidence_key(snap.retail.by_id[c].model_dump()) for c in window],
                        "calls": calls,
                        "reason": payload.get("reason"),
                        "ms": round(ms, 4) if ms is not None else None,
                        "chars": len(payload["answer"]),
                    }
                )
    out.mkdir(exist_ok=True, parents=True)
    write(out / "pred.jsonl", observed)
    write(out / "blind.jsonl", [unique[k] for k in sorted(unique)])
    info = {
        name: digest(archive / name)
        for name in ["PROTOCOL.md", "usage.jsonl", *(a + ".jsonl" for a in MODEL_ARMS)]
    }
    info["blind.jsonl"] = digest(out / "blind.jsonl")
    info["inputs"] = digest(root / "external-input.jsonl")
    info["pairs"] = key([{k: v for k, v in p.items() if k != "ms"} for p in observed])
    (out / "export.json").write_text(json.dumps(info, indent=2) + "\n", "utf8")
    print(len(observed), "predictions", len(unique), "unique", info["blind.jsonl"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--prepare", action="store_true")
    p.add_argument("--out", type=Path, default=STUDY)
    args = p.parse_args()
    if args.prepare:
        prompts(args.root)
    else:
        asyncio.run(blind(args.root, args.out))
