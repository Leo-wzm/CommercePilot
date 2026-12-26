"""Re-score six immutable evidence suites. No downloads, provider calls or raw reasoning.

Default operating points are fixed before consuming the reserve. The neural
arms are for manual triage or offline audits, never authority for a write.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import statistics
import time
from pathlib import Path
from typing import Any

from app.guardrails.aligned_facts import check_aligned_facts
from app.guardrails.policy_facts import check_policy_facts
from app.guardrails.scoped_facts import check_scoped_facts
from eval.answers import claim_reserve, claim_transfer, policy_facts
from eval.answers.choice_judge import SPLITS, outcomes
from eval.answers.entailment import examples

Row = dict[str, Any]


def queries(split: str) -> dict[str, str]:
    if split == "reserve":
        return {}
    if split in {"transfer", "alignment"}:
        return {
            r["id"] + "-" + side: r["query"]
            for r in claim_transfer.load_pairs(split == "alignment")
            for side in ("good", "bad")
        }
    return {q.id: q.query for q in policy_facts.cases(split, policy_facts.catalog()[0])}


def stats(rows: list[Row], method: str) -> Row:
    if not rows or len(rows) % 2 or any(r["supported"] != (i % 2 == 0) for i, r in enumerate(rows)):
        raise ValueError("expected complete, alternating support pairs")
    flags = [r["blocked"][method] for r in rows]
    return {
        "n_pairs": len(rows) // 2,
        "blocked_wrong": sum(flags[1::2]),
        "blocked_true": sum(flags[::2]),
        "pairs": sum(not a and b for a, b in zip(flags[::2], flags[1::2], strict=True)),
        "abstentions": sum(r["decisions"].get(method) == "abstain" for r in rows),
    }


def frozen(split: str, root: Path, choice: list[Row], std: dict[str, Row], repeats: int = 3) -> Row:
    nli = json.loads((root / f"nli-{split}.json").read_text("utf8"))
    gold = list(examples(split))
    diagnoses = claim_reserve.relations() if split == "reserve" else {}
    labels = queries(split)
    rows = []
    rule_cost: dict[str, list[float]] = {}
    for (key, answer, chunks, good), nr, cr in zip(gold, nli["rows"], choice, strict=True):
        if not (key == nr["id"] == cr["id"] and nr["supported"] == cr["supported"] == good):
            raise ValueError(f"stale or mismatched predictions: {split} {key}")
        dec: dict[str, str] = {}
        wall: dict[str, list[float]] = {}
        for turn in range(repeats):
            checks: list[tuple[str, Any, Row]] = [
                ("anchored", check_policy_facts, {}),
                ("scoped", check_scoped_facts, {}),
                ("aligned_roles", check_aligned_facts, {"lexical": False}),
                ("aligned", check_aligned_facts, {}),
            ]
            for name, fn, kw in checks if turn % 2 == 0 else checks[::-1]:
                tick = time.perf_counter_ns()
                report = fn(answer, chunks, query=labels.get(key, ""), **kw)
                elapsed = (time.perf_counter_ns() - tick) / 1000
                if name in dec and dec[name] != report.decision:
                    raise AssertionError("unstable rule")
                dec[name] = report.decision
                wall.setdefault(name, []).append(elapsed)
        for method, values in wall.items():
            rule_cost.setdefault(method, []).append(statistics.median(values))
        flags = {k: v == "conflict" for k, v in dec.items()}
        nli_signal = nr["views"]["whole"]["contradiction"] >= 0.85
        qwen = outcomes(cr)
        flags.update(
            {
                "nli": nli_signal,
                "choice": not qwen["balanced"],
                "choice_agreed": not qwen["cautious_reject"],
                "choice_either": not qwen["require_agreement"],
                "aligned_or_nli": flags["aligned"] or nli_signal,
                "aligned_or_choice": flags["aligned"] or not qwen["balanced"],
                "aligned_or_both": flags["aligned"] or (nli_signal and not qwen["cautious_reject"]),
            }
        )
        if (item := std.get(key)) and item["split"] == split:
            if item["answer"] != answer or item["supported"] != good:
                raise ValueError("mismatched JSON judge")
            flags["json_failure"] = not item["parsed"]
            flags["json_judge"] = not item["judge_supported"]
            flags["aligned_or_json"] = not item["judge_supported"] or flags["aligned"]
        rows.append(
            {
                "id": key,
                "supported": good,
                "relation": diagnoses.get(key),
                "decisions": dec,
                "blocked": flags,
                "swapped": qwen["A_first"] != qwen["B_first"],
            }
        )
    summary = {k: stats(rows, k) for k in rows[0]["blocked"]}
    if diagnoses:
        for k in summary:
            for label in ("contradiction", "neutral"):
                group = [r for r in rows if r["relation"] == label]
                summary[k][label] = [sum(r["blocked"][k] for r in group), len(group)]
    cost = {
        k: {
            "p50": round(statistics.median(v), 2),
            "p95": round(sorted(v)[int(0.95 * (len(v) - 1))], 2),
        }
        for k, v in rule_cost.items()
    }
    digest = hashlib.sha256(
        json.dumps(
            [(key, a, [c.index_text for c in cs], g) for key, a, cs, g in gold],
            ensure_ascii=False,
            separators=(",", ":"),
        ).encode()
    ).hexdigest()
    return {
        "split": split,
        "evidence_digest": digest,
        "nli_single_median_ms": nli["single_median_ms"],
        "timing_rule_us": cost,
        "choice_flips": sum(r["swapped"] for r in rows),
        "summary": summary,
        "rows": rows,
    }


def compare(root: Path, repeats: int) -> Row:
    choice = json.loads((root / "local-choice.json").read_text("utf8"))
    numbers = {
        r["id"]: r
        for r in map(json.loads, (root / "local-numbers.jsonl").read_text("utf8").splitlines())
    }
    arms = {
        split: frozen(
            split, root, [r for r in choice["rows"] if r["split"] == split], numbers, repeats
        )
        for split in SPLITS
    }
    if sum(r["summary"].get("json_judge", {}).get("n_pairs", 0) for r in arms.values()) * 2 != len(
        numbers
    ):
        raise ValueError("missing or reused JSON rows")
    return {
        "rules": "offline, conflict only, abstain is not a pass verdict",
        "neural": "offline whole content NLI >=.85 contradiction, Qwen3 two label orders, relative logits",
        "qwen_ms_per_statement_batched": choice["mean_ms_per_statement"],
        "repeats": repeats,
        "splits": arms,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--repeats", type=int, default=5)
    args = cli.parse_args()
    if not 1 <= args.repeats <= 20:
        cli.error("choose 1 to 20 repeats")
    report = compare(args.input, args.repeats)
    for name, data in report["splits"].items():
        print(
            name,
            {
                m: [r["blocked_wrong"], r["blocked_true"], r["pairs"]]
                for m, r in data["summary"].items()
            },
        )
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")
