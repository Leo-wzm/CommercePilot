"""Replay the sealed customer-facing DeepSeek comparison without credentials or generation.

One paired observation per question. "Both" counts only complete answers or
named gaps accepted by BOTH blind readers and with no scope bias from either.
Independent agents are not human annotators and may have correlated errors.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from hashlib import sha256
from math import ceil
from pathlib import Path
from statistics import median
from typing import Any

from eval.answers import gap_transfer, policy_scope_final
from eval.answers.evidence_answers import key, rows
from eval.answers.section_scores import keyed, paired
from eval.answers.section_study import digest

BASE = Path(__file__).resolve().parents[1] / "reports/persistent/provider"
BLIND = "02fce84711d7c2c3d48003d5a75939140d434ffcc145e5370ffb1306d85d52c2"
MODELS = ("synthesis", "narrow", "guided")
ARMS = ("same_doc", "linked", "scoped", "bounded", *MODELS, *(x + "_first" for x in MODELS))
GRADES = ("complete", "partial", "gap", "off", "wrong")
Row = dict[str, Any]


def ensure(ok: bool, detail: str) -> None:
    if not ok:
        raise ValueError(detail)


def usage(root: Path) -> dict[int, Row]:
    events = rows(root / "usage.jsonl")
    ledger: dict[int, Row] = {}
    for item in events:
        no = item["number"]
        if no in ledger:
            other = ledger[no]
            ensure(
                other["status"] == "reserved" and item["status"] == 200, "duplicate or failed call"
            )
            ensure(all(item[k] == other[k] for k in ("prompt_hash", "arm", "id")), "corrupt ledger")
            ensure(item["prompt"] == item["hit"] + item["miss"], "inconsistent cache counters")
            ensure(
                item["charged_nano"] == 300 * item["prompt"] + 1200 * item["completion"],
                "inconsistent price cap",
            )
        else:
            ensure(item["status"] == "reserved", "reservation missing")
        ledger[no] = item
    ensure(set(ledger) == set(range(1, 570)) and len(events) == 1138, "incomplete ledger")
    return ledger


def cost(items: list[Row]) -> Row:
    count = {
        field: sum(r[field] for r in items)
        for field in ("prompt", "hit", "miss", "completion", "charged_nano")
    }
    total = count.pop("charged_nano")
    return {
        "calls": len(items),
        **count,
        "cache_hit_share": round(count["hit"] / count["prompt"], 6) if items else None,
        "peak_usd_no_discount": total / 1e9,
        "peak_usd_reported_cache": (total - 294 * count["hit"]) / 1e9,
    }


def agreement(xs: list[tuple], grades: tuple) -> Row:
    a, b = zip(*xs, strict=True)
    freq_a = Counter(a)
    freq_b = Counter(b)
    n = len(xs)
    same = sum(x == y for x, y in xs)
    pe = sum(freq_a[k] * freq_b[k] for k in grades) / n**2
    return {
        "n": n,
        "agree": same,
        "kappa": round((same / n - pe) / (1 - pe), 5) if pe != 1 else None,
        "labels": list(grades),
        "matrix_a_by_b": [[xs.count((x, y)) for y in grades] for x in grades],
    }


def verified(root: Path, pred: list[Row]) -> dict[int, Row]:
    manifest = json.loads((root / "export.json").read_text("utf8"))
    ensure(manifest["blind.jsonl"] == BLIND, "blind hash")
    for name in ("PROTOCOL.md", "blind.jsonl", *(x + ".jsonl" for x in MODELS)):
        ensure(manifest[name] == digest(root / name), name)
    pairs = key([{k: v for k, v in p.items() if k != "ms"} for p in pred])
    ensure(pairs == manifest["pairs"], "changed predictions")
    raw = (root / "usage.jsonl").read_text("utf8").splitlines(keepends=True)
    prefix = "".join(s for s in raw if json.loads(s)["number"] <= 434)
    ensure(sha256(prefix.encode()).hexdigest() == manifest["usage.jsonl"], "usage prefix")
    ledger = usage(root)
    counted = []
    for arm in MODELS:
        for item in rows(root / (arm + ".jsonl")):
            for number in item["calls"]:
                call = ledger[number]
                ensure(call["arm"] == arm and call["id"] == item["id"], "misattributed call")
                counted.append(number)
    ensure(sorted(counted) == list(range(1, 435)), "overlapping or lost calls")
    return ledger


def parse(merits: dict[str, Row], votes: list[dict[str, Row]], pred: Row, label: Row) -> Row:
    uid = pred["key"]
    view = merits[uid]
    ensure(
        view["query"] == label["query"] and len(view["answer"]) == pred["chars"], "answer mismatch"
    )
    ensure(len(view["cited"]) == len(pred["refs"]), "citation length")
    ensure(
        all(
            r.split("#", 1)[1] == c["section"]
            for r, c in zip(pred["refs"], view["cited"], strict=True)
        ),
        "citation mismatch",
    )
    target = "complete" if label["answerable"] else "gap"
    a, b = [v[uid] for v in votes]
    ensure(all(r["grade"] in GRADES and type(r["scope_bias"]) is bool for r in (a, b)), "grade")
    ok_a, ok_b = [r["grade"] == target and not r["scope_bias"] for r in (a, b)]
    return {
        **pred,
        "yes": label["answerable"],
        "group": label["group"],
        "a": ok_a,
        "b": ok_b,
        "both": ok_a and ok_b,
        "either": ok_a or ok_b,
        "unanimous_grade": a["grade"] == b["grade"],
        "risk_either": a["scope_bias"] or b["scope_bias"],
        "risk_both": a["scope_bias"] and b["scope_bias"],
        "wrong_either": any(r["grade"] == "wrong" for r in (a, b)),
        "multi": len(label["required"]) > 1,
        "cross": len(label["relevant_doc_ids"]) > 1,
        "cited": not pred["refused"] and set(label["required"]) <= set(pred["refs"]),
        "has_evidence": set(label["required"]) <= set(pred["window"]),
    }


def bucket(rs: list[Row]) -> Row:
    totals = {
        k: sum(r[k] for r in rs)
        for k in (
            "a",
            "b",
            "both",
            "either",
            "wrong_either",
            "risk_either",
            "risk_both",
            "refused",
            "cited",
            "has_evidence",
        )
    }
    return {
        "n": len(rs),
        **totals,
        "both_cited": sum(r["both"] and r["cited"] for r in rs),
        "failed": [r["id"] for r in rs if not r["both"]],
    }


def describe(rs: list[Row], ledger: dict[int, Row]) -> Row:
    timings = sorted(r["ms"] for r in rs if r["ms"] is not None)
    spends = cost([ledger[c] for r in rs for c in r["calls"]])
    return {
        "overall": bucket(rs),
        "answerable": bucket([r for r in rs if r["yes"]]),
        "insufficient": bucket([r for r in rs if not r["yes"]]),
        "multi": bucket([r for r in rs if r["multi"]]),
        "cross": bucket([r for r in rs if r["cross"]]),
        "groups": {
            k: bucket([r for r in rs if r["group"] == k]) for k in sorted({r["group"] for r in rs})
        },
        "component_p50_ms": round(median(timings), 3) if timings else None,
        "component_p95_ms": timings[ceil(len(timings) * 0.95) - 1] if timings else None,
        "length_median": median(r["chars"] for r in rs),
        "calls_histogram": dict(sorted(Counter(str(len(r["calls"])) for r in rs).items())),
        "token_cost": spends,
    }


def changes(before: list[Row], after: list[Row]) -> Row:
    def flags(rs, k, yes):
        return {r["id"]: r[k] for r in rs if yes is None or r["yes"] == yes}

    d: Row = {}
    for field, yes in (
        ("both", None),
        ("both", True),
        ("both", False),
        ("a", None),
        ("b", None),
        ("risk_either", None),
    ):
        metric = field if yes is None else "yes" if yes else "no"
        d[metric] = paired(flags(before, field, yes), flags(after, field, yes))
    return d


def score(root: Path) -> Row:
    pred = rows(root / "pred.jsonl")
    ledger = verified(root, pred)
    blind = keyed(rows(root / "blind.jsonl"))
    votes = [keyed(rows(root / f"review-{letter}.jsonl")) for letter in "ab"]
    ensure(len(blind) == 425 and all(v.keys() == blind.keys() for v in votes), "missing votes")
    ensure({r["key"] for r in pred} == set(blind), "missing predictions")
    audit = policy_scope_final.audit()
    gold = keyed(policy_scope_final.examples(), "id")
    ids = set(gold)
    ensure(len(pred) == len(ARMS) * len(ids), "incomplete experiments")
    arms = {}
    readers: dict[str, tuple[bool, bool]] = {}
    for name in ARMS:
        selected = keyed([r for r in pred if r["arm"] == name], "id")
        ensure(selected.keys() == ids, "unpaired " + name)
        arr = [parse(blind, votes, selected[i], gold[i]) for i in sorted(ids)]
        for r in arr:
            readers[r["key"]] = (r["a"], r["b"])
        arms[name] = arr
    # Only compute anonymous overlap counts. No held-out customer journey is returned.
    test = [gap_transfer._norm(r["query"]) for r in gold.values()]
    old = gap_transfer._prior() + [gap_transfer._norm(r["query"]) for r in gap_transfer.examples()]
    overlap = gap_transfer._overlap(test, old, same=False)
    cmp = [
        ("synthesis", "guided"),
        ("narrow", "guided"),
        ("synthesis", "narrow"),
        ("same_doc", "linked"),
        ("linked", "scoped"),
        ("linked", "bounded"),
        ("bounded", "guided"),
        ("synthesis_first", "guided"),
        *((k + "_first", k) for k in MODELS),
    ]
    return {
        "scope": "80 synthetic questions, two AI reader passes. Case-paired descriptive exact tests, no multiplicity correction. No live customers, no write calls.",
        "metrics": "both=both reviewers correct grade for ground truth and neither flagged scope. risk_either=at least one flag. cited=all target clauses cited on non-refusal. has_evidence=target subset of logged window (same_doc unavailable). Flags are not measured hallucination rates.",
        "data": audit,
        "question_overlap": overlap,
        "blind_sha": BLIND,
        "review_sha": [digest(root / f"review-{letter}.jsonl") for letter in "ab"],
        "agreement": {
            "grade": agreement(
                [(votes[0][k]["grade"], votes[1][k]["grade"]) for k in blind], GRADES
            ),
            "scope_bias": agreement(
                [(votes[0][k]["scope_bias"], votes[1][k]["scope_bias"]) for k in blind],
                (False, True),
            ),
            "pass": agreement(list(readers.values()), (False, True)),
        },
        "strategies": {name: describe(rs, ledger) for name, rs in arms.items()},
        "comparisons": {a + "_to_" + b: changes(arms[a], arms[b]) for a, b in cmp},
        "total_provider_calls_including_tools": cost(list(ledger.values())),
        "billing": "peak estimates in USD, 300/1200 nano input/output, 6 nano cached. _first uses only the first request of a full run. Do not add these rows twice.",
        "policy_calls": cost([r for n, r in ledger.items() if n <= 434]),
        "tool_calls": cost([r for n, r in ledger.items() if n > 434]),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=BASE)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = score(args.root)
    path = args.root / "summary.json"
    if args.check:
        ensure(json.loads(path.read_text("utf8")) == result, "score mismatch")
    else:
        path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", "utf8")
    print("agreement", [(k, r["agree"], r["kappa"]) for k, r in result["agreement"].items()])
    print(result["question_overlap"])
    for name, arm in result["strategies"].items():
        r = arm["overall"]
        print(
            name,
            r["both"],
            r["a"],
            r["b"],
            r["risk_either"],
            arm["component_p50_ms"],
            arm["component_p95_ms"],
        )
    for name, compare in result["comparisons"].items():
        r = compare["both"]
        print(name, len(r["gains"]), len(r["losses"]), r["paired_exact_2s"])


if __name__ == "__main__":
    main()
