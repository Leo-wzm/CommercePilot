"""Offline, arm-blind grading. The experiment itself never receives gold or votes."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from math import comb
from pathlib import Path
from statistics import mean, median
from typing import Any

from eval.answers.evidence_answers import key, rows
from eval.answers.section_study import ARMS, HERE, STUDY, digest

Row = dict[str, Any]
LOCK = {
    "pred-gap.jsonl": "0c4893bcec4f47f822a9af8227e416f8d540726e75847268ef62bd671dfd69ff",
    "blind-gap.jsonl": "5f0eeb47fb4f4a03a91c36a2bcc3b30465420bd8cd9f31d55848318a8911af54",
    "blind-votes.jsonl": "818a90dabcc540d82f6c5861a3a57fc1bb2f9d087bbed77671d4c2d27d8a8d31",
}


def paired(before: dict[str, bool], after: dict[str, bool]) -> Row:
    if before.keys() != after.keys() or not before:
        raise ValueError("unpaired")
    gains = [k for k, v in before.items() if after[k] and not v]
    losses = [k for k, v in before.items() if v and not after[k]]
    n = len(gains) + len(losses)
    p = min(1.0, 2 * sum(comb(n, i) for i in range(min(len(gains), len(losses)) + 1)) / 2**n)
    return {
        "n": len(before),
        "before": sum(before.values()),
        "after": sum(after.values()),
        "gains": gains,
        "losses": losses,
        "paired_exact_2s": round(p, 7),
    }


def keyed(data: list[Row], name: str = "key") -> dict[str, Row]:
    unique = {d[name]: d for d in data}
    if len(unique) != len(data):
        raise ValueError("duplicate " + name)
    return unique


def assess(row: Row, item: Row, label: Row, vote: Row, split: str) -> Row:
    if (
        label["query"] != item["query"]
        or row["chars"] != len(item["answer"])
        or len(row["refs"]) != len(item["cited"])
    ):
        raise ValueError("inconsistent review item")
    yes = label.get("answerable", True)
    answered = bool(row["refs"]) and not row["refused"]
    target = set(label.get("required", []))
    cited = set(row["refs"])
    common = {**row, "answerable": yes, "group": label.get("group", "dev")}
    if split == "dev":
        docs = {s.split("#")[0] for s in cited}
        return {
            **common,
            "strict": answered
            and bool(docs.intersection(label["relevant_doc_ids"]))
            and all(s in item["answer"] for s in label["gold_answer_contains"]),
        }
    common.update(clause_complete=answered and target <= cited, extra_refs=len(cited - target))
    if split == "reserve":
        from eval.answers.answer_reserve import lexical

        return {
            **common,
            "strict": bool(
                yes and common["clause_complete"] and lexical(label, item["answer"])["lexical_pass"]
            ),
        }
    grade = vote["grade"]
    if (
        grade not in {"complete", "partial", "wrong", "off", "gap"}
        or type(vote["scope_bias"]) is not bool
    ):
        raise ValueError("unknown grade")
    good = grade == ("complete" if yes else "gap") and not vote["scope_bias"]
    return {
        **common,
        "grade": grade,
        "scope_bias": vote["scope_bias"],
        "blind_pass": good,
        "cited_pass": good and (not yes or common["clause_complete"]),
    }


def stats(data: list[Row], split: str) -> Row:
    pos = [r for r in data if r["answerable"]]
    neg = [r for r in data if not r["answerable"]]
    cpu = [r["cpu_ms"] for r in data if r["cpu_ms"] is not None]
    info: Row = {
        "n": len(data),
        "calls": sum(r["calls"] for r in data),
        "input_tokens": sum(r["input_tokens"] for r in data),
        "chars_mean": round(mean(r["chars"] for r in data), 1),
        "selector_median_ms": round(median(cpu), 4) if cpu else None,
        "n_supported": len(pos),
        "n_insufficient": len(neg),
        "wrong_refusal": sum(r["refused"] for r in pos),
        "refused_insufficient": sum(r["refused"] for r in neg),
    }
    if split != "dev":
        info.update(
            all_required=sum(r["clause_complete"] for r in pos),
            non_required_refs=sum(r["extra_refs"] for r in pos),
        )
    if split != "gap":
        info["strict"] = sum(r["strict"] for r in pos)
        return info
    info.update(
        complete_clean=sum(r["blind_pass"] for r in pos),
        gap_named=sum(r["blind_pass"] for r in neg),
        blind_pass=sum(r["blind_pass"] for r in data),
        blind_and_citations=sum(r["cited_pass"] for r in data),
        scope_bias=sum(r["scope_bias"] for r in data),
        grades=dict(Counter(r["grade"] for r in data)),
    )
    return info


def table(arms: dict[str, list[Row]], split: str) -> Row:
    info = {a: stats(values, split) for a, values in arms.items()}
    ablations: Row = {}
    if split == "gap":
        for left, right in (
            ("same_doc", "scoped"),
            ("synthesis", "scoped"),
            ("linked", "scoped"),
            ("same_doc", "linked"),
            ("window", "scoped"),
            ("synthesis", "linked"),
        ):
            ablations[left + "_to_" + right] = {}
            for group, keep in [("answerable", True), ("insufficient", False), ("all", None)]:
                a, b = (
                    {
                        v["id"]: v["blind_pass"]
                        for v in arms[name]
                        if keep is None or v["answerable"] == keep
                    }
                    for name in [left, right]
                )
                ablations[left + "_to_" + right][group] = paired(a, b)
    return {"strategies": info, "comparisons": ablations}


def grade(split: str, out: Path) -> Row:
    from eval.answers import answer_reserve, gap_transfer

    if split == "gap" and any(digest(out / f) != h for f, h in LOCK.items()):
        raise ValueError("blind input/votes are no longer frozen")
    blind = keyed(rows(out / f"blind-{split}.jsonl"))
    votes = keyed(rows(out / "blind-votes.jsonl")) if split == "gap" else {}
    if split == "gap" and (blind.keys() != votes.keys() or len(votes) != 491):
        raise ValueError("incomplete review")
    for uid, record in blind.items():
        if (
            key(["policy-section-transfer-v1", {k: v for k, v in record.items() if k != "key"}])
            != uid
        ):
            raise ValueError("mismatched review key")
    gold = keyed(
        gap_transfer.examples()
        if split == "gap"
        else answer_reserve.examples()
        if split == "reserve"
        else rows(HERE / "dataset/rag_eval.jsonl"),
        "id",
    )
    preds = rows(out / f"pred-{split}.jsonl")
    if (
        len(preds) != len(gold) * len(ARMS)
        or {(r["arm"], r["id"]) for r in preds} != {(a, i) for a in ARMS for i in gold}
        or {r["key"] for r in preds} != blind.keys()
    ):
        raise ValueError("partial or misaligned grid")
    byarm = {
        a: [
            assess(r, blind[r["key"]], gold[r["id"]], votes.get(r["key"], {}), split)
            for r in preds
            if r["arm"] == a
        ]
        for a in ARMS
    }
    changes = []
    for i, b in keyed(byarm["selected_reverse"], "id").items():
        a = keyed(byarm["selected"], "id")[i]
        if a["key"] != b["key"]:
            changes.append(i)
    groups = (
        {
            g: {
                a: stats([p for p in values if p["group"] == g], split)
                for a, values in byarm.items()
            }
            for g in sorted({d.get("group", "dev") for d in gold.values()})
        }
        if split == "gap"
        else {}
    )
    return {
        "split": split,
        "frozen": LOCK if split == "gap" else {},
        "n": len(gold),
        "distinct": len(blind),
        "order_changed": changes,
        "grades": "AI blind. Answerable: complete without scope_bias. Missing: correct specific gap without scope_bias. Calls/tokens exclude retrieval and judge labor."
        if split == "gap"
        else "development only; lexical and source proxy, not correctness",
        **table(byarm, split),
        "by_group": groups,
        "observations": byarm,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=STUDY)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    for split in ("dev", "reserve", "gap"):
        report = grade(split, args.out)
        data = json.dumps(report, indent=2, ensure_ascii=False) + "\n"
        file = args.out / f"scores-{split}.json"
        if args.check:
            if file.read_text("utf8") != data:
                raise ValueError("score changed for " + split)
        else:
            file.write_text(data, "utf8")
        print(split, report["n"], report["distinct"], "flips", len(report["order_changed"]))
        for name in ("same_doc", "linked", "scoped"):
            print(name, report["strategies"][name])


if __name__ == "__main__":
    main()
