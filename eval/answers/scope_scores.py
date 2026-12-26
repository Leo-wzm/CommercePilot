"""Separate corpus answerability from sufficient evidence in a specific window."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from pathlib import Path
from statistics import mean
from typing import Any

from eval.answers.evidence_answers import rows
from eval.answers.section_scores import keyed
from eval.models.provider_scores import ensure

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE / "reports/persistent"
DATA = {
    "dev": "rag_eval",
    "reserve": "policy_answer_reserve",
    "gap": "policy_gap_transfer",
    "external": "policy_scope_final",
}
Row = dict[str, Any]


def load(root: Path, external: bool) -> tuple[list[Row], Row]:
    stem = "external" if external else "scope"
    base = root / "llm-study"
    manifest = json.loads((base / "manifest.json").read_text("utf8"))
    prompts = base / f"{stem}-prompts.jsonl"
    issues = keyed(rows(prompts), "id")
    n = 80 if external else 175
    ensure(len(issues) == n, stem)
    inputs = sha256(prompts.read_bytes()).hexdigest()
    ensure(manifest[prompts.name] == inputs, "prompts")
    cases: dict[str, Row] = {}
    for split, file in DATA.items():
        if (split == "external") != external:
            continue
        if external:
            predictions = rows(root / "provider/pred.jsonl")
        else:
            predictions = rows(root / "section-study" / f"pred-{split}.jsonl")
        linked = keyed([r for r in predictions if r["arm"] == "linked"], "id")
        for label in rows(HERE / "dataset" / (file + ".jsonl")):
            ident = label["id"]
            item = issues[ident]
            ensure(label["query"] == item["answer"] and item["split"] == split, ident)
            context = linked[ident]["window" if external else "refs"]
            ensure(
                linked[ident]["refs"] == context and not linked[ident]["refused"], "missing input"
            )
            ensure(
                all(
                    not s.split("#", 1)[1] or s.split("#", 1)[1] in item["passage"] for s in context
                ),
                "heading mismatch",
            )
            corpus = label.get("answerable", True)
            if split == "dev":
                ok = bool(
                    {s.split("#")[0] for s in context}.intersection(label["relevant_doc_ids"])
                ) and all(w in item["passage"] for w in label["gold_answer_contains"])
            else:
                ok = bool(corpus and set(label["required"]) <= set(context))
            cases[ident] = {
                "id": ident,
                "split": split,
                "corpus": corpus,
                "window": ok,
                "scores": {},
                "orders": {},
            }
    ensure(cases.keys() == issues.keys(), "missing gold")
    meta: Row = {}
    for name in ("specialist", "control", "votes"):
        path = base / (stem + "-" + name + ".json")
        ensure(manifest[path.name] == sha256(path.read_bytes()).hexdigest(), "modified output")
        result = json.loads(path.read_text("utf8"))
        ensure(result.get("input_sha", result.get("dataset")) == inputs, "different prompts")
        total = 0
        calls = 0
        for r in result["rows"]:
            entry = cases[r["id"]]
            ensure(entry["split"] == r["split"], "wrong split")
            arm = r.get("arm", name)
            ensure(arm not in entry["scores"], "duplicate result")
            if name == "specialist":
                value = r["margin"]
                total += r["tokens"]
                calls += 1
            else:
                value = mean(r["scores"])
                entry["orders"][name] = r["scores"]
                total += sum(r["lengths"])
                calls += 2
            entry["scores"][arm] = value
        meta[name] = {
            "elapsed_seconds": result["elapsed"],
            "forward_examples": calls,
            "total_tokens": total,
            "dtype": result["model"]["dtype"],
            "batch": result["model"]["batch_size"],
        }
    for case in cases.values():
        ensure(
            set(case["scores"]) == {"votes", "control", "relevant", "sufficient", "coverage"},
            "incomplete arms",
        )
    return list(cases.values()), meta


def fit(points: list[tuple[float, bool]]) -> float:
    """Maximise balanced accuracy on development, preferring a smaller absolute midpoint."""
    groups: dict[float, list[bool]] = defaultdict(list)
    for v, y in points:
        groups[v].append(y)
    values = sorted(groups)
    pos = sum(y for _, y in points)
    neg = len(points) - pos
    if not pos or not neg:
        raise ValueError("both labels required")
    tp = pos
    tn = 0
    options = []
    for i, v in enumerate(values[:-1]):
        group = groups[v]
        tp -= sum(group)
        tn += len(group) - sum(group)
        cutoff = (v + values[i + 1]) / 2
        options.append((Fraction(tp, pos) + Fraction(tn, neg), -abs(cutoff), -cutoff))
    return -max(options)[2] if options else 0.0


def metrics(items: list[Row], label: str, name: str, t: float) -> Row:
    yes = [c for c in items if c[label]]
    no = [c for c in items if not c[label]]
    fn = [c["id"] for c in yes if c["scores"][name] < t]
    fp = [c["id"] for c in no if c["scores"][name] >= t]
    rank = sum(
        (a["scores"][name] > b["scores"][name]) + 0.5 * (a["scores"][name] == b["scores"][name])
        for a in yes
        for b in no
    )
    matched = len(yes) * len(no)
    flips = (
        sum((c["orders"][name][0] >= t) != (c["orders"][name][1] >= t) for c in items)
        if name in ("votes", "control")
        else None
    )
    return {
        "n": len(items),
        "yes": len(yes),
        "no": len(no),
        "false_reject": len(fn),
        "false_accept": len(fp),
        "accuracy": round(1 - (len(fn) + len(fp)) / len(items), 5),
        "balanced_accuracy": round(1 - (len(fn) / len(yes) + len(fp) / len(no)) / 2, 5)
        if matched
        else None,
        "auc": round(rank / matched, 5) if matched else None,
        "order_flip": flips,
        "fn": fn,
        "fp": fp,
    }


def score(root: Path) -> Row:
    dev, train_meta = load(root, False)
    test, test_meta = load(root, True)
    comparisons: Row = {}
    for label in ("corpus", "window"):
        comparisons[label] = {}
        for name in dev[0]["scores"]:
            threshold = fit([(r["scores"][name], r[label]) for r in dev])
            comparisons[label][name] = {
                "threshold": threshold,
                "train": metrics(dev, label, name, threshold),
                "external_zero": metrics(test, label, name, 0),
                "external": metrics(test, label, name, threshold),
                "development_by_split": {
                    s: metrics([c for c in dev if c["split"] == s], label, name, threshold)
                    for s in ("dev", "reserve", "gap")
                },
            }
    return {
        "protocol": "Fit only on 175 earlier queries; 80 independent queries evaluated at fixed and zero thresholds. Two letter orders averaged per chat judge. No generated answer graded.",
        "target": "corpus: can the full store answer; window: required sections in linked AND corpus answerable. First 65 use doc match plus keyword proxy on the exact passage.",
        "comparisons": comparisons,
        "cost": {"dev": train_meta, "external": test_meta},
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    data = score(ROOT)
    dest = ROOT / "provider/scope-summary.json"
    if args.check:
        ensure(json.loads(dest.read_text("utf8")) == data, "summary mismatch")
    else:
        dest.write_text(json.dumps(data, indent=2) + "\n", "utf8")
    for label, group in data["comparisons"].items():
        for name, arm in group.items():
            r = arm["external"]
            print(
                label,
                name,
                round(arm["threshold"], 3),
                r["yes"],
                r["false_reject"],
                r["false_accept"],
                r["balanced_accuracy"],
                r["auc"],
                r["order_flip"],
                arm["external_zero"]["balanced_accuracy"],
            )


if __name__ == "__main__":
    main()
