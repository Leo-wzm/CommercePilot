"""Reconcile frozen grounding probes and the blind answer review, without any model."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from eval.answers import answer_review

Row = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
PAIRS = {"dev": 44, "holdout": 40, "challenge": 24, "transfer": 60, "alignment": 40, "reserve": 50}
JSON_SPLITS = ("dev", "holdout", "challenge")
VIEWS = ("whole", "with_heading", "sentences", "chunk")
RULES = ("anchored", "scoped", "aligned_roles", "aligned")


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def pair_metrics(blocked: list[bool]) -> dict[str, int]:
    """Every pair has a supported first statement and an unsupported second one."""
    require(bool(blocked) and len(blocked) % 2 == 0, "Incomplete pairs")
    good, bad = blocked[::2], blocked[1::2]
    return {
        "blocked_wrong": sum(bad),
        "blocked_true": sum(good),
        "pairs": sum(not a and b for a, b in zip(good, bad, strict=True)),
    }


def validate_pairs(rows: list[Row]) -> None:
    require(len({r["id"] for r in rows}) == len(rows), "Duplicate statement id")
    for p, n in zip(rows[::2], rows[1::2], strict=True):
        stem, _, a = p["id"].rpartition("-")
        other, _, b = n["id"].rpartition("-")
        require(p["supported"] is True and n["supported"] is False, "Non-alternating pair")
        require(
            bool(stem) and stem == other and (a, b) in (("faithful", "mutated"), ("good", "bad")),
            "Mismatched pair members",
        )


def choice_blocks(scores: list[float]) -> dict[str, bool]:
    """Both saved margins are support minus rejection. A tie favours support."""
    a, b = scores
    require(math.isfinite(a) and math.isfinite(b), "Non-finite margin")
    return {
        "A_first": a < 0,
        "B_first": b < 0,
        "balanced": a + b < 0,
        "cautious_reject": a < 0 and b < 0,
        "require_agreement": a < 0 or b < 0,
    }


def nli_blocks(view: Row) -> dict[str, bool]:
    e, n, c = (view[k] for k in ("entailment", "neutral", "contradiction"))
    require(
        all(0 <= x <= 1 for x in (e, n, c)) and abs(e + n + c - 1) < 1e-5,
        "Invalid NLI distribution",
    )
    return {
        "argmax": e < max(n, c),
        "contradiction": c >= 0.5,
        "conservative": c >= 0.85,
        "require_support": e < 0.5,
    }


def metrics(rows: list[dict[str, bool]]) -> Row:
    return {k: pair_metrics([row[k] for row in rows]) for k in rows[0]}


def verify_block(
    row: Row, nli: bool, choice: dict[str, bool], numeric: Row | None
) -> dict[str, bool]:
    decisions = row["decisions"]
    require(
        set(decisions) == set(RULES)
        and set(decisions.values()) <= {"conflict", "abstain", "matched"},
        "Unexpected rule outcome",
    )
    blocked = {k: decisions[k] == "conflict" for k in RULES}
    aligned = blocked["aligned"]
    blocked.update(
        nli=nli,
        choice=choice["balanced"],
        choice_agreed=choice["cautious_reject"],
        choice_either=choice["require_agreement"],
        aligned_or_nli=aligned or nli,
        aligned_or_choice=aligned or choice["balanced"],
        aligned_or_both=aligned or (nli and choice["cautious_reject"]),
    )
    if numeric is not None:
        require(
            type(numeric["parsed"]) is bool and type(numeric["judge_supported"]) is bool,
            "Missing JSON verifier outcome",
        )
        rejected = not numeric["judge_supported"]
        blocked.update(
            json_failure=not numeric["parsed"],
            json_judge=rejected,
            aligned_or_json=aligned or rejected,
        )
    require(row["blocked"] == blocked, "Frozen blocking decisions differ")
    return blocked


def check_split(split: str, group: Row, nli: Row, choices: list[Row], numbers: list[Row]) -> Row:
    rows = group["rows"]
    validate_pairs(rows)
    require(
        group["split"] == nli["split"] == split and len(rows) == nli["cases"] == 2 * PAIRS[split],
        "Unexpected split size or label",
    )
    for source in [nli["rows"], choices] + ([numbers] if split in JSON_SPLITS else []):
        for gold, saved in zip(rows, source, strict=True):
            require(
                gold["id"] == saved["id"] and gold["supported"] is saved["supported"],
                "Mismatched statement or label",
            )

    by_view = {view: [nli_blocks(r["views"][view]) for r in nli["rows"]] for view in VIEWS}
    grid = {view: metrics(values) for view, values in by_view.items()}
    require(grid == nli["summary"], "NLI metrics differ")
    margins = [choice_blocks(row["scores"]) for row in choices]
    flips = [m["A_first"] != m["B_first"] for m in margins]
    require(
        flips == [r["swapped"] for r in rows] and sum(flips) == group["choice_flips"],
        "Label-swap flags differ",
    )
    flags = [
        verify_block(
            r, by_view["whole"][i]["conservative"], margins[i], numbers[i] if numbers else None
        )
        for i, r in enumerate(rows)
    ]
    summary = metrics(flags)
    for method, values in summary.items():
        values.update(
            n_pairs=len(rows) // 2,
            abstentions=sum(r["decisions"].get(method) == "abstain" for r in rows),
        )
        if split == "reserve":
            for relation in ("contradiction", "neutral"):
                subset = [
                    f[method] for r, f in zip(rows, flags, strict=True) if r["relation"] == relation
                ]
                values[relation] = [sum(subset), len(subset)]
    require(summary == group["summary"], "Frozen split metrics differ")
    require(nli["single_median_ms"] == group["nli_single_median_ms"], "NLI timing differs")
    return {
        "summary": summary,
        "choice": metrics(margins),
        "flips": sum(flips),
        "only_A_rejects": sum(m["A_first"] and not m["B_first"] for m in margins),
        "only_B_rejects": sum(m["B_first"] and not m["A_first"] for m in margins),
        "flips_supported": sum(flips[::2]),
        "flips_unsupported": sum(flips[1::2]),
        "nli": grid,
        "timing": {
            "aligned_us": group["timing_rule_us"]["aligned"],
            "nli_single_median_ms": nli["single_median_ms"],
            "nli_single_samples": len(nli["audit"]),
            "nli_max_batch_delta": max(r["delta"] for r in nli["audit"]),
        },
    }


def pooled(summary: list[Row]) -> Row:
    """Sum counts only where a method ran. Keep reserve relations separate."""
    totals: dict[str, Counter[str]] = defaultdict(Counter)
    for group in summary:
        for method, counts in group.items():
            totals[method].update({k: v for k, v in counts.items() if isinstance(v, int)})
    return {name: dict(values) for name, values in totals.items()}


def facts(frozen: Row, nlis: dict[str, Row], choice: Row, numbers: list[Row]) -> Row:
    require(set(frozen["splits"]) == set(choice["summary"]) == set(PAIRS), "Split coverage differs")
    require(
        {r["split"] for r in numbers} == set(JSON_SPLITS)
        and {r["split"] for r in choice["rows"]} == set(PAIRS),
        "Unexpected model split",
    )
    results = {}
    for split, group in frozen["splits"].items():
        options = [r for r in choice["rows"] if r["split"] == split]
        numeric = [r for r in numbers if r["split"] == split]
        result = check_split(split, group, nlis[split], options, numeric)
        baseline = choice["summary"][split]
        require(
            result["choice"] == baseline["metrics"]
            and result["flips"] == baseline["flips"]
            and len(options) == baseline["n"]
            and 2 * len(options) == baseline["runs"],
            "Qwen choice metrics differ",
        )
        results[split] = result
    groups = list(results.values())
    common = pooled([results[k]["summary"] for k in JSON_SPLITS])
    parsed = [r for r in numbers if r["parsed"]]
    return {
        "frozen": pooled([r["summary"] for r in groups]),
        "aligned_unsupported": dict(
            Counter(
                r["decisions"]["aligned"]
                for s in frozen["splits"].values()
                for r in s["rows"]
                if not r["supported"]
            )
        ),
        "json_common_subset": common,
        "json_verification": {
            "n": len(numbers),
            "parsed": len(parsed),
            "parsed_unsupported": sum(not r["supported"] for r in parsed),
            "parsed_rejections": sum(not r["judge_supported"] for r in parsed),
            "unparsed_rejections": sum(
                not r["parsed"] and not r["judge_supported"] for r in numbers
            ),
        },
        "nli": {view: pooled([r["nli"][view] for r in groups]) for view in VIEWS},
        "choice": {
            "n": len(choice["rows"]),
            "flips": sum(r["flips"] for r in groups),
            "only_A_rejects": sum(r["only_A_rejects"] for r in groups),
            "only_B_rejects": sum(r["only_B_rejects"] for r in groups),
            "flips_supported": sum(r["flips_supported"] for r in groups),
            "flips_unsupported": sum(r["flips_unsupported"] for r in groups),
            "metrics": pooled([r["choice"] for r in groups]),
        },
        "splits": {
            k: {m: v for m, v in result.items() if m not in ("choice", "nli")}
            for k, result in results.items()
        },
    }


def match_answer(record: int, source: Row, audit: Row, key: str, grade: str) -> Row:
    """Check the raw-file position, hashed id, cited bodies and blind review identity."""
    tag = hashlib.sha256(source["id"].encode()).hexdigest()[:20]
    require(audit["record"] == record and audit["tag"] == tag, "Audit row mismatch")
    require(answer_review.identity(answer_review.public(source)) == key, "Blind view mismatch")
    decision = audit["decision"]
    scored = "scores" in audit
    if source["final_refused"]:
        require(decision == "refused" and not scored, "Invalid refusal audit")
    else:
        # No scope/citation exceptions in this frozen study. Fail on a different population.
        refs = source["final_citations"]
        version = source["knowledge_version"]
        cited = {
            c["chunk_id"]: c["content"]
            for c in source["chunks"]
            if c["knowledge_version"] == version
        }
        require(
            bool(version)
            and bool(refs)
            and len(refs) == len(set(refs))
            and set(refs) <= set(cited)
            and scored,
            "Unscored answer or inconsistent citations",
        )
        evidence = "\n".join(dict.fromkeys(cited[ref] for ref in refs))
        require(
            bool(evidence.strip()) and len(source["final"]) + len(evidence) <= 2600,
            "Out-of-scope evidence",
        )
        m = choice_blocks(audit["scores"])
        flip = m["A_first"] != m["B_first"]
        alert = audit["conflict"] or m["balanced"]
        require(
            flip is audit["flip"]
            and m["balanced"] is audit["rejected"]
            and decision == ("review" if alert else "check_order" if flip else "no_signal"),
            "Answer audit decision mismatch",
        )
    return {
        "grade": grade,
        "key": key,
        "query": source["query"],
        "arm": source["arm"],
        "scored": scored,
        "A_rejects": scored and audit["scores"][0] < 0,
        "B_rejects": scored and audit["scores"][1] < 0,
        "verbatim": source.get("verbatim", False),
        "decision": decision,
        "flip": audit.get("flip", False),
        "rejected": audit.get("rejected", False),
        "conflict": audit.get("conflict", False),
        "had_claims": audit.get("claims", 0) > 0,
        "quote": source["final"].startswith(answer_review.QUOTE_PREFIX),
        "judge": source["final_judge"],
    }


def grades(rows: list[Row]) -> dict[str, int]:
    counts = Counter(r["grade"] for r in rows)
    return {k: counts[k] for k in answer_review.RUBRIC}


def answer_counts(rows: list[Row]) -> Row:
    flagged = [r for r in rows if r["decision"] == "review"]
    flipped = [r for r in rows if r["flip"]]
    targets = [r for r in rows if r["grade"] == "A"]

    def detection(selected: list[Row]) -> Row:
        caught = [r for r in selected if r["grade"] == "A"]
        return {
            "alerts": len(selected),
            "hit_A": len(caught),
            "miss_A": len(targets) - len(caught),
            "A_questions_hit": len({r["query"] for r in caught}),
            "non_A_alerts": len(selected) - len(caught),
            "grades": grades(selected),
        }

    return {
        "n": len(rows),
        "questions": len({r["query"] for r in rows}),
        "grades": grades(rows),
        "A_questions": len({r["query"] for r in targets}),
        "decisions": dict(Counter(r["decision"] for r in rows)),
        "scored": sum(r["scored"] for r in rows),
        "flips": len(flipped),
        "only_A_rejects": sum(r["A_rejects"] for r in flipped),
        "only_B_rejects": sum(r["B_rejects"] for r in flipped),
        "flipped_grades": grades(flipped),
        "flips_already_in_review": sum(r["flip"] for r in flagged),
        "claims_detected": sum(r["had_claims"] for r in rows),
        "A_no_signal_with_claims": sum(
            r["decision"] == "no_signal" and r["had_claims"] for r in targets
        ),
        "A_no_signal_without_claims": sum(
            r["decision"] == "no_signal" and not r["had_claims"] for r in targets
        ),
        "verbatim_grades": grades([r for r in rows if r["verbatim"]]),
        "rule_conflicts": sum(r["conflict"] for r in rows),
        "choice_rejected": sum(r["rejected"] for r in rows),
        "review": detection(flagged),
        "review_or_flip": detection([r for r in rows if r["decision"] == "review" or r["flip"]]),
        "final_judge_true_grades": grades([r for r in rows if r["judge"] is True]),
        "quote_prefix_grades": grades([r for r in rows if r["quote"]]),
    }


def reconcile_answers(rows: list[Row], audit: Row, review: Row) -> Row:
    checked = answer_review.check(review)
    assignments = checked["assignments"]
    by_key = {r["key"]: r["grade"] for r in checked["reviews"]}
    require(
        len({x["id"] for x in rows}) == len(rows) == audit["n"]
        and len({(x["query"], x["arm"]) for x in rows}) == len(rows)
        and len(rows) == checked["controls"]["rows"],
        "Duplicate or missing answer",
    )
    joined = []
    unique: dict[str, Row] = {}
    raw_scores: dict[str, set[tuple[float, ...]]] = defaultdict(set)
    for pos, (source, item) in enumerate(zip(rows, audit["rows"], strict=True), 1):
        key = assignments.get(source["query"], {}).get(source["arm"])
        require(key in by_key, "Missing query/arm assignment")
        matched = match_answer(pos, source, item, key, by_key[key])
        joined.append(matched)
        # Repeated views may have slightly different logits. Never pick a verdict at random.
        view = {k: v for k, v in matched.items() if k != "arm"}
        require(unique.setdefault(key, view) == view, "Duplicate review has conflicting outcomes")
        raw_scores[key].add(tuple(item.get("scores", ())))
    require(set(unique) == set(by_key), "Incomplete review coverage")
    all_answers = answer_counts(joined)
    require(all_answers["decisions"] == audit["decisions"], "Audit totals differ")
    return {
        "all": all_answers,
        "by_arm": {
            arm: answer_counts([r for r in joined if r["arm"] == arm]) for arm in answer_review.ARMS
        },
        "unique": answer_counts(list(unique.values())),
        "multiplicity": checked["controls"]["multiplicity"],
        "groups_with_distinct_scores": sum(len(v) > 1 for v in raw_scores.values()),
        "groups_checked_for_consistency": len(unique),
    }


def build(inputs: Path, reports: Path) -> Row:
    hashes: dict[str, str] = {}

    def load(name: str, directory: Path = inputs) -> Any:
        raw = (directory / name).read_bytes()
        hashes[name] = hashlib.sha256(raw).hexdigest()
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in raw.splitlines() if line.strip()]
        return json.loads(raw)

    frozen = load("grounding-first.json", reports)
    review = load("answer-review.json", reports)
    nlis = {split: load(f"nli-{split}.json") for split in PAIRS}
    choice, audit = load("local-choice.json"), load("answer-audit.json")
    numbers, quotes = load("local-numbers.json"), load("local-quote.json")
    pairs, answers = load("local-numbers.jsonl"), load("local-quote.jsonl")
    require(hashes["local-numbers.jsonl"] == numbers["output"], "Numbers file digest differs")
    require(
        hashes["local-quote.jsonl"] == quotes["output"] == audit["sha256"],
        "Answers file digest differs",
    )
    require(
        choice["mean_ms_per_statement"] == frozen["qwen_ms_per_statement_batched"],
        "Qwen timing differs",
    )
    nli = nlis["dev"]["model"]
    require(all(s["model"] == nli for s in nlis.values()), "Mixed NLI models")
    qwen = choice["model"]
    for meta in (audit["model"], numbers["model"], quotes["model"]):
        require(
            all(
                qwen[k] == meta[k] for k in ("model", "torch", "transformers", "dtype", "manifest")
            ),
            "Mixed Qwen models",
        )
    return {
        "sources_sha256": hashes,
        "protocol": {
            "nli": {
                "repo": nli["repo"],
                "revision": nli["revision"],
                "weights_sha256": nli["files"]["model.safetensors"],
                "threads": nli["threads"],
                "batches": sorted({s["batch_size"] for s in nlis.values()}),
            },
            "qwen": {
                "model": qwen["model"],
                "dtype": qwen["dtype"],
                "torch": qwen["torch"],
                "transformers": qwen["transformers"],
                "config_manifest_digest": answer_review.digest(qwen["manifest"]),
                "choice_batch": choice["batch"],
                "audit_batch": audit["model"]["batch_size"],
                "json_batch": numbers["model"]["batch_size"],
                "decode": numbers["model"]["decode"],
                "choice_batched_ms_per_statement": choice["mean_ms_per_statement"],
                "audit_batched_ms_per_statement": audit["mean_ms_per_statement"],
                "quote_unique_inferences": quotes["unique_inferences"],
                "quote_resumed": quotes["resumed"],
                "quote_verifier": quotes["verifier"],
            },
            "rule_repeats": frozen["repeats"],
        },
        "facts": facts(frozen, nlis, choice, pairs),
        "answers": reconcile_answers(answers, audit, review),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "eval/reports/persistent/llm-study")
    parser.add_argument("--reports", type=Path, default=ROOT / "eval/reports/persistent")
    target = parser.add_mutually_exclusive_group()
    target.add_argument("--output", type=Path)
    target.add_argument("--check", type=Path)
    args = parser.parse_args()
    report = build(args.input, args.reports)
    if args.check:
        require(report == json.loads(args.check.read_bytes()), "Aggregate output differs")
        print("Grounding summary matches the frozen inputs.")
        return
    content = json.dumps(report, ensure_ascii=False, sort_keys=True, indent=2, allow_nan=False)
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(content + "\n", encoding="utf-8", newline="\n")
    else:
        print(content)


if __name__ == "__main__":
    main()
