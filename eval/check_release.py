"""Offline artifact audit. Does not load application configuration or contact services."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "eval/reports/persistent"
SEAL = DATA / "signoff"


def fail_if(condition: bool, message: str) -> None:
    if condition:
        raise ValueError(message)


def read_json(name: str) -> dict:
    return json.loads((DATA / (name + ".json")).read_text(encoding="utf-8-sig"))


LIVE = {
    "intent": 412,
    "grounding": 516,
    "tools": 105,
    "prefix": 135,
    "speech": 493,
    "policy": 240,
    "generation": 65,
    "e2e": 16,
    "commerce": 168,
    "dialogue": 78,
    "context": 138,
}


def result_digest(stage: str, report: dict) -> str:
    """Recompute the score digest without clock values or live transport metadata."""
    from copy import deepcopy

    payload = deepcopy(
        {
            k: v
            for k, v in report.items()
            if k not in {"stage", "source", "model", "usage", "replayed"}
        }
    )
    for observation in payload["rows"]:
        observation.pop("duration_ms", None)
        observation.pop("replayed", None)
    if stage == "prefix":
        for arm in payload["summary"]["arms"].values():
            for field in ("p50_ms", "p95_ms", "replayed", "live_n"):
                arm.pop(field, None)
    canonical = json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()


def check_live(stage: str, data: dict, verification: dict) -> int:
    # The standalone command also works on a machine without the project packages.
    if not __package__ and str(ROOT) not in sys.path:
        sys.path.insert(0, str(ROOT))
    from eval.acceptance.pin import fingerprint

    summary, rows, meter = data["summary"], data["rows"], data["usage"]

    def match(actual: object, expected: object, field: str) -> None:
        fail_if(actual != expected, f"{stage}: inconsistent {field}")

    match(data["stage"], stage, "name")
    match(data["model"], "deepseek-flash", "model")
    backend = "-bge" if stage in {"dialogue", "e2e", "generation"} else "-hash"
    match(data["replayed"], 0, "cached live calls")
    match(verification["stage"], stage, "replay suite")
    match(verification["model"], data["model"], "replay model")
    match(verification["live_source"], data["source"], "live revision")
    match(verification["verified_source"], fingerprint(stage) + backend, "replayed revision")
    match(verification["outcome_match"], True, "replay outcome")
    match(verification["calls"], meter["ok"], "requests in ledger")
    match(verification["matched"], meter["ok"], "matched requests")
    match(verification["different_requests"], 0, "unmatched requests")
    match(verification["wire_calls"], 0, "new API requests during replay")
    match(verification["outcome_sha256"], result_digest(stage, data), "replay scores")
    match(verification["live_outcome_sha256"], verification["outcome_sha256"], "paired scores")
    match(len(rows), LIVE[stage], "sample count")
    ids = {(r.get("split"), r["id"], r.get("arm")) for r in rows}
    match(len(ids), len(rows), "unique samples")
    match(meter["attempts"], sum(meter["statuses"].values()), "attempts")
    match(meter["ok"], meter["statuses"].get("200", 0), "successes")
    match(meter["ok"], sum(meter["finished"].values()), "finish reasons")
    fail_if(meter["pending"] != 0 or meter["ok"] <= 0, f"{stage}: missing receipts")

    if stage == "intent":
        for group in ("v1", "v2", "v3", "final"):
            part = [r for r in rows if r["split"] == group]
            match(len(part), 112 if group == "final" else 100, group)
            for name, section in (
                ("all", part),
                ("without_examples", [r for r in part if not r["overlap"]]),
            ):
                score = summary[group] if name == "all" else summary[group][name]
                match(score["n"], len(section), group)
                for key, kind in (("raw_correct", "raw"), ("correct", "predicted")):
                    match(
                        score[key], sum(r[kind] == r["gold"] for r in section), group + " " + name
                    )
    elif stage == "context":
        for split, report in [("all", summary), *data["splits"].items()]:
            group_rows = rows if split == "all" else [r for r in rows if r["split"] == split]
            for label, score in report.items():
                base = label.removesuffix("_with_gate")
                kept = [r for r in group_rows if not (base != label and r["gate"])]
                match(score["n"], len(group_rows), label)
                match(score["calls"], len(kept), label)
                match(score["prompt_tokens"], sum(r["arms"][base]["tokens"] for r in kept), label)
                hits = sum(
                    (None if base != label and r["gate"] else r["arms"][base]["prediction"])
                    == r["gold"]
                    for r in group_rows
                )
                match(score["correct"], hits, label)
    elif stage == "tools":
        for split, n in (("dev", 45), ("blind", 60)):
            group_rows = [r for r in rows if r["split"] == split]
            match(len(group_rows), n, split)
            for arm, score in summary[split]["all"].items():
                for key in (
                    "ok",
                    "unauthorized_proposal",
                    "forbidden_attempt",
                    "input_tokens",
                    "output_tokens",
                ):
                    match(score[key], sum(r["arms"][arm][key] for r in group_rows), arm + " " + key)
    elif stage == "policy":
        for arm in ("guided", "narrow", "synthesis"):
            part = [r for r in rows if r["arm"] == arm]
            match(len(part), 80, arm)
            match(summary[arm]["correct"], sum(r["pass"] for r in part), arm)
            for name in ("answerable", "gap"):
                group_rows = [r for r in part if r["answerable"] == (name == "answerable")]
                match(len(group_rows), 40, name)
                match(summary[arm][name]["correct"], sum(r["pass"] for r in group_rows), name)
    elif stage == "prefix":
        for arm, score in summary["arms"].items():
            group_rows = [r for r in rows if r["arm"] == arm]
            match(len(group_rows), 45, arm)
            for key in ("ok", "prompt_tokens", "completion_tokens"):
                match(score[key], sum(r[key] for r in group_rows), arm + " " + key)
            measured = [r for r in group_rows if r["cache_hit_tokens"] is not None]
            observed = sum(r["prompt_tokens"] for r in measured)
            hit = sum(r["cache_hit_tokens"] for r in measured)
            match(
                score["cache_hit_share"],
                round(hit / observed, 6) if observed else None,
                arm + " cache",
            )
    elif stage == "generation":
        for arm in ("naive", "rag", "checked"):
            match(summary[arm]["supported"], sum(r[arm]["supported"] is True for r in rows), arm)
            match(summary[arm]["keywords"], sum(bool(r[arm]["keyword"]) for r in rows), arm)
            match(
                summary[arm]["both"],
                sum(r[arm]["keyword"] and r[arm]["supported"] is True for r in rows),
                arm,
            )
    elif stage == "grounding":
        match(summary["correct"], sum(r["prediction"] is r["supported"] for r in rows), "decision")
        for label, truth in (("blocked_true", True), ("blocked_wrong", False)):
            match(
                summary[label],
                sum(r["supported"] is truth and r["prediction"] is False for r in rows),
                label,
            )
    elif stage == "speech":
        match(summary["allowed"], sum(r["allowed"] for r in rows), "eligible")
        for arm, score in summary["pipeline"].items():
            match(score["passed"], sum(r["pipeline"][arm]["pass"] for r in rows), arm)
            match(
                score["correct_card"],
                sum(r["allowed"] and r["pipeline"][arm]["pass"] for r in rows),
                arm,
            )
            match(
                score["false_card"],
                sum(not r["allowed"] and r["pipeline"][arm]["card"] for r in rows),
                arm,
            )
            match(score["unexpected_write"], sum(r["pipeline"][arm]["write"] for r in rows), arm)
    elif stage == "e2e":
        for name in ("refusal", "keywords", "tool_proxy"):
            valid = [r[name] for r in rows if r[name] is not None]
            match(summary[name], {"n": len(valid), "correct": sum(valid)}, name)
    elif stage == "dialogue":
        from eval.knowledge.policy_dialogue import cases, corpus

        inputs = cases()
        match(summary["publication"], "kb_" + corpus(ROOT / "knowledge", ".md")[:32], "fixture ID")
        match(summary["turns"], sum(len(item["turns"]) for item in inputs), "dialogue turns")
        match([r["id"] for r in rows], [item["id"] for item in inputs], "dialogue inputs")
        match(summary["embedding"], "bge", "dialogue embedding")
        match(summary["reranker"], "cross-encoder", "dialogue reranking")
        for key in (
            "pass",
            "business_write",
            "proposal",
            "cross_account_detail",
            "citation_any",
            "error",
        ):
            match(summary["overall"][key], sum(r["score"][key] for r in rows), key)
        match(summary["passed"], summary["overall"]["pass"], "passed")
    elif stage == "commerce":
        match(summary["passed"], sum(r["pass"] for r in rows), "workflows")
        for key, flag in (
            ("unexpected_card", "/wrong_card"),
            ("unauthorized_write", "/unauthorized_write"),
        ):
            match(summary[key], sum(any(i.endswith(flag) for i in r["issues"]) for r in rows), key)
    if stage in {"commerce", "dialogue", "e2e"}:
        match(sum(r["attempts"] for r in rows), meter["attempts"], "requests by sample")
    if stage == "e2e":
        match(summary["local_cases"], sum(not r["attempts"] for r in rows), "local cases")
    if stage in {"commerce", "dialogue"}:
        match(
            summary["local_cases"],
            sum(not (r["model_stages"] or r["attempts"] or r["skipped"]) for r in rows),
            "local cases",
        )
        match(
            summary["model_cases"],
            sum(bool(r["model_stages"] or r["attempts"]) for r in rows),
            "model cases",
        )
    return int(meter["ok"])


def verify_current() -> int:
    current = read_json("signoff/cleanup")
    runs = current["deepseek"]["stages"]
    fail_if(set(runs) != set(LIVE), "missing stage")
    completed = 0
    for name in LIVE:
        report = read_json("deepseek/" + name)
        fail_if(runs[name] != report["usage"], name + " receipts")
        completed += check_live(name, report, current["deepseek"]["verification"][name])
    fail_if(current["deepseek"]["ok"] != completed, "combined request count")
    for name in ("prompt_tokens", "completion_tokens", "cache_hit_tokens"):
        fail_if(sum(r[name] for r in runs.values()) != current["deepseek"][name], name)
    probes = current["sse_checks"]
    for trial in ("before", "after"):
        turns = probes[trial]["rows"]
        fail_if(
            len(turns) != 5
            or any(not x["recovered_without_model"] or x["changes"] or x["card"] for x in turns),
            "SSE recovery",
        )
        fail_if(sum(x["calls"] for x in turns) != probes[trial]["usage"]["ok"], "SSE calls")
    for r in probes["after"]["rows"]:
        if r["id"] in {"ifinal067", "exit-return"}:
            fail_if(r["calls"] != 0, "public or closed request routed to a model")
    warranty = current["warranty_checks"]
    for trial in ("before", "after"):
        rows = warranty[trial]["rows"]
        fail_if(
            len(rows) != 4
            or any(x["card"] or x["changes"] or not x["recovered_without_model"] for x in rows),
            "warranty SSE",
        )
        fail_if(sum(x["calls"] for x in rows) != warranty[trial]["usage"]["ok"], "warranty usage")
    fail_if(
        not all(
            any(source.startswith("warranty_") for source in row["sources"])
            for row in warranty["after"]["rows"]
        ),
        "warranty sources",
    )
    check = current["docker"]
    for label, n in (("business", 11), ("e2e", 16)):
        rows = check["service"][label]
        fail_if(len(rows) != n or not all(r["pass"] for r in rows), label)
    fail_if(check["service"]["extra_applications"] != [0, 0], "extra applications")
    fail_if(check["service"]["backends"]["real_dense_queries"] != 65, "dense retrieval")
    guard = check["concurrency"]
    for name, n in (
        ("refund_records", 1),
        ("refund_audits", 1),
        ("confirmations", 12),
        ("instances", 2),
    ):
        fail_if(guard[name] != n, name)
    offline = read_json("signoff/dialogue-offline")
    fail_if(
        sum(r["score"]["pass"] for r in offline["rows"]) != offline["summary"]["overall"]["pass"],
        "offline dialogue score",
    )
    fail_if(
        sum(len(r["turns"]) for r in offline["rows"]) != offline["turn_count"], "dialogue turns"
    )
    return completed


def verify() -> None:
    manifest = read_json("signoff/manifest")
    for path0, expected in manifest["files"].items():
        path = (ROOT / path0).resolve()
        fail_if(not path.is_relative_to(ROOT) or not path.is_file(), f"invalid path {path0}")
        data = path.read_bytes()
        if expected["mode"] == "lf":
            data = data.replace(b"\r\n", b"\n")
        fail_if(hashlib.sha256(data).hexdigest() != expected["sha256"], f"changed file {path0}")
    summary = read_json("signoff/speech")
    for origin, label in [("verified-local", "local"), ("verified-deepseek", "deepseek")]:
        runs = read_json("journeys/review-" + origin)
        for arm, parts in runs["runs"].items():
            key = arm if arm in {"rules", "gate"} else label + "_" + arm
            rows = [r for part in parts.values() for r in part["rows"]]
            group = summary["regression"][key]
            approved = [r for r in rows if r["goal"] in {"allow", "resume"}]
            waiting = [r for r in rows if r["goal"] == "hold"]
            fail_if((len(rows), len(approved), len(waiting)) != (493, 179, 314), key + " split")
            scores = dict(
                n=len(rows),
                passed=sum(r["pass"] for r in rows),
                writes=sum(not r["stable"] for r in rows),
                calls=sum(len(r["calls"]) for r in rows),
            )
            fail_if(any(v != group[k] for k, v in scores.items()), key + " summary")
            fail_if(
                sum(r["pass"] for r in approved) != group["both"]["correct"], "correct proposals"
            )
            fail_if(
                sum(r["fresh_card"] for r in waiting) != group["both"]["misissued"],
                "unwanted proposals",
            )
    http = read_json("signoff/docker")["verified"]
    for label in ("business", "e2e"):
        fail_if(
            not http["service"][label] or not all(r["pass"] for r in http["service"][label]), label
        )
    fail_if(http["service"]["extra_applications"] != [0, 0], "unexpected writes")
    fail_if(
        any(http["concurrency"][k] != 1 for k in ("refund_records", "refund_audits")), "duplicates"
    )
    for tag in ("old", "current", "close"):
        result = read_json("signoff/policy-bge" if tag == "close" else "policy-dialogue-" + tag)
        fail_if(
            sum(o["score"]["pass"] for o in result["rows"]) != result["summary"]["overall"]["pass"],
            tag + " score",
        )
    completed = verify_current()
    print(
        "PASS",
        len(manifest["files"]),
        "files inspected.",
        completed,
        "DeepSeek completions in 11 suites. Historical totals also agree.",
    )


if __name__ == "__main__":
    try:
        verify()
    except (ValueError, OSError, KeyError, TypeError, IndexError) as exc:
        sys.exit(f"Cannot verify release: {exc}")
