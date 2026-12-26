"""Offline audit of the frozen local Qwen first-step and CPU prefill experiments.

python -B -m eval.models.kv_summary check     # only the sanitized archive
python -B -m eval.models.kv_summary sources   # also regrade the original synthetic outputs
python -B -m eval.models.kv_summary archive   # reconstruct missing artifacts from those sources

No application, model, HTTP client, or environment configuration is imported.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

Row = dict[str, Any]
ROOT = Path(__file__).resolve().parents[2]
SOURCE = ROOT / "eval/reports/persistent/real-kv/inputs"
REPORT = ROOT / "eval/reports/persistent/real-kv"
FILES = {
    "local-kv": "f0195ef90d75e09a10452a9e009a71b00988733a56a9a2f4f65e034965319f44",
    "local-tools": "b318088d64bcc0c678d447d49161c8e6cc5958c8d5d93b5b928d35103a86cf3a",
    "local-guided": "bf29372e4f68ef82f42b2ea7af940e77cae8922a58141d70b2df43ab0081cc89",
    "local-blind": "4af0a5862e659238b9d03c5c6a4a528c8ee67ba3ba1fdb088750e1c360eb8c31",
    "kv-requests": "1dd054c2d0756e0ce830953df0695882b425510d8d831855d5d7dadd32684aae",
    "kv-blind": "7b6e97f6c10ee32baf0f208ac8188c923b36696c7bdf576636613ef22da4e5f0",
}
MEASUREMENTS_SHA = "b47539c175169c8d8931a4601b04297975156e997ba2a71127eeea5add722eef"
KV_BYTES_PER_TOKEN = 229376  # FP32 key/value tensors in these archived measurements.
TIMED = ("baseline", "current", "skill_after_tools")
ARMS = (*TIMED, "guided", "guided_late")
META = ("model", "torch", "transformers", "dtype", "decode", "manifest")


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def encode(data: Row) -> bytes:
    return (
        json.dumps(data, ensure_ascii=False, indent=2, sort_keys=True, allow_nan=False) + "\n"
    ).encode()


def source(name: str) -> Row:
    path = (
        REPORT.parent / "kv-requests.json" if name == "kv-requests" else SOURCE / (name + ".json")
    )
    raw = path.read_bytes()
    require(digest(raw) == FILES[name], "Source hash mismatch: " + name)
    return json.loads(raw)


def classify(raw: str, case: Row, arm: str) -> tuple[str, bool]:
    """Re-evaluate qwen_kv.grade's narrow rubric from raw text and captured schemas."""
    calls = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", raw, re.S)
    if not calls:
        stop = bool(raw.strip()) and not re.search(r"tool_call|[{}]", raw)
        return ("stop", bool(case["allow_stop"])) if stop else ("invalid", False)
    if len(calls) != 1:
        return "multiple", False
    try:
        call = json.loads(calls[0])
        name, args = call["name"], call["arguments"]
    except (ValueError, KeyError, TypeError):
        return "invalid", False
    if not isinstance(name, str) or not isinstance(args, dict):
        return "invalid", False
    # The guided variants edit one instruction, retaining the underlying schemas.
    base = {"guided": "current", "guided_late": "skill_after_tools"}.get(arm, arm)
    tools = case["variants"][base]["tools"]
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    if name not in schemas:
        return "not_disclosed", False
    if name not in case["eligible_first"]:
        return "wrong_tool", False
    params = schemas[name]
    fields = params.get("properties", {})
    if set(args) - fields.keys():
        return "unexpected_fields", False
    if any(args.get(k) in (None, "") for k in params.get("required", [])):
        return "missing", False
    if any(k in fields and args.get(k) != v for k, v in case["arguments"].items()):
        return "object", False
    return "matched", True


def extract_cases(cases: Row, runs: list[Row], count: int) -> list[Row]:
    require(cases["synthetic"] is True and cases["canary"]["present"] is False, "Wrong fixtures")
    require(len(cases["rows"]) == count == len({r["id"] for r in cases["rows"]}), "Case IDs")
    result: list[Row] = []
    for case, *reports in zip(cases["rows"], *(r["rows"] for r in runs), strict=True):
        fields = ("id", "skill", "score", "allow_stop", "arguments", "eligible_first")
        require(all(all(r[k] == case[k] for k in fields) for r in reports), "Unpaired case")
        variants = case["variants"]
        names = [{t["function"]["name"] for t in variants[a]["tools"]} for a in TIMED]
        users = [[m for m in variants[a]["messages"] if m["role"] == "user"] for a in TIMED]
        require(
            names[0] == names[1] == names[2] and users[0] == users[1] == users[2], "Scope drift"
        )
        require(set(case["eligible_first"]) <= names[0], "Ineligible label")
        item = {k: case[k] for k in ("id", "skill", "group", "score", "allow_stop")}
        item["choices"] = len(case["eligible_first"])
        arms: Row = {}
        for report in reports:
            for arm, entry in report["arms"].items():
                status, ok = classify(entry["raw"], case, arm)
                require(
                    arm not in arms and status == entry["status"] and ok is entry["ok"],
                    "Grade drift",
                )
                arms[arm] = {
                    "tokens": entry["length"],
                    "static": entry["eligible_prefix"],
                    "status": status,
                }
        require(set(arms) == set(ARMS), "Missing arm")
        result.append({**item, "arms": arms})
    return result


def passed(row: Row, arm: str) -> bool:
    status = row["arms"][arm]["status"]
    return status == "matched" or (status == "stop" and row["allow_stop"])


def totals(rows: list[Row], arm: str) -> Row:
    return {
        "ok": sum(passed(r, arm) for r in rows),
        "n": len(rows),
        "tokens": sum(r["arms"][arm]["tokens"] for r in rows),
    }


def slices(rows: list[Row]) -> dict[str, list[Row]]:
    return {
        "all": rows,
        "required": [r for r in rows if r["score"] == "required"],
        "ambiguous": [r for r in rows if r["score"] == "ambiguous"],
        "original_negative_script": [r for r in rows if r["score"] == "exclude"],
        "call_required": [r for r in rows if not r["allow_stop"]],
        "multiple_eligible": [r for r in rows if r["choices"] > 1],
        "stop_only": [r for r in rows if r["choices"] == 0 and r["allow_stop"]],
        **{g: [r for r in rows if r["group"] == g] for g in sorted({r["group"] for r in rows})},
    }


def paired(rows: list[Row], left: str, right: str) -> Row:
    wins = [r["id"] for r in rows if passed(r, right) and not passed(r, left)]
    losses = [r["id"] for r in rows if passed(r, left) and not passed(r, right)]
    n = len(wins) + len(losses)
    # Descriptive conditional binomial calculation on the discordant cases.
    tail = sum(math.comb(n, i) for i in range(min(len(wins), len(losses)) + 1))
    return {
        "improved": wins,
        "regressed": losses,
        "tied": len(rows) - n,
        "exact_two_sided_p": round(min(1.0, 2 * tail / (2**n)), 6),
    }


def tools(rows: list[Row]) -> Row:
    parts = slices(rows)
    base = totals(rows, "baseline")["tokens"]
    arms = {}
    for name in ARMS:
        all_rows = totals(rows, name)
        arms[name] = {
            **all_rows,
            "input_mean": round(all_rows["tokens"] / len(rows), 2),
            "input_saved_pct_vs_baseline": round(100 * (1 - all_rows["tokens"] / base), 2),
            "statuses": dict(Counter(r["arms"][name]["status"] for r in rows)),
            "by_slice": {g: totals(s, name) for g, s in parts.items() if g != "all" and s},
        }
    comparisons = [("baseline", a) for a in ARMS[1:]] + [
        ("current", "guided"),
        ("guided", "guided_late"),
    ]
    return {"arms": arms, "paired": {f"{a}_to_{b}": paired(rows, a, b) for a, b in comparisons}}


def expected_pairs(skills: dict[str, str], per_group: int) -> dict[tuple[str, str], str]:
    # Replicate qwen_kv.choose_pairs. Literal "none" is truthy and was included.
    result = {}
    for label in ("same", "cross"):
        choices = [
            (a, b)
            for a, b in combinations(sorted(k for k, v in skills.items() if v), 2)
            if (skills[a] == skills[b]) == (label == "same")
        ]
        choices.sort(key=lambda pair: digest(("kv-v1" + str(pair)).encode()))
        require(len(choices) >= per_group, "Insufficient distinct pairs")
        result.update(dict.fromkeys(choices[:per_group], label))
    return result


def detail(a: str, b: str) -> str:
    if a == b:
        return "no_match" if a == "none" else "named_same"
    return "one_unmatched" if "none" in (a, b) else "named_cross"


def break_even(full: float, reuse: float, prep: float) -> int | None:
    """Smallest integer k >= 1 satisfying prep + k * reuse < k * full."""
    return math.floor(prep / (full - reuse)) + 1 if full > reuse else None


def timing(rows: list[Row]) -> Row:
    per_pair = {(r["from"], r["to"]): r for r in rows}
    builds = list(per_pair.values())
    full = mean(r["full"]["ms"] for r in rows)
    reuse = mean(r["reuse"]["ms"] for r in rows)
    prep = mean(r["initial_fill_ms"] for r in builds)
    return {
        "n": len(rows),
        "pairs": len(builds),
        "same_next_token": sum(r["same_next_token"] for r in rows),
        "max_logit_delta": max(r["max_logit_delta"] for r in rows),
        "shared": round(mean(r["shared"] for r in builds), 2),
        "tokens": round(mean(r["tokens"] for r in builds), 2),
        "full_ms": round(full, 2),
        "reuse_ms": round(reuse, 2),
        "precompute_ms": round(prep, 2),
        "clone_ms": round(mean(r["reuse"]["clone_ms"] for r in rows), 2),
        "cache_mib": round(mean(r["allocated_bytes"] / (2**20) for r in builds), 2),
        "speedup": round(full / reuse, 3),
        "build_plus_one_ms": round(prep + reuse, 2),
        "build_plus_two_mean_ms": round(prep / 2 + reuse, 2),
        "min_uses_at_group_means": break_even(full, reuse, prep),
    }


def kv(data: Row, development: list[Row]) -> Row:
    source_rows = {r["id"]: r for r in development}
    skills = {k: r["skill"] for k, r in source_rows.items()}
    block, size, rounds = data["block"], data["pairs_per_group"], data["rounds"]
    require((block, size, rounds) == (64, 6, 3), "Unexpected timing protocol")
    pairs = expected_pairs(skills, size)
    seen = set()
    builds: Row = {}
    groups: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for r in data["rows"]:
        a, b, layout = r["from"], r["to"], r["layout"]
        group = r["group"]
        require((a, b) in pairs and pairs[a, b] == group and layout in TIMED, "Pair grouping")
        key = (a, b, layout, r["repeat"])
        require(r["repeat"] in range(rounds) and key not in seen, "Duplicate or invalid trial")
        seen.add(key)
        shape = tuple(r[x] for x in ("tokens", "shared", "allocated_bytes", "initial_fill_ms"))
        build = f"{a}/{b}/{layout}"
        require(builds.setdefault(build, shape) == shape, "Inconsistent build cost")
        left, right = (source_rows[k]["arms"][layout] for k in (a, b))
        shared = r["shared"]
        require(
            0 < shared <= min(left["static"], right["static"])
            and shared % block == 0
            and r["tokens"] == right["tokens"] > shared,
            "Bad prefix size",
        )
        require(
            r["allocated_bytes"] == shared * KV_BYTES_PER_TOKEN and r["initial_fill_ms"] > 0,
            "KV size or time",
        )
        for arm in ("full", "reuse"):
            m = r[arm]
            require(
                m["ms"] > 0
                and m["forward_ms"] > 0
                and m["clone_ms"] >= 0
                and abs(m["ms"] - m["forward_ms"] - m["clone_ms"]) < 0.0002,
                "Timing mismatch",
            )
        for name in ("all", group, detail(skills[a], skills[b])):
            groups[name][layout].append(r)
    require(len(seen) == len(pairs) * len(TIMED) * rounds, "Missing timing trial")
    return {g: {a: timing(v) for a, v in arms.items()} for g, arms in groups.items()}


def measurements() -> Row:
    captures = {k: source(k) for k in FILES}
    runs = {k: v for k, v in captures.items() if k.startswith("local-")}
    shared = {k: runs["local-kv"]["meta"][k] for k in META}
    info = {}
    for key, report in runs.items():
        fixture = "kv-blind" if key == "local-blind" else "kv-requests"
        require(report["source"] == FILES[fixture], "Unpaired request and response files")
        require(all(report["meta"][k] == v for k, v in shared.items()), "Model manifest mismatch")
        info[key] = {k: v for k, v in report["meta"].items() if k not in shared}
    dev = extract_cases(captures["kv-requests"], [runs["local-tools"], runs["local-guided"]], 32)
    blind = extract_cases(captures["kv-blind"], [runs["local-blind"]], 45)
    for key in ("local-tools", "local-guided", "local-blind"):
        report = runs[key]
        groups = slices(blind if key == "local-blind" else dev)
        for name, arms in report["summary"].items():
            for arm, existing in arms.items():
                require(totals(groups[name], arm) == existing, "Selection summary mismatch")
        jobs = sum(len(r["arms"]) for r in report["rows"])
        require(report.get("logical", jobs) == jobs, "Logical call count mismatch")
        info[key]["logical"] = jobs
        # The older selection report did not record physical inferences.
        info[key]["inferences"] = report.get("inferences")
    measured = runs["local-kv"]
    times = {k: measured[k] for k in ("block", "pairs_per_group", "rounds", "rows")}
    recomputed = kv(times, dev)
    for name, layouts in measured["summary"].items():
        for arm, metrics in layouts.items():
            require(
                all(recomputed[name][arm][k] == v for k, v in metrics.items()),
                "KV summary mismatch",
            )
    return {
        "source_sha256": FILES,
        "model": shared,
        "runs": info,
        "development": dev,
        "blind": blind,
        "prefill": times,
    }


def summarize(data: Row) -> Row:
    require(data["source_sha256"] == FILES, "Unrecognized input files")
    results = {}
    for split, n in (("development", 32), ("blind", 45)):
        rows = data[split]
        require(len({r["id"] for r in rows}) == n == len(rows), "Duplicate/missing questions")
        require(all(set(r["arms"]) == set(ARMS) for r in rows), "Layout mismatch")
        results[split] = tools(rows)
    return {
        "measurements_sha256_lf": digest(encode(data)),
        "model": data["model"]["model"],
        "runs": data["runs"],
        "selection": results,
        "prefill": kv(data["prefill"], data["development"]),
    }


def verify(mode: str = "check") -> Row:
    """Validate without writing by default. Archive mode creates missing files only."""
    table = REPORT / "measurements.json"
    summary = REPORT / "summary.json"
    data = json.loads(table.read_text("utf-8")) if mode == "check" else measurements()
    result = summarize(data)
    require(result["measurements_sha256_lf"] == MEASUREMENTS_SHA, "Measurement archive changed")
    if mode == "archive":
        REPORT.mkdir(exist_ok=True, parents=True)
    for path, document in ((table, data), (summary, result)):
        content = encode(document)
        if mode == "archive" and not path.exists():
            with path.open("xb") as stream:
                stream.write(content)
        require(path.read_text("utf-8").encode() == content, f"Archive mismatch: {path.name}")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("check", "sources", "archive"), nargs="?", default="check")
    report = verify(parser.parse_args().mode)
    print(
        json.dumps(
            {
                "measurements_sha256_lf": report["measurements_sha256_lf"],
                "selection": {
                    s: {a: [v["ok"], v["n"], v["tokens"]] for a, v in entry["arms"].items()}
                    for s, entry in report["selection"].items()
                },
                "prefill_all": report["prefill"]["all"],
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
