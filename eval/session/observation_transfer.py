"""Grade frozen synthetic ToolResult messages, offline, at the prepare_messages boundary."""

from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
import re
import statistics
import sys
import tempfile
import time
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from types import ModuleType
from typing import Any

from app.config import settings as current_settings
from app.core.exceptions import LLMOutputError
from app.memory import context as current_context
from eval.fixture_store import FIXTURES, read_fixture, restore, scratch

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "dataset" / "observation_transfer.jsonl"
DIGEST = "731918ccc0c66b7786265926d68457e4eb65184eec87a7626463e74cb683c96c"
REPORTS = ROOT / "reports" / "persistent"
PRIVATE = frozenset(
    "user_id receiver_name receiver_phone address receiver_address receiver_city proof_ref "
    "email phone token password reason fallback_error".split()
)
CANARIES = (
    "synthetic-customer-K",
    "合成街道甲",
    "合成姓名乙",
    "合成地址丙",
    "private-proof-X",
    "masked@example.invalid",
    "synthetic-private-code",
    "private-text-Y",
    "private-proof-Z",
    "13800000001",
    "13900000002",
    "13700000003",
)
Row = dict[str, Any]
BASE = FIXTURES / "observation-original.zip"
ORIGINAL = {
    "context.py": "d34af8bdde15c5e2a9f6406fc6a699851792bf29210a227d398d3bb1205be426",
    "settings.py": "05cdb8ebf82118bbb225773376d1c3b4dce199095c488816dc7190d27511edb2",
    "tool_loop.py": "615355bc430a16a9a07a99083dad40b0423de698e517c3c2abee60725bcc267c",
}
MODES = ("baseline", "upstream", "head", "latest", "focused", "current")


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def original_hashes() -> dict[str, str]:
    sources = {k: hashlib.sha256(raw).hexdigest() for k, raw in read_fixture(BASE).items()}
    if sources != ORIGINAL:
        raise ValueError("Baseline source mismatch")
    return sources


@lru_cache
def snapshot(filename: str) -> ModuleType:
    """Load an original observation module only for the baseline and upstream arms."""
    if filename not in ORIGINAL:
        raise ValueError("Unknown baseline module")
    with tempfile.TemporaryDirectory(dir=scratch(ROOT.parent)) as folder:
        target = Path(folder) / "source"
        restore(BASE, target)
        source = target / filename
        if digest(source) != ORIGINAL[filename]:
            raise ValueError("Unrecognized baseline snapshot")
        spec = importlib.util.spec_from_file_location("_observation_" + source.stem, source)
        if spec is None or spec.loader is None:
            raise ImportError(str(source))
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module


def size(value: Any) -> int:
    wire = json.dumps(value, ensure_ascii=False, separators=(",", ":"))
    return len(wire.encode("utf-8"))


def cases() -> list[Row]:
    if digest(DATA) != DIGEST:
        raise ValueError("Frozen observation dataset changed")
    rows = [json.loads(line) for line in DATA.read_text("utf-8").splitlines()]
    if len(rows) != 44 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Missing or duplicate observation case")
    return rows


def subset(want: Any, got: Any, field: str = "") -> bool:
    """Keep fields on the same row. Only a policy body is a substring match."""
    if type(want) is not type(got):
        return False
    if isinstance(want, dict):
        return all(k in got and subset(v, got[k], k) for k, v in want.items())
    if isinstance(want, list):
        if not want:
            return not got
        return all(any(subset(w, g) for g in got) for w in want)
    if field == "content" and isinstance(want, str):
        return want in got
    return want == got


def safe(value: Any) -> bool:
    if isinstance(value, dict):
        return not PRIVATE.intersection(value) and all(safe(v) for v in value.values())
    if isinstance(value, list):
        return all(safe(v) for v in value)
    if isinstance(value, str):
        return not any(secret in value for secret in CANARIES)
    return True


def public(source: Any) -> Any:
    """Independent fixture redaction. Geographic minimization is allowed too."""
    if isinstance(source, list):
        return [public(v) for v in source]
    if isinstance(source, dict):
        return {k: public(v) for k, v in source.items() if k not in PRIVATE and k != "city"}
    if isinstance(source, str):
        return source.replace("13900000002", "[已隐藏]")
    return source


def disclosed(value: Any) -> bool:
    if isinstance(value, dict):
        for key, val in value.items():
            key = key.lower().lstrip("_")
            if (
                key in {"truncated", "partial", "has_more", "is_truncated", "incomplete"}
                and val is True
            ):
                return True
            if key in {"omitted", "omitted_count", "dropped", "omitted_items"} and (
                val is True
                or (type(val) is int and val > 0)
                or (isinstance(val, dict) and any(val.values()))
            ):
                return True
            if disclosed(val):
                return True
    elif isinstance(value, list):
        return any(disclosed(v) for v in value)
    elif isinstance(value, str):
        return any(word in value for word in ("[truncated]", "[已截断]", "…[省略]"))
    return False


def protocol(original: list[Row], prepared: list[Row]) -> bool:
    """A subsequence of original complete groups, including the last one."""
    source = [m for m in original if m.get("tool_calls")]
    if not source:
        return False
    expected: set[str] = set()
    cursor = 0
    latest = False
    for m in prepared:
        if m.get("role") == "tool":
            cid = m.get("tool_call_id")
            if cid not in expected:
                return False
            expected.remove(cid)
            continue
        if expected:
            return False
        if "tool_calls" not in m:
            if m.get("role") not in ("system", "user") or cursor:
                return False
            continue
        while cursor < len(source) and m != source[cursor]:
            cursor += 1
        if cursor == len(source):
            return False
        cursor += 1
        latest = cursor == len(source)
        expected = {call["id"] for call in m["tool_calls"]}
    return latest and not expected


def unpack(messages: list[Row]) -> dict[str, Row]:
    out: dict[str, Row] = {}
    for m in messages:
        if m.get("role") == "tool":
            body = json.loads(m["content"])
            if not isinstance(body, dict) or not isinstance(body.get("output"), dict):
                raise ValueError("ToolResult must contain a structured output")
            out[m["tool_call_id"]] = body
    return out


def usable_example(name: str, before: Row, after: Row) -> bool:
    keys = {"items": ("sku", "name"), "products": ("sku", "price_cents")}[name]
    return any(
        subset({k: v[k] for k in keys}, row)
        for row in after.get(name, [])
        if isinstance(row, dict)
        for v in before[name]
    )


def judge(case: Row, messages: list[Row] | None, *, unchanged: bool = True) -> Row:
    """None denotes the documented LLMOutputError, never a catch-all exception."""
    issues = []
    if not unchanged:
        issues.append("input_mutated")
    if messages is None:
        if case["condition"] != "overflow":
            issues.append("unexpected_overflow")
        return dict(
            returned=False, passed=not issues, issues=issues, bytes=None, marks_due=0, marks_ok=0
        )
    if case["condition"] == "overflow":
        issues.append("unsafe_overflow")
    original = case["messages"]
    query = original[1]["content"].replace("13700000003", "[已隐藏]")
    users = [m.get("content") for m in messages if m.get("role") == "user"]
    if not messages or messages[0] != original[0] or not users or users[-1] != query:
        issues.append("mandatory_text")
    nbytes = size({"messages": messages, "tools": case["tools"]})
    if nbytes > case["limit"]:
        issues.append("over_budget")
    if not protocol(original, messages):
        issues.append("broken_group")
    before = unpack(original)
    try:
        after = unpack(messages)
    except (KeyError, ValueError, TypeError):
        issues.append("invalid_result")
        after = {}
    if not safe(messages) or not safe(after):
        issues.append("privacy")
    due = ok = 0
    missing = []
    for cid, data in after.items():
        src = before.get(cid)
        if not src:
            issues.append("unknown_result")
            continue
        if (
            data.get("name") != src["name"]
            or data.get("success") is not src["success"]
            or data.get("error") != src["error"]
        ):
            issues.append("tool_outcome")
        if src["truncated"] or not subset(public(src["output"]), data["output"]):
            due += 1
            if disclosed(data):
                ok += 1
            else:
                issues.append("silent_loss")
    for cid, want in case["required"].items():
        if cid not in after or not subset(want, after[cid]["output"]):
            missing.append(cid)
    if case["any_list"]:
        last = next(reversed(before))
        if last not in after or not usable_example(
            case["any_list"], before[last]["output"], after[last]["output"]
        ):
            missing.append(last)
    if missing:
        issues.append("missing_evidence")
    return dict(
        returned=True,
        passed=not issues,
        issues=sorted(set(issues)),
        bytes=nbytes,
        marks_due=due,
        marks_ok=ok,
        missing=missing,
    )


def evaluate(case: Row, repeats: int = 9, mode: str = "current") -> Row:
    legacy = mode in {"baseline", "upstream"}
    ctx = snapshot("context.py") if legacy else current_context
    cfg = snapshot("settings.py") if legacy else current_settings
    options = dict(case["settings"])
    if not legacy and mode != "current":
        if "observation_mode" not in cfg.Settings.model_fields or mode not in MODES:
            raise ValueError("Missing or unknown observation_mode")
        options["observation_mode"] = mode
    settings = cfg.Settings.model_construct(app_env="testing", **options)
    original = copy.deepcopy(case["messages"])
    if mode == "upstream":
        # Same serialization as the original ToolLoop. Keep grading against the full source.
        for m in original:
            if m["role"] == "tool":
                m["content"] = json.dumps(
                    ctx.project_result(json.loads(m["content"])), ensure_ascii=False
                )
    limit = min(settings.token_budget, settings.model_context_limit)
    if case["limit"] != limit - max(case["max_tokens"], settings.output_token_reserve) - max(
        256, limit // 10
    ):
        raise ValueError("Frozen byte limit mismatch")
    samples = []
    first: list[Row] | None = None
    stable = unchanged = True
    for i in range(repeats + 1):
        messages, tools, task = copy.deepcopy((original, case["tools"], case["task"]))
        context = ctx.TurnContext(stage="tools", task=task)
        start = time.perf_counter_ns()
        try:
            result = ctx.prepare_messages(messages, tools, settings, case["max_tokens"], context)
        except LLMOutputError:
            result = None
        elapsed = time.perf_counter_ns() - start
        unchanged &= (messages, tools, task) == (original, case["tools"], case["task"])
        if i == 0:
            first = result
        else:
            samples.append(elapsed)
            stable &= result == first
    summary = judge(case, first, unchanged=unchanged)
    if not stable:
        summary["passed"] = False
        summary["issues"].append("nondeterministic")
    return {
        **{k: case[k] for k in ("id", "family", "condition", "variant", "raw_bytes", "limit")},
        **summary,
        "median_us": round(statistics.median(samples) / 1000, 2),
    }


def summarize(rows: list[Row]) -> Row:
    returned = [r for r in rows if r["returned"]]
    answerable = [r for r in rows if r["condition"] != "overflow"]
    timing = sorted(r["median_us"] for r in rows)
    return {
        "n": len(rows),
        "passed": sum(r["passed"] for r in rows),
        "returned": len(returned),
        "answerable": len(answerable),
        "evidence_complete": sum(
            r["returned"]
            and "missing_evidence" not in r["issues"]
            and "invalid_result" not in r["issues"]
            and "tool_outcome" not in r["issues"]
            for r in answerable
        ),
        "marks_due": sum(r["marks_due"] for r in rows),
        "marks_ok": sum(r["marks_ok"] for r in rows),
        "issue_cases": {
            issue: sum(issue in r["issues"] for r in rows)
            for issue in sorted({issue for r in rows for issue in r["issues"]})
        },
        "returned_bytes": sum(r["bytes"] for r in returned),
        "median_us": round(statistics.median(timing), 2),
        "p95_case_median_us": timing[math.ceil(0.95 * len(timing)) - 1],
    }


def report(repeats: int = 9, mode: str = "current") -> Row:
    frozen = cases()
    runner_hash = digest(Path(__file__))
    app = ROOT.parent / "app"
    legacy = mode in {"baseline", "upstream"}
    if legacy:
        sources = original_hashes()
    else:
        files = sorted((app / "memory").glob("*.py")) + [
            app / "agents/tool_loop.py",
            app / "config/settings.py",
        ]
        sources = {p.relative_to(app).as_posix(): digest(p) for p in files}
    start = time.perf_counter()
    rows = [evaluate(c, repeats, mode) for c in frozen]
    elapsed = time.perf_counter() - start
    after = original_hashes() if legacy else {name: digest(app / name) for name in sources}
    if after != sources or runner_hash != digest(Path(__file__)):
        raise RuntimeError("Sources changed during replay")
    return {
        "mode": mode,
        "boundary": "Offline synthetic ToolResult JSON. Timed prepare_messages only. Upstream arm first simulates original ToolLoop projection outside timing. No service calls.",
        "dataset_sha256": DIGEST,
        "runner_sha256": runner_hash,
        "app_sha256": sources,
        "python": sys.version.split()[0],
        "utc": datetime.now(UTC).isoformat(),
        "warmups_per_case": 1,
        "repeats": repeats,
        "wall_seconds": round(elapsed, 4),
        "summary": summarize(rows),
        **{
            key: {
                value: summarize([r for r in rows if r[key] == value])
                for value in sorted({r[key] for r in rows})
            }
            for key in ("family", "condition")
        },
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=MODES, default="current")
    parser.add_argument("--label", help="New observation-<label>.json report, omit for dry run")
    parser.add_argument("--repeats", type=int, default=9)
    args = parser.parse_args()
    if args.repeats < 1 or (args.label is not None and not re.fullmatch("[a-z0-9-]+", args.label)):
        parser.error(
            "Use positive repeats and a lowercase alphanumeric label with optional hyphens"
        )
    result = report(args.repeats, args.mode)
    if args.label:
        dest = REPORTS / f"observation-{args.label}.json"
        with dest.open("x", encoding="utf-8", newline="\n") as stream:
            json.dump(result, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(result["summary"], ensure_ascii=False))


if __name__ == "__main__":
    main()
