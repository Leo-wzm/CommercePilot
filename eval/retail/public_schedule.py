"""Run python -B -m eval.retail.public_schedule for an offline, seeded SQLite comparison."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import random
import sqlite3
import tempfile
from contextlib import ExitStack
from dataclasses import dataclass, field
from importlib.metadata import version
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.config.settings import Settings
from app.core.exceptions import ToolExecutionError
from app.core.time import utcnow
from app.repositories.models import AgentRunRow
from app.schemas.chat import ChatRequest
from app.services import session_runtime
from app.services.container import AppContainer, build_container
from app.services.public_schedule import SOURCES, Mode
from eval.fixture_store import scratch

ROOT = Path(__file__).resolve().parents[2]
MIXED = "查 ORD10001 的物流，周末客服几点上班？仓库几点截单？"
PUBLIC = "周末客服几点上班？仓库几点截单？"
MODES: tuple[Mode, ...] = ("legacy", "serial", "parallel")
DELAYS = {"local": (0, 0), "io_10_10": (10, 10), "io_40_40": (40, 40), "io_10_40": (10, 40)}
SEED = 4103


@dataclass
class LockWindow:
    """Wall clock from successful _persist fence to return of the same DB commit."""

    fences: int = 0
    session: AsyncSession | None = None
    started: float = 0
    ended: float = 0
    patches: ExitStack = field(default_factory=ExitStack)

    def instrument(self) -> ExitStack:
        fence = session_runtime.fence
        commit = AsyncSession.commit

        async def measured_fence(db, *args, **kwargs):
            await fence(db, *args, **kwargs)
            self.fences += 1
            if self.fences == 2:  # _prepare owns the first short transaction.
                self.session = db
                self.started = perf_counter()

        async def measured_commit(db):
            await commit(db)
            if db is self.session:
                self.ended = perf_counter()

        self.patches.enter_context(patch.object(session_runtime, "fence", measured_fence))
        self.patches.enter_context(patch.object(AsyncSession, "commit", measured_commit))
        return self.patches

    def duration_ms(self) -> float:
        if self.fences != 2 or not self.ended > self.started > 0:
            raise RuntimeError("The persistence transaction was not uniquely measured")
        return round((self.ended - self.started) * 1000, 3)


def delayed(run, ms: int, fault: str):
    async def invoke(args, ctx):
        if fault == "timeout":
            await asyncio.Event().wait()
        elif fault == "cancelled":
            raise asyncio.CancelledError
        elif fault == "error":
            raise ToolExecutionError("synthetic fault")
        if ms:
            await asyncio.sleep(ms / 1000)
        return await run(args, ctx)

    return invoke


async def measure(
    app: AppContainer,
    mode: Mode,
    *,
    delay: str = "local",
    fault: str = "",
    budget: int = 6,
    public_only: bool = False,
) -> dict[str, Any]:
    app.settings.public_read_schedule = mode
    app.settings.public_read_timeout_seconds = 0.025 if fault == "timeout" else 1.0
    app.settings.max_tool_calls = budget
    trace = uuid4().hex
    request = ChatRequest(
        user_id="u_demo", message=PUBLIC if public_only else MIXED, session_id=trace
    )
    lock = LockWindow()
    with lock.instrument() as patches:
        for i, (name, ms) in enumerate(zip(SOURCES, DELAYS[delay], strict=True)):
            effect = fault if i == 0 else ""
            if ms or effect:
                tool = app.chat_service.registry.get(name)
                patches.enter_context(patch.object(tool, "run", delayed(tool.run, ms, effect)))
        start = perf_counter()
        response = await app.chat_service.chat(request, trace_id=trace)
        total_ms = round((perf_counter() - start) * 1000, 3)
    async with app.session_factory() as db:
        record = await db.scalar(
            select(AgentRunRow.details_json).where(AgentRunRow.trace_id == trace)
        )
    if not record:
        raise RuntimeError("Turn has no committed audit")
    details = json.loads(record)
    event = next(e for e in details["events"] if e["stage"] == "public_reads")
    attempted = details["tool_attempts"]
    private_slots = 0 if public_only else 1
    expected = ["hours", "cutoff"] if public_only else ["logistics", "hours", "cutoff"]
    slots = min(budget, len(expected))
    statuses = ["completed"] * slots + ["incomplete"] * (len(expected) - slots)
    branches = ["ok"] * (slots - private_slots) + ["budget_exhausted"] * (len(expected) - slots)
    if fault:
        statuses[private_slots] = "incomplete"
        branches[0] = fault
    actual = [o["status"] for o in response.outcomes]
    receipt = (response.receipt or {}).get("order_id")
    if (
        [o["goal"] for o in response.outcomes] != expected
        or actual != statuses
        or [tool["status"] for tool in event["tools"]] != branches
        or attempted != slots
        or event["mode"] != mode
        or response.pending_action
        or receipt != (None if public_only else "ORD10001")
    ):
        raise RuntimeError(
            f"Wrong outcome for {mode}/{delay}/{fault}/{budget}: {actual}, {attempted}, {event}"
        )
    return {
        "total_ms": total_ms,
        "lock_window_ms": lock.duration_ms(),
        "public_ms": event["latency_ms"],
        "attempts": attempted,
        "goals": dict(zip(expected, actual, strict=True)),
        "tools": {item["name"]: item["status"] for item in event["tools"]},
        "private_receipt": bool(receipt),
    }


def summary(values: list[float]) -> dict[str, float]:
    return {
        "p50": round(median(values), 3),
        "p95": sorted(values)[math.ceil(0.95 * len(values)) - 1],
    }


async def experiment(app: AppContainer, repeats: int) -> dict[str, Any]:
    rng = random.Random(SEED)
    arms = [(label, mode) for label in DELAYS for mode in MODES]
    rows: dict[tuple[str, Mode], list[dict[str, float]]] = {arm: [] for arm in arms}
    for mode in MODES:
        await measure(app, mode)
    metrics = ("total_ms", "lock_window_ms", "public_ms")
    for _ in range(repeats):
        rng.shuffle(arms)
        for label, mode in arms:
            sample = await measure(app, mode, delay=label)
            rows[label, mode].append({key: sample[key] for key in metrics})
    results = []
    for (label, mode), values in rows.items():
        results.append(
            {
                "profile": label,
                "mode": mode,
                "injected_sleep_ms": DELAYS[label],
                **{key: summary([row[key] for row in values]) for key in metrics},
                "samples": values,
            }
        )

    checks: list[dict[str, Any]] = []
    for mode in MODES:
        for budget in (1, 2):
            checks.append(
                {
                    "mode": mode,
                    "case": f"mixed_budget_{budget}",
                    **await measure(app, mode, budget=budget),
                }
            )
        checks.append(
            {
                "mode": mode,
                "case": "public_only_budget_1",
                **await measure(app, mode, budget=1, public_only=True),
            }
        )
        # The original execution strategy has no timeout or isolated child.
        faults = ["error"] if mode == "legacy" else ["error", "timeout", "cancelled"]
        for fault in faults:
            checks.append({"mode": mode, "case": fault, **await measure(app, mode, fault=fault)})
    return {
        "measured_at_utc": utcnow().isoformat(),
        "command": f"python -B -m eval.retail.public_schedule --repeats {repeats}",
        "runtime": {
            "os": platform.system(),
            "python": platform.python_version(),
            "sqlite": sqlite3.sqlite_version,
            "sqlalchemy": version("SQLAlchemy"),
            "aiosqlite": version("aiosqlite"),
        },
        "method": {
            "backend": "offline ChatService.chat, seeded demo order and file-backed SQLite",
            "workload": "one fresh session per turn, logistics plus store hours and warehouse cutoff",
            "total_ms": "entry to return of ChatService.chat, including commit, excluding audit lookup",
            "lock_window_ms": "second session_runtime.fence return to same AsyncSession.commit return; proxy, not engine lock telemetry",
            "public_ms": "audited wall time for lookup batch excluding final formatting",
            "io": "local uses native local handlers. io_* inject asyncio.sleep before each native handler. No remote calls.",
            "rounds": repeats,
            "shuffle_seed": SEED,
            "warmup": "one unmeasured local turn per mode",
            "p50": "median",
            "p95": "nearest rank",
            "timeout_test_seconds": 0.025,
            "checks": "assert receipt, attempt count, goal order and branch statuses on every turn",
        },
        "timings": results,
        "functional_checks": checks,
    }


def comparable(row: dict[str, Any]) -> dict[str, Any]:
    # The invocation order is intentionally different. Compare which observations
    # were used, customer-visible order, the evaluator's items and side effects.
    return {
        **{
            key: row[key]
            for key in (
                "answer",
                "outcomes",
                "proposal",
                "items",
                "violations",
                "effects",
                "complete",
            )
        },
        "calls": sorted(row["calls"], key=lambda call: call["name"]),
    }


async def mixed_regression() -> None:
    """Compare existing frozen fixtures by scenario, keeping their grader unchanged."""
    from eval.retail import mixed_reads

    series: list[dict[str, Any]] = []
    for profile in ("default", "shifted"):
        for split in ("dev", "holdout", "challenge"):
            baseline: dict[str, Any] = {}
            scores: dict[str, Any] = {}
            for mode in MODES:
                with patch.dict(os.environ, PUBLIC_READ_SCHEDULE=mode):
                    result = await mixed_reads.run(split, True, profile)
                actual = {row["id"]: comparable(row) for row in result["rows"]}
                if mode == "legacy":
                    baseline = actual
                if actual.keys() != baseline.keys():
                    raise RuntimeError("Frozen case identifiers changed")
                summary_row = result["summary"]
                scores[mode] = {
                    **{
                        k: summary_row[k]
                        for k in (
                            "n",
                            "complete",
                            "item_n",
                            "item_done",
                            "value_only_n",
                            "missing_source_but_value",
                            "omissions",
                            "public_calls",
                            "public_requests_with_context",
                            "extra_public_calls",
                            "violations",
                        )
                    },
                    "incomplete_ids": [k for k, row in actual.items() if not row["complete"]],
                    "differences_vs_legacy": {
                        k: [field for field in row if row[field] != baseline[k][field]]
                        for k, row in actual.items()
                        if row != baseline[k]
                    },
                    "files_changed_during_run": result["app_changed"],
                    "app_sha256_before": result["app_sha256_before"],
                    "app_sha256_after": result["app_sha256_after"],
                }
                print(
                    split,
                    profile,
                    mode,
                    scores[mode]["complete"],
                    scores[mode]["differences_vs_legacy"],
                    flush=True,
                )
            series.append({"split": split, "profile": profile, "scores": scores})
    report = {
        "measured_at_utc": utcnow().isoformat(),
        "command": "python -B -m eval.retail.public_schedule --mixed",
        "method": "Frozen eval.retail.mixed_reads scenarios, operational_facts enabled in all modes, existing grader, offline SQLite. Compare normalized answer, ordered outcomes, proposal, items, violations, effects, completion and observations sorted by tool name.",
        "datasets_sha256_crlf": mixed_reads.FROZEN,
        "results": series,
    }
    path = _save_report("public-schedule-mixed.json", report)
    if any(
        score["differences_vs_legacy"] for entry in series for score in entry["scores"].values()
    ):
        raise RuntimeError(f"Scheduling changed answers or observations. See {path.name}")


def _save_report(filename: str, report: dict[str, Any]) -> Path:
    path = scratch(ROOT) / "reports" / filename
    if path.resolve() != path or (path.is_file() and path.stat().st_nlink > 1):
        raise ValueError("Unexpected report link")
    path.parent.mkdir(exist_ok=True)
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return path


async def main(repeats: int) -> None:
    with tempfile.TemporaryDirectory(prefix="schedule-eval-", dir=scratch(ROOT)) as temp:
        folder = Path(temp)
        knowledge = folder / "knowledge"
        knowledge.mkdir()
        (knowledge / "order.md").write_text("# 演示\n请核对订单号。", encoding="utf-8")
        opts: dict[str, Any] = dict(
            _env_file=None,
            app_env="testing",
            deepseek_api_key="",
            embedding_api_key="",
            database_url=f"sqlite+aiosqlite:///{(folder / 'app.db').as_posix()}",
            knowledge_dir=str(knowledge),
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            unstructured_enabled=False,
            mcp_enabled=True,
            mcp_remote_url="",
            redis_url="",
            qdrant_url="",
            rate_limit_per_minute=1_000_000,
            operational_facts=True,
            direct_order_workflow=True,
            knowledge_auto_bootstrap=True,
        )
        app = await build_container(Settings(**opts), seed=True)
        try:
            report = await experiment(app, repeats)
        finally:
            await app.aclose()
    _save_report("public-schedule.json", report)
    for row in report["timings"]:
        print(row["profile"], row["mode"], row["total_ms"], row["lock_window_ms"], row["public_ms"])
    print("Verified", len(report["functional_checks"]), "fault and budget cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=40)
    parser.add_argument(
        "--mixed",
        action="store_true",
        help="Compare all frozen mixed-read cases instead of timing.",
    )
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("repeats must be positive")
    os.environ.update(DEEPSEEK_API_KEY="", EMBEDDING_API_KEY="")
    asyncio.run(mixed_regression() if args.mixed else main(args.repeats))
