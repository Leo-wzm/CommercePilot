"""Bounded dispatch of the two parameterless store lookups.

A child gets one authorized local handler and an anonymous tool context.
It never receives the parent AgentState, an AsyncSession, or a model tool call.
"""

from __future__ import annotations

import asyncio
from contextvars import Context
from dataclasses import dataclass, field
from time import perf_counter
from typing import Literal

from app.agents.state import AgentState
from app.core.enums import ToolRisk
from app.core.exceptions import AppError
from app.core.time import utcnow
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatResponse
from app.tools.base import Tool, ToolContext
from app.tools.permissions import assert_permitted
from app.tools.registry import ToolRegistry

Mode = Literal["legacy", "serial", "parallel"]
# Both allocation and display use this order. Hours and night share one call.
SOURCES = {
    "mcp_store_hours": ("hours", "night"),
    "mcp_warehouse_cutoff": ("cutoff",),
}


@dataclass(frozen=True)
class PublicRead:
    status: str
    latency_ms: float = 0.0
    result: ToolResult | None = None
    checked_at: str = field(default_factory=lambda: utcnow().isoformat())


@dataclass(frozen=True)
class PublicBatch:
    mode: Mode
    reads: dict[str, PublicRead]
    latency_ms: float
    private_reserve: int


def _private_reserve(state: AgentState, reply: ChatResponse) -> int:
    """Upper bound on workflow.process calls that have yet to run under its lock.

    The loop's previous attempts are already in step_count. Conditional private
    goals may be skipped after checking the order. Leave their slots unused
    rather than run a second round of public I/O in the transaction.
    """
    task = state.get("task_context", {})
    goals = task.get("goals") or []
    if state.get("operations_only") or not goals:
        return 0
    if not (
        state.get("workflow")
        or reply.pending_action
        or (
            task.get("verified")
            and task.get("source") == "reference"
            and any(g.get("mode") == "apply" for g in goals)
        )
    ):
        return 0
    first = goals[0]["kind"]
    if first in {"product", "recommendation"}:
        return 1
    if (
        state.get("user_id") == "anonymous"
        or not task.get("active_order_id")
        or task.get("source") == "none"
        or first == "revoke"
        or any(g["kind"] == "handoff" for g in goals)
    ):
        return 0
    return sum(
        g["kind"] in {"logistics", "return_status", "refund_status"} and g.get("mode") != "excluded"
        for g in goals
    )


def _authorized(tool: Tool, name: str) -> bool:
    try:
        assert_permitted(tool, confirmed=False)
    except AppError:
        return False
    return (
        tool.name == name
        and name in SOURCES
        and tool.risk in {ToolRisk.READ, ToolRisk.EXTERNAL}
        and getattr(tool, "transport", None) == "local"
        and getattr(tool, "read_only", False) is True
    )


async def _call(name: str, tool: Tool, trace_id: str, timeout: float | None) -> PublicRead:
    # A mutable proxy may have changed since planning, e.g. while a serial
    # predecessor ran. Recheck immediately before the actual invocation.
    if not _authorized(tool, name):
        return PublicRead("denied")
    started = perf_counter()
    context = ToolContext(user_id="anonymous", session_id="public", trace_id=trace_id)
    result = None
    try:
        if timeout is None:  # Original in-transaction baseline.
            value = await tool.run({}, context)
        else:
            async with asyncio.timeout(timeout) as deadline:
                value = await tool.run({}, context)
            if deadline.expired():
                raise TimeoutError
        if (
            isinstance(value, ToolResult)
            and value.name == name
            and isinstance(value.risk, ToolRisk)
            and value.risk in {ToolRisk.READ, ToolRisk.EXTERNAL}
            and type(value.success) is bool
            and type(value.truncated) is bool
            and isinstance(value.output, dict)
        ):
            result = value
            status = (
                "ok"
                if value.success and not value.truncated and not value.output.get("fallback_from")
                else "unverified"
            )
        else:
            status = "unverified"
    except TimeoutError:
        status = "timeout"
    except Exception:
        # Exception text may contain arguments. Parent cancellation is a
        # BaseException and propagates through TaskGroup, draining all children.
        status = "error"
    return PublicRead(status, round((perf_counter() - started) * 1000, 3), result)


async def collect(
    state: AgentState,
    reply: ChatResponse,
    registry: ToolRegistry,
    limit: int,
    *,
    mode: Mode,
    timeout_seconds: float | None,
) -> PublicBatch:
    """Reserve slots synchronously, then collect observations without mutating replies."""
    started = perf_counter()
    reserve = 0 if mode == "legacy" else _private_reserve(state, reply)
    facts = state["operational_facts"]
    wanted = [name for name, keys in SOURCES.items() if any(k in facts for k in keys)]
    reads: dict[str, PublicRead] = {}
    calls: dict[str, Tool] = {}
    for name in wanted:
        if state.get("step_count", 0) + reserve >= limit:
            reads[name] = PublicRead("budget_exhausted")
            continue
        try:
            tool = registry.get(name)
        except AppError:
            reads[name] = PublicRead("unavailable")
            continue
        if not _authorized(tool, name):
            reads[name] = PublicRead("denied")
            continue
        state["step_count"] = state.get("step_count", 0) + 1
        calls[name] = tool

    if mode == "legacy":
        for name, tool in calls.items():
            reads[name] = await _call(name, tool, state["trace_id"], None)
    elif calls:
        # A fresh Context also protects callers nested inside request_session.
        # asyncio.wait lets a cancelled child finish without cancelling siblings.
        tasks = {}
        async with asyncio.TaskGroup() as group:
            for name, tool in calls.items():
                child = group.create_task(
                    _call(name, tool, state["trace_id"], timeout_seconds),
                    name=f"public:{name}",
                    context=Context(),
                )
                tasks[name] = child
                if mode == "serial":
                    await asyncio.wait({child})
        for name, child in tasks.items():
            reads[name] = PublicRead("cancelled") if child.cancelled() else child.result()
    # A proxy revoked between admission and execution used no tool call.
    refunded = sum(reads[name].status == "denied" for name in calls)
    if refunded:
        state["step_count"] -= refunded
    ordered = {name: reads[name] for name in wanted}
    return PublicBatch(mode, ordered, round((perf_counter() - started) * 1000, 3), reserve)
