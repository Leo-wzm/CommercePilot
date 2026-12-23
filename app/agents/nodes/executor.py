"""Read-tool execution and bounded fallback; writes use ActionStore exclusively."""

from __future__ import annotations

import time
from dataclasses import dataclass

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.exceptions import AppError, ToolExecutionError, ToolPermissionError
from app.observability.metrics import TOOL_CALLS
from app.schemas.agent import PlanStep, ToolResult
from app.schemas.common import LatencyBreakdown
from app.tools.base import Tool, ToolContext
from app.tools.permissions import WRITE_RISKS, can_offer
from app.tools.registry import ToolRegistry

READ_FALLBACKS: dict[str, list[str]] = {
    "get_order": ["search_knowledge"],
    "get_order_items": ["get_order", "search_knowledge"],
    "track_shipment": ["get_order", "search_knowledge"],
    "get_product_detail": ["search_products", "search_knowledge"],
    "search_products": ["search_knowledge"],
    "recommend_products": ["search_products", "search_knowledge"],
    "get_coupon": ["search_knowledge"],
    "get_warranty": ["search_knowledge"],
    "get_refund_status": ["search_knowledge"],
    "check_inventory": ["search_products", "search_knowledge"],
    "mcp_store_hours": ["search_knowledge"],
    "mcp_warehouse_cutoff": ["search_knowledge"],
}


@dataclass
class CallBudget:
    limit: int
    used: int = 0

    def consume(self) -> None:
        if self.used >= self.limit:
            raise ToolExecutionError("tool call budget exhausted")
        self.used += 1


def fallback_arguments(tool_name: str, step: PlanStep, query: str) -> dict:
    if tool_name == "search_knowledge":
        return {"query": query[:200]}
    if tool_name in {"search_products", "recommend_products"}:
        return {"query": (step.arguments.get("query") or query)[:80]}
    return dict(step.arguments)


async def execute_with_fallback(
    tool: Tool,
    step: PlanStep,
    context: ToolContext,
    registry: ToolRegistry,
    query: str,
    budget: CallBudget | None = None,
    allowed: set[str] | None = None,
) -> ToolResult:
    budget = budget or CallBudget(3)

    async def run(candidate: Tool, arguments: dict) -> ToolResult:
        from app.core.task import orders_in

        if (
            allowed is not None
            and "order_id" in arguments
            and orders_in(query) != [arguments["order_id"]]
        ):
            raise ToolPermissionError("order outside current task")
        if allowed is not None and candidate.name not in allowed:
            raise ToolPermissionError("tool outside task scope")
        if not can_offer(candidate):
            raise ToolPermissionError("external tool not authorized")
        if candidate.risk in WRITE_RISKS:
            raise ToolPermissionError("write tools require persisted confirmation execution")
        budget.consume()
        value = await candidate.run(arguments, context)
        if not value.success:
            raise ToolExecutionError(value.error or "tool returned success=false")
        TOOL_CALLS.labels(tool=candidate.name, status="ok").inc()
        return value

    try:
        return await run(tool, step.arguments)
    except ToolPermissionError:
        raise
    except AppError as exc:
        last_error = str(exc)
        for name in READ_FALLBACKS.get(tool.name, []):
            if budget.used >= budget.limit or name not in registry.names():
                continue
            fallback = registry.get(name)
            if fallback.risk in WRITE_RISKS:
                continue
            try:
                result = await run(fallback, fallback_arguments(name, step, query))
                return result.model_copy(
                    update={
                        "output": {
                            **result.output,
                            "fallback_from": tool.name,
                            "fallback_error": last_error,
                        }
                    }
                )
            except AppError:
                continue
        raise


async def executor_node(state: AgentState, *, registry: ToolRegistry, settings: Settings) -> dict:
    plan = state.get("plan")
    if plan is None or state.get("pending_action"):
        return {"tool_results": []}
    started = time.perf_counter()
    previous = state.get("step_count") or 0
    budget = CallBudget(max(0, settings.max_tool_calls - previous))
    from app.agents.nodes.planner import enabled_tools
    from app.skills.loader import match_skill

    query = state.get("resolved_query") or state["user_query"]
    intent = state.get("intent")
    allowed = enabled_tools(
        match_skill(query, intent.label.value if intent else ""), registry, query
    )
    results: list[ToolResult] = []
    context = ToolContext(
        user_id=state["user_id"], session_id=state["session_id"], trace_id=state["trace_id"]
    )
    for step in plan.steps:
        if budget.used >= budget.limit:
            break
        if not step.tool_name:
            continue
        tool = registry.get(step.tool_name)
        try:
            result = await execute_with_fallback(
                tool,
                step,
                context,
                registry,
                state.get("resolved_query") or state["user_query"],
                budget,
                allowed,
            )
        except AppError as exc:
            result = ToolResult(name=tool.name, success=False, error=str(exc), risk=tool.risk)
            TOOL_CALLS.labels(tool=tool.name, status="error").inc()
        results.append(result)
    latency = state.get("latency") or LatencyBreakdown()
    latency.tool_ms += (time.perf_counter() - started) * 1000
    return {"tool_results": results, "step_count": previous + budget.used, "latency": latency}
