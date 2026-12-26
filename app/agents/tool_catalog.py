"""Build a stable, task-scoped view of the store's tools for one model turn.

Tool metadata answers "what might help?". Reads are re-authorized at execution,
and a write tool presented here can only propose an action for confirmation.
"""

from __future__ import annotations

from collections.abc import Set
from dataclasses import dataclass
from typing import Any

from app.agents.state import AgentState
from app.core.enums import ToolRisk
from app.core.request_intent import line_read_order
from app.core.task import WRITES, orders_in, permits
from app.skills.loader import match_skill
from app.tools.base import Tool
from app.tools.permissions import WRITE_RISKS, can_offer
from app.tools.registry import ToolRegistry

# A policy lookup is shared by skills. Keep that schema first, then group
# order, product, store, and proposal tools independently of plugin load order.
_ORDER_READS = frozenset({"get_order", "get_order_items", "get_refund_status", "track_shipment"})
_PROPOSALS = frozenset(WRITES.values())
_TOPICS = (
    (("营业", "上班", "夜间", "客服时间"), "mcp_store_hours"),
    (("截单", "当天发货"), "mcp_warehouse_cutoff"),
    (("优惠券",), "get_coupon"),
    (("保修",), "get_warranty"),
)


@dataclass(frozen=True)
class Selection:
    names: frozenset[str]
    guidance: str
    skill: str = "none"


def enabled_tools(
    skill: dict | None,
    registry: ToolRegistry,
    query: str,
    *,
    original: str | None = None,
    verified_order: str | None = None,
) -> set[str]:
    """Previous focus can supply an order number, never a write instruction."""
    current = query if original is None else original
    ids = orders_in(query)
    explicit = orders_in(current)
    unique_order = len(ids) == 1 and (explicit == ids if explicit else ids[0] == verified_order)
    names = {"search_knowledge"}
    if skill:
        names.update(skill.get("tools", ()))
    if unique_order and any(word in query for word in ("订单", "物流", "查询")):
        names.add("get_order")
    if unique_order and "取消" in current and permits(current, "cancel_order"):
        names.update(("get_order", "cancel_order"))
    for terms, name in _TOPICS:
        if any(term in query for term in terms):
            names.add(name)
    if not unique_order:
        names.difference_update(_ORDER_READS | _PROPOSALS)
    if skill and skill.get("name") == "refund_status":
        names.intersection_update({"get_refund_status", "search_knowledge"})

    allowed = set()
    for tool in registry.all():
        if tool.name not in names or not can_offer(tool):
            continue
        if tool.risk in WRITE_RISKS or tool.name in _PROPOSALS:
            if (
                tool.name not in _PROPOSALS
                or tool.risk not in WRITE_RISKS
                or not unique_order
                or not permits(current, tool.name)
                or (current != query and not permits(query, tool.name))
            ):
                continue
        allowed.add(tool.name)
    # A line-only view may replace an already authorized full order read. It never
    # adds to a skill, inherits a previous order, or enables a fallback on failure.
    if (
        skill
        and skill.get("name") == "order_tracking"
        and unique_order
        and explicit
        and line_read_order(current) == ids[0]
    ):
        return {
            tool.name
            for tool in registry.all()
            if "get_order" in allowed
            and "get_order" in skill.get("tools", ())
            and tool.name == "get_order_items"
            and tool.risk == ToolRisk.READ
            and can_offer(tool)
        }
    return allowed


def guidance(skill: dict | None, allowed: Set[str]) -> str:
    """Only selected workflow steps are needed. The schemas carry tool names."""
    if allowed == {"get_order_items"}:
        return "只查当前订单的商品明细和件数，不查金额、订单状态或物流。"
    if not skill:
        return "按需查询本轮可用信息。"
    if skill.get("action"):
        if skill["action"] not in allowed:
            return "仅限咨询。核对已知事实和政策，不生成操作提案。"
        # The full workflow also describes execution after confirmation. The
        # proposal model owns only the pre-check and the confirmation card.
        return skill["steps"][0] + "，符合条件时仅生成待确认提案。"
    return "、".join(skill.get("steps", ())) or "按需查询本轮可用信息。"


def verified_order(state: AgentState) -> str | None:
    task = state.get("task_context") or {}
    if task.get("verified") is True and task.get("source") in {"reference", "case", "explicit"}:
        return task.get("active_order_id")
    return None


def selection(state: AgentState, registry: ToolRegistry) -> Selection:
    query = state.get("resolved_query") or state["user_query"]
    intent = state.get("intent")
    skill = match_skill(query, intent.label.value if intent else "faq_policy")
    names = enabled_tools(
        skill, registry, query, original=state["user_query"], verified_order=verified_order(state)
    )
    return Selection(frozenset(names), guidance(skill, names), skill["name"] if skill else "none")


def _sort_key(tool: Tool) -> tuple[int, str]:
    if tool.risk in WRITE_RISKS:
        group = 5
    elif tool.name == "search_knowledge":
        group = 0
    elif tool.name == "get_order":
        group = 1
    elif tool.name in _ORDER_READS:
        group = 2
    elif tool.name.startswith("mcp_"):
        group = 4
    else:
        group = 3
    return group, tool.name


def ordered_tools(registry: ToolRegistry, allowed: Set[str]) -> list[Tool]:
    return sorted((t for t in registry.all() if t.name in allowed and can_offer(t)), key=_sort_key)


def description(tool: Tool) -> str:
    # The long developer descriptions cross-reference unavailable tools in
    # "何时不用". Send the purpose and positive trigger as complete sentences.
    text = tool.description.partition("何时不用")[0]
    if tool.risk in WRITE_RISKS:
        return "只创建待确认提案，用户确认前不执行。" + text
    return text


def schemas(registry: ToolRegistry, allowed: Set[str]) -> list[dict[str, Any]]:
    """Render once per turn. Retain parameter help, constraints and required keys."""
    catalog = []
    for tool in ordered_tools(registry, allowed):
        schema = tool.openai_schema()
        fn = schema["function"]
        fn["description"] = description(tool)
        parameters = fn["parameters"]
        # Suppress generated model/field titles, never properties named "title".
        if tool.risk in WRITE_RISKS:
            parameters["additionalProperties"] = False
        parameters.pop("title", None)
        for field in parameters.get("properties", {}).values():
            if isinstance(field, dict):
                field.pop("title", None)
        catalog.append(schema)
    return catalog
