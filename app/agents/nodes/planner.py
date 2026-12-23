"""Planner that turns intent, skills and complexity into tool plans."""

from __future__ import annotations

from app.agents.state import AgentState
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.core.ids import new_id
from app.core.task import ORDER, SKU, orders_in, permits
from app.prompts.planner import PLANNER_SYSTEM, PLANNER_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.schemas.agent import AgentPlan, PlanStep
from app.schemas.chat import ActionProposal
from app.skills.loader import match_skill
from app.tools.permissions import WRITE_RISKS, can_offer
from app.tools.registry import ToolRegistry

_ORDER_RE = ORDER
_ALWAYS_AVAILABLE = ("search_knowledge",)


class Planner:
    def __init__(self, llm: LLMProvider, registry: ToolRegistry) -> None:
        self._llm = llm
        self._registry = registry

    def _tool_catalog(self, allowed: set[str] | None = None) -> str:
        lines = []
        for tool in self._registry.all():
            if allowed is not None and tool.name not in allowed:
                continue
            lines.append(f"- {tool.name}: {tool.description} [{tool.risk.value}]")
        return "\n".join(lines) or "- (no tools)"

    async def create_plan(self, query: str, intent_label: str, summary: str) -> AgentPlan:
        skill = match_skill(query, intent_label)
        allowed = enabled_tools(skill, self._registry, query)
        if isinstance(self._llm, OfflineLLMProvider):
            return (
                skill_to_plan(skill, query, self._registry)
                if skill
                else _knowledge_fallback(query, self._registry)
            )
        try:
            response = await self._llm.generate(
                [
                    {
                        "role": "system",
                        "content": PLANNER_SYSTEM.format(
                            tools=self._tool_catalog(allowed),
                            skill_context=_format_skill(skill),
                        ),
                    },
                    {
                        "role": "user",
                        "content": PLANNER_USER.format(
                            query=query, intent=intent_label, summary=summary or "无"
                        ),
                    },
                ],
                temperature=0.0,
                max_tokens=512,
                response_format={"type": "json_object"},
            )
            plan = parse_model(response.content, AgentPlan)
            plan = _sanitize_plan(plan, self._registry, allowed)
            if plan.steps:
                if skill:
                    plan.rationale = f"skill:{skill['name']};{plan.rationale}"
                return plan
        except (LLMOutputError, LLMProviderError):
            pass
        if skill:
            return skill_to_plan(skill, query, self._registry)
        return _knowledge_fallback(query, self._registry)


def _allowed_tools(skill: dict | None, registry: ToolRegistry) -> set[str] | None:
    if skill is None:
        return None
    names = set(registry.names())
    allowed = {name for name in skill.get("tools", []) if name in names}
    allowed.update(name for name in _ALWAYS_AVAILABLE if name in names)
    return allowed or None


def enabled_tools(skill: dict | None, registry: ToolRegistry, query: str) -> set[str]:
    allowed = _allowed_tools(skill, registry) or {"search_knowledge"}
    if orders_in(query) and ("订单" in query or "物流" in query or "查询" in query):
        allowed.add("get_order")
    if not orders_in(query):
        allowed.difference_update(
            {"get_order", "track_shipment", "get_order_items", "get_refund_status"}
        )
    if "取消" in query and permits(query, "cancel_order"):
        allowed.update({"get_order", "cancel_order"})
    for term, name in [
        ("营业|上班|夜间|客服时间", "mcp_store_hours"),
        ("截单|当天发货", "mcp_warehouse_cutoff"),
        ("优惠券", "get_coupon"),
        ("保修", "get_warranty"),
    ]:
        if any(t in query for t in term.split("|")):
            allowed.add(name)
    allowed &= {tool.name for tool in registry.all() if can_offer(tool)}
    if skill and skill.get("name") == "refund_status":
        allowed.intersection_update({"get_refund_status", "search_knowledge"})
    return {
        name
        for name in allowed
        if registry.get(name).risk not in WRITE_RISKS
        or (permits(query, name) and len(orders_in(query)) == 1)
    }


def _format_skill(skill: dict | None) -> str:
    if skill is None:
        return "仅允许本轮已授权的查询"
    steps = "、".join(skill.get("steps") or [])
    tools = ", ".join(skill.get("tools") or [])
    return f"{skill['name']}：{skill.get('description', '')}。步骤：{steps}。工具：{tools}"


def _sanitize_plan(
    plan: AgentPlan,
    registry: ToolRegistry,
    allowed: set[str] | None,
) -> AgentPlan:
    names = set(registry.names())
    if allowed is not None:
        names = names & allowed
    steps = [step for step in plan.steps if not step.tool_name or step.tool_name in names]
    return AgentPlan(steps=steps[:6], rationale=plan.rationale)


def skill_to_plan(skill: dict, query: str, registry: ToolRegistry) -> AgentPlan:
    # A skill's allowlist is a capability boundary, not a list of commands.
    allowed = enabled_tools(skill, registry, query)
    sku = SKU.search(query)
    choices = {
        "order_tracking": "track_shipment"
        if any(w in query for w in ("物流", "快递", "运单"))
        else "get_order",
        "refund_status": "get_refund_status",
        "product_recommend": (
            ("check_inventory" if "库存" in query else "get_product_detail")
            if sku
            else "recommend_products"
            if "推荐" in query
            else "search_products"
        ),
    }
    name = choices.get(skill["name"]) or skill.get("action")
    if not name or name not in allowed:
        return _knowledge_fallback(query, registry)
    args = _tool_arguments(name, query)
    if name in {"get_product_detail", "check_inventory"} and sku:
        args = {"sku": sku.group().upper()}
    return AgentPlan(
        steps=[PlanStep(step_id=1, goal=skill["name"], tool_name=name, arguments=args)],
        rationale=f"skill:{skill['name']}",
    )


def _tool_arguments(tool_name: str, query: str) -> dict:
    if tool_name in {"search_knowledge"}:
        return {"query": query[:200]}
    if tool_name in {"search_products"}:
        return {"query": query[:80]}
    if tool_name == "recommend_products":
        return {"query": query[:80]}
    if tool_name in {
        "get_order",
        "get_order_items",
        "get_refund_status",
        "track_shipment",
        "cancel_order",
        "create_return_request",
        "create_refund_request",
    }:
        match = _ORDER_RE.search(query)
        if match:
            arguments = {"order_id": match.group(0).upper()}
            if tool_name in {"create_return_request", "create_refund_request"}:
                arguments["reason"] = query[:200]
            return arguments
    return {}


def _knowledge_fallback(query: str, registry: ToolRegistry) -> AgentPlan:
    if "search_knowledge" in registry.names():
        return AgentPlan(
            steps=[
                PlanStep(
                    step_id=1,
                    goal="policy lookup",
                    tool_name="search_knowledge",
                    arguments={"query": query},
                    needs_retrieval=True,
                )
            ],
            rationale="fallback_knowledge",
        )
    return AgentPlan(steps=[], rationale="empty")


async def planner_node(state: AgentState, planner: Planner) -> dict:
    intent = state.get("intent")
    plan = await planner.create_plan(
        state.get("resolved_query") or state["user_query"],
        intent.label.value if intent else "faq_policy",
        state.get("summary") or "",
    )
    return prepare_plan(state, plan, planner._registry)


def prepare_plan(state: AgentState, plan: AgentPlan, registry: ToolRegistry) -> dict:
    """Apply the same explicit-write and confirmation rules to any proposed plan."""
    write_steps = [
        step
        for step in plan.steps
        if step.tool_name and registry.get(step.tool_name).risk in WRITE_RISKS
    ]
    if any(
        _explicit_write_request(state["user_query"], step.tool_name or "") for step in write_steps
    ):
        if any(not step.arguments.get("order_id") for step in write_steps):
            return {
                "plan": plan.model_copy(update={"steps": []}),
                "extra": {"missing_order_id": True},
            }
    plan = plan.model_copy(
        update={
            "steps": [
                step
                for step in plan.steps
                if step not in write_steps
                or (
                    _explicit_write_request(state["user_query"], step.tool_name or "")
                    and orders_in(state.get("resolved_query") or state["user_query"])
                    == [step.arguments.get("order_id")]
                )
            ]
        }
    )
    pending = None
    for step in plan.steps:
        if not step.tool_name:
            continue
        tool = registry.get(step.tool_name)
        if tool.risk in WRITE_RISKS and not state.get("confirm_action_id"):
            pending = ActionProposal(
                action_id=new_id("act_"),
                tool_name=tool.name,
                arguments=step.arguments,
                risk=tool.risk,
                summary=_action_summary(tool.name, step.arguments),
            )
            break
    return {"plan": plan, "pending_action": pending}


def _explicit_write_request(query: str, tool_name: str) -> bool:
    return permits(query, tool_name)


def _action_summary(tool_name: str, arguments: dict) -> str:
    order_id = arguments.get("order_id", "该订单")
    if tool_name == "cancel_order":
        return f"确认后将取消订单 {order_id}。请核对订单号。"
    if tool_name == "create_refund_request":
        return f"确认后将为订单 {order_id} 提交退款申请；提交不代表退款已到账。"
    if tool_name == "create_return_request":
        return f"确认后将为订单 {order_id} 提交退货申请；提交不代表退款已到账。"
    return "确认后将提交该操作。"
