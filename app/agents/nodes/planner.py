"""Planner that turns intent, skills and complexity into tool plans."""

from __future__ import annotations

from app.agents.state import AgentState
from app.agents.tool_catalog import (
    description,
    enabled_tools,
    guidance,
    ordered_tools,
    selection,
    verified_order,
)
from app.core.exceptions import InvalidRequestError, LLMOutputError, LLMProviderError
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


class Planner:
    def __init__(self, llm: LLMProvider, registry: ToolRegistry) -> None:
        self._llm = llm
        self._registry = registry

    def _tool_catalog(self, allowed: set[str]) -> str:
        return (
            "\n".join(
                f"- {tool.name}: {description(tool)} [{tool.risk.value}]"
                for tool in ordered_tools(self._registry, allowed)
            )
            or "- (no tools)"
        )

    async def create_plan(
        self,
        query: str,
        intent_label: str,
        summary: str,
        *,
        original: str | None = None,
        reference_order: str | None = None,
    ) -> AgentPlan:
        skill = match_skill(query, intent_label)
        allowed = enabled_tools(
            skill, self._registry, query, original=original, verified_order=reference_order
        )
        if isinstance(self._llm, OfflineLLMProvider):
            return (
                skill_to_plan(
                    skill, query, self._registry, original=original, reference_order=reference_order
                )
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
                            skill_context=guidance(skill, allowed),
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
            return skill_to_plan(
                skill, query, self._registry, original=original, reference_order=reference_order
            )
        return _knowledge_fallback(query, self._registry)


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


def skill_to_plan(
    skill: dict,
    query: str,
    registry: ToolRegistry,
    *,
    original: str | None = None,
    reference_order: str | None = None,
) -> AgentPlan:
    # A skill's allowlist is a capability boundary, not a list of commands.
    allowed = enabled_tools(
        skill, registry, query, original=original, verified_order=reference_order
    )
    sku = SKU.search(query)
    choices = {
        "order_tracking": "get_order_items"
        if allowed == {"get_order_items"}
        else "track_shipment"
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
    if "search_knowledge" in registry.names() and can_offer(registry.get("search_knowledge")):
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
        original=state["user_query"],
        reference_order=verified_order(state),
    )
    return prepare_plan(state, plan, planner._registry)


def _proposal_fields_valid(step: PlanStep, registry: ToolRegistry) -> bool:
    # Pydantic normally ignores unknown properties. A proposal persists the raw
    # arguments, so reject additional fields before constructing a card.
    tool = registry.get(step.tool_name or "")
    if step.arguments.keys() - tool.input_model.model_fields.keys():
        return False
    try:
        tool.parse(step.arguments)
    except InvalidRequestError:
        return False
    return True


def prepare_plan(state: AgentState, plan: AgentPlan, registry: ToolRegistry) -> dict:
    """Apply the same explicit-write and confirmation rules to any proposed plan."""
    write_steps = [
        step
        for step in plan.steps
        if step.tool_name and registry.get(step.tool_name).risk in WRITE_RISKS
    ]
    write_permission = selection(state, registry).names if write_steps else frozenset()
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
                    step.tool_name in write_permission
                    and _proposal_fields_valid(step, registry)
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
