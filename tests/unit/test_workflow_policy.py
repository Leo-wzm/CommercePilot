from copy import deepcopy

import pytest

from app.agents.nodes.intent_overlay import high_precision_intent
from app.agents.nodes.planner import enabled_tools, skill_to_plan
from app.core.enums import IntentLabel
from app.core.exceptions import ToolPermissionError
from app.core.task import goals_for
from app.mcp.adapter import MCPToolProxy
from app.skills.loader import load_skills, skill_by_name, validate_skills
from app.tools.base import ToolContext
from app.tools.factory import build_tool_registry


@pytest.mark.parametrize(
    "query",
    ["先别转人工", "人工客服几点上班？", "怎么转人工", "凌晨能转人工退款审核吗", "人工客服在线吗"],
)
def test_information_is_not_handoff(query):
    assert high_precision_intent(query) != IntentLabel.HUMAN_HANDOFF
    assert not any(g.kind == "handoff" for g in goals_for(query))


def test_plan_for_offline_recommendation_is_one_legal_step():
    reg = build_tool_registry(None)
    plan = skill_to_plan(skill_by_name("product_recommend"), "想给妈妈推荐一款礼物", reg)
    assert [x.tool_name for x in plan.steps] == ["recommend_products"]


@pytest.mark.parametrize(
    "key,value",
    [("stages", ["submitted"]), ("tools", ["destroy"]), ("receipt", "status"), ("required", [])],
)
def test_untrusted_skill_cannot_redefine_action(key, value):
    skills = deepcopy(load_skills())
    next(x for x in skills if x["name"] == "refund")[key] = value
    with pytest.raises(ValueError):
        validate_skills(skills, set(build_tool_registry(None).names()))


@pytest.mark.asyncio
async def test_mcp_transport_must_be_classified():
    reg = build_tool_registry(None)
    tool = MCPToolProxy("mcp_store_hours", "no remote access", transport="http")
    reg.register(tool)
    assert tool.name not in enabled_tools(None, reg, "客服营业时间")
    with pytest.raises(ToolPermissionError):
        await tool.run({}, ToolContext(user_id="u_demo", session_id="ss", trace_id="t"))


@pytest.mark.asyncio
async def test_card_dispute_goes_to_desk(backend):
    from app.schemas.chat import ChatRequest

    res = await backend.chat_service.chat(
        ChatRequest(message="我怀疑订单 ORD10003 信用卡盗刷", user_id="u_demo"), trace_id="dispute"
    )
    assert not res.refused and res.receipt["ticket_id"] and not res.pending_action
