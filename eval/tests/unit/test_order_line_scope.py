"""Scope a list of purchased items without opening the order header."""

import json
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.planner import skill_to_plan
from app.agents.tool_catalog import enabled_tools
from app.core.enums import ToolRisk
from app.core.request_intent import line_read_order, scope_turn
from app.memory.context import prepare_messages, render_observations
from app.providers.base import LLMResponse, ToolCall
from app.schemas.chat import ChatRequest
from app.skills.loader import skill_by_name
from eval.models.tool_boundary_study import capture_all, config
from eval.session.call_budget_study import service_for
from eval.session.prefix_study import registry_for_replay

OID = "ORD10001"
LIST = f"本来想看实付，现在不核金额了。{OID} 就给我列一下买过的货号和各自数量。"
NO_TRACKING = f"别查 {OID} 的物流，只要货号和各行数量。"


@pytest.mark.parametrize(
    "query",
    [
        LIST,
        NO_TRACKING,
        f"{OID} 先不查金额和运单，帮我列货号和数量",
        f"只查订单 {OID} 的商品清单",
        f"订单 {OID} 只看明细，不看金额和物流。",
        f"订单 {OID} 不要金额，只列货号和数量。",
        f"订单 {OID} 总共多少件？",
    ],
)
async def test_only_items_are_offered_even_after_a_correction(query):
    assert line_read_order(query) == OID
    (row,) = await capture_all([{"id": "line", "query": query}])
    assert all(entry["offered"] == ["get_order_items"] for entry in row["arms"].values())
    reg = registry_for_replay()
    plan = skill_to_plan(skill_by_name("order_tracking"), query, reg)
    assert [(s.tool_name, s.arguments) for s in plan.steps] == [
        ("get_order_items", {"order_id": OID})
    ]


@pytest.mark.parametrize(
    "query",
    [
        f"{OID} 订单实付多少钱？",
        f"{OID} 现在的物流轨迹",
        f"{OID} 货号和数量，以及运单号码",
        f"{OID} 货号和数量，订单金额多少",
        f"{OID} 商品明细和单价",
        f"{OID} 货号和数量，顺便查退款进度",
        f"{OID} 不用查商品明细了",
        f"{OID} 和 ORD10002 的货号和数量",
        "这单的货号和数量",
        f"{OID} 只列蓝色商品明细",
        f"{OID} 那件衣服申请退货",
    ],
)
def test_mixed_ambiguous_and_declined_requests_do_not_opt_into_listing(query):
    assert line_read_order(query) is None


@pytest.mark.parametrize(
    "remark", ["我记下货号了", "我把货号发给你再说", "商品编号我还没找到", "货号不用了"]
)
def test_incidental_item_reference_does_not_restore_a_denied_lookup(remark):
    result = scope_turn(f"先别查我的订单 {OID}，{remark}。")
    assert result.reply and not result.text


def test_item_view_cannot_inherit_an_order_or_expand_another_skill():
    registry = registry_for_replay()
    skill = skill_by_name("order_tracking")
    assert "get_order_items" not in enabled_tools(
        skill, registry, LIST, original="这单货号和数量", verified_order=OID
    )
    assert "get_order_items" not in enabled_tools(
        skill, registry, LIST, original=LIST.replace(OID, "ORD10002")
    )
    assert "get_order_items" not in enabled_tools(None, registry, LIST)
    assert "get_order_items" not in enabled_tools(
        {"name": "order_tracking", "tools": []}, registry, LIST
    )
    registry.get("get_order_items").risk = ToolRisk.EXTERNAL
    assert enabled_tools(skill, registry, LIST) == set()


def test_only_requested_fields_enter_model_observations():
    line = {
        "sku": "SKU-TEE",
        "quantity": 2,
        "name": "test",
        "unit_price_cents": 17831,
        "customized": False,
    }
    item = {
        "name": "get_order_items",
        "success": True,
        "output": {"order_id": OID, "items": [line]},
    }
    call = ToolCall("x", "get_order_items", json.dumps({"order_id": OID}))
    messages = [
        {"role": "user", "content": LIST},
        LLMResponse("", tool_calls=[call]).as_message(),
        {"role": "tool", "tool_call_id": "x", "content": json.dumps(item)},
    ]
    history = prepare_messages(messages, None, config("bounded"), 128)
    for read in (
        json.loads(history[-1]["content"]),
        json.loads(render_observations([item], LIST))[0],
    ):
        assert read["output"] == {"order_id": OID, "items": [{"sku": "SKU-TEE", "quantity": 2}]}
    assert line["unit_price_cents"] == 17831
    assert "unit_price_cents" in render_observations([item], f"{OID} 商品单价多少？")


@pytest.mark.parametrize("direct", [True, False])
@pytest.mark.parametrize("query", [LIST, NO_TRACKING])
async def test_line_workflow_keeps_both_online_routes_local(backend, direct, query):
    settings = backend.settings.model_copy(update={"direct_order_workflow": direct})
    model = AsyncMock()
    model.generate.side_effect = AssertionError("Line reads must stay local")
    service = service_for(backend, settings, model)
    response = await service.chat(ChatRequest(user_id="u_demo", message=query), trace_id="items")
    assert response.outcomes[0]["source"] == "order_items"
    assert set(response.receipt) == {"order_id", "aggregate"}
    assert response.receipt["aggregate"]["lines"] == [{"sku": "SKU-HEADSET", "quantity": 1}]
    assert "SF1234567890" not in response.answer and "元" not in response.answer
    other = await service.chat(ChatRequest(user_id="u_other", message=query), trace_id="foreign")
    assert not other.receipt and "SKU-HEADSET" not in other.answer
    model.generate.assert_not_awaited()
