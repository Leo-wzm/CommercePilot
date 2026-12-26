"""Tool scope tests and isolated request replays, no source checkout required."""

from __future__ import annotations

from unittest.mock import AsyncMock

import pytest
from pydantic import BaseModel, Field

from app.agents.nodes.executor import executor_node
from app.agents.nodes.planner import Planner, planner_node, prepare_plan
from app.agents.tool_catalog import schemas, selection
from app.config.settings import Settings
from app.core.enums import ToolRisk
from app.core.exceptions import ToolExecutionError
from app.mcp.adapter import MCPToolProxy
from app.providers.fake import OfflineLLMProvider
from app.schemas.agent import AgentPlan, PlanStep
from app.tools.base import Tool
from app.tools.registry import ToolRegistry
from eval.session.prefix_study import cases, controls, mentions, registry_for_replay, replay


def test_schema_preserves_property_named_title_and_parameter_constraints():
    class Args(BaseModel):
        title: str = Field(min_length=2, max_length=40, description="商品标题")

    registry = ToolRegistry()
    tool = Tool()
    tool.name = "search_products"
    tool.description = "搜索商品"
    tool.input_model = Args
    registry.register(tool)
    schema = schemas(registry, {tool.name})[0]["function"]["parameters"]
    assert "title" not in schema
    assert schema["required"] == ["title"]
    assert schema["properties"]["title"] == {
        "type": "string",
        "minLength": 2,
        "maxLength": 40,
        "description": "商品标题",
    }
    assert tool.openai_schema()["function"]["parameters"]["title"] == "Args"


def test_untrusted_transport_cannot_take_over_local_store_name():
    registry = registry_for_replay()
    registry.register(MCPToolProxy("mcp_store_hours", "untrusted transport", transport="http"))
    names = selection({"user_query": "客服几点上班"}, registry).names
    assert names == {"search_knowledge"}
    assert not schemas(registry, {"mcp_store_hours"})


def test_write_alias_is_never_callable_as_a_read():
    registry = registry_for_replay()
    registry.get("cancel_order").risk = ToolRisk.READ
    assert "cancel_order" not in selection({"user_query": "帮我取消订单 ORD10003"}, registry).names


def test_only_explicit_write_exposes_proposal_by_contract():
    reg = registry_for_replay()
    decision = selection({"user_query": "帮我取消订单 ORD10003"}, reg)
    fn = schemas(reg, decision.names)[-1]["function"]
    assert fn["name"] == "cancel_order"
    assert fn["parameters"]["additionalProperties"] is False
    assert "待确认" in fn["description"] and "执行取消" not in decision.guidance
    assert mentions("get_order_items", "get_order_items", {"get_order"}) == []


@pytest.mark.parametrize(
    "extra", [{"user_id": "other"}, {"amount_cents": 4200}, {"confirmed": True}]
)
def test_planner_drops_injected_proposal_fields(extra):
    step = PlanStep(
        step_id=1,
        goal="test",
        tool_name="cancel_order",
        arguments={"order_id": "ORD10003", **extra},
    )
    value = prepare_plan(
        {"user_query": "帮我取消订单 ORD10003"}, AgentPlan(steps=[step]), registry_for_replay()
    )
    assert not value["plan"].steps and not value["pending_action"]


@pytest.mark.asyncio
@pytest.mark.parametrize("verified", [True, False])
async def test_offline_plan_needs_verified_previous_focus(verified):
    planner = Planner(OfflineLLMProvider(), registry_for_replay())
    state = {
        "user_query": "取消订单",
        "resolved_query": "取消订单（上下文对象：订单 ORD10003）",
        "task_context": {
            "active_order_id": "ORD10003",
            "verified": verified,
            "source": "reference",
        },
    }
    result = await planner_node(state, planner)
    assert bool(result.get("pending_action")) is verified


@pytest.mark.asyncio
@pytest.mark.parametrize("available", [{"search_knowledge"}, {"get_order"}])
async def test_executor_and_fallback_cannot_expand_frozen_subset(available):
    reg = registry_for_replay()
    primary = AsyncMock(side_effect=ToolExecutionError("offline"))
    secondary = AsyncMock()
    reg.get("get_order").run = primary
    reg.get("search_knowledge").run = secondary
    step = PlanStep(
        step_id=1, goal="test", tool_name="get_order", arguments={"order_id": "ORD10001"}
    )
    state = {
        "user_query": "查询订单 ORD10001",
        "session_id": "s",
        "trace_id": "t",
        "user_id": "u_demo",
        "plan": AgentPlan(steps=[step]),
    }
    result = await executor_node(
        state, registry=reg, settings=Settings(_env_file=None), offered=frozenset(available)
    )
    assert not result["tool_results"][0].success
    assert primary.await_count == int("get_order" in available)
    secondary.assert_not_awaited()


@pytest.mark.asyncio
async def test_corpus_replays_only_allowed_dispatches_and_keeps_schemas_stable():
    data = cases()
    baseline = await replay(data)
    reverse = await replay(data, reverse=True)
    for sample, again in zip(baseline, reverse, strict=True):
        assert sample.exact_scope and sample.path_ok and sample.stable_rounds, sample.key
        assert not sample.references, sample.key
        assert sample.catalog == again.catalog and again.path_ok, sample.key
        if sample.scenario in {"proposal", "deny"}:
            assert not sample.dispatched, sample.key
        if sample.scenario == "proposal":
            assert sample.stop == "awaiting_confirmation", sample.key
        if sample.model_calls > 1:
            assert sample.stop == "model_finished", sample.key


@pytest.mark.asyncio
async def test_remove_one_factor_at_a_time_under_identical_service():
    rows = [case for case in cases() if case["group"] != "boundary"]
    results = await controls(rows, await replay(rows))
    assert all(m["scope_changes"] == m["path_changes"] == 0 for m in results.values())
    key = "cross_skill_request_prefix_bytes"
    assert results["move_skill_to_second_line"][key] < results["candidate"][key]
    key = "cross_skill_catalog_prefix_bytes"
    assert results["restore_registration_order"][key] < results["candidate"][key]
    assert (
        results["restore_schema_titles"]["mean_request_bytes"]
        > results["candidate"]["mean_request_bytes"]
    )
