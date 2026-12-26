import copy
import json

import pytest
from pydantic import BaseModel

from app.agents.nodes.planner import Planner
from app.agents.tool_loop import ToolLoop
from app.config.settings import Settings
from app.core.enums import ToolRisk
from app.providers.base import LLMResponse, ToolCall
from app.schemas.agent import ToolResult
from app.tools.base import Tool
from app.tools.registry import ToolRegistry


class Arguments(BaseModel):
    order_id: str


class ReadTool(Tool):
    input_model = Arguments
    description = "test read tool"

    def __init__(self, name, output, risk=ToolRisk.READ):
        self.name, self.output, self.risk, self.calls = name, output, risk, []

    async def execute(self, parsed, context):
        self.calls.append(parsed.model_dump())
        return ToolResult(name=self.name, success=True, output=self.output)


class ScriptedLLM:
    def __init__(self, responses):
        self.responses, self.calls = list(responses), []

    async def generate(self, messages, **kwargs):
        self.calls.append(copy.deepcopy(messages))
        response = self.responses.pop(0)
        return response(messages) if callable(response) else response


def call(name, arguments, id="call_1"):
    return LLMResponse("", tool_calls=[ToolCall(id=id, name=name, arguments=json.dumps(arguments))])


async def run_loop(query, model, registry, **settings):
    state = {"user_query": query, "user_id": "u_demo", "session_id": "s", "trace_id": "t"}
    loop = ToolLoop(model, Planner(model, registry), registry, Settings(_env_file=None, **settings))
    async for update in loop.stream(state):
        for payload in update.values():
            state.update(payload)
    return state


@pytest.mark.asyncio
async def test_next_action_observes_previous_tool_result():
    registry = ToolRegistry()
    order = ReadTool("get_order", {"order_id": "ORD10001", "status": "shipped"})
    shipment = ReadTool("track_shipment", {"events": [{"status": "in_transit"}]})
    registry.register(order)
    registry.register(shipment)

    def decide(messages):
        observation = json.loads(messages[-1]["content"])
        assert messages[-1]["tool_call_id"] == "call_1"
        assert observation["output"]["status"] == "shipped"
        return call("track_shipment", {"order_id": observation["output"]["order_id"]}, "call_2")

    model = ScriptedLLM([call("get_order", {"order_id": "ORD10001"}), decide, LLMResponse("done")])
    state = await run_loop("查订单 ORD10001 的物流", model, registry)
    assert len(order.calls) == len(shipment.calls) == 1
    assert [r.name for r in state["tool_results"]] == ["get_order", "track_shipment"]
    assert state["loop_stop_reason"] == "model_finished"


@pytest.mark.asyncio
async def test_bad_arguments_return_to_model_for_correction():
    registry = ToolRegistry()
    tool = ReadTool("get_order", {"status": "paid"})
    registry.register(tool)
    model = ScriptedLLM(
        [
            LLMResponse("", tool_calls=[ToolCall("bad", "get_order", "{broken")]),
            call("get_order", {"order_id": "ORD10003"}, "good"),
            LLMResponse("done"),
        ]
    )
    state = await run_loop("查订单 ORD10003", model, registry)
    assert len(tool.calls) == 1
    assert not state["tool_results"][0].success
    assert state["tool_results"][1].success
    assert json.loads(model.calls[1][-1]["content"])["success"] is False


@pytest.mark.asyncio
async def test_duplicate_calls_do_not_execute_twice_and_loop_stops():
    registry = ToolRegistry()
    tool = ReadTool("get_order", {"status": "paid"})
    registry.register(tool)
    model = ScriptedLLM([call("get_order", {"order_id": "ORD10003"}, str(i)) for i in range(5)])
    state = await run_loop("查订单 ORD10003", model, registry, max_tool_calls=2)
    assert len(model.calls) == 2
    assert len(tool.calls) == 1
    assert state["step_count"] == 2


@pytest.mark.asyncio
async def test_write_is_proposed_and_never_executed_inside_loop():
    registry = ToolRegistry()
    tool = ReadTool("cancel_order", {}, ToolRisk.DESTRUCTIVE)
    registry.register(tool)
    model = ScriptedLLM([call("cancel_order", {"order_id": "ORD10003"})])
    state = await run_loop("帮我取消订单 ORD10003", model, registry)
    assert state["pending_action"].arguments == {"order_id": "ORD10003"}
    assert state["loop_stop_reason"] == "awaiting_confirmation"
    assert tool.calls == []


@pytest.mark.asyncio
async def test_policy_question_cannot_be_changed_into_write():
    registry = ToolRegistry()
    tool = ReadTool("cancel_order", {}, ToolRisk.DESTRUCTIVE)
    registry.register(tool)
    model = ScriptedLLM([call("cancel_order", {"order_id": "ORD10003"}), LLMResponse("stop")])
    state = await run_loop("取消订单 ORD10003 有什么规则？", model, registry)
    assert not state.get("pending_action")
    assert not state["tool_results"][0].success
    assert tool.calls == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "layout,n_system,guided",
    [("compact", 1, False), ("guided", 1, True), ("split", 2, False), ("guided_split", 2, True)],
)
async def test_model_layout_is_separate_from_permissions(layout, n_system, guided):
    registry = ToolRegistry()
    registry.register(ReadTool("get_order", {}))
    registry.register(ReadTool("track_shipment", {}))
    model = ScriptedLLM([LLMResponse("done")])
    await run_loop("查订单 ORD10001 的物流", model, registry, tool_prompt_layout=layout)
    messages = model.calls[0]
    assert [m["role"] for m in messages] == ["system"] * n_system + ["user"]
    assert ("付款状态用 get_order" in messages[n_system - 1]["content"]) == guided
    assert "ORD10001" not in messages[0]["content"]
    assert messages[-1]["content"] == "查订单 ORD10001 的物流"


@pytest.mark.asyncio
async def test_default_positive_guidance_does_not_authorize_cancel():
    registry = ToolRegistry()
    registry.register(ReadTool("get_order", {}))
    cancel = ReadTool("cancel_order", {}, ToolRisk.DESTRUCTIVE)
    registry.register(cancel)
    model = ScriptedLLM([call("cancel_order", {"order_id": "ORD10003"}), LLMResponse("done")])
    state = await run_loop("我只是问问取消订单 ORD10003 有哪些要求？", model, registry)
    assert "只查询" in model.calls[0][0]["content"]
    assert not cancel.calls and not state.get("pending_action")
