import json

import pytest

from app.config.settings import Settings
from app.core.exceptions import LLMOutputError
from app.memory.context import TurnContext, encoded_size, prepare_messages, resolve_task
from app.schemas.chat import ChatMessage


def test_context_is_bounded_and_does_not_change_current_request():
    context = TurnContext(
        summary="旧摘要" * 500,
        history=[ChatMessage(role="user", content="历史" * 1000) for _ in range(12)],
        task={"active_order_id": "ORD10003"},
    )
    settings = Settings(_env_file=None, token_budget=4000, output_token_reserve=500)
    messages = [
        {"role": "system", "content": "system"},
        {"role": "user", "content": "这单能取消吗"},
    ]
    result = prepare_messages(messages, None, settings, 256, context)
    assert result[-1] == messages[-1]
    assert "ORD10003" in json.dumps(result, ensure_ascii=False)
    assert encoded_size({"messages": result, "tools": []}) <= 3100
    assert len(context.history) == 12


def test_overlarge_mandatory_input_fails_before_model_call():
    settings = Settings(_env_file=None, token_budget=3000, output_token_reserve=500)
    with pytest.raises(LLMOutputError):
        prepare_messages([{"role": "user", "content": "x" * 10_000}], None, settings, 256)


def test_explicit_order_switch_overrides_old_focus_and_ambiguity_requires_question():
    task, query, clarification = resolve_task("取消这单", {"active_order_id": "ORD10003"})
    assert "ORD10003" in query and clarification is None
    task, _, _ = resolve_task("查 ORD10001", task)
    assert task["active_order_id"] == "ORD10001"
    task, _, _ = resolve_task("查 ORD10001 和 ORD10003", task)
    assert resolve_task("取消这单", task)[2]


def test_compression_keeps_tool_call_result_pairs_complete():
    messages = [
        {"role": "system", "content": "rules"},
        {"role": "user", "content": "query"},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "one", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "one", "content": json.dumps({"output": "x" * 10_000})},
        {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {"id": "two", "type": "function", "function": {"name": "read", "arguments": "{}"}}
            ],
        },
        {"role": "tool", "tool_call_id": "two", "content": '{"status":"paid"}'},
    ]
    result = prepare_messages(
        messages, None, Settings(_env_file=None, token_budget=4000, output_token_reserve=500), 256
    )
    expected = {c["id"] for m in result for c in m.get("tool_calls", [])}
    actual = {m["tool_call_id"] for m in result if m["role"] == "tool"}
    assert expected == actual and "two" in actual


def test_general_policy_does_not_inherit_old_order_or_require_order_disambiguation():
    prior = {"active_order_id": "ORD10003", "active_sku": "SKU-RING"}
    _, query, clarification = resolve_task("普通商品退货政策是什么", prior)
    assert query == "普通商品退货政策是什么" and clarification is None
    prior["order_candidates"] = ["ORD10001", "ORD10003"]
    assert resolve_task("普通商品退货政策是什么", prior)[2] is None
    assert "ORD10003" in resolve_task("这单的退货政策是什么", {"active_order_id": "ORD10003"})[1]
