"""Tool receipts are bound before pruning and re-budgeted only from safe data."""

import copy
import json
from unittest.mock import AsyncMock

import pytest

from app.core.exceptions import LLMOutputError
from app.core.tool_reply import matches_call
from app.memory.context import (
    ContextualLLM,
    InvalidToolGroup,
    TurnContext,
    encoded_size,
    prepare_messages,
    render_observations,
    turn_context,
)
from eval.session.context_reclaim import cfg, history

PRIVATE = "INTERNAL-RECEIPT-CANARY"
ORDER = "ORD42100"


def call(key, name, args):
    return {
        "id": key,
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(args)},
    }


def receipt(key, name, output):
    body = {
        "name": name,
        "success": True,
        "output": {**output, "operator_note": PRIVATE},
        "error": PRIVATE,
    }
    return {"role": "tool", "tool_call_id": key, "content": json.dumps(body)}


def group(calls, *results, question="商品明细"):
    return [
        {"role": "user", "content": question},
        {"role": "assistant", "content": None, "tool_calls": calls},
        *results,
    ]


def project(messages, limit=4200):
    original = copy.deepcopy(messages)
    result = prepare_messages(messages, None, cfg(limit), 128)
    assert messages == original
    assert PRIVATE not in repr(result)
    assert encoded_size({"messages": result, "tools": []}) <= limit - 768 - max(256, limit // 10)
    return result


@pytest.mark.parametrize(
    "problem",
    [
        "payload-name",
        "envelope-name",
        "order",
        "sku",
        "missing-origin",
        "wrong-origin",
        "illegal-target",
        "fallback-order",
    ],
)
def test_mismatched_receipt_cannot_supply_a_fact(problem):
    requested = actual = "get_order_items"
    args = {"order_id": ORDER}
    output = {"order_id": ORDER, "items": [{"sku": "SKU-OTHER", "quantity": 1, "name": PRIVATE}]}
    if problem == "payload-name":
        requested = "get_order"
    elif problem == "order":
        output["order_id"] = "ORD99999"
    elif problem == "sku":
        requested = actual = "check_inventory"
        args = {"sku": "SKU-PUBLIC"}
        output = {"sku": "SKU-OTHER", "inventory": 28173}
    elif problem == "illegal-target":
        requested = "get_refund_status"
        output["fallback_from"] = requested
    elif problem in {"missing-origin", "wrong-origin", "fallback-order"}:
        requested, actual = "track_shipment", "get_order"
        output = {"order_id": ORDER, "status": "shipped"}
        if problem == "wrong-origin":
            output["fallback_from"] = "get_order_items"
        if problem == "fallback-order":
            output.update(order_id="ORD99999", fallback_from=requested)
    entry = receipt("k", actual, output)
    if problem == "envelope-name":
        entry["name"] = "get_order"
    else:
        assert not matches_call(requested, args, actual, output, allow_fallback=True)
    result = project(group([call("k", requested, args)], entry))
    body = json.loads(result[-1]["content"])
    assert body["success"] is False and body["source_incomplete"]
    assert body["output"] == {} and body["name"] == "unavailable"
    assert all(token not in repr(result) for token in ("SKU-OTHER", "ORD99999", "28173", "shipped"))


@pytest.mark.parametrize("question", ["订单商品明细", "查这单的物流"])
def test_permitted_fallback_keeps_actual_source_and_original_request(question):
    args = {"order_id": ORDER}
    out = {
        **args,
        "status": "shipped",
        "fallback_from": "track_shipment",
        "fallback_error": PRIVATE,
    }
    assert not matches_call("track_shipment", args, "get_order", out)
    assert matches_call("track_shipment", args, "get_order", out, allow_fallback=True)
    reply = receipt("k", "get_order", out)
    messages = group([call("k", "track_shipment", args)], reply, question=question)
    body = json.loads(project(messages)[-1]["content"])
    assert body["success"] and body["name"] == "get_order"
    assert body["output"]["status"] == "shipped"
    assert body["output"]["order_id"] == ORDER
    assert body["output"].get("fallback_from") == "track_shipment"
    embedded = render_observations([json.loads(reply["content"])], question)
    assert PRIVATE not in repr(embedded)
    assert json.loads(embedded)[0]["output"].get("fallback_from") == "track_shipment"


def test_matching_sku_preserves_the_public_inventory_only():
    args = {"sku": "SKU-PUBLIC"}
    reply = receipt("k", "check_inventory", {**args, "inventory": 7, "customer_id": PRIVATE})
    messages = group([call("k", "check_inventory", args)], reply)
    body = json.loads(project(messages)[-1]["content"])
    assert body["success"]
    assert body["output"] == {**args, "inventory": 7}


@pytest.mark.parametrize("swapped", [False, True])
def test_out_of_order_parallel_results_bind_by_identifier_not_position(swapped):
    ids = {"a": ORDER, "b": "ORD42101"}
    calls = [call(k, "get_order", {"order_id": oid}) for k, oid in ids.items()]
    responses = [
        receipt("b", "get_order", {"order_id": ids["a" if swapped else "b"], "status": "paid"}),
        receipt("a", "get_order", {"order_id": ids["b" if swapped else "a"], "status": "shipped"}),
    ]
    outgoing = project(group(calls, *responses))
    assert [msg["tool_call_id"] for msg in outgoing[2:]] == ["b", "a"]
    for msg in outgoing[2:]:
        body = json.loads(msg["content"])
        if swapped:
            assert not body["success"] and body["output"] == {}
        else:
            assert body["success"]
            assert body["output"]["order_id"] == ids[msg["tool_call_id"]]


def test_reuse_of_identifier_in_next_group_does_not_rebind_the_first_result():
    messages = history(2, 3)
    messages[3]["tool_calls"][0]["id"] = messages[4]["tool_call_id"] = "req0"
    result = project(messages)
    assert [
        json.loads(m["content"])["output"]["order_id"] for m in result if m["role"] == "tool"
    ] == [
        "ORD42100",
        "ORD42101",
    ]


@pytest.mark.parametrize("broken_id", ["other", " ", None, [PRIVATE]])
async def test_invalid_old_group_blocks_provider_before_any_pruning(broken_id):
    messages = history(5, 9)
    messages[2]["tool_call_id"] = broken_id
    messages[2]["content"] = PRIVATE
    provider = AsyncMock()
    context = TurnContext(stage="tools")
    with turn_context(context), pytest.raises(InvalidToolGroup) as caught:
        await ContextualLLM(provider, cfg(1820)).generate(messages, max_tokens=128)
    provider.generate.assert_not_awaited()
    assert context.calls == [{"stage": "tools", "skipped": "invalid_tool_group"}]
    assert PRIVATE not in repr((caught.value, context.calls))


@pytest.mark.parametrize(
    ("groups", "items", "escaped", "limit", "retained", "latest"),
    [(2, 3, False, 1700, 1, 3), (5, 5, True, 1860, 1, 5), (5, 3, True, 2180, 2, 3)],
)
def test_released_space_restores_latest_items_like_the_retained_suffix(
    groups, items, escaped, limit, retained, latest
):
    messages = history(groups, items, escaped=escaped)
    result = project(messages, limit)
    assert len(result) == 1 + 2 * retained
    assert result == project(messages[:1] + messages[-2 * retained :], limit)
    for index in range(1, len(result), 2):
        assert result[index]["tool_calls"][0]["id"] == result[index + 1]["tool_call_id"]
    last = json.loads(result[-1]["content"])
    assert last["output"]["order_id"] == f"ORD{42100 + groups - 1}"
    assert len(last["output"]["items"]) == latest
    assert last["output"]["items"] == json.loads(messages[-1]["content"])["output"]["items"]


def test_reclaim_never_restores_raw_fields_or_a_rejected_observation():
    messages = history(5, 5, escaped=True)
    raw = json.loads(messages[-1]["content"])
    raw["output"].update({"operator_note": PRIVATE, "receiver_name": PRIVATE})
    raw["error"] = PRIVATE
    messages[-1]["content"] = json.dumps(raw)
    allowed = project(messages, 1900)
    assert len(allowed) == 3
    # The omission notice has a byte cost. Compare with the same sanitized suffix.
    assert allowed == project(messages[:1] + messages[-2:], 1900)
    assert len(json.loads(allowed[-1]["content"])["output"]["items"]) > 1
    raw["output"]["order_id"] = "ORD99999"
    messages[-1]["content"] = json.dumps(raw)
    rejected = project(messages, 1900)
    assert len(rejected) < len(messages)
    assert "ORD99999" not in repr(rejected)
    blocked = json.loads(rejected[-1]["content"])
    assert not blocked["success"] and blocked["output"] == {}


def mixed_group():
    order = {"order_id": ORDER}
    product = {"sku": "SKU-PUBLIC"}
    calls = [
        call("fallback", "track_shipment", order),
        call("inventory", "check_inventory", product),
        call("items", "get_order_items", order),
    ]
    fallback = receipt(
        "fallback",
        "get_order",
        {
            **order,
            "status": "shipped",
            "fallback_from": "track_shipment",
            "fallback_error": PRIVATE,
        },
    )
    inventory = receipt("inventory", "check_inventory", {**product, "inventory": 7})
    lines = json.loads(history(1, 15, escaped=True)[-1]["content"])
    items = receipt("items", "get_order_items", lines["output"])
    return group(calls, fallback, inventory, items, question="查这单的物流")


def check_mixed(rows):
    assert PRIVATE not in repr(rows)
    assert [r["name"] for r in rows] == ["get_order", "check_inventory", "get_order_items"]
    assert all(r["success"] for r in rows)
    assert rows[0]["output"]["fallback_from"] == "track_shipment"
    assert rows[0]["output"]["order_id"] == rows[2]["output"]["order_id"] == ORDER
    assert rows[1]["output"] == {"sku": "SKU-PUBLIC", "inventory": 7}
    count = len(rows[2]["output"]["items"])
    assert 1 <= count <= 15
    if count < 15:
        assert rows[2]["truncated"]
    return count


def test_embedded_three_receipts_collapse_to_one_notice_or_keep_each_source():
    messages = mixed_group()
    raw = [json.loads(msg["content"]) for msg in messages[2:]]
    sizes = set()
    for budget in [2, 5, 12, 17, 18, 28, 57, 80, 110, 200, *range(400, 2201, 80)]:
        text = render_observations(raw, messages[0]["content"], budget=budget)
        assert len(text.encode()) <= budget
        assert PRIVATE not in repr(text)
        rows = json.loads(text)
        if isinstance(rows, dict):
            assert (rows.get("truncated") or rows == {}) and not rows.get("success")
            sizes.add(0)
        else:
            sizes.add(check_mixed(rows))
    assert {0, 15} <= sizes and any(0 < n < 15 for n in sizes)


def test_native_three_calls_stay_paired_even_near_the_minimum_budget():
    messages = mixed_group()
    sizes = set()
    for limit in range(1440, 3921, 80):
        try:
            result = project(messages, limit)
        except LLMOutputError as exc:
            assert "mandatory context" in str(exc)
            assert PRIVATE not in repr(exc)
            sizes.add(0)
            continue
        assert [m["tool_call_id"] for m in result[2:]] == ["fallback", "inventory", "items"]
        sizes.add(check_mixed([json.loads(m["content"]) for m in result[2:]]))
    assert {0, 15} <= sizes and any(0 < n < 15 for n in sizes)
