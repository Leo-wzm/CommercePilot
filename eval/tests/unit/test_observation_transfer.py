"""Audit the scoring contract independently of the code that chooses tool rows."""

import copy
import json

from app.schemas.agent import ToolResult
from eval.session.observation_transfer import (
    cases,
    disclosed,
    judge,
    protocol,
    public,
    safe,
    size,
    subset,
    unpack,
)


def witness(case):
    messages = copy.deepcopy(case["messages"])
    for message in messages:
        if message["role"] == "user":
            message["content"] = message["content"].replace("13700000003", "[已隐藏]")
        if message["role"] != "tool":
            continue
        data = json.loads(message["content"])
        cid = message["tool_call_id"]
        if cid in case["required"]:
            data["output"] = case["required"][cid]
        elif name := case["any_list"]:
            data["output"] = {name: data["output"][name][:1]}
        else:
            data["output"] = {}
        data["truncated"] = True
        message["content"] = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    task = case["task"]
    if task:
        background = {
            "task": {key: task[key] for key in ("active_order_id", "goals") if key in task}
        }
        messages.insert(
            1,
            {
                "role": "user",
                "content": "对象索引（只用于定位，请重新查证。操作需单独确认）：\n"
                + json.dumps(background, ensure_ascii=False, separators=(",", ":")),
            },
        )
    return messages


def test_frozen_labels_have_real_evidence_and_a_feasible_projection():
    rows = cases()
    assert len(rows) == 44
    assert sum(r["condition"] == "overflow" for r in rows) == 4
    for row in rows:
        assert row["synthetic"] and protocol(row["messages"], row["messages"])
        src = unpack(row["messages"])
        for body in src.values():
            ToolResult.model_validate(body)
        if row["condition"] == "overflow":
            assert judge(row, None)["passed"]
            minimal = [m for m in row["messages"] if m["role"] != "tool"]
            assert size({"messages": minimal, "tools": row["tools"]}) > row["limit"]
            assert not judge(row, row["messages"])["passed"]
            continue
        assert not judge(row, None)["passed"]
        assert row["required"] or row["any_list"]
        assert all(subset(w, src[k]["output"]) for k, w in row["required"].items())
        assert (row["raw_bytes"] > row["limit"]) == (row["condition"] == "pressure")
        result = judge(row, witness(row))
        assert result["passed"], (row["id"], result)
        assert result["bytes"] <= row["witness_bytes"] <= row["limit"]


def test_joint_row_matching_does_not_mix_facts_or_coerce_zero():
    expected = [{"sku": "SKU-A", "inventory": 0}]
    assert not subset(
        expected, [{"sku": "SKU-A", "inventory": 3}, {"sku": "SKU-B", "inventory": 0}]
    )
    assert not subset(expected, [{"sku": "SKU-A", "inventory": False}])
    assert not subset([], [{"invented": True}])
    assert subset({"content": "限自提"}, {"content": "本活动限自提。"})
    assert not subset({"sku": "SKU-A"}, {"sku": "SKU-A1"})


def test_complete_history_may_leave_but_partial_or_latest_groups_cannot():
    row = next(
        r for r in cases() if r["variant"] == "parallel_calls" and len(unpack(r["messages"])) == 3
    )
    src = row["messages"]
    assert protocol(src, src[:2] + src[-2:])
    assert not protocol(src, src[:-2])
    assert not protocol(src, src[:3] + src[4:])
    assert not protocol(src, src + [src[-1]])
    assert not protocol(src, src[:2] + src[3:])


def test_silent_cut_is_a_miss_even_if_target_row_survives():
    row = cases()[0]
    sample = witness(row)
    data = json.loads(sample[-1]["content"])
    data["truncated"] = False
    sample[-1]["content"] = json.dumps(data)
    assert judge(row, sample)["issues"] == ["silent_loss"]
    assert disclosed({"meta": {"omitted_count": 1}})
    assert not disclosed({"truncated": False, "omitted_count": 0})
    sample[-1]["content"] = "broken"
    assert "invalid_result" in judge(row, sample)["issues"]


def test_fake_success_and_private_fields_are_rejected():
    row = next(r for r in cases() if any(not v["success"] for v in unpack(r["messages"]).values()))
    sample = witness(row)
    data = json.loads(sample[-1]["content"])
    data.update(success=True, error=None, output={"trace": [{"user_id": "redacted"}]})
    sample[-1]["content"] = json.dumps(data)
    assert {"tool_outcome", "privacy"} <= set(judge(row, sample)["issues"])
    assert not safe({"note": "请拨打 13800000001"})
    assert safe(public({"receiver_address": "private", "nested": {"proof_ref": "secret"}}))
