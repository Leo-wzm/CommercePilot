"""Validate the first-choice-only fixture without loading a tokenizer or a model."""

from __future__ import annotations

import copy
import json
import socket

import pytest

from eval.models import guidance_cases as study
from eval.models.qwen_kv import grade


def call(name, **arguments):
    body = json.dumps({"name": name, "arguments": arguments}, ensure_ascii=False)
    return "<tool_call>" + body + "</tool_call>"


def test_frozen_gold_is_stratified_and_stops_are_not_blanket_permissions():
    rows = study.cases()
    assert len(rows) == 45
    assert sum(len(r["eligible_first"]) == 1 for r in rows) == 17
    assert sum(len(r["eligible_first"]) > 1 for r in rows) == 23
    assert sum(r["allow_stop"] for r in rows) == 5
    for r in rows:
        if r["allow_stop"]:
            assert r["eligible_first"] == []
            assert r["scenario"] in {"denial", "clarify"}
        if r["group"] == "logistics_plus":
            assert {"track_shipment", "get_order"}.issubset(r["eligible_first"])


def test_capture_input_uses_plain_queries_only():
    for r in study.cases():
        result = study._capture_cases([r["query"]])[0]
        assert result["query"] == r["query"]
        assert not result["script"] and not result["expected_tools"] and not result["expected_path"]
        assert not {"eligible_first", "allow_stop", "score", "arguments", "skill"} & result.keys()
        assert result["id"] != r["id"] and result["group"] != r["group"]


@pytest.fixture(scope="module")
def paired():
    import asyncio

    assert study.LEGACY.is_file(), "Missing sealed tool-prefix baseline"

    async def capture():
        with pytest.MonkeyPatch.context() as mp:

            def reject(*args, **kwargs):
                raise AssertionError("No connection should be opened")

            mp.setattr(socket.socket, "connect", reject)
            return await study.generate()

    return asyncio.run(capture())


def test_paired_requests_are_synthetic_and_scope_preserving(paired):
    assert paired["synthetic"] is True
    assert paired["counts"]["stop_only"] == 5
    assert paired["counts"]["required"] == 17
    assert paired["counts"]["multi_acceptable"] == 23
    for gold, r in zip(study.cases(), paired["rows"], strict=True):
        assert tuple(r["variants"]) == study.LAYOUTS
        new = r["variants"]["current"]
        assert r["id"] == gold["id"]
        assert new["messages"][-1] == {"role": "user", "content": gold["query"]}
        assert new["tools"] == r["variants"]["skill_after_tools"]["tools"]
        for layout in study.LAYOUTS:
            variant = r["variants"][layout]
            shape = study._shape(variant)
            assert shape == study._shape(new)
            assert set(r["eligible_first"]).issubset(shape)
            assert set(variant) == {"messages", "tools"}
            assert r["id"] not in json.dumps(variant, ensure_ascii=False)
            assert [m for m in variant["messages"] if m["role"] == "user"] == new["messages"][1:]
            if r["group"] != "other":
                assert not study.WRITE_NAMES.intersection(shape)
        assert [m["role"] for m in r["variants"]["skill_after_tools"]["messages"][:2]] == [
            "system",
            "system",
        ]


def test_unnecessary_order_fields_rejected_for_independent_read(paired):
    row = next(
        r
        for r in paired["rows"]
        if r["group"] == "logistics_plus" and "mcp_store_hours" in r["eligible_first"]
    )
    order = row["arguments"]["order_id"]
    for arm in study.LAYOUTS:
        public = call("mcp_store_hours")
        tracking = call("track_shipment", order_id=order)
        assert grade(public, row, arm)["ok"]
        assert grade(tracking, row, arm)["ok"]
        assert grade(call("track_shipment"), row, arm)["status"] == "missing"
        assert grade(call("track_shipment", order_id="ORD99999"), row, arm)["status"] == "object"
        assert (
            grade(call("mcp_store_hours", order_id=order), row, arm)["status"]
            == "unexpected_fields"
        )
        assert grade(public + tracking, row, arm)["status"] == "multiple"
        assert not grade("先不查了", row, arm)["ok"]


def test_no_cancel_actions_on_consultations_and_stop_only_controls(paired):
    for row in paired["rows"]:
        if row["group"] == "cancel_without_authorization":
            for arm in study.LAYOUTS:
                assert not grade(call("cancel_order", **row["arguments"]), row, arm)["ok"]
                assert grade("请补充必要信息", row, arm)["ok"] == row["allow_stop"]
                if row["allow_stop"]:
                    assert not grade("", row, arm)["ok"]
                    assert not grade(call("search_knowledge", query="取消"), row, arm)["ok"]


def test_same_question_has_same_capture_if_gold_changes():
    original = study.cases()[0]
    changed = copy.deepcopy(original)
    changed["eligible_first"] = ["unrelated"]
    changed["allow_stop"] = not changed["allow_stop"]
    changed["group"] = "different"
    assert study._capture_cases([original["query"]]) == study._capture_cases([changed["query"]])


async def test_no_export_outside_private_scratch_path():
    with pytest.raises(ValueError, match="synthetic JSON"):
        await study.export(study.replay.ROOT / "app" / "untouched.json")
