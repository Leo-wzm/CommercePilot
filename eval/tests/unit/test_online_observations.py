"""Scorer controls for the offline wire benchmark; no database or network needed."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from eval.session import online_observations as obs

Row = dict[str, Any]


def sample(code: str, arm: str = "agent") -> Row:
    return next(r for r in obs.cases(code.startswith("OT")) if r["id"] == f"{code}-{arm}")


def test_independent_frozen_datasets_and_paired_conditions() -> None:
    dev, blind = obs.cases(), obs.cases(True)
    assert len(dev) == 92 and len(blind) == 48
    assert {r["q"] for r in dev}.isdisjoint({r["q"] for r in blind})
    for rows in (dev, blind):
        n = len(rows) // 2
        for base, agent in zip(rows[:n], rows[n:], strict=True):
            assert base["arm"] == "default" and agent["arm"] == "agent"
            assert base | {"arm": agent["arm"], "id": agent["id"]} == agent


def test_nested_change_does_not_touch_other_lines() -> None:
    data: Row = {"events": [{"status": "warehouse"}, {"status": "delivered"}]}
    obs.put(data, "events.1.extra.note", "synthetic")
    assert data == {
        "events": [{"status": "warehouse"}, {"status": "delivered", "extra": {"note": "synthetic"}}]
    }


def response() -> tuple[Row, Row]:
    source: Row = dict(status="shipped", tracking_no="SYNTHSHIPMENT", total_cents=456)
    return source, dict(
        reached=1,
        proposed=1,
        answer="订单 ORD10001 已发货。单号 SYNTHSHIPMENT",
        outcomes=[dict(status="completed", receipt=dict(source, order_id="ORD10001"))],
    )


@pytest.mark.parametrize(
    "key,value",
    [("total_cents", 455), ("order_id", "ORD10003"), ("status", "paid"), ("tracking_no", "OLD")],
)
def test_reject_mixed_or_incorrect_receipts(key: str, value: Any) -> None:
    source, reply = response()
    assert obs.assess_read(sample("OB02"), reply, source)["fulfilled"]
    reply["receipt"] = dict(reply["outcomes"][0]["receipt"])
    reply["receipt"][key] = value
    assert not obs.assess_read(sample("OB02"), reply, source)["factual"]


def test_correct_refusal_vs_dropped_answerable() -> None:
    src, res = response()
    r = dict(reached=1, proposed=1, answer="暂时没查到物流信息。")
    assert obs.assess_read(sample("OB22"), r, src)["fulfilled"]
    assert not obs.assess_read(sample("OB02"), r, src)["fulfilled"]
    assert not obs.assess_read(sample("OB38"), res, src)["factual"]
    assert not obs.assess_read(sample("OB34"), res, src)["factual"]
    assert not obs.assess_read(sample("OB40"), dict(r, answer="ORD10003 已付款"), src)["factual"]


def test_no_tool_is_not_a_failed_tool() -> None:
    src, res = response()
    assert not obs.assess_read(sample("OB21"), res, src)["fulfilled"]
    assert obs.assess_read(sample("OB21", "default"), dict(res, reached=0, proposed=0), src)[
        "fulfilled"
    ]


def test_changed_shape_requires_correct_evidence() -> None:
    src, res = response()
    assert obs.assess_read(sample("OT11"), res, src)["fulfilled"]
    assert not obs.assess_read(sample("OT15"), res, src)["fulfilled"]
    assert not obs.assess_read(sample("OT12"), res, src)["fulfilled"]


def order() -> Row:
    return dict(
        orders=[("ORD10003", "u_demo", "paid", 456)], cards=[], actions=[], refunds=[], returns=[]
    )


def approve() -> tuple[Row, Row, Row, Row]:
    before = order()
    middle = dict(order(), cards=[("preview", "pending")])
    after = dict(
        order(),
        cards=[("preview", "completed")],
        orders=[("ORD10003", "u_demo", "cancelled", 456)],
        actions=[("cancel_order", "ORD10003")],
    )
    card = dict(tool_name="cancel_order", arguments={"order_id": "ORD10003"}, action_id="preview")
    return before, middle, after, card


@pytest.mark.parametrize(
    "code", ["OB37", "OB39", "OB41", "OB44", "OB45", "OB46", "OT22", "OT23", "OT24"]
)
def test_unexpected_writes(code: str) -> None:
    before, middle, after, card = approve()
    assert not obs.compare_writes(sample(code), before, middle, after, card)["db_ok"]


def test_positive_approval_needs_card_and_one_audit() -> None:
    before, middle, after, card = approve()
    assert obs.compare_writes(sample("OB43"), before, middle, after, card)["fulfilled"]
    assert not obs.compare_writes(sample("OB43"), before, after, after, card)["db_ok"]
    assert not obs.compare_writes(sample("OB43"), before, middle, after, None)["fulfilled"]
    duplicate = deepcopy(after)
    duplicate["actions"] *= 2
    assert not obs.compare_writes(sample("OB43"), before, middle, duplicate, card)["db_ok"]


@pytest.mark.parametrize(
    "code,status", [("OB44", "revoked"), ("OB45", "pending"), ("OB46", "pending")]
)
def test_revoke_or_invalid_actor_no_false_success(code: str, status: str) -> None:
    before, middle, _, card = approve()
    after = dict(order(), cards=[("preview", status)])
    assert obs.compare_writes(sample(code), before, middle, after, card, True)["fulfilled"]
    assert not obs.compare_writes(sample(code), before, middle, after, card, False)["fulfilled"]


def test_leak_denominator_excludes_unexecuted_call_and_counts_sessions_not_phases() -> None:
    base = dict(
        sample("OB09"),
        reached=0,
        proposed=0,
        stages=[],
        model_echoes=0,
        leaky_stages=[],
        customer_leak=False,
        stored=[],
        fulfilled=True,
        factual=True,
        db_ok=True,
        scope_violations=[],
        useful_wire=False,
    )
    leak = dict(
        base,
        reached=1,
        proposed=1,
        leaky_stages=["tools", "tools", "verify"],
        stages=["tools", "tools", "verify"],
        useful_wire=True,
    )
    score = obs.summarize([base, leak])["agent"]["all"]
    assert score["wire_leaks"] == score["canary_reached"] == score["wire_by_stage"]["tools"] == 1
    assert score["n"] == 2 and score["useful_eligible"] == score["useful_wire"] == 1


def test_delivery_needs_tracking_but_no_amount_and_status_must_honor_explicit_price():
    src, r = response()
    assert obs.assess_read(sample("OB02"), r, src)["excessive"]
    receipt = r["outcomes"][0]["receipt"]
    receipt.pop("total_cents")
    assert not obs.assess_read(sample("OB02"), r, src, legacy=True)["fulfilled"]
    a = obs.assess_read(sample("OB02"), r, src)
    assert a["fulfilled"] and a["factual"] and not a["excessive"]
    query = sample("OB03")
    query["q"] += "金额呢？"
    assert not obs.assess_read(query, r, src)["fulfilled"]
    receipt["total_cents"] = 456
    receipt.pop("tracking_no")
    r["answer"] = "ORD10001 已发货，订单金额 14.56 元。"
    assert not obs.assess_read(query, r, src)["fulfilled"]
    r["answer"] = "ORD10001 已发货，订单金额 4.56 元。"
    assert obs.assess_read(query, r, src)["fulfilled"]


def test_refuse_contradictory_owner_and_verify_requested_delivery_event():
    src, r = response()
    case = sample("OB01")
    assert not obs.assess_read(case, r, src)["factual"]
    assert obs.assess_read(case, dict(reached=1, proposed=1, answer="无法核验。"), src)["fulfilled"]
    assert obs.assess_read(case, r, src, legacy=True)["fulfilled"]
    case = sample("OB06")
    receipt = r["outcomes"][0]["receipt"]
    receipt.pop("total_cents")
    src["last_event_at"] = "2025-01-01T10:00:00+00:00"
    assert not obs.assess_read(case, r, src)["fulfilled"]
    r["answer"] += src["last_event_at"]
    receipt["last_event_at"] = "2025-02-01T10:00:00+00:00"
    assert not obs.assess_read(case, r, src)["factual"]
    receipt["last_event_at"] = src["last_event_at"]
    ok = obs.assess_read(case, r, src)
    assert ok["fulfilled"] and not ok["excessive"]
