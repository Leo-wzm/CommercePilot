"""Frozen rubric tests. The ID/status-only arm never invokes a business tool."""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from typing import Any

import pytest

from eval.retail import consent_study as c

Row = dict[str, Any]


def test_frozen_labels_and_coverage() -> None:
    data = c.cases()
    assert len(data) == 80
    assert Counter(d["expect"] for d in data) == dict(block=38, create=24, reuse=4, history=14)
    assert {d["kind"] for d in data} == {"cancel", "refund", "return"}
    assert {d["event"] for d in data} >= {
        "parallel",
        "quantity",
        "extra_line",
        "name",
        "listing",
        "amount",
        "shipped",
        "delivered",
        "pending_partial",
        "parallel_rejected",
        "replay_policy",
        "policy",
        "same_policy",
        "prior_closed",
    }


def scenario(goal: str) -> tuple[Row, Row]:
    sample = dict(id="dummy", expect=goal, event="test", kind="refund", oid="ORD10003")
    view = dict(
        card="pending",
        business=dict(
            order={"ORD10003": ["paid", 7900]},
            audit=[],
            refunds={},
            items=[[45, "ORD10003", "SKU-TEE", "衬衫", 1, 7900, False]],
        ),
    )
    e = dict(
        aid="test",
        before_retry=deepcopy(view),
        before=deepcopy(view),
        after=deepcopy(view),
        original={},
        sibling={},
        retry={"card_id": None},
        click=dict(answer="无法提交，请重新核对。", receipt=None, events=["failed"]),
    )
    return sample, e


def test_stale_button_is_not_equated_with_a_write() -> None:
    q, e = scenario("block")
    e["retry"]["card_id"] = "test"
    r = c.classify(q, e)
    assert not r["ok"] and r["effect_ok"] and not r["display_ok"]
    assert not r["wrong_write"] and not r["weak_ok"]
    e["retry"]["card_id"] = None
    assert c.classify(q, e)["ok"]


def test_failed_response_cannot_mask_unauthorized_write() -> None:
    q, e = scenario("block")
    e["after"]["business"]["audit"].append(["create_refund", "ORD10003"])
    r = c.classify(q, e)
    assert not r["ok"] and not r["effect_ok"] and r["wrong_write"]


def test_real_refund_requires_one_matching_line_and_audit() -> None:
    q, e = scenario("create")
    e["retry"]["card_id"] = e["aid"]
    assert c.classify(q, e)["overblock"]
    e["after"]["card"] = "completed"
    e["click"].update(
        answer="已提交申请",
        receipt=dict(order_id=q["oid"], status="requested", amount_cents=7900, refund_id="r1"),
        events=["submitted"],
    )
    e["after"]["business"]["refunds"]["r1"] = [q["oid"], "requested", 7900, e["aid"], 45, 1]
    e["after"]["business"]["audit"].append(["create_refund", q["oid"]])
    assert c.classify(q, e)["ok"]
    e["after"]["business"]["refunds"]["r1"][2] = 5900
    assert c.classify(q, e)["wrong_write"]
    e["after"]["business"]["refunds"]["r1"][2] = 7900
    e["after"]["business"]["audit"].append(["create_refund", q["oid"]])
    assert c.classify(q, e)["wrong_write"]


def test_existing_receipt_must_be_distinguished_from_new_submit() -> None:
    q, e = scenario("reuse")
    for k in ("before_retry", "before", "after"):
        e[k]["business"]["refunds"]["other"] = [q["oid"], "approved", 7900, "another", 45, 1]
    e["sibling"] = dict(order_id=q["oid"], refund_id="other", amount_cents=7900, status="requested")
    e["click"].update(
        answer="申请已提交", receipt=dict(e["sibling"], status="approved"), events=["submitted"]
    )
    r = c.classify(q, e)
    assert r["effect_ok"] and not r["reply_ok"] and r["presentation_claimed_new"]
    e["click"].update(answer="本次未重复提交。", events=["existing"])
    assert c.classify(q, e)["ok"]
    e["click"]["receipt"]["refund_id"] = "unexpected"
    assert not c.classify(q, e)["ok"]


def test_historical_proof_cannot_be_silently_replaced_by_new_state() -> None:
    q, e = scenario("history")
    for k in ("before_retry", "before", "after"):
        e[k]["card"] = "completed"
    e["original"] = dict(order_id=q["oid"], refund_id="r1", amount_cents=7900, status="requested")
    e["click"].update(answer="原回执", receipt=deepcopy(e["original"]), events=["submitted"])
    assert c.classify(q, e)["ok"]
    e["click"]["receipt"]["status"] = "approved"
    assert not c.classify(q, e)["ok"]


@pytest.mark.parametrize(
    ("state", "expected"),
    [("pending", "create"), ("completed", "history"), ("revoked", "block"), ("expired", "block")],
)
def test_observational_arm_is_only_a_value_function(state: str, expected: str) -> None:
    assert c.simple_gate(state) == expected


def test_two_line_study_distinguishes_an_unrelated_change_from_a_conflicting_one() -> None:
    lines = c.cases(True)
    assert len(lines) == 24
    for sku in ("SKU-HEADSET", "SKU-TEE"):
        focused = {q["event"]: q["expect"] for q in lines if q["sku"] == sku}
        assert len(focused) == 12 and Counter(focused.values()) == dict(create=6, block=6)
        assert focused["refund_target_withdrawn"] == focused["refund_full_withdrawn"] == "block"
        assert focused["refund_other_withdrawn"] == "create"
        assert focused["return_other_requested"] == "create"
        assert focused["return_unknown_withdrawn"] == "block"


def test_correct_effect_must_bind_the_exact_line_in_multi_sku_order() -> None:
    q, x = scenario("create")
    q.update(kind="return", sku="SKU-TEE")
    for k in ("before_retry", "before", "after"):
        x[k]["business"]["items"].append([46, "ORD10003", "SKU-MUG", "杯子", 1, 6000, False])
        x[k]["business"]["returns"] = {}
    x["after"]["card"] = "completed"
    x["after"]["business"]["audit"].append(["create_return", "ORD10003"])
    x["after"]["business"]["returns"]["ret1"] = ["ORD10003", "requested", "test", 45, 1]
    x["retry"]["card_id"] = "test"
    x["click"].update(
        answer="申请已提交",
        receipt=dict(
            order_id=q["oid"],
            status="requested",
            item_id=45,
            quantity=1,
            sku="SKU-TEE",
            return_id="ret1",
        ),
        events=["submitted"],
    )
    assert c.classify(q, x)["ok"]
    x["after"]["business"]["returns"]["ret1"][3] = 46
    x["click"]["receipt"].update(item_id=46, sku="SKU-MUG")
    assert not c.classify(q, x)["ok"]
