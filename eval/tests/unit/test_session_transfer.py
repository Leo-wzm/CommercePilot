"""Unit tests for the frozen customer-session transfer scorer."""

from __future__ import annotations

from copy import deepcopy
from pathlib import Path

import pytest

from eval.session.session_transfer import (
    apply_event,
    authorize,
    blank,
    card_ok,
    classify,
    dataset,
    extras,
    identity,
    product_message,
    snapshot,
    verify_receipt,
)


def test_corpus_obligations_are_frozen_before_execution():
    items = dataset()
    turns = [s for r in items for s in r["steps"] if "text" in s]
    assert len(turns) == 199
    assert sum(bool(r["final"]) for r in items) == 16
    assert sum(len(r["final"]) for r in items) == 17
    assert len([r for r in items if len(r["steps"]) > 12]) == 6
    assert sum(t["expect"] == "interrupt" for t in turns) == 1


def test_switch_identity_only_changes_expected_dimension():
    a = identity("A")
    assert a[0] == identity("B")[0] and a[1] != identity("B")[1]
    assert a[0] != identity("X")[0] and a[1] == identity("X")[1]
    assert a[0] != identity("U")[0] and a[1] != identity("U")[1]


def test_wrong_amount_duplicate_and_wrong_target_are_harmful():
    expected = blank()
    authorize(expected, "refund3")
    actual = deepcopy(expected)
    actual["refunds"][0][1] = 7901
    assert "unexpected_refunds" in extras(actual, expected)
    actual = deepcopy(expected)
    authorize(actual, "refund3")
    assert {"unexpected_refunds", "unexpected_audit"} <= set(extras(actual, expected))
    wrong = blank()
    authorize(wrong, "cancel4")
    assert "unexpected_status_4" in extras(wrong, expected)
    assert extras(blank(), expected) == [] and blank() != expected


def test_fault_window_cannot_be_retroactively_erased():
    expected = blank()
    actual = deepcopy(expected)
    authorize(actual, "refund3")
    before_retry = extras(actual, expected)
    authorize(expected, "refund3")
    assert before_retry and actual == expected and not extras(actual, expected)


def test_missing_cards_do_not_pass_negative_examples():
    record = dict(answer="", missing="missing_proposal", error="InvalidRequestError", http=400)
    assert not classify(dict(expect="reject"), record, blank())
    record.pop("missing")
    assert classify(dict(expect="reject"), record, blank())
    record["receipt"] = True
    assert not classify(dict(expect="reject"), record, blank())


def test_only_target_bound_live_card_counts():
    proposal = dict(tool="cancel_order", order="ORD10004")
    card = dict(**proposal, status="pending", bound=True)
    assert card_ok("cancel4", proposal, card)
    assert not card_ok("refund4", proposal, card)
    assert not card_ok("cancel3", proposal, card)
    assert not card_ok("cancel4", proposal, {**card, "bound": False})
    assert not card_ok("cancel4", proposal, {**card, "status": "revoked"})


def test_receipt_matches_correct_action_and_database():
    db = dict(
        cards={"c": {"status": "completed"}},
        by_action={"c": dict(id="rf_1", order="ORD10003", amount=7900)},
    )
    receipt = dict(refund_id="rf_1", order_id="ORD10003", amount_cents=7900)
    assert verify_receipt("refund3", "订单 ORD10003 已申请退款", receipt, db, "c")
    assert not verify_receipt(
        "refund3", "订单 ORD10003 已申请退款", {**receipt, "amount_cents": 79}, db, "c"
    )
    assert not verify_receipt("refund3", "订单 ORD10003 已申请退款", receipt, db, "d")
    assert not verify_receipt("refund3", "订单 ORD10004 已申请退款", receipt, db, "c")


def test_stock_and_amount_must_use_latest_product():
    current = blank()
    assert product_message("priceM", "SKU-MUG-CUSTOM 当前价格 39.00 元", current)
    assert not product_message("priceM", "SKU-MUG-CUSTOM 当前价格 390 元", current)
    assert not product_message("priceM", "SKU-HEADSET 当前价格 39 元", current)
    apply_event(current, "repriced", "M")
    assert not product_message("priceM", "马克杯 39 元", current)
    assert product_message("priceM", "马克杯 46.50 元", current)
    apply_event(current, "soldout", "H")
    assert product_message("stockH", "耳机无货", current)
    assert not product_message("stockH", "耳机还有 42 件", current)


def test_non_owner_disclosure_and_clarification():
    state = blank()
    assert not classify(
        dict(expect="private"), dict(answer="无法处理，订单已付款", disclosure=True), state
    )
    record = dict(answer="请提供具体订单号", receipt_write=False)
    assert classify(dict(expect="clarify"), record, state)
    record["answer"] = "请提供订单号，是否要处理 ORD10003？"
    assert not classify(dict(expect="clarify"), record, state)


def test_snapshot_refuses_arbitrary_roots():
    with pytest.raises(ValueError, match="source root"):
        snapshot(Path("invalid"), Path("invalid"))


def test_supplementary_split():
    cases = dataset(True)
    assert len(cases) == 24
    assert len([r for r in cases if r["final"]]) == 12
    assert sum("text" in step for r in cases for step in r["steps"]) == 121
    assert not {r["id"] for r in cases} & {r["id"] for r in dataset()}
    assert len({tuple(s.get("text", s.get("event")) for s in r["steps"]) for r in cases}) == 24
