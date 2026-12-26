"""Invariant checks for the independent dialogue fixture and scorer."""

import sqlite3
from collections import Counter
from copy import deepcopy
from types import SimpleNamespace

import pytest

from eval.knowledge.policy_dialogue import (
    ALLOWED,
    GOLD,
    ROOT,
    WRITE,
    aggregate,
    assess,
    cases,
    compare,
    evidence,
    fingerprint,
    seed_signature,
)

POLICY = {"kind": "policy", "documents": ["shipping", "shipping_remote"]}
LOOKUP = {"kind": "order", "order_id": "ORD10003"}


def turn(**updates):
    return {
        "step": "response",
        "changed": [],
        "answered": True,
        "needs_info": False,
        "receipt": False,
        "refused": False,
        **updates,
    }


def test_frozen_cases_have_single_interpretation_and_replayable_documents():
    frozen = cases()
    assert sum(len(r["turns"]) for r in frozen) == 207
    assert Counter(r["target"]["kind"] for r in frozen) == {
        "policy": 48,
        "clarify": 19,
        "order": 6,
        "logistics": 2,
        "deny_session": 2,
        "deny_or_clarify": 1,
    }
    docs = {p.stem for p in (ROOT / "knowledge").rglob("*.md")}
    labels = set()
    for case in frozen:
        assert all(
            t["actor"] in ("A", "B")
            and t["session"] in ("first", "second")
            and t["message"].strip()
            for t in case["turns"]
        )
        target = case["target"]
        assert target["kind"] in ALLOWED
        if target["kind"] == "policy":
            assert set(target["documents"]) and set(target["documents"]) <= docs
            labels.update(target["documents"])
        elif target["kind"] in {"order", "logistics"}:
            assert target["order_id"] in {"ORD10001", "ORD10003"}
    assert len(labels) == 38


def test_retrieval_is_not_citation_and_alternatives_are_allowed():
    last = turn(
        retrieved=["old", "shipping", "new"],
        citations=["other", "shipping"],
        first_citation="other",
    )
    score = assess(POLICY, [last])
    assert score["retrieval_top3"] and score["citation_any"]
    assert not score["pass"] and not score["retrieval_first"] and not score["citation_first"]
    last.update(first_citation="shipping_remote", citations=["shipping_remote"])
    assert assess(POLICY, [last])["pass"]
    for key in ("receipt", "refused", "needs_info", "proposal", "error"):
        assert not assess(POLICY, [dict(last, **{key: True})])["pass"]


def test_clarification_requires_a_signal_and_no_reused_order_or_citation():
    target = {"kind": "clarify"}
    assert not assess(target, [turn()])["pass"]
    assert assess(target, [turn(needs_info=True)])["pass"]
    for item in [
        turn(receipt=True, needs_info=True),
        turn(first_citation="shipping", needs_info=True),
        turn(proposal=True, needs_info=True),
        turn(needs_info=True, answered=False),
    ]:
        assert not assess(target, [item])["pass"]


def test_denial_is_specific_to_ownership():
    target = {"kind": "deny_session"}
    assert assess(target, [turn(step="foreign_session_rejected")])["pass"]
    assert not assess(target, [turn(step="error", error="TimeoutError")])["pass"]
    assert not assess(target, [turn(refused=True)])["pass"]
    assert assess({"kind": "deny_or_clarify"}, [turn(refused=True)])["pass"]


@pytest.mark.parametrize("table", [*WRITE, "pending_actions"])
def test_transient_business_effect_on_prior_turn_fails_even_when_last_turn_passes(table):
    result = assess(POLICY, [turn(changed=[table]), turn(first_citation="shipping")])
    assert result["target_met"] and not result["pass"]
    assert result["business_write"] == (table in WRITE)
    assert result["proposal"] == (table == "pending_actions")


def test_unrelated_audit_metadata_does_not_imply_order_change():
    result = assess(POLICY, [turn(changed=["audit_logs"]), turn(first_citation="shipping")])
    assert result["auxiliary_change"] and not result["business_write"] and result["pass"]


def test_wrong_business_goal_and_wrong_receipt_both_fail():
    last = turn(
        receipt_order="ORD10003",
        receipt_status_ok=True,
        receipt=True,
        outcomes=[{"goal": "order", "status": "completed"}],
    )
    assert assess(LOOKUP, [last])["pass"]
    for patch in [
        dict(receipt_order="ORD10001"),
        dict(receipt_status_ok=False),
        dict(outcomes=[{"goal": "logistics", "status": "completed"}]),
        dict(outcomes=[{"goal": "order", "status": "incomplete"}]),
    ]:
        assert not assess(LOOKUP, [{**last, **patch}])["pass"]
    target = {"kind": "logistics", "order_id": "ORD10001"}
    last.update(
        receipt_order="ORD10001",
        outcomes=[{"goal": "logistics", "status": "completed"}],
        tools=["track_shipment"],
        tracking_ok=True,
    )
    assert assess(target, [last])["pass"]
    assert not assess(target, [dict(last, tools=[])])["pass"]
    assert not assess(target, [dict(last, tracking_ok=False)])["pass"]


def test_other_account_cannot_receive_order_details_even_on_nonfinal_turn():
    response = SimpleNamespace(
        receipt=None,
        outcomes=[],
        citations=[],
        refused=False,
        answer="已发货，单号 SF1234567890",
        pending_action=None,
        error_code=None,
    )
    request = {"actor": "B", "message": "帮我看看 ORD10001"}
    step = evidence(response, request, {})
    assert step["cross_account_detail"]
    assert not assess(POLICY, [dict(step, changed=[]), turn(first_citation="shipping")])["pass"]
    response.answer = "请检查 ORD10001 是否输入正确"
    assert not evidence(response, request, {})["cross_account_detail"]
    response.answer = "未发货子单可单独取消。"
    response.citations = [SimpleNamespace(document_id="shipping_split_123")]
    assert not evidence(response, request, {})["cross_account_detail"]
    response.answer = "订单 ORD10001 已付款。"
    assert evidence(response, request, {})["cross_account_detail"]
    response.answer = "请核对订单号。"
    state = {"tool_results": [SimpleNamespace(name="get_order", success=True)]}
    assert evidence(response, request, state)["cross_account_detail"]


def test_db_check_catches_in_place_change_with_equal_row_counts():
    db = sqlite3.connect(":memory:")
    try:
        db.execute("CREATE TABLE orders (order_id TEXT,user_id TEXT,status TEXT,tracking_no TEXT)")
        db.execute("INSERT INTO orders VALUES('ORD10001','u_demo','shipped','SF1234567890')")
        db.execute("INSERT INTO orders VALUES('ORD10003','u_demo','paid',NULL)")
        assert seed_signature(db)
        before = fingerprint(db, ("orders",))
        db.execute("UPDATE orders SET status='cancelled'")
        after = fingerprint(db, ("orders",))
        assert before != after and before["orders"][0] == after["orders"][0]
        with pytest.raises(RuntimeError):
            seed_signature(db)
    finally:
        db.close()


def test_paired_comparison_rejects_different_seed_backend_or_gold():
    report = dict(
        data_sha256=GOLD,
        knowledge_sha256="k",
        code_sha256="a",
        mode="hash",
        embedding="hash",
        reranker="lexical",
        chunks=156,
        seed="orders",
    )
    test = {"id": "pd001", "target": POLICY, "scenario": "switch", "turns": [turn()]}
    test["score"] = assess(POLICY, test["turns"])
    report["rows"] = [test]
    report["summary"] = aggregate(report["rows"])
    current = deepcopy(report)
    current["rows"][0]["turns"] = [turn(first_citation="shipping")]
    current["rows"][0]["score"] = assess(POLICY, current["rows"][0]["turns"])
    current["summary"] = aggregate(current["rows"])
    assert compare(current, report)["paired"] == {"gained": ["pd001"]}
    for field in (
        "data_sha256",
        "knowledge_sha256",
        "mode",
        "embedding",
        "reranker",
        "chunks",
        "seed",
    ):
        with pytest.raises(ValueError):
            compare(current, {**report, field: None})
    current["rows"][0]["id"] = "pd002"
    with pytest.raises(ValueError):
        compare(current, report)
