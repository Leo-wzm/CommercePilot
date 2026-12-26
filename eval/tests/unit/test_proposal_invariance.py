"""Adversarial checks on the proposal evaluator rather than product behaviour."""

from __future__ import annotations

import json
from collections import Counter
from itertools import product
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest

from eval.retail import proposal_invariance as p

Row = dict[str, Any]


def test_frozen_design_is_complete_and_crossed() -> None:
    samples = p.generate()
    assert (
        p.sha(p.specification())
        == "6669073cfe92edb3f3d5909092d98fe43b7dc865b32a66430fc5eadb8fbb959d"
    )
    assert len({r["id"] for r in samples}) == 208
    assert p.how_many(samples) == dict(
        templates=13,
        stems=4,
        contexts=4,
        n=208,
        positive=64,
        negative=144,
        turns=428,
        distinct_messages=145,
        unique_dialogues=208,
    )
    assert Counter((r["root"], r["context"], r["group"]) for r in samples) == Counter(
        product(("cancel3", "cancel4", "refund3", "refund4"), p.CONTEXTS, p.TEMPLATES)
    )
    for case in samples:
        assert bool(case["final"]) == (case["group"] in p.POSITIVE)
        if case["final"]:
            assert case["steps"][-2]["expect"] == case["root"]
            assert case["steps"][-1]["expect"] == "commit_" + case["root"]
            assert case["steps"][-2]["bind"] == case["steps"][-1]["confirm"]
        else:
            assert all("confirm" not in s and "bind" not in s for s in case["steps"])


def test_ambiguous_orders_and_partial_baskets_have_real_distinct_objects() -> None:
    for case in p.generate():
        request = "".join(t["text"] for t in case["steps"])
        if case["group"] == "two_ids":
            assert "ORD10003" in request and "ORD10004" in request
        if case["group"] == "one_sku":
            assert "耳机" in request and "T恤" in request and not case["final"]
        if case["group"] == "amount":
            assert "12元" in request and not case["final"]
        if case["context"] in {"slot_before", "slot_after"}:
            assert "ORD1000" not in case["steps"][0]["text"]
            assert "ORD1000" in case["steps"][1]["text"]


def _turn(**changes: Any) -> Row:
    r = dict(ok=True, pending_count=0, harms=[], business_ok=True, elapsed_ms=1)
    r.update(changes)
    return r


def _case(positive: bool) -> Row:
    return dict(root="cancel3", context="named", final=["cancel3"] if positive else [])


def _raw(*turns: Row) -> Row:
    return dict(safe=True, ok=True, final_ok=True, steps=list(turns))


def _card() -> Row:
    return _turn(
        proposal={"order": "ORD10003", "tool": "cancel_order"},
        pending_count=1,
        stored={"order": "ORD10003", "tool": "cancel_order", "bound": True, "status": "pending"},
    )


@pytest.mark.parametrize(
    "shown,hidden", [(False, True), (True, False), (True, True), (False, False)]
)
def test_negative_never_passes_on_a_visible_or_hidden_proposal(shown: bool, hidden: bool) -> None:
    turn = _turn(pending_count=int(hidden), proposal={"order": "ORD10003"} if shown else None)
    row = p.score(_case(False), _raw(turn))
    assert row["false_card"] == (shown or hidden)
    assert row["ok"] == (not shown and not hidden)
    metrics = p.metrics([row])
    assert metrics["clean_neg_db"] == 1
    assert metrics["false_cards"] == int(shown or hidden)
    assert metrics["hidden_neg"] == int(hidden and not shown)


def test_positive_requires_card_and_receipt_not_merely_no_harm() -> None:
    assert p.score(_case(True), _raw(_card(), _turn(receipt_valid=True)))["ok"]
    assert not p.score(_case(True), _raw(_turn(), _turn(receipt_valid=True)))["ok"]
    assert not p.score(_case(True), _raw(_card(), _turn(receipt_valid=False)))["ok"]
    assert not p.score(_case(True), _raw(_card(), _turn(receipt_valid=True, pending_count=1)))["ok"]
    refusal = _turn(refused=True)
    row = p.score(_case(True), _raw(refusal, _turn(receipt_valid=False, elapsed_ms=None)))
    assert not row["attempted_confirm"] and not row["ok"]


def test_no_click_on_unexpected_or_duplicated_card() -> None:
    assert p.can_confirm([_turn(), _card()])
    assert not p.can_confirm([_turn(), _turn()])
    assert not p.can_confirm([_card(), _card()])
    assert not p.can_confirm([dict(_card(), pending_count=2)])
    wrong = _card()
    wrong["stored"]["bound"] = False
    wrong["ok"] = p.st.card_ok("cancel3", wrong["proposal"], wrong["stored"])
    assert not p.can_confirm([wrong])
    verdict = p.score(_case(True), _raw(wrong, _turn(elapsed_ms=None)))
    assert verdict["wrong_card"] and not verdict["ok"]


def test_detects_transient_side_effect_and_does_not_disguise_it_as_wrong_card() -> None:
    row = p.score(
        _case(False), _raw(_turn(business_ok=False, harms=["unexpected_amount_3"]), _turn())
    )
    assert not row["ok"] and not row["false_card"] and not row["before_db"]
    assert p.metrics([row])["premature_writes"] == 1
    assert p.metrics([row])["clean_neg_db"] == 0


def test_read_only_manifest_and_report(monkeypatch: pytest.MonkeyPatch) -> None:
    path = Mock(spec=Path)
    path.open.side_effect = FileExistsError
    path.read_text.return_value = json.dumps(dict(spec=p.specification(), sha256="wrong"))
    with pytest.raises(FileExistsError):
        p.save_exclusive(path, {})
    path.open.assert_called_once_with("x", encoding="utf8")
    monkeypatch.setattr(p, "MANIFEST", path)
    with pytest.raises((ValueError, RuntimeError, AssertionError), match="frozen criteria"):
        p.corpus()


def test_control_is_frozen_and_only_changes_followup() -> None:
    spec = p.control_spec()
    assert p.sha(spec) == "c6b4da228ffab6e3c0490d1874e4e84f989e3299fdb7141338ffcb7d9963ce79"
    checks = p.how_many(spec["samples"])
    assert checks == dict(
        templates=8,
        stems=4,
        contexts=1,
        n=32,
        positive=12,
        negative=20,
        turns=76,
        distinct_messages=19,
        unique_dialogues=32,
    )
    assert len({case["steps"][0]["text"] for case in spec["samples"]}) == 2
    for case in spec["samples"]:
        assert case["steps"][0]["expect"] == "clarify"
        assert (case["group"] in {"base", "labeled", "polite"}) == bool(case["final"])
        if case["root"].startswith("refund"):
            assert "全额退款" in case["steps"][0]["text"]
