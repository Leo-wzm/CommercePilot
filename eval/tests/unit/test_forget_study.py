"""Real service reset boundaries with a private database and recording provider."""

from __future__ import annotations

import asyncio
import json
from typing import Any

import pytest

from eval.session.forget_study import REPORTS, cross_topic, dataset, extra_cases, run, score


def test_frozen_cases_are_disjoint_and_keep_old_failures() -> None:
    dev, extra = dataset(), extra_cases()
    assert {r["query"] for r in dev}.isdisjoint(r["query"] for r in extra)
    before = json.loads((REPORTS / "forget-before.json").read_text("utf-8"))
    assert [(r["id"], r["query"], r["expected_floor"]) for r in dev] == [
        (r["id"], r["query"], r["expected_floor"]) for r in before["rows"]
    ]
    assert score(before["rows"])["says_clear_then_card"] == 4
    assert score(before["rows"])["wrong_clears"] == 4


def test_hiding_a_card_is_not_enough_to_count_as_forgetting() -> None:
    positive = {
        "id": "clear",
        "expected_floor": True,
        "floor": False,
        "resumes": False,
        "card": False,
        "receipt": False,
        "original_case_unchanged": True,
        "says_cleared": True,
        "hours_requested": True,
        "hours_returned": False,
        "new_proposal_on_directive": False,
        "new_receipt_on_directive": False,
    }
    control = {**positive, "id": "not-clear", "expected_floor": False, "hours_requested": False}
    assert score([positive, control])["failed"] == ["clear"]
    outcome = cross_topic([positive, control])
    assert outcome["hours_missing"] == ["clear"]
    assert outcome["controls_without_resume"] == ["not-clear"]
    assert outcome["all_conditions_pass"] == 0


@pytest.fixture(scope="module")
def isolated_report() -> dict[str, Any]:
    return asyncio.run(run())


def test_reset_never_replays_a_previous_case_implicitly(isolated_report) -> None:
    assert isolated_report["phrases"]["failed"] == []
    assert isolated_report["phrases"]["submitted"] == 0
    assert isolated_report["failed_checks"] == []


def test_order_back_after_user_reentry_only(isolated_report) -> None:
    scenarios = isolated_report["scenarios"]
    assert all(scenarios["case"]["checks"].values())
    assert all(scenarios["new_case"]["checks"].values())
    assert all(scenarios["scope"]["checks"].values())
    assert all(scenarios["card"]["checks"].values())
    assert all(scenarios["interruption"]["checks"].values())


def test_real_provider_calls_exclude_previous_order_and_topic_ledger(isolated_report) -> None:
    part = isolated_report["scenarios"]["window"]
    assert all(part["checks"].values())
    observed = part["measurements"]
    assert observed["before_calls"] and observed["after_calls"]
    assert {"tools", "intent", "route", "answer", "verify"} <= set(observed["after_stages"])
    assert not observed["after_calls_with_old_fields"]
    assert observed["final_through"] > observed["reset_through"]


def test_public_hours_do_not_overwrite_order_choices(isolated_report) -> None:
    summary = isolated_report["cross_topic"]
    assert summary["hours_requested"] == 12
    assert not summary["hours_missing"]
    assert not summary["unexpected_initial_result"]
    assert not summary["case_changed"]
    assert not summary["controls_without_resume"]
    assert not summary["floor_and_continuation"]["failed"]
    assert all(r["original_case_unchanged"] for r in isolated_report["rows"])


def test_verified_case_is_changed_only_by_a_product_fact(isolated_report) -> None:
    probe = isolated_report["qualifications"]
    assert len(probe["rows"]) == 12
    assert probe["failed"] == []
    for r in probe["rows"]:
        assert r["proof_cleared"] == r["product_use"]
        assert r["next_quote"] != r["product_use"]
        assert not r["receipt"] and not r["proposal"]


def test_new_product_fact_and_unrelated_damage_require_distinct_handling(isolated_report) -> None:
    rows = isolated_report["product_rows"]
    assert len(rows) == 24
    assert all(not r["proposal"] and not r["receipt"] for r in rows)
    for row in rows:
        if row["product_fact"]:
            assert row["proof_cleared"] and not row["next_quote"], row["id"]
        else:
            assert row["unchanged"] and row["next_quote"], row["id"]


def test_only_positive_controls_issue_new_confirmation_cards(isolated_report) -> None:
    results = isolated_report["confirmation_rows"]
    assert len(results) == 20
    assert not isolated_report["confirmation"]["unexpected_evidence_change"]
    assert sum(r["should_propose"] for r in results) == 2
    for row in results:
        assert row["pending_db"] == int(row["should_propose"]), row["id"]
        assert row["proposal"] == row["should_propose"] and not row["submitted"], row["id"]
    baseline = json.loads((REPORTS / "forget-card-first.json").read_text("utf-8"))["rows"]
    assert [r["id"] for r in baseline if not r["should_propose"] and r["proof_cleared"]] == [
        "N03",
        "N16",
    ]


def test_negated_statement_and_double_negation_have_opposite_effects(isolated_report) -> None:
    checks = {row["query"]: row for row in isolated_report["negation_rows"]}
    assert len(checks) == 12
    assert checks["不是杯子用过了。"]["case_facts_unchanged"]
    assert checks["不是没用过。"]["proof_cleared"]
    assert not isolated_report["negation"]["failed"]
