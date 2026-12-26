"""Local tests for frozen-evidence accounting. No inference or service fixtures."""

from __future__ import annotations

import hashlib
import json

import pytest

from eval.answers import answer_review as blind, grounding_summary as gs


def test_pair_metric_requires_both_members_to_be_right():
    assert gs.pair_metrics([False, True, True, True, False, False]) == {
        "pairs": 1,
        "blocked_wrong": 2,
        "blocked_true": 1,
    }
    with pytest.raises(ValueError, match="Incomplete pairs"):
        gs.pair_metrics([True])


@pytest.mark.parametrize("identifier, supported", [("x-mutated", False), ("p-mutated", True)])
def test_mismatched_pairs_fail_even_if_total_count_is_right(identifier, supported):
    pair = [{"id": "p-faithful", "supported": True}, {"id": identifier, "supported": supported}]
    with pytest.raises(ValueError, match="pair"):
        gs.validate_pairs(pair)


def test_ties_and_label_swap_use_the_published_margin_convention():
    assert gs.choice_blocks([2, -2]) == {
        "A_first": False,
        "B_first": True,
        "balanced": False,
        "cautious_reject": False,
        "require_agreement": True,
    }
    assert not any(gs.choice_blocks([0.0, 0.0]).values())
    with pytest.raises(ValueError, match="Non-finite"):
        gs.choice_blocks([float("nan"), 1.0])


def test_nli_thresholds_have_explicit_boundaries():
    assert gs.nli_blocks(dict(entailment=0.1, neutral=0.05, contradiction=0.85))["conservative"]
    assert gs.nli_blocks(dict(entailment=0.5, neutral=0.0, contradiction=0.5)) == {
        "argmax": False,
        "contradiction": True,
        "conservative": False,
        "require_support": False,
    }
    with pytest.raises(ValueError, match="distribution"):
        gs.nli_blocks(dict(entailment=0.5, neutral=0.5, contradiction=0.5))


def test_only_splits_with_json_runs_contribute_to_json_denominator():
    result = gs.pooled(
        [
            {"json": {"n_pairs": 44}, "aligned": {"n_pairs": 44}},
            {"aligned": {"n_pairs": 50, "neutral": [3, 15]}},
        ]
    )
    assert result == {"json": {"n_pairs": 44}, "aligned": {"n_pairs": 94}}


def sample():
    row = {
        "id": "one",
        "arm": "policy",
        "query": "期限呢？",
        "final": "限两天。",
        "final_refused": False,
        "final_judge": True,
        "knowledge_version": "v1",
        "final_citations": ["c1"],
        "chunks": [{"chunk_id": "c1", "knowledge_version": "v1", "content": "限一天。"}],
    }
    key = blind.identity(blind.public(row))
    item = {
        "record": 1,
        "tag": hashlib.sha256(b"one").hexdigest()[:20],
        "decision": "review",
        "conflict": False,
        "rejected": True,
        "scores": [-2.0, 1.0],
        "flip": True,
        "claims": 1,
    }
    return row, item, key


def test_review_and_swap_are_counted_once_and_refusal_is_unscored():
    source, item, key = sample()
    alerted = gs.match_answer(1, source, item, key, "A")
    refused = gs.match_answer(
        1,
        {**source, "final_refused": True, "final_judge": None},
        {"record": 1, "tag": item["tag"], "decision": "refused"},
        key,
        "B",
    )
    totals = gs.answer_counts([alerted, refused])
    assert totals["scored"] == 1
    assert totals["flips"] == totals["flips_already_in_review"] == 1
    assert totals["review_or_flip"]["alerts"] == totals["review"]["hit_A"] == 1


@pytest.mark.parametrize(
    "field, wrong",
    [
        ("record", 2),
        ("tag", "other id"),
        ("decision", "check_order"),
        ("flip", False),
        ("rejected", False),
    ],
)
def test_audit_row_corruption_fails_closed(field, wrong):
    source, item, key = sample()
    with pytest.raises(ValueError, match="mismatch"):
        gs.match_answer(1, source, {**item, field: wrong}, key, "A")


def test_assignment_alone_does_not_prove_matching_final_answer_or_evidence():
    source, item, key = sample()
    with pytest.raises(ValueError, match="Blind view"):
        gs.match_answer(1, {**source, "final": "三天"}, item, key, "A")
    source["chunks"][0]["knowledge_version"] = "v2"
    with pytest.raises(ValueError, match="citations"):
        gs.match_answer(1, source, item, key, "A")


def test_deduplication_does_not_hide_disagreement(monkeypatch):
    source, item, key = sample()
    arm2 = {**source, "arm": "bm25", "id": "two"}
    second = {
        **item,
        "record": 2,
        "tag": hashlib.sha256(b"two").hexdigest()[:20],
        "decision": "no_signal",
        "flip": False,
        "rejected": False,
        "scores": [1.0, 1.0],
    }
    review = {
        "assignments": {source["query"]: {"policy": key, "bm25": key}},
        "reviews": [{"key": key, "grade": "A"}],
        "controls": {"rows": 2},
    }
    monkeypatch.setattr(blind, "check", lambda data: data)
    with pytest.raises(ValueError, match="conflicting outcomes"):
        gs.reconcile_answers([source, arm2], {"n": 2, "rows": [item, second]}, review)


def test_frozen_aggregates_against_public_splits_and_blind_review():
    reports = gs.ROOT / "eval/reports/persistent"
    summary = json.loads((reports / "grounding-study/summary.json").read_bytes())
    baseline = json.loads((reports / "grounding-first.json").read_bytes())
    review = blind.check(json.loads((reports / "answer-review.json").read_bytes()))
    facts = summary["facts"]
    for name, group in baseline["splits"].items():
        assert facts["splits"][name]["summary"] == group["summary"]
    assert facts["frozen"]["aligned"]["n_pairs"] == 258
    assert facts["json_common_subset"]["aligned"]["n_pairs"] == 108
    assert facts["json_verification"]["parsed_rejections"] == 0
    assert facts["choice"]["flips"] == 42
    answers = summary["answers"]
    assert answers["all"]["n"] == review["controls"]["rows"] == 195
    assert answers["unique"]["n"] == review["controls"]["unique_reviews"] == 128
    assert answers["all"]["flips"] == 11
    assert answers["all"]["only_A_rejects"] == 3
    assert answers["all"]["only_B_rejects"] == 8
    assert answers["all"]["A_no_signal_with_claims"] == 26
    assert answers["all"]["A_no_signal_without_claims"] == 6
    assert answers["all"]["quote_prefix_grades"]["A"] == 0
    assert answers["all"]["review_or_flip"]["miss_A"] == 32
    assert answers["unique"]["review_or_flip"]["miss_A"] == 20
    for arm in blind.ARMS:
        assert answers["by_arm"][arm]["grades"] == gs.grades(
            [
                {"grade": next(r["grade"] for r in review["reviews"] if r["key"] == mapping[arm])}
                for mapping in review["assignments"].values()
            ]
        )
    raw = json.dumps(summary, ensure_ascii=False)
    assert not any(question in raw for question in review["assignments"])
