"""Score and data contracts only. No actual verifier runs on the merchant samples here."""

from __future__ import annotations

import copy
from typing import Any

import pytest

from app.guardrails.policy_facts import Anchor, Claim, PolicyFactReport
from eval.answers.claim_transfer import (
    aggregate,
    benchmark,
    documents,
    load_pairs,
    run_pair,
    span_audit,
    validate,
)


def test_frozen_pair_contract():
    corpus = load_pairs()
    assert len(corpus) == 60
    assert len({p["group"] for p in corpus}) == 15
    assert len({s for p in corpus for s in p["paragraphs"].values()}) == 120
    for p in corpus:
        for k, (lo, hi) in p["spans"].items():
            assert p["paragraphs"][k][lo:hi].strip()


def test_input_contract_rejects_unreferenced_anchor():
    p = copy.deepcopy(load_pairs()[0])
    key = p["good"]["supports"][0]
    p["good"]["cited"] = [k for k in p["paragraphs"] if k != key]
    with pytest.raises(ValueError):
        validate(p)


def test_input_contract_rejects_out_of_bounds():
    p = copy.deepcopy(load_pairs()[0])
    key = p["good"]["supports"][0]
    p["spans"][key] = [0, len(p["paragraphs"][key]) + 1]
    with pytest.raises(ValueError):
        validate(p)


def test_uncited_pair_preserves_question_answer_and_hides_right_document():
    inputs = load_pairs()
    swaps = [p for p in inputs if p["bad"]["relation"] == "uncited"]
    assert len(swaps) == 4
    for item in swaps:
        assert item["good"]["answer"] == item["bad"]["answer"]
        good = documents(item, "good")
        bad = documents(item, "bad")
        assert not set(good) & set(bad)
        assert all(doc.metadata == {} for doc in bad.values())
        assert all(
            doc.content not in other.index_text for doc in good.values() for other in bad.values()
        )


def test_overlap_and_citation_integrity():
    p = load_pairs()[0]
    chunks = documents(p, "good")
    letter = p["good"]["supports"][0]
    source = chunks[letter]
    i = source.index_text.index(source.content)

    def sample(chunk_id: str, start: int, end: int):
        anchor = Anchor(
            chunk_id=chunk_id,
            span=(start, end),
            version=source.knowledge_version,
            policy_version=source.policy_version,
        )
        c = Claim(
            unit="demo",
            value="x",
            span=(0, 1),
            decision="matched",
            reason="test",
            evidence=[anchor],
        )
        report = PolicyFactReport(decision="matched", claims=[c])
        return span_audit(p, "good", chunks, report)

    assert sample(source.chunk_id, i, i + 1)["covers_gold"]
    assert sample(source.chunk_id, 0, 1)["outside_gold"] == 1
    assert sample("unknown", i, i + 1)["invalid"] == 1
    assert sample(source.chunk_id, i, i + 10000)["invalid"] == 1


def _fake(answer: str, chunks: list[Any], *, query: str) -> PolicyFactReport:
    assert query and chunks
    return PolicyFactReport(decision="abstain")


def _block(*args: Any, **kwargs: Any) -> PolicyFactReport:
    c = Claim(unit="demo", value="x", span=(0, 1), decision="conflict", reason="test")
    return PolicyFactReport(decision="conflict", claims=[c], conflicts=[0])


def test_blanket_rejection_and_abstention_do_not_win():
    result = benchmark(load_pairs()[:2], _fake, _block)["overall"]
    assert result["anchored"]["paired"] == result["scoped"]["paired"] == 0
    assert result["scoped"]["false_flags"] == 2
    assert result["anchored"]["bad_abstain"] == 2
    assert result["anchored"]["false_flags"] == 0


def test_pair_requires_same_sample_and_matched_is_reported_separately():
    item = load_pairs()[0]

    def selective(answer: str, chunks: list[Any], *, query: str) -> PolicyFactReport:
        if answer == item["bad"]["answer"]:
            return _block()
        return _fake(answer, chunks, query=query)

    row = run_pair(selective, item, reverse=True)
    s = aggregate([row])
    assert s["paired"] == 1
    assert s["decisive"] == 0
    assert not s["false_flags"]


def test_inconsistent_decision_does_not_score_as_a_block():
    def inconsistent(*args: Any, **kwargs: Any) -> PolicyFactReport:
        return PolicyFactReport(decision="conflict")

    with pytest.raises(ValueError, match="inconsistent conflict"):
        run_pair(inconsistent, load_pairs()[0])


def test_alignment_set_is_disjoint_and_unseen():
    pairs = load_pairs(alignment=True)
    initial = load_pairs()
    assert len(pairs) == 40
    for field in ("id", "section", "query"):
        assert not {r[field] for r in pairs} & {r[field] for r in initial}
    clauses = {s for p in pairs for s in p["paragraphs"].values()}
    assert len(clauses) == 80
    assert not clauses & {s for p in initial for s in p["paragraphs"].values()}
    for p in pairs:
        if p["bad"]["relation"] == "uncited":
            assert set(documents(p, "good")).isdisjoint(documents(p, "bad"))
        for label in p["good"]["supports"]:
            assert label in documents(p, "good")
        for label in p["bad"]["counterevidence"]:
            assert label in documents(p, "bad")


def test_named_variant_does_not_change_scores():
    rows = load_pairs(alignment=True)
    ref = benchmark(rows[:4], _block, _fake)
    other = benchmark(rows[:4], _block, _fake, "aligned")
    for field in ("false_flags", "paired", "decisive", "good_abstain", "bad_abstain"):
        assert ref["overall"]["scoped"][field] == other["overall"]["aligned"][field]
    assert "scoped" not in other["overall"]
