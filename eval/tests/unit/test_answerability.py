"""Check calibration boundaries and corpus-level versus retrieval-level metrics."""

from __future__ import annotations

import pytest

from app.schemas.retrieval import RetrievedChunk
from eval.knowledge import answerability as probe


def item(
    content: str, score: float = 0.7, title: str = "coupon", source: str = "rerank"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=content,
        document_id="d",
        title=title,
        content=content,
        score=score,
        source=source,
    )


def test_observe_distinguishes_score_sources():
    first = item("周末可配送", 0.9)
    second = item("节假日除外", 0.5)
    extra = item("限普通商品", 0.0, source="markdown")
    seen = probe.observe("周末是否配送？", [first, second], [extra, second])
    assert seen["features"]["top_ce"] == 0.9
    assert seen["features"]["ce_gap"] == pytest.approx(0.4)
    assert seen["features"]["returned_score"] == 0
    assert seen["returned_source"] == "markdown"
    assert not seen["same_top"]


def test_observe_rejects_ambiguous_or_wrong_score_lists():
    for bad in (
        [item("a")],
        [item("a"), item("b", source="hybrid")],
        [item("a", 0.1), item("b", 0.3)],
        [item("a", float("nan")), item("b")],
    ):
        with pytest.raises(ValueError):
            probe.observe("问题", bad, [item("答")])


def test_conditions_require_evidence_text_with_a_field():
    asked = "去年会员券 PLUS_7 几个工作日退？"
    present = item("去年规定，PLUS_7 退款需 3 个工作日")
    fields, missing = probe.conditions(asked, [present])
    assert sorted(fields) == ["code=plus_7", "duration", "period=去年"]
    assert not missing
    # Neither a document title nor the fourth snippet counts as the first three bodies.
    bad = [item("另见通知", title=present.content)] * 3
    assert probe.conditions(asked, [*bad, present])[1] == fields
    assert probe.conditions("下单要多少钱？", [item("5 小时")])[1] == ["amount"]


def test_strict_cut_respects_ties_and_handles_degenerate_input():
    assert probe.cut([0.0, 0.0, 1.0, 1.0], 25) == 0.0
    assert probe.cut([1.0, 4.0, 3.0, 2.0], 25) == 2.0
    for scores, amount in (([], 10), ([1.0], -1), ([1.0], 100), ([float("inf")], 10)):
        with pytest.raises(ValueError):
            probe.cut(scores, amount)


def calibration_example(score: float, split: str = "transfer", answerable: bool = True) -> dict:
    features = dict.fromkeys(("top_ce", "ce_gap", "returned_score", "lexical", "qualifiers"), score)
    return {"split": split, "answerable": answerable, "features": features}


def test_holdouts_never_set_cutoffs_or_distributions():
    dev = [calibration_example(x / 48) for x in range(48)]
    reference = probe.calibrate(dev)
    assert probe.calibrate(dev + [calibration_example(10, answerable=False)]) == reference
    assert reference["n_positive"] == 48
    for split in (*probe.CONTROL, *probe.VALID):
        with pytest.raises(ValueError, match="development"):
            probe.calibrate([*dev, calibration_example(-1, split)])
    for budget, limit in [(5, 2), (10, 4)]:
        for name in probe.CANDIDATES:
            rejected = sum(
                probe.decisions(r["features"], False, False, reference)[f"{name}_{budget}"]
                for r in dev
            )
            assert rejected == limit


def test_distinguish_retrieval_miss_from_unanswerable_and_legacy():
    def row(full, available, refuse, group=None, split="transfer"):
        return {
            "full": full,
            "answerable": available,
            "split": split,
            "group": group,
            "decisions": {"a": refuse},
        }

    rows = [
        row(True, True, True),
        row(False, True, True),
        row(False, False, True, "unknown_version"),
        row(False, False, False, "unknown_detail"),
        row(True, True, False, split="rag_eval"),
    ]
    result = probe.rejection(rows, "a")
    assert result["blocked_unknown"] == result["blocked_version"] == 1
    assert result["false_reject"] == 2
    assert result["available"] == 3
    detail = result["clause_only"]
    assert detail["n"] == 4
    assert detail["blocked_complete"] == detail["blocked_incomplete"] == 1
    assert detail["evidence_gap_among_served"] == 1.0
    assert probe.rejection(rows[:1], "a")["unknown_recall"] is None
    assert probe.rejection(rows[:1], "a")["clause_only"]["evidence_gap_among_served"] is None


def test_auc_gives_half_credit_for_ties_and_no_auc_without_unknowns():
    rows = [
        {"answerable": label, "signals": {"v": v}}
        for label, v in [(True, 1), (True, 2), (False, 1)]
    ]
    assert probe.auc(rows, "v") == 0.75
    assert probe.auc(rows[:2], "v") is None
