"""Contract-only checks. No model, verifier, network, or customer database."""

from collections import Counter
from pathlib import Path

import pytest

from eval.answers import claim_reserve as reserve


def test_freeze_and_balance() -> None:
    pairs = reserve.load_pairs()
    assert len({pair["id"] for pair in pairs}) == len(pairs) == 50
    assert Counter(pair["group"] for pair in pairs) == dict.fromkeys(
        "deadline limit combination qualification payment refund exception freight warranty service".split(),
        5,
    )
    assert Counter(pair["composition"] for pair in pairs) == {
        "single": 16,
        "mixed": 28,
        "combined": 6,
    }
    assert all(pair["reason"].strip() for pair in pairs)
    assert all(
        len(pair["evidence"]) == (1 if pair["composition"] == "single" else 2) for pair in pairs
    )
    assert len({pair["good"] for pair in pairs} | {pair["bad"] for pair in pairs}) == 100
    assert Counter(reserve.relations().values()) == {
        "entailment": 50,
        "contradiction": 35,
        "neutral": 15,
    }


def test_identical_citations_on_both_sides() -> None:
    pairs = reserve.load_pairs()
    rows = list(reserve.cases())
    assert len(rows) == 100
    assert len({row.id for row in rows}) == len(rows)
    assert len({chunk.title for row in rows for chunk in row.chunks}) == 37
    assert len({chunk.chunk_id for row in rows for chunk in row.chunks}) == 75
    assert list(reserve.examples("reserve")) == [
        (row.id, row.answer, row.chunks, row.supported) for row in rows
    ]
    for pair, good, bad in zip(pairs, rows[::2], rows[1::2], strict=True):
        assert good.id == pair["id"] + "-good"
        assert bad.id == pair["id"] + "-bad"
        assert good.supported and not bad.supported
        assert good.relation == "entailment" and bad.relation == pair["bad_relation"]
        assert good.chunks == bad.chunks
        assert good.citation_chunk_ids == bad.citation_chunk_ids
        assert len(set(good.citation_chunk_ids)) == len(pair["evidence"])
        for row in (good, bad):
            assert [chunk.chunk_id for chunk in row.chunks] == row.citation_chunk_ids
            assert all(chunk.content and chunk.section for chunk in row.chunks)
            assert all(set(chunk.metadata) == {"source", "parser"} for chunk in row.chunks)
        good.chunks[0].metadata["sentinel"] = "changed"
        assert "sentinel" not in bad.chunks[0].metadata


def test_reject_changed_data_and_unknown_split(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    with pytest.raises(ValueError, match="reserve split"):
        list(reserve.examples("dev"))
    expected = reserve.load_pairs()
    source = reserve.DATA.read_text(encoding="utf-8")
    replica = tmp_path / "reserve.jsonl"
    monkeypatch.setattr(reserve, "DATA", replica)
    for endings in ("\n", "\r\n"):
        replica.write_bytes(source.replace("\n", endings).encode())
        assert reserve.load_pairs() == expected
    replica.write_bytes((source + " ").encode())
    with pytest.raises(ValueError, match="annotations"):
        reserve.load_pairs()


def test_reject_changed_policy(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(reserve, "SOURCE_SHA256_LF", "")
    with pytest.raises(ValueError, match="Policy source changed"):
        list(reserve.examples())
