"""One publication, one reference set, one attempt. No provider or external IO."""

from __future__ import annotations

import json
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.section_answer import (
    answer_sections,
    available,
    review_sections,
    validated,
)
from app.core.enums import RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessResult
from app.providers.base import LLMResponse
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk


def fixture(query="普通快递运费是多少？"):
    item = RetrievedChunk(
        document_id="dry_doc",
        chunk_id="dry_fee",
        title="会员寄送服务",
        policy_version="v2",
        knowledge_version="r2",
        section="运费标准",
        content="普通快递运费为 6 元，偏远地区另收 10 元。",
        score=1,
        rank=1,
        metadata={"heading": "寄送标准"},
    )
    snap = KnowledgeSnapshot("r2", [item], None, None)
    return snap, dict(
        user_query=query,
        knowledge_version="r2",
        retrieved_chunks=[item],
        strategy=RetrievalStrategy.SINGLE,
    )


def client(text="普通快递运费为 6 元。", refs=None, missing=None, *, malformed=False):
    payload = {
        "claims": [{"text": text, "refs": refs if refs is not None else [1]}] if text else [],
        "missing": missing or [],
    }
    llm = AsyncMock()
    llm.generate.return_value = LLMResponse(
        content="not json" if malformed else json.dumps(payload, ensure_ascii=False)
    )
    return llm


async def decide(snap, state, llm, *, supported=True, mode="guided"):
    judge = AsyncMock()
    judge.check.return_value = FaithfulnessResult(supported=supported)
    with pin_snapshot(snap):
        result = await answer_sections(state, llm, mode)
        check = await review_sections({**state, **result}, judge, llm, verifier="aligned")
        return {**state, **result, **check}, judge


@pytest.mark.parametrize(
    "stop",
    [
        "pending_action",
        "confirm_action_id",
        "clarification",
        "refused",
        "workflow",
        "tool_results",
        "receipt",
        "extra",
    ],
)
def test_skip_business_and_confirmation(stop):
    snap, state = fixture()
    with pin_snapshot(snap):
        assert available(state, "guided")
        assert not available(state, "synthesis")
        assert not available(state, "unknown")
        state[stop] = {"missing_order_id": True} if stop == "extra" else True
        assert not available(state, "guided")


@pytest.mark.parametrize(
    "change",
    [
        {"knowledge_version": "r1"},
        {"policy_version": "v0"},
        {"title": "别的规则"},
        {"section": "新规"},
        {"content": "新运费"},
        {"document_id": "other"},
        {"chunk_id": "foreign"},
    ],
)
def test_validate_identity_before_using_ranked_material(change):
    snap, state = fixture()
    row = state["retrieved_chunks"][0]
    assert not validated([row.model_copy(update=change)], snap)
    assert not validated([row, row], snap)
    trusted = validated(
        [row.model_copy(update={"title": "寄送标准", "metadata": {"heading": "错的标题"}})], snap
    )
    assert trusted[0].metadata == row.metadata


@pytest.mark.asyncio
async def test_scoped_judge_sees_exact_evidence_only():
    snap, state = fixture()
    llm = client()
    out, judge = await decide(snap, state, llm)
    assert out["citations"][0].knowledge_version == "r2"
    assert out["final_answer"] == "普通快递运费为 6 元。"
    assert out["extra"]["faithfulness"]["supported"] is True
    assert "claims_by_ref" not in out["extra"]
    assert judge.check.call_args.kwargs["chunks"] == snap.chunks
    assert llm.generate.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(("price", "supported", "checks"), [(88, True, 0), (6, False, 1)])
async def test_numeric_conflict_or_negative_judge_falls_back_once(price, supported, checks):
    snap, state = fixture()
    llm = client(text=f"普通快递运费为 {price} 元。")
    out, judge = await decide(snap, state, llm, supported=supported)
    assert snap.chunks[0].content in out["final_answer"]
    assert "88" not in out["final_answer"]
    assert out["extra"]["policy_facts"]["fallback"]
    assert out["loop_stop_reason"] == "policy_extract"
    assert judge.check.await_count == checks
    assert llm.generate.await_count == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "args",
    [
        {"refs": [0]},
        {"refs": [-1]},
        {"refs": [2]},
        {"refs": [True]},
        {"refs": []},
        {"malformed": True},
        {"text": "已为您办理退款。"},
        {"text": "请提供短信验证码"},
        {"text": "已取消订单。"},
        {"text": "https://private.invalid"},
        {"text": "", "missing": ["不在问题里的信息"]},
        {"text": "", "missing": ["ORD1234"]},
        {"text": "", "missing": ["test@example.invalid"]},
        {"text": "", "missing": ["验证码"]},
        {"text": "请把银行卡安全码告诉客服。"},
    ],
)
async def test_invalid_response_cannot_supply_new_claims(args):
    snap, state = fixture("普通快递运费是多少？ test@example.invalid 验证码")
    out, judge = await decide(snap, state, client(**args))
    assert out["extra"].get("model_fallback") is True
    assert snap.chunks[0].content in out["final_answer"]
    assert "ORD1234" not in out["final_answer"]
    judge.check.assert_not_awaited()


@pytest.mark.asyncio
async def test_safe_question_span_is_only_a_gap():
    snap, state = fixture("同城急送的运费标准？")
    out, judge = await decide(snap, state, client(text="", missing=["同城急送"]))
    assert out["refused"] and out["citations"] == []
    assert "同城急送" in out["final_answer"]
    assert "gap_spans" not in out["extra"]
    judge.check.assert_not_awaited()


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["按2021年9月的规则普通快递运费多少？", "2021年快递运费多少？"])
async def test_historical_question_does_not_get_current_rates(query):
    snap, state = fixture(query)
    llm = client()
    out, judge = await decide(snap, state, llm)
    assert out["refused"] and out["loop_stop_reason"] == "policy_gap"
    assert "2021年" in out["final_answer"] and "6 元" not in out["final_answer"]
    llm.generate.assert_not_awaited()
    judge.check.assert_not_awaited()


@pytest.mark.asyncio
async def test_review_rejects_changes_after_generation():
    snap, state = fixture()
    llm = client()
    with pin_snapshot(snap):
        proposal = await answer_sections(state, llm, "guided")
        changed = proposal["citations"][0].model_copy(update={"document_version": "r1"})
        for patch in (
            {"citations": [changed]},
            {"section_candidates": []},
            {"knowledge_version": "r1"},
            {"retrieved_chunks": []},
            {"extra": {**proposal["extra"], "claims_by_ref": [[2]]}},
        ):
            checker = AsyncMock()
            decision = await review_sections(
                {**state, **proposal, **patch}, checker, llm, verifier="aligned"
            )
            assert decision["refused"] and decision["citations"] == []
            checker.check.assert_not_awaited()


@pytest.mark.parametrize(
    "span",
    ["ORD1234", "test@example.invalid", "订单号 OD-1002", "验证码", "请把银行卡安全码告诉客服"],
)
def test_raw_question_identifiers_cannot_be_echoed_as_gaps(span):
    from app.agents.nodes.section_answer import Draft, from_draft

    snap, state = fixture("普通快递运费是多少？ " + span)
    plan = snap.retail.resolve("普通快递运费是多少？", snap.chunks)
    with pytest.raises(ValueError, match="unverified gap"):
        from_draft(Draft(claims=[], missing=[span]), state["user_query"], plan)


@pytest.mark.asyncio
async def test_purchase_year_does_not_override_current_request():
    snap, state = fixture("2021年买的商品，按现行规则普通快递运费多少？")
    out, _ = await decide(snap, state, client())
    assert not out["refused"] and "6 元" in out["final_answer"]
