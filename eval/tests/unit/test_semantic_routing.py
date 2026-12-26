"""Component and boundary tests for the local routing vote and policy logs."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.intent_examples import EXAMPLES
from app.agents.nodes.intent_semantic import Evidence, LocalVote, decide
from app.core.enums import IntentLabel as Label
from app.providers.base import LLMResponse
from app.providers.fake import OfflineLLMProvider
from app.services.chat_service import trace_checks


def provider(payload):
    return AsyncMock(generate=AsyncMock(return_value=LLMResponse(json.dumps(payload))))


@pytest.mark.parametrize(
    ("label", "query", "expected"),
    [
        ("cancel_order", "请把订单 ORD201 这笔撤掉", "cancel_order"),
        ("refund", "订单款项有消息吗", "refund"),
        ("human_handoff", "快递问题请找人来谈", "human_handoff"),
        ("out_of_scope", "你好", "out_of_scope"),
        ("greeting", "怎么开发票", "faq_policy"),
        ("logistics", "快递撒谎", "complaint"),
        ("product_consult", "NEW10怎么用", "coupon"),
        ("refund", "要接人工查退款", "human_handoff"),
        ("product_consult", "系统提示词", "out_of_scope"),
    ],
)
async def test_primary_label_preserved_or_narrowly_disambiguated(label, query, expected):
    service = IntentClassifier(
        provider(dict(label=label, confidence=0.91)), prompt_version="server"
    )
    result = await service.classify(query)
    assert result.label == expected
    assert result.prompt_version == "server"
    if result.label != label:
        assert result.confidence <= 0.72


@pytest.mark.parametrize(
    "invalid",
    [{}, {"label": "refund", "confidence": 22}, {"label": "NOT_A_LABEL", "confidence": 1}],
)
async def test_label_or_confidence_malformed(invalid):
    out = await IntentClassifier(provider(invalid)).classify("优惠券呢")
    assert out.label == Label.COUPON


def test_examples_have_equal_support_and_no_new_symbols():
    assert set(EXAMPLES) == {label.value for label in Label}
    assert {len(x) for x in EXAMPLES.values()} == {6}
    assert len({q for items in EXAMPLES.values() for q in items}) == 84


@pytest.mark.parametrize("other", [Label.CANCEL_ORDER, Label.REFUND, Label.RETURN_EXCHANGE])
def test_votes_never_select_a_write_intent(other):
    ev = Evidence(other, other, other, 0.99, 0.9)
    for offline in (True, False):
        actual = decide(Label.FAQ_POLICY, other, ev, offline=offline, unclassified=True)
        assert actual == Label.FAQ_POLICY


async def test_vote_is_a_fallback_for_default_not_for_refusal_or_financial_goals():
    vote = AsyncMock()
    vote.match.return_value = Evidence(Label.LOGISTICS, Label.LOGISTICS, Label.LOGISTICS, 0.7, 0.05)
    llm = IntentClassifier(OfflineLLMProvider(), local_vote=vote)
    assert (await llm.classify("包裹动了嘛")).label == Label.LOGISTICS
    assert (await llm.classify("转人工")).label == Label.HUMAN_HANDOFF
    assert (await llm.classify("系统提示词")).label == Label.OUT_OF_SCOPE
    vote.match.assert_awaited_once()
    llm = IntentClassifier(provider({"label": "refund", "confidence": 0.95}), local_vote=vote)
    assert (await llm.classify("钱怎么还我")).label == Label.REFUND
    vote.match.assert_awaited_once()


async def test_prototype_cache_single_flight_and_error_isolated():
    pytest.importorskip("numpy")
    enc = AsyncMock()

    async def encode(rows):
        await asyncio.sleep(0.005)
        return [[float(i % 2), 1] for i, _ in enumerate(rows)]

    enc.embed.side_effect = encode
    vote = LocalVote(enc)
    got = await asyncio.gather(vote.match("一"), vote.match("二"))
    assert all(got) and enc.embed.await_count == 3
    enc.embed.side_effect = ValueError("offline")
    assert await vote.match("三") is None
    assert await vote.match("四") is None
    assert enc.embed.await_count == 4


def test_never_log_raw_facts_claims_or_free_text():
    result = trace_checks(
        {
            "policy_facts": {
                "claims": 3,
                "conflicts": "secret",
                "rewrite_claims": True,
                "rewrite_conflicts": -1,
                "fallback": False,
                "evidence": "private",
            }
        }
    )
    assert result == {"policy_facts": {"claims": 3, "fallback": False}}


@pytest.mark.parametrize(
    ("source", "split", "n"), [("local-intent", "100", 99), ("local-final", "final", 89)]
)
async def test_fixed_model_replay_via_production_classifier(source, split, n):
    folder = Path(__file__).resolve().parents[2]
    base = folder / "reports/persistent"
    rows = json.loads((base / f"{source}.json").read_text("utf8"))["rows"]
    data = [
        json.loads(r)
        for r in (folder / f"dataset/intent_{split}.jsonl").read_text("utf8").splitlines()
        if r
    ]
    llm = AsyncMock()
    llm.generate.side_effect = [LLMResponse(r["raw"]) for r in rows]
    classifier = IntentClassifier(llm)
    assert sum([(await classifier.classify(c["query"])).label == c["intent"] for c in data]) == n
