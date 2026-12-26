"""Contract tests for the deployed selector, budget and offline policy scorecard."""

from __future__ import annotations

import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.retrieval.evidence import policy_bundle, policy_depth
from app.retrieval.snapshots import KnowledgeSnapshot, current_snapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk
from eval.knowledge.retrieval_study import (
    SPLITS,
    compare,
    one_per_document,
    read_cases,
    run,
    score,
    summarize,
    validate_cases,
)


def chunk(
    key: str, section: str, body: str, doc: str = "policy", version: str = "v1"
) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=key,
        document_id=f"{doc}_xyz",
        section=section,
        content=body,
        title=doc,
        score=0.4,
        knowledge_version=version,
    )


def snapshot(*chunks: RetrievedChunk, version: str = "v1") -> KnowledgeSnapshot:
    return KnowledgeSnapshot(version, list(chunks), MagicMock(), MagicMock())


def test_sale_rule_binds_both_promotion_and_code():
    default = chunk("a", "普通券 BUY20", "不与品类券叠加")
    other = chunk("b", "秒杀", "仅限 BUY200，其他券不可用。", "sale")
    special = chunk("c", "秒杀", "不可使用 BUY20。", "sale")
    with pin_snapshot(snapshot(default, other, special)):
        assert policy_bundle("秒杀能用 ｂｕｙ２０ 吗", [default])[0] == special
        assert policy_bundle("不是秒杀，BUY20 满多少可用", [other, default]) == [other, default]
        assert policy_bundle("查 BUY20X", [other]) == [other]
        assert policy_bundle("平时 BUY20 满多少可用", [other])[0] == default
        assert policy_bundle("别的秒杀券 BUY200", [default])[0] == other


def test_code_pair_prefers_joint_evidence_and_keeps_same_document():
    primary = chunk("a", "普通券 BUY20", "满 300 减 20")
    shipping = chunk("b", "包邮券 MAIL0", "仅抵基础运费")
    joint = chunk("c", "会员权益", "STORE_SHIP 与 BUY20 可同单使用。", "member")
    with pin_snapshot(snapshot(primary, shipping, joint)):
        assert policy_bundle("store_ship 与 BUY20 搭配？", [shipping, primary])[0] == joint
        assert policy_bundle("BUY20 可以和包邮券同用吗", [primary]) == [primary, shipping]
        assert policy_bundle("BUY20、MAIL0 一起用？", [shipping, primary]) == [shipping, primary]


def test_returns_are_not_forced_to_a_generic_rule():
    generic = chunk("a", "7 天无理由退货", "签收时计算。")
    custom = chunk("b", "定制", "定制品不适用。")
    with pin_snapshot(snapshot(generic, custom)):
        assert policy_bundle("刻字能无理由退货吗", [custom, generic, custom]) == [custom, generic]
        assert policy_bundle("普通商品无理由退货", [generic]) == [generic]


def test_pinned_versions_do_not_leak_when_requests_overlap():
    a = chunk("a", "新客券 NEW10", "规则甲")
    b = chunk("b", "新客券 NEW10", "规则乙", version="v2")

    async def read(one: RetrievedChunk) -> list[RetrievedChunk]:
        with pin_snapshot(snapshot(one, version=one.knowledge_version or "")):
            await asyncio.sleep(0)
            return policy_bundle("new10", [b, a])

    async def both():
        return await asyncio.gather(read(a), read(b))

    assert asyncio.run(both()) == [[a], [b]]
    assert current_snapshot() is None
    assert policy_bundle("new10", []) == []


def test_keep_banner_only_on_version_request_and_bound_output():
    banner = chunk("v", "规则", "政策版本：2026-12-v1")
    rules = [chunk(str(i), "政策", f"第{i}条") for i in range(8)]
    assert policy_bundle("规定是什么", [banner, *rules]) == rules[:6]
    assert policy_bundle("什么版本", [banner, *rules])[0] == banner


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("普通退货运费谁出？", 3),
        ("普通商品，签收几天内能退？", 3),
        ("哪天能退，手续费谁出？", 8),
        ("支持几期？运费多少？", 8),
        ("满多少包邮哪些省例外", 8),
        ("费用和时效分别怎么算", 8),
    ],
)
def test_budget_for_independent_questions(query, expected):
    assert policy_depth(query, simple=3, expanded=8) == expected
    assert policy_depth(query, simple=5, expanded=4) == 5


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("variant", "expected_k", "calls"), [(None, 8, 1), ("提炼后的一个问题", 3, 2)]
)
async def test_node_uses_resolved_query_without_multiplying_rewrite_cost(
    variant, expected_k, calls
):
    query = "衣服能退吗？运费谁出？"
    retriever, reranker, rewriter, self_rag = AsyncMock(), AsyncMock(), AsyncMock(), AsyncMock()
    item = chunk("c", "有效期", "仅限当月。")
    retriever.retrieve.return_value = [item]
    reranker.rerank.return_value = [item]
    rewriter.rewrite.return_value = [variant or query]
    result = await retrieval_node(
        {"resolved_query": query, "user_query": "那怎么处理", "strategy": RetrievalStrategy.SINGLE},
        retriever=retriever,
        reranker=reranker,
        rewriter=rewriter,
        self_rag=self_rag,
        settings=Settings(retrieval_top_k_simple=3, retrieval_top_k_complex=8, rerank_top_n=5),
    )
    assert result["retrieved_chunks"] == [item]
    assert retriever.retrieve.await_count == calls
    assert all(c.kwargs["top_k"] == expected_k for c in retriever.retrieve.await_args_list)
    reranker.rerank.assert_awaited_once_with(query, [item], top_n=5)
    self_rag.retrieve.assert_not_awaited()


def test_clause_score_does_not_award_a_whole_document_or_duplicate():
    a, b = chunk("a", "运费", "邮费 10 元"), chunk("b", "期限", "签收后 3 天内")
    row = {"id": "one", "group": "同文多条", "required": ["policy#运费", "policy#期限"]}
    validate_cases([row], [a, b])
    assert score(row, [a, a, a, b], 0, 0)["r3"] == 0.5
    assert score(row, [a, b], 0, 0)["complete3"] == 1
    assert score({"group": "document", "required": ["policy"]}, [a], 0, 0)["complete3"] == 1
    assert one_per_document("q", [a, b]) == [a]
    with pytest.raises(ValueError, match="Invalid reference"):
        validate_cases([row], [a])
    with pytest.raises(ValueError, match="Invalid distractor"):
        validate_cases([{**row, "distractor": "policy#运费"}], [a, b])


def test_paired_metrics_record_gains_and_losses():
    a, b = chunk("a", "运费", "邮费 10 元"), chunk("b", "期限", "签收后 3 天内")
    rows = []
    for key, first, second in [("q1", a, b), ("q2", b, a)]:
        row = {"id": key, "group": "例外", "required": ["policy#运费"], "distractor": "policy#期限"}
        rows.append(
            {
                **row,
                "arms": {"before": score(row, [first], 1, 0), "after": score(row, [second], 2, 3)},
            }
        )
    assert compare(rows, "before", "after")["complete3"] == {
        "better": ["q2"],
        "worse": ["q1"],
        "tied": 0,
    }
    assert summarize(rows)["after"]["distractor_first"] == 1


def test_manual_splits_are_disjoint_and_balanced():
    rows = [r for split in SPLITS for r in read_cases(split)]
    assert len(rows) == len({r["query"] for r in rows}) == len({r["id"] for r in rows}) == 129
    for split in ("dev", "holdout"):
        items = read_cases(split)
        assert len(items) == 32
        assert sum(len(r["required"]) == 2 for r in items) == 16
        assert sum(bool(r["distractor"]) for r in items) == 12


@pytest.mark.asyncio
async def test_evaluator_rejects_unisolated_execution(monkeypatch):
    monkeypatch.delenv("ISOLATED_BENCHMARK", raising=False)
    with pytest.raises(RuntimeError, match="compose.verify"):
        await run("dev")


def _warranty(key, text, *, section="范围", version="v1", doc="standard"):
    item = chunk(key, section, text, doc=doc, version=version)
    item.metadata["heading"] = "保修政策"
    return item


@pytest.mark.parametrize(
    "query,word",
    [
        ("耳机进水了，能不能保修？", "进液"),
        ("我的设备不小心掉进水里，还能走保修吗？", "进液"),
        ("进了水还能质保吗", "进水"),
        ("手机摔坏了能不能保修", "摔损"),
        ("私自拆过还有保修吗", "私拆"),
        ("私自改装影响保修吗", "非授权改装"),
    ],
)
def test_recover_the_requested_scope_without_overwriting_the_policy(query, word):
    period = _warranty("p", "自签收起有效期十二个月。", section="期限")
    scope = _warranty("s", f"{word}按最新扩展条款在保。")
    other = chunk("x", "期限", "电池以循环次数为准。")
    with pin_snapshot(snapshot(period, scope, other)):
        assert policy_bundle(query, [other, period, period]) == [scope, other, period]
        assert policy_bundle(query, [scope, other, period]) == [scope, other, period]
    new_period = _warranty("p2", "自签收起有效期两个月。", section="期限", version="v2")
    revised = _warranty("s2", f"{word}不在保修范围。", version="v2")
    with pin_snapshot(snapshot(new_period, revised, version="v2")):
        assert policy_bundle(query, [period, new_period]) == [revised, new_period]
        assert not policy_bundle(query, [period])


def test_scope_reuses_verified_rerank_hit_and_does_not_trust_foreign_text():
    period = _warranty("p", "自签收起有效期十二个月。", section="期限")
    scope = _warranty("s", "进液不在保。")
    hit = scope.model_copy(
        update={"title": "保修政策", "rank": 2, "source": "rerank", "score": 0.92}
    )
    fake = hit.model_copy(update={"content": "进液可以免费维修。"})
    with pin_snapshot(snapshot(period, scope)):
        ranked = policy_bundle("进水能保修吗", [period, hit, hit])
        assert ranked == [hit, period]
        assert ranked[0] is not hit
        assert policy_bundle("进水能保修吗", [period, fake]) == [scope, period]


def test_warranty_never_joins_ambiguous_unrelated_or_withdrawn_clauses():
    query = "手机进水了能保修吗"
    period = _warranty("p", "自签收起有效期十二个月。", section="期限")
    scope = _warranty("s", "进液在保。")
    conflict = _warranty("s2", "进液不在保。")
    foreign = _warranty("t", "进液在保。", doc="other")
    stale = _warranty("s3", "进液不在保。", version="old")
    item = chunk("b", "标准", "更换电池的时间", doc="battery")
    for clauses in (
        (scope, conflict),
        (scope, foreign),
        (stale,),
        (),
        (_warranty("m", "摔损不在保。"),),
    ):
        with pin_snapshot(snapshot(period, item, *clauses)):
            assert policy_bundle(query, [period]) == [period]
    with pin_snapshot(snapshot(period, scope, item)):
        assert policy_bundle(query, []) == []
        assert policy_bundle(query, [item]) == [item]
        for q in (
            "手机保修有多久",
            "电池进水能保修吗",
            "不是进水，保修有多久",
            "进水保修和退货一起问",
            "旧版政策进水能保修吗",
            "私拆和进水都在保修范围内吗",
        ):
            assert policy_bundle(q, [period]) == [period]


@pytest.mark.parametrize("reverse", [False, True])
async def test_offline_quotes_both_duration_and_scope_with_exact_citations(reverse):
    from app.agents.nodes.generate import generate_node
    from app.providers.fake import OfflineLLMProvider

    period = _warranty("dur", "自签收起保修十二个月。", section="期限")
    scope = _warranty("rule", "进液不在保修范围。")
    other = chunk("x", "期限", "耗材不保。", doc="battery")
    data = [period, other, scope]
    state = {
        "user_query": "设备质保多久，进水还保吗？",
        "strategy": RetrievalStrategy.MULTI,
        "retrieved_chunks": data[::-1] if reverse else data,
    }
    reply = await generate_node(state, OfflineLLMProvider())
    assert period.content in reply["final_answer"] and scope.content in reply["final_answer"]
    assert other.content not in reply["final_answer"]
    assert {x.chunk_id for x in reply["citations"]} == {"dur", "rule"}


@pytest.mark.parametrize("variant", ["old", "document", "revision", "duplicate"])
async def test_offline_scope_excerpt_never_joins_unverified_duration(variant):
    from app.agents.nodes.generate import generate_node
    from app.providers.fake import OfflineLLMProvider

    scope = _warranty("s", "浸水不在保修范围。")
    period = _warranty("d", "自签收起十二个月。", section="期限")
    if variant == "old":
        period.knowledge_version = "stale"
    if variant == "document":
        period.document_id = "other"
    if variant == "revision":
        period.policy_version = "older"
    bank = [scope, period]
    if variant == "duplicate":
        bank.append(_warranty("e", "三个月。", section="期限"))
    reply = await generate_node(
        {
            "user_query": "保修时间有多久，浸水保吗",
            "strategy": RetrievalStrategy.SINGLE,
            "retrieved_chunks": bank,
        },
        OfflineLLMProvider(),
    )
    assert "个月" not in reply["final_answer"] and [x.chunk_id for x in reply["citations"]] == ["s"]
