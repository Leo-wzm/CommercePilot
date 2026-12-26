"""Opt-in selector is confined to fresh unmodified single policy queries."""

from unittest.mock import AsyncMock

import pytest

from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.retrieval.anchor import anchored_evidence
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk

QUESTION = "货到付款时当面拒收手续费退吗？"


def snapshot():
    rows = [
        RetrievedChunk(
            chunk_id=f"a{i}",
            document_id="shipping_cod",
            title="货到付款",
            section=k,
            content=v,
            policy_version="r8",
            knowledge_version="v1",
            score=0.9,
            rank=i + 1,
            chunk_index=i,
        )
        for i, (k, v) in enumerate(
            [
                ("拒收", "有质量问题拒收免手续费。"),
                ("开通范围", "需实付不超过 2000 元。"),
                ("手续费", "手续费 2 元。"),
                ("说明", "请查看订单详情。"),
                ("配送", "支持送至自提柜。"),
            ]
        )
    ]
    return KnowledgeSnapshot("v1", rows, None, None)


@pytest.mark.parametrize("limit", [0, -1, 1, 2, 3, 5, 6, 9])
def test_selection_budget(limit):
    snap = snapshot()
    rows = anchored_evidence(QUESTION, snap.chunks, snap, limit=limit)
    assert len(rows) == min(5, max(0, limit))
    assert len({i.chunk_id for i in rows}) == len(rows)
    if rows:
        assert rows[0] == snap.chunks[0]
        assert [x.rank for x in rows] == list(range(1, len(rows) + 1))
        rows[0].content = "modified"
        assert snap.chunks[0].content != "modified"


@pytest.mark.parametrize(
    "change",
    [
        {"title": "other"},
        {"document_id": "other"},
        {"knowledge_version": "v3"},
        {"policy_version": "earlier"},
        {"content": "new"},
        {"chunk_index": -1},
    ],
)
def test_decline_unverifiable_or_duplicated_inputs(change):
    snap = snapshot()
    first = snap.chunks[0]
    assert not anchored_evidence(QUESTION, [first, first], snap)
    assert not anchored_evidence(QUESTION, [first, snap.chunks[1].model_copy(update=change)], snap)
    assert not anchored_evidence(QUESTION, [], snap)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "option,expected",
    [
        ("opt-in", "anchor"),
        ("default", "current"),
        ("followup", "current"),
        ("multi", "current"),
        ("rewrite", "current"),
        ("tools", "current"),
        ("guided", "current"),
        ("operational", "current"),
        ("missing", "current"),
        ("foreign", "current"),
        ("short", "anchor"),
        ("no-snapshot", "current"),
        ("resolved", "current"),
        ("card", "current"),
        ("mixed", "current"),
    ],
)
async def test_live_node(option, expected):
    snap = snapshot()
    retriever, reranker, rewriter, loop = [AsyncMock() for _ in range(4)]
    retriever.retrieve.return_value = reranker.rerank.return_value = loop.retrieve.return_value = (
        snap.chunks
    )
    rewriter.rewrite.return_value = [QUESTION + "替换"] if option == "rewrite" else [QUESTION]
    cfg = Settings(_env_file=None)
    if option != "default":
        cfg.policy_evidence_mode = "anchor"
    if option == "short":
        cfg.rerank_top_n = 1
    if option == "guided":
        cfg.policy_answer_mode = "guided"
    state = {
        "user_query": QUESTION,
        "knowledge_version": "v1",
        "strategy": RetrievalStrategy.SINGLE,
    }
    state.update(
        {
            "followup": {"task_context": {"subject_use": "followup"}},
            "multi": {"strategy": RetrievalStrategy.MULTI},
            "tools": {"tool_results": [True]},
            "operational": {"operational_facts": ("hours",)},
            "missing": {"extra": {"missing_order_id": True}},
            "foreign": {"knowledge_version": "v2"},
            "resolved": {"resolved_query": "另一个问题"},
            "card": {"pending_action": True},
            "mixed": {"business_plan": {"goal": "read"}},
        }.get(option, {})
    )

    async def run():
        return await retrieval_node(
            state,
            retriever=retriever,
            reranker=reranker,
            rewriter=rewriter,
            self_rag=loop,
            settings=cfg,
        )

    if option == "no-snapshot":
        out = await run()
    else:
        with pin_snapshot(snap):
            out = await run()
    assert out["evidence_selection"] == expected
    if expected == "anchor":
        assert len(out["retrieved_chunks"]) == (1 if option == "short" else 3)
        assert out["retrieved_chunks"][0].chunk_id == "a0"
        retriever.retrieve.assert_awaited_once()
        reranker.rerank.assert_awaited_once()
