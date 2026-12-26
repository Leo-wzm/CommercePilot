"""Hash + lexical outage checks. Never fetch a model or touch a customer's store."""

from __future__ import annotations

import asyncio
import contextlib
import tempfile
from unittest.mock import Mock

import pytest

from app.providers.embeddings import HashEmbeddingProvider
from app.providers.reranker import LexicalRerankProvider
from app.retrieval.cache import RetrievalCache
from app.retrieval.lexical_fallback import lexical_fallback
from app.retrieval.reranker import DocumentReranker
from app.retrieval.snapshots import HeadingRetriever
from app.retrieval.vector import InMemoryVectorStore, VectorRetriever
from app.schemas.chat import ChatRequest
from app.services.container import build_container
from eval.knowledge import fallback_study


@pytest.fixture(scope="module")
def index():
    setup = fallback_study.models()
    vector = VectorRetriever(InMemoryVectorStore(), HashEmbeddingProvider(512))
    return HeadingRetriever(setup["chunks"], vector, rrf_k=60, cache=RetrievalCache())


def find(index, query, *, limit=8, n=5):
    return lexical_fallback(
        query, index, DocumentReranker(LexicalRerankProvider()), candidate_limit=limit, top_n=n
    )


@pytest.mark.parametrize(
    "question,section",
    [
        (fallback_study.PROBE["query"], "7 天无理由退货"),
        ("退货政策", "7 天无理由退货"),
        ("手机撕开防伪贴怎么办", "拆封贴"),
        ("是否可以预约上门取件", "预约"),
    ],
)
def test_first_section_and_pinned_identity(index, question, section):
    hits = find(index, question, n=3)
    assert hits and hits[0].section == section
    assert 1 <= len(hits) <= 3
    for i, h in enumerate(hits, 1):
        assert h.source == "lexical" and h.rank == i
        assert 0 < h.score <= 1 and h.knowledge_version == fallback_study.study.SOURCE_SHA
        assert not fallback_study.study.VERSION.fullmatch(h.content)
    # An out-of-band mutation must not poison a subsequent read of this index.
    hits[0].content = "stale"
    assert find(index, question)[0].content != "stale"


@pytest.mark.parametrize(
    "q", ["礼品卡买完有效期多长啊？", "请问电子礼品卡能用几个月？", "礼品卡有效期是多久"]
)
def test_lifetime_matching_in_the_named_policy(index, q):
    results = find(index, q, limit=3, n=3)
    assert results and "12 个月有效" in results[0].content and len(results) <= 3


def test_lifetime_match_abstains_for_ambiguity_and_negated_topics(index):
    from app.retrieval.lexical_fallback import _duration_match

    raw = index.search_lexical("礼品卡有效期", top_k=24)
    hit = _duration_match("礼品卡有效期", raw)
    assert hit and "有效" in hit.content
    for q in [
        "不问礼品卡有效期",
        "礼品卡有效期过期后能补发吗",
        "礼品卡有效期和卡密错误",
        "使用有效期多久",
    ]:
        assert _duration_match(q, raw) is None
    alternative = hit.model_copy(update={"chunk_id": "second", "content": "此前为 9 个月有效"})
    assert _duration_match("礼品卡有效期", [*raw, alternative]) is None
    other = hit.model_copy(update={"document_id": "other", "title": "购物卡"})
    assert _duration_match("礼品卡和购物卡有效期", [*raw, other]) is None


def test_version_no_match_and_empty_budget_keep_original_path(index):
    assert find(index, "退货政策版本是什么") is None
    assert find(index, "zzzzzzzzz") is None
    assert find(index, "退货", limit=0) is None
    assert find(index, "退货", n=0) is None


def test_index_exception_does_not_break_existing_error_path(index, monkeypatch):
    monkeypatch.setattr(index, "search_lexical", Mock(side_effect=RuntimeError("unavailable")))
    assert find(index, "退货") is None


def test_other_backends_are_unaffected(index, monkeypatch):
    boom = Mock(side_effect=AssertionError("Do not access the sparse index"))
    monkeypatch.setattr(index, "search_lexical", boom)
    model = DocumentReranker(Mock(backend="cross-encoder"))
    assert lexical_fallback("退货", index, model, candidate_limit=8, top_n=5) is None
    monkeypatch.setattr(index._vector.embedder, "backend", "bge-small-zh-v1.5")
    assert find(index, "退货") is None
    boom.assert_not_called()


def test_chat_cites_current_original():
    config = fallback_study.models()["settings"].model_copy(
        update={
            "knowledge_dir": str(fallback_study.study.ROOT / "knowledge"),
            "database_url": "sqlite+aiosqlite:///:memory:",
            "redis_url": "",
            "qdrant_url": "",
            "mcp_enabled": False,
            "mcp_remote_url": "",
            "semantic_intent": False,
            "knowledge_auto_bootstrap": True,
        }
    )

    async def check():
        app = await build_container(config)
        try:
            answer = await app.chat_service.chat(
                ChatRequest(user_id="isolated_policy_check", message=fallback_study.PROBE["query"]),
                trace_id="isolated_citation_test",
            )
            assert answer.citations
            hit = answer.citations[0]
            assert hit.knowledge_version and hit.section == "7 天无理由退货"
            source = await app.snapshots.citation(hit.knowledge_version, hit.chunk_id)
            assert source["status"] == "current"
            assert source["title"] == hit.title == "return_policy"
            assert hit.display_title == source["metadata"]["heading"] == "退换货政策"
            assert source["document_id"] == hit.document_id
            assert "签收" in source["content"] and "退货" in source["content"]
            assert "签收" in answer.answer
        finally:
            await app.aclose()

    with tempfile.TemporaryDirectory() as directory, contextlib.chdir(directory):
        asyncio.run(check())


def test_frozen_scores_are_reproducible():
    import json

    before = json.loads(fallback_study.BASE.read_text("utf-8"))
    after = json.loads(fallback_study.BASE.with_name("fallback-after.json").read_text("utf-8"))
    assert len(before["rows"]) == len(after["rows"]) == 314
    assert fallback_study.summarize(before["rows"]) == before["summary"]
    assert fallback_study.summarize(after["rows"]) == after["summary"]
    for old, new in zip(before["rows"], after["rows"], strict=True):
        assert old["id"] == new["id"] and old["arms"]["current"] == new["arms"]["current"]
        if old["split"] in {"confirmation", "final"}:
            assert set(old["arms"]) == {"current"}


def test_frozen_dense_results_unchanged():
    import json

    root = fallback_study.BASE.parent
    old = json.loads((root / "evidence-transfer-switch.json").read_text("utf8"))
    current = json.loads((root / "fallback-bge.json").read_text("utf8"))
    for key in (
        "dataset_sha256_lf",
        "corpus_sha256_lf",
        "models",
        "settings",
        "versions",
        "switch_sha256_lf",
        "feature_flags",
        "script_sha256_lf",
    ):
        assert old[key] == current[key]
    assert len(old["rows"]) == len(current["rows"]) == 313
    for x, y in zip(old["rows"], current["rows"], strict=True):
        assert {k: v for k, v in x.items() if k != "actual_ms"} == {
            k: v for k, v in y.items() if k != "actual_ms"
        }
