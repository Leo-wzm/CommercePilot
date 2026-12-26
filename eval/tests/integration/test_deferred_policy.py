"""Knowledge must be present for a new decision, but not to withdraw one."""

from __future__ import annotations

import json
from dataclasses import replace
from unittest.mock import AsyncMock
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.exceptions import InvalidRequestError
from app.repositories.models import (
    AuditLogRow,
    CaseRow,
    KnowledgeHeadRow,
    KnowledgeVersionRow,
    PendingActionRow,
    RefundRow,
    SessionRow,
)
from app.schemas.chat import ChatRequest
from app.services import cases
from eval.knowledge.snapshot_study import QUERIES


async def ask(backend, q, sid, card=None):
    return await backend.chat_service.chat(
        ChatRequest(message=q, user_id="u_demo", session_id=sid, confirm_action_id=card),
        trace_id=uuid4().hex,
    )


@pytest.mark.parametrize("case", list(QUERIES))
async def test_read_pin_is_scoped_to_dependent_requests(backend, monkeypatch, case):
    query, requires = QUERIES[case]
    loader = AsyncMock(wraps=backend.snapshots.current)
    monkeypatch.setattr(backend.snapshots, "current", loader)
    await ask(backend, query, case)
    assert loader.await_count == int(requires)


@pytest.mark.parametrize("case", ["policy", "cancel", "refund", "return", "combo"])
async def test_no_new_financial_authority_with_empty_catalog(backend, monkeypatch, case):
    snap = await backend.snapshots.current()
    monkeypatch.setattr(
        backend.snapshots, "current", AsyncMock(return_value=replace(snap, chunks=[]))
    )
    res = await ask(backend, QUERIES[case][0], case)
    assert not res.pending_action and not res.citations
    assert not any(x["status"] in {"pending", "submitted"} for x in res.outcomes)
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(AuditLogRow))


async def test_clear_is_a_bound_on_implicit_return_lookup_not_deletion(backend):
    sid = "clear-proof"
    quote = await ask(backend, "ORD10002 杯子印错了，帮我申请退货", sid)
    assert quote.case_id
    async with backend.session_factory() as db:
        await cases.evidence(db, quote.case_id, "u_demo", "verified:invoice")
    reset = await ask(backend, "别再用之前对话的信息了", sid)
    assert "清除" in reset.answer
    for q in ("你好", "积分多久过期", "继续办理之前的退货"):
        reply = await ask(backend, q, sid)
        assert "10002" not in reply.answer and not reply.pending_action
    async with backend.session_factory() as db:
        task = json.loads((await db.get(SessionRow, sid)).task_json)
        assert task.get("recall_after") and not task.get("active_order_id")
        assert (await db.get(CaseRow, quote.case_id)).stage == "needs_information"
    # A fresh, explicit order rebinds the subject, but cannot directly execute.
    quote2 = await ask(backend, "继续办理退货 ORD10002", sid)
    assert quote2.pending_action and not quote2.receipt


async def test_clear_drops_quote_and_order_focus(backend):
    sid = "forget-me"
    card = (await ask(backend, "取消订单 ORD10003", sid)).pending_action
    assert card
    await ask(backend, "刚说的订单号别记了，清掉它", sid)
    status = await ask(backend, "这笔付过钱吗？", sid)
    assert not status.receipt and "订单号" in status.answer
    with pytest.raises(InvalidRequestError):
        await ask(backend, "确认", sid, card.action_id)


async def test_not_paying_deposit_is_not_a_request_to_forget(backend):
    sid = "deposit"
    await ask(backend, "直播预售定金的规则", sid)
    result = await ask(backend, "忘记付尾款了会怎么算？", sid)
    assert "已清除" not in result.answer and result.citations


@pytest.mark.parametrize(
    "query", ["这一笔订单状态有变化吗？", "订单现在到哪一步了", "麻烦再说一次我这笔订单的状态"]
)
async def test_followup_order_read_is_verified(backend, query):
    sid = "pay"
    await ask(backend, "查订单 ORD10003", sid)
    result = await ask(backend, query, sid)
    assert result.receipt["order_id"] == "ORD10003"
    assert result.outcomes[0]["goal"] == "order"
    assert not result.pending_action


@pytest.mark.parametrize("fault", ["shadow", "renamed", "unpublished", "empty", "cross_catalog"])
async def test_policy_pin_uses_one_published_namespace(backend, fault):
    sid = "namespace"
    quote = await ask(backend, "给我申请退款 ORD10003", sid)
    assert quote.pending_action
    async with backend.session_factory() as db:
        head = await db.get(KnowledgeHeadRow, backend.settings.qdrant_collection)
        version = await db.get(KnowledgeVersionRow, head.version_id)
        if fault == "shadow":
            db.add(KnowledgeHeadRow(name="other", version_id=head.version_id))
            head.version_id = "replaced"
        if fault == "renamed":
            backend.settings.qdrant_collection = "elsewhere"
        if fault == "unpublished":
            version.published = False
        if fault == "empty":
            version.chunk_count = 0
        if fault == "cross_catalog":
            version.namespace = "other"
        await db.commit()
    res = await ask(backend, "确认", sid, quote.pending_action.action_id)
    assert "更新" in res.answer and not res.receipt
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))
