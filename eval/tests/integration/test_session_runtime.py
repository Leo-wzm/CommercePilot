"""Recovery and isolation invariants on the same services used by the API."""

import asyncio
import json
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    MessageRow,
    PendingActionRow,
    RefundRow,
    SessionLease,
    TurnRow,
)
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest
from app.services import session_runtime, turns


def req(msg, sid=None, **kw):
    return ChatRequest(user_id="u_demo", session_id=sid, message=msg, **kw)


async def check_atomic(service, factory, monkeypatch):
    quote = await service.chat(req("帮我申请退款 ORD10003"), trace_id="card")
    sid, aid = quote.session_id, quote.pending_action.action_id
    confirm = req("确认", sid, confirm_action_id=aid, idempotency_key="operation")
    for msg in ("不要", "确认后会怎样", "确认退款但只退运费", "我要求取消订单"):
        with pytest.raises(InvalidRequestError):
            await service.chat(req(msg, sid, confirm_action_id=aid), trace_id="other")

    async def fail(*args, **kwargs):
        raise RuntimeError("customer data hidden")

    with monkeypatch.context() as patch:
        patch.setattr(SessionRepository, "append_message", fail)
        with pytest.raises(RuntimeError):
            await service.chat(confirm, trace_id="failed")
    async with factory() as db:
        assert not await db.scalar(select(RefundRow))
        assert not await db.scalar(select(AuditLogRow).where(AuditLogRow.action == "create_refund"))
        assert (await db.get(PendingActionRow, aid)).status == "pending"
        assert (await db.get(TurnRow, ("u_demo", "operation"))).status == "retry"
        assert not await db.get(SessionLease, sid)
        trace = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == "failed"))
        assert (
            json.loads(trace.details_json)["status"] == "failed"
            and "customer data" not in trace.details_json
        )
    retry = await service.chat(confirm, trace_id="retry")
    assert retry.receipt == (await service.chat(confirm, trace_id="dup")).receipt
    assert (await turns.recover(factory, confirm))["response"].receipt == retry.receipt
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 4


async def test_atomic_postgres(backend, postgres_factory, monkeypatch):
    from app.services.chat_service import ChatService

    svc = ChatService(
        settings=backend.settings.model_copy(
            update={"database_url": "postgresql+asyncpg://unused"}
        ),
        llm=backend.llm,
        retriever=backend.retriever,
        reranker=backend.chat_service._loop._reranker,
        session_factory=postgres_factory,
        rate_limiter=backend.chat_service._rate_limiter,
    )
    await check_atomic(svc, postgres_factory, monkeypatch)


async def test_atomic_sqlite(backend, monkeypatch):
    await check_atomic(backend.chat_service, backend.session_factory, monkeypatch)


async def test_interleaved_requests_observe_committed_focus(backend, monkeypatch):
    service = backend.chat_service
    sid = (await service.chat(req("你好"), trace_id="first")).session_id
    gate = asyncio.Event()
    release = asyncio.Event()
    original = service._loop.stream

    async def controlled(state):
        if state["trace_id"] == "slow":
            gate.set()
            await release.wait()
        async for event in original(state):
            yield event

    monkeypatch.setattr(service._loop, "stream", controlled)
    slow = asyncio.create_task(service.chat(req("查订单 ORD10003", sid), trace_id="slow"))
    await asyncio.wait_for(gate.wait(), 3)
    fast = asyncio.create_task(service.chat(req("取消这单", sid), trace_id="fast"))
    other = await asyncio.wait_for(service.chat(req("你好"), trace_id="parallel"), 3)
    assert other.answer and not fast.done()
    release.set()
    _, second = await asyncio.gather(slow, fast)
    assert second.pending_action.arguments["order_id"] == "ORD10003"
    async with backend.session_factory() as db:
        rows = list(
            await db.scalars(
                select(MessageRow.content)
                .where(MessageRow.session_id == sid, MessageRow.role == "user")
                .order_by(MessageRow.id)
            )
        )
        assert rows == ["你好", "查订单 ORD10003", "取消这单"]


async def test_expiry_fences_abandoned_holder(backend):
    factory = backend.session_factory
    await session_runtime.acquire(factory, "s", "u_demo", "old", ttl=20, wait=0)
    with pytest.raises(InvalidRequestError):
        await session_runtime.acquire(factory, "s", "u_demo", "new", ttl=20, wait=0)
    async with factory() as db:
        (await db.get(SessionLease, "s")).expires_at = utcnow() - timedelta(seconds=2)
        await db.commit()
    await session_runtime.acquire(factory, "s", "u_demo", "new", ttl=20, wait=0)
    async with factory() as db:
        with pytest.raises(InvalidRequestError):
            await session_runtime.fence(db, "s", "old")
        await session_runtime.release(db, "s", "old")
        await session_runtime.fence(db, "s", "new")


async def test_interrupted_stream_is_retryable_and_has_stage_record(backend, monkeypatch):
    service = backend.chat_service

    async def hang(state):
        yield {"apply_guardrail": {}}
        await asyncio.Event().wait()

    message = req("你好", idempotency_key="interrupted")
    with monkeypatch.context() as patch:
        patch.setattr(service._loop, "stream", hang)
        stream = service.stream(message, trace_id="gone")
        await anext(stream)
        assert (await anext(stream))["node"] == "apply_guardrail"
        assert (await turns.recover(backend.session_factory, message))["status"] == "running"
        await stream.aclose()
    assert (await turns.recover(backend.session_factory, message))["status"] == "retry"
    async with backend.session_factory() as db:
        trace = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == "gone"))
        details = json.loads(trace.details_json)
        assert details["status"] == "cancelled" and details["last_stage"] == "apply_guardrail"
        assert not await db.scalar(select(SessionLease))
    assert (await service.chat(message, trace_id="again")).answer


async def test_interrupted_relative_request_cannot_switch_orders(backend, monkeypatch):
    service = backend.chat_service
    sid = (await service.chat(req("查订单 ORD10001"), trace_id="one")).session_id
    old = req("取消这单", sid, idempotency_key="immutable")

    async def fail(*args, **kwargs):
        raise RuntimeError("disconnected")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_run", fail)
        with pytest.raises(RuntimeError):
            await service.chat(old, trace_id="interrupted")
    await service.chat(req("查订单 ORD10003", sid), trace_id="switch")
    for i in range(2):
        with pytest.raises(InvalidRequestError, match="会话已更新"):
            await service.chat(old, trace_id=f"retry-{i}")
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert (await db.get(TurnRow, ("u_demo", "immutable"))).bound_revision == 1


async def test_worker_lost_after_claim_before_admission(backend):
    service = backend.chat_service
    sid = (await service.chat(req("查订单 ORD10001"), trace_id="one")).session_id
    old = req("取消这单", sid, idempotency_key="preclaim")
    await turns.claim(backend.session_factory, old, "lost")
    assert (await turns.recover(backend.session_factory, old))["status"] == "running"
    await service.chat(req("查订单 ORD10003", sid), trace_id="switch")
    async with backend.session_factory() as db:
        row = await db.get(TurnRow, ("u_demo", "preclaim"))
        row.deadline = utcnow() - timedelta(seconds=1)
        await db.commit()
    with pytest.raises(InvalidRequestError, match="会话已更新"):
        await service.chat(old, trace_id="new-worker")


async def test_waiter_cannot_inherit_replacement_first_turn(backend, monkeypatch):
    service = backend.chat_service
    sid = "never-committed"
    waiter = req("取消这单", sid, idempotency_key="waiting")
    entered, release = asyncio.Event(), asyncio.Event()
    original = service._run

    async def interrupt(request, *args):
        if request.message == "查订单 ORD10001":
            entered.set()
            await release.wait()
            raise RuntimeError("owner disconnected")
        return await original(request, *args)

    monkeypatch.setattr(service, "_run", interrupt)
    with monkeypatch.context() as patch:
        patch.setattr(service._settings, "session_wait_seconds", 0.08)
        first = asyncio.create_task(service.chat(req("查订单 ORD10001", sid), trace_id="first"))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            with pytest.raises(InvalidRequestError):
                await service.chat(waiter, trace_id="timeout")
        finally:
            release.set()
            with pytest.raises(RuntimeError):
                await first
    await service.chat(req("查订单 ORD10003", sid), trace_id="new")
    with pytest.raises(InvalidRequestError, match="会话已更新"):
        await service.chat(waiter, trace_id="wrong-first")
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))


@pytest.mark.parametrize("msg", ["取消订单 ORD10003", "我想退货 ORD10004", "会员权益有哪些？"])
async def test_policy_outage_defers_fresh_decisions(backend, monkeypatch, msg):
    from app.core.exceptions import RetrievalError

    async def down():
        raise RetrievalError("unavailable")

    monkeypatch.setattr(backend.snapshots, "current", down)
    result = await backend.chat_service.chat(req(msg), trace_id="down")
    assert not result.pending_action and not result.receipt
    assert result.outcomes[0]["status"] in {"incomplete", "needs_information"}
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
