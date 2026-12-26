"""Versioned chat requests through the real dispatcher and isolated test database."""

import asyncio
import os
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    CaseRow,
    IdempotencyRow,
    MessageRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    SessionLease,
    SessionRow,
    TurnRow,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import session_runtime, turns

SID = "two-tabs"
USER = "u_demo"


def request(message, version, key, *, card=None, sid=SID):
    return ChatRequest(
        session_id=sid,
        user_id=USER,
        message=message,
        idempotency_key=key,
        expected_session_version=version,
        confirm_action_id=card,
    )


async def send(service, payload):
    return await service.chat(payload, trace_id=uuid4().hex)


async def snapshot(factory, *, include_attempts=True):
    """Compare whole rows in each private fixture, including pre-existing cards."""
    tables = (
        SessionRow,
        SessionLease,
        MessageRow,
        PendingActionRow,
        CaseRow,
        OrderRow,
        IdempotencyRow,
        RefundRow,
        AuditLogRow,
    )
    if include_attempts:
        tables += (AgentRunRow, TurnRow)
    async with factory() as db:
        result = {}
        for model in tables:
            table = model.__table__
            result[table.name] = (
                await db.execute(select(table).order_by(*table.primary_key))
            ).all()
        return result


async def recover(backend, payload):
    before = await snapshot(backend.session_factory)
    try:
        return await turns.recover(
            backend.session_factory, payload, namespace=backend.settings.qdrant_collection
        )
    finally:
        assert await snapshot(backend.session_factory) == before


async def test_version_requires_named_session_and_current_first_revision(backend):
    factory = backend.session_factory
    before = await snapshot(factory)
    with pytest.raises(InvalidRequestError):
        await send(backend.chat_service, request("取消订单 ORD10003", 0, "missing", sid=None))
    assert await snapshot(factory) == before

    first = request("取消订单 ORD10003", 1, "future")
    with pytest.raises(turns.SupersededTurn) as error:
        await send(backend.chat_service, first)
    assert error.value.http_status == 409
    assert await recover(backend, first) == {"status": "superseded", "response": None}
    async with factory() as db:
        assert await db.get(SessionRow, SID) is None
        assert await db.scalar(select(PendingActionRow)) is None
    # The rejected key cannot become usable just because the session reaches 1.
    current = await send(backend.chat_service, request("查订单 ORD10003", 0, "start"))
    assert current.session_version == 1
    with pytest.raises(turns.SupersededTurn):
        await send(backend.chat_service, first)
    async with factory() as db:
        assert await db.scalar(select(PendingActionRow)) is None


async def test_replay_retains_original_version_but_never_revives_replaced_quote(backend):
    service = backend.chat_service
    quote = request("取消订单 ORD10003", 0, "quote")
    first = await send(service, quote)
    assert first.session_version == 1 and first.pending_action
    before = await snapshot(backend.session_factory)
    assert await send(service, quote) == first
    assert (await recover(backend, quote))["response"] == first

    for changed in (
        request(quote.message, 1, "quote"),
        request(quote.message, None, "quote"),
        request(quote.message, 0, "quote", sid="other"),
        request(quote.message, 0, "quote").model_copy(update={"user_id": "other"}),
    ):
        with pytest.raises(InvalidRequestError):
            await recover(backend, changed)
        if changed.user_id == USER:
            with pytest.raises(InvalidRequestError):
                await send(service, changed)
    assert await snapshot(backend.session_factory) == before

    moved = await send(service, request("查订单 ORD10001", 1, "switch"))
    assert moved.session_version == 2
    before = await snapshot(backend.session_factory)
    cached = await send(service, quote)
    assert cached.session_version == 1 and cached.trace_id == first.trace_id
    assert not cached.pending_action and not cached.receipt
    assert cached.outcomes == [{"goal": "action", "status": "superseded"}]
    assert await recover(backend, quote) == {"status": "done", "response": cached}
    assert await snapshot(backend.session_factory) == before


@pytest.mark.parametrize("key", [None, "stale"])
async def test_stale_view_cannot_create_card_or_confirm_a_still_valid_card(backend, key):
    service, factory = backend.chat_service, backend.session_factory
    quote = await send(service, request("帮我申请退款 ORD10003", 0, "propose"))
    assert quote.pending_action and quote.session_version == 1
    action_id = quote.pending_action.action_id
    read = await send(service, request("查这单的状态", 1, "read"))
    assert read.session_version == 2
    async with factory() as db:
        assert (await db.get(PendingActionRow, action_id)).status == "pending"
    before = await snapshot(factory, include_attempts=False)
    for stale in (
        request("取消这单", 1, key),
        request("确认", 1, "confirm-old" if key else None, card=action_id),
    ):
        with pytest.raises(turns.SupersededTurn) as error:
            await send(service, stale)
        assert error.value.http_status == 409
        if stale.idempotency_key:
            assert await recover(backend, stale) == {"status": "superseded", "response": None}
        assert await snapshot(factory, include_attempts=False) == before

    # Positive control: the exact same card still works at the correct revision.
    confirm = request("确认", 2, "confirm-current", card=action_id)
    submitted = await send(service, confirm)
    assert submitted.session_version == 3 and submitted.receipt["refund_id"]
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        assert (await db.get(PendingActionRow, action_id)).status == "completed"
    before = await snapshot(factory)
    assert await send(service, confirm) == submitted
    assert (await recover(backend, confirm))["response"] == submitted
    assert await snapshot(factory) == before


async def test_expired_quote_replay_has_no_button_and_recovery_writes_nothing(backend):
    payload = request("取消订单 ORD10003", 0, "expire")
    first = await send(backend.chat_service, payload)
    async with backend.session_factory() as db:
        card = await db.get(PendingActionRow, first.pending_action.action_id)
        card.expires_at = utcnow() - timedelta(seconds=1)
        await db.commit()
    before = await snapshot(backend.session_factory)
    reply = await send(backend.chat_service, payload)
    assert not reply.pending_action and reply.session_version == 1
    assert reply.outcomes == [{"goal": "action", "status": "expired"}]
    assert await recover(backend, payload) == {"status": "done", "response": reply}
    assert await snapshot(backend.session_factory) == before


@pytest.mark.parametrize("switch", [False, True], ids=["unchanged", "new-order"])
async def test_recovery_observes_running_retry_and_superseded_without_resuming(
    backend, monkeypatch, switch
):
    service, factory = backend.chat_service, backend.session_factory
    await send(service, request("查订单 ORD10003", 0, "start"))
    attempt = request("取消这单", 1, "interrupted")
    entered, release = asyncio.Event(), asyncio.Event()

    async def disconnect(*args):
        entered.set()
        await release.wait()
        raise ConnectionError("synthetic disconnect after preparation")

    with monkeypatch.context() as patch:
        patch.setattr(service, "_run", disconnect)
        task = asyncio.create_task(send(service, attempt))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            assert await recover(backend, attempt) == {"status": "running", "response": None}
            with pytest.raises(InvalidRequestError, match="处理中"):
                await send(service, attempt)
        finally:
            release.set()
            with pytest.raises(ConnectionError):
                await asyncio.wait_for(task, 5)

    assert await recover(backend, attempt) == {"status": "retry", "response": None}
    async with factory() as db:
        assert (await db.get(SessionRow, SID)).task_version == 1
        assert not await db.get(SessionLease, SID)
    if not switch:
        accepted = await send(service, attempt)
        assert accepted.session_version == 2
        assert accepted.pending_action.arguments["order_id"] == "ORD10003"
        assert await recover(backend, attempt) == {"status": "done", "response": accepted}
        return

    await send(service, request("查订单 ORD10001", 1, "move"))
    assert await recover(backend, attempt) == {"status": "superseded", "response": None}
    async with factory() as db:
        # The read calculates the conflict. Only a real retry records it.
        assert (await db.get(TurnRow, (USER, "interrupted"))).status == "retry"
    for _ in range(2):
        with pytest.raises(turns.SupersededTurn):
            await send(service, attempt)
    async with factory() as db:
        assert (await db.get(TurnRow, (USER, "interrupted"))).status == "superseded"
        assert (await db.get(SessionRow, SID)).task_version == 2
        assert await db.scalar(select(PendingActionRow)) is None


@pytest.mark.parametrize("version", [0, 1])
async def test_recover_after_claim_without_session_does_not_offer_an_impossible_retry(
    backend, monkeypatch, version
):
    payload = request("取消订单 ORD10003", version, "claim-only")

    async def interrupted(*args, **kwargs):
        raise ConnectionError("synthetic disconnect before admission")

    with monkeypatch.context() as patch:
        patch.setattr(session_runtime, "acquire", interrupted)
        with pytest.raises(ConnectionError):
            await send(backend.chat_service, payload)

    async with backend.session_factory() as db:
        assert await db.get(SessionRow, SID) is None
        assert (await db.get(TurnRow, (USER, "claim-only"))).bound_revision == 0
    observed = await recover(backend, payload)
    if version == 0:
        assert observed == {"status": "retry", "response": None}
        resumed = await send(backend.chat_service, payload)
        assert resumed.session_version == 1 and resumed.pending_action
    else:
        with pytest.raises(turns.SupersededTurn):
            await send(backend.chat_service, payload)
        assert observed == {"status": "superseded", "response": None}


async def test_two_confirmations_from_one_view_publish_one_refund_and_one_receipt(backend):
    service, factory = backend.chat_service, backend.session_factory
    first = await send(service, request("帮我申请退款 ORD10003", 0, "quote"))
    action_id = first.pending_action.action_id
    tabs = [request("确认", 1, key, card=action_id) for key in ("left", "right")]
    replies = await asyncio.gather(*(send(service, tab) for tab in tabs), return_exceptions=True)
    assert sum(isinstance(r, ChatResponse) for r in replies) == 1, replies
    assert sum(isinstance(r, turns.SupersededTurn) for r in replies) == 1, replies
    for tab, reply in zip(tabs, replies, strict=True):
        if isinstance(reply, ChatResponse):
            assert reply.session_version == 2 and reply.receipt["refund_id"]
            assert await recover(backend, tab) == {"status": "done", "response": reply}
        else:
            assert await recover(backend, tab) == {"status": "superseded", "response": None}
    async with factory() as db:
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 4
        assert (await db.get(SessionRow, SID)).task_version == 2
        assert (await db.get(PendingActionRow, action_id)).status == "completed"
        assert await db.get(SessionLease, SID) is None


async def check_parallel_proposals(first, second, factory):
    await send(first, request("查订单 ORD10003", 0, "start"))
    requests = [request("取消这单", 1, key) for key in ("tab-a", "tab-b")]
    results = await asyncio.gather(
        send(first, requests[0]), send(second, requests[1]), return_exceptions=True
    )
    accepted = [r for r in results if isinstance(r, ChatResponse)]
    rejected = [r for r in results if isinstance(r, turns.SupersededTurn)]
    assert len(accepted) == len(rejected) == 1, results
    assert accepted[0].session_version == 2 and accepted[0].pending_action
    assert rejected[0].http_status == 409
    async with factory() as db:
        assert (await db.get(SessionRow, SID)).task_version == 2
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 4
        assert await db.scalar(select(func.count()).select_from(CaseRow)) == 1
        assert await db.scalar(select(func.count()).select_from(PendingActionRow)) == 1
        assert (
            await db.get(PendingActionRow, accepted[0].pending_action.action_id)
        ).status == "pending"
        assert await db.get(SessionLease, SID) is None
        rows = await db.scalars(
            select(TurnRow.status).where(TurnRow.request_key.in_(["tab-a", "tab-b"]))
        )
        assert sorted(rows) == ["done", "superseded"]


async def test_sqlite_two_tabs_cannot_both_publish_from_one_version(backend):
    await check_parallel_proposals(
        backend.chat_service, backend.chat_service, backend.session_factory
    )


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"), reason="Requires isolated PostgreSQL test DB"
)
async def test_postgres_two_pools_cannot_both_publish_from_one_version():
    from eval.session.runtime_study import workers

    async with workers() as pair:
        assert len(set(pair.servers)) == 2
        await check_parallel_proposals(pair.a, pair.b, pair.db)
