"""Order focus, recovery and the policy version can change while a turn waits."""

from __future__ import annotations

import asyncio
from datetime import timedelta
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import func, select

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import (
    AuditLogRow,
    CaseRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    SessionRow,
    TurnRow,
)
from app.schemas.chat import ChatRequest
from app.services import session_runtime, turns

USER = "u_demo"


def message(sid, text, *, card=None, key=None):
    return ChatRequest(
        session_id=sid,
        user_id=USER,
        message=text,
        idempotency_key=key or uuid4().hex,
        confirm_action_id=card,
    )


async def send(service, req):
    return await service.chat(req, trace_id=uuid4().hex)


async def recover(backend, req):
    return await turns.recover(
        backend.session_factory, req, namespace=backend.settings.knowledge_namespace
    )


@pytest.mark.parametrize("keyed", [True, False], ids=["key", "no_key"])
@pytest.mark.parametrize("earlier", [False, True], ids=["initial", "established"])
@pytest.mark.parametrize("scenario", ["publish", "interrupted", "replacement", "overtake"])
async def test_live_waiter_follows_only_recorded_predecessor(backend, earlier, scenario, keyed):
    svc = backend.chat_service
    sid = uuid4().hex
    if earlier:
        await send(svc, message(sid, "查订单 ORD10001"))
    original = svc._run
    acquire = session_runtime.acquire
    waiter = message(sid, "取消这单")
    if not keyed:
        waiter = waiter.model_copy(update={"idempotency_key": None})
    lead = message(sid, "查订单 ORD10003")
    entered, release, blocked, resume = [asyncio.Event() for _ in range(4)]

    async def ordered(req, *args, **kwargs):
        if req.idempotency_key == lead.idempotency_key:
            entered.set()
            await release.wait()
            if scenario in {"interrupted", "replacement"}:
                raise ConnectionError("first query disconnected")
        return await original(req, *args, **kwargs)

    async def hold(*args, **kwargs):
        if asyncio.current_task() is waiting:
            blocked.set()
            await resume.wait()
        return await acquire(*args, **kwargs)

    with patch.object(svc, "_run", ordered):
        first = asyncio.create_task(send(svc, lead))
        await asyncio.wait_for(entered.wait(), 8)
        with patch.object(session_runtime, "acquire", hold):
            waiting = asyncio.create_task(send(svc, waiter))
            try:
                await asyncio.wait_for(blocked.wait(), 8)
                release.set()
                if scenario in {"interrupted", "replacement"}:
                    with pytest.raises(ConnectionError):
                        await asyncio.wait_for(first, 8)
                else:
                    assert (await asyncio.wait_for(first, 8)).receipt["order_id"] == "ORD10003"
                if scenario in {"replacement", "overtake"}:
                    # A replacement may even name the same product/order. A
                    # matching ID alone cannot stand in for the missing turn.
                    await send(svc, message(sid, "查询订单 ORD10003"))
            finally:
                release.set()
                resume.set()
            if scenario == "publish":
                assert (await asyncio.wait_for(waiting, 8)).pending_action.arguments[
                    "order_id"
                ] == "ORD10003"
                return
            with pytest.raises(turns.SupersededTurn):
                await asyncio.wait_for(waiting, 8)
    if keyed:
        assert (await recover(backend, waiter))["status"] == "superseded"
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(RefundRow))


@pytest.mark.parametrize(
    "case",
    [
        "revoke",
        "expiry",
        "inspected_expiry",
        "replaced",
        "unchanged",
        "completed",
        "new_policy",
        "facts_changed",
    ],
)
async def test_confirmation_after_disconnect_tracks_card_even_if_version_unchanged(backend, case):
    svc = backend.chat_service
    sid = uuid4().hex
    proposal = await send(svc, message(sid, "整单退款 ORD10003，帮我申请"))
    aid = proposal.pending_action.action_id
    retry = message(sid, "确认", card=aid)
    with (
        patch.object(svc, "_run", side_effect=ConnectionError("client went away")),
        pytest.raises(ConnectionError),
    ):
        await send(svc, retry)
    if case == "new_policy":
        (Path(backend.settings.knowledge_dir) / "amended.md").write_text(
            "# 售后政策\n\n取消订单需本人确认。", encoding="utf8"
        )
        await backend.snapshots.sync()
    elif case == "facts_changed":
        async with backend.session_factory() as db:
            order = await db.get(OrderRow, "ORD10003")
            order.total_cents += 9
            await db.commit()
    elif case == "revoke":
        await svc.actions.inspect(aid, USER, sid, revoke=True)
    elif case == "completed":
        assert (
            await svc.actions.execute(aid, session_id=sid, user_id=USER, trace_id=uuid4().hex)
        ).success
    elif case in {"expiry", "inspected_expiry", "replaced"}:
        async with backend.session_factory() as db:
            card = await db.get(PendingActionRow, aid)
            if case == "replaced":
                card.status = "superseded"
            else:
                card.expires_at = utcnow() - timedelta(seconds=1)
            await db.commit()
        if case == "inspected_expiry":
            await svc.actions.inspect(aid, USER, sid)
    ok = case in {"unchanged", "completed"}
    assert (await recover(backend, retry))["status"] == ("retry" if ok else "superseded")
    async with backend.session_factory() as db:
        assert (await db.get(TurnRow, (USER, retry.idempotency_key))).status == "retry"
        assert (await db.get(SessionRow, sid)).task_version == 1
    if ok:
        result = await send(svc, retry)
        assert result.receipt and result.receipt["refund_id"]
        assert (await recover(backend, retry))["response"] == result
    else:
        with pytest.raises(InvalidRequestError):
            await send(svc, retry)
        assert (await recover(backend, retry))["status"] == "superseded"
    async with backend.session_factory() as db:
        row = await db.get(TurnRow, (USER, retry.idempotency_key))
        assert row.status == ("done" if ok else "superseded")
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == int(ok)
        count = await db.scalar(
            select(func.count())
            .select_from(AuditLogRow)
            .where(AuditLogRow.action == "create_refund")
        )
        assert count == int(ok)


@pytest.mark.parametrize("replace", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "申请退款 ORD10003",
        "取消订单 ORD10003",
        "帮我申请退货 ORD10001，不喜欢，未拆封，未激活，配件齐全",
    ],
)
async def test_publish_between_read_and_proposal(backend, replace, query):
    svc = backend.chat_service
    sid = uuid4().hex
    if "退货" in query:
        async with backend.session_factory() as db:
            order = await db.get(OrderRow, "ORD10001")
            order.status = "delivered"
            order.delivered_at = utcnow() - timedelta(days=1)
            await db.commit()
    first = message(sid, query)
    persist = svc._persist
    observed = []

    async def publish(req, resp, state, *args):
        observed.append(state["knowledge_version"])
        if replace:
            root = Path(backend.settings.knowledge_dir)
            (root / "holiday.md").write_text(
                "# 假日退货规则\n\n本月退货审核需 3 个工作日。", encoding="utf8"
            )
        await backend.snapshots.sync()
        await persist(req, resp, state, *args)

    with patch.object(svc, "_persist", publish):
        answer = await send(svc, first)
    assert (observed[0] != await backend.snapshots.head()) == replace
    assert (await recover(backend, first))["response"] == answer
    async with backend.session_factory() as db:
        if replace:
            assert not answer.pending_action and not answer.receipt
            assert answer.outcomes[0]["status"] == "incomplete"
            assert not await db.scalar(select(PendingActionRow))
            assert not await db.scalar(select(CaseRow))
        else:
            assert answer.pending_action
        assert not await db.scalar(select(RefundRow))
