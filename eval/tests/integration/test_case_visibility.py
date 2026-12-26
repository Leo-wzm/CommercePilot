"""Cross-device handoffs, quote visibility and idempotent confirmation."""

import asyncio
import json
import runpy
from datetime import timedelta
from pathlib import Path

import pytest
from sqlalchemy import create_engine, func, inspect, select
from starlette.requests import Request

from alembic.migration import MigrationContext
from alembic.operations import Operations
from app.api.routes.chat import case_status
from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    Base,
    CaseRow,
    HandoffSessionRow,
    MessageRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    SessionRow,
    TicketRow,
)
from app.repositories.session_repository import SessionRepository
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatRequest
from app.services import cases, turns
from eval.retail.case_visibility import measure

USER = "u_demo"
HANDOFF = "订单 ORD10001 转人工"


def payload(sid, text, key, *, action=None):
    return ChatRequest(
        session_id=sid,
        user_id=USER,
        message=text,
        idempotency_key=key,
        confirm_action_id=action,
    )


async def ask(app, sid, text, key, *, action=None):
    return await app.chat_service.chat(payload(sid, text, key, action=action), trace_id=key)


async def status(app, case_id, sid, user=USER):
    request = Request({"type": "http", "method": "GET", "headers": []})
    return await case_status(case_id, sid, request, user, app)


async def count(db, model):
    return await db.scalar(select(func.count()).select_from(model))


async def test_public_views_match_after_switch_and_remote_confirmation(backend):
    report = await measure(backend, samples=2)
    assert report["passed"] == report["total"], report


async def test_only_committed_handoffs_grant_access_and_replay_never_grants(backend, monkeypatch):
    original = await ask(backend, "source", HANDOFF, "start")
    cid = original.case_id

    async def fail_after_registration(*args, **kwargs):
        raise RuntimeError("synthetic rollback")

    with monkeypatch.context() as patch:
        patch.setattr(SessionRepository, "append_message", fail_after_registration)
        with pytest.raises(RuntimeError, match="rollback"):
            await ask(backend, "second", HANDOFF, "share")
    async with backend.session_factory() as db:
        assert await count(db, HandoffSessionRow) == 0
    with pytest.raises(InvalidRequestError):
        await status(backend, cid, "second")

    second = await ask(backend, "second", HANDOFF, "share")
    duplicate = await ask(backend, "second", HANDOFF, "repeat")
    assert original.receipt == second.receipt == duplicate.receipt
    assert (await status(backend, cid, "second"))["ticket_id"] == original.receipt["ticket_id"]
    async with backend.session_factory() as db:
        assert await count(db, HandoffSessionRow) == await count(db, TicketRow) == 1
        # Simulate rows predating 0006. The old focus still names the same case.
        link = await db.get(HandoffSessionRow, (cid, "second"))
        assert link and link.user_id == USER and link.ticket_id == original.receipt["ticket_id"]
        await db.delete(link)
        await db.commit()

    recovered = await turns.recover(backend.session_factory, payload("second", HANDOFF, "share"))
    frames = [
        frame
        async for frame in backend.chat_service.stream(
            payload("second", HANDOFF, "share"), trace_id="stream-replay"
        )
    ]
    assert recovered["response"] == second
    assert next(f["data"]["case_id"] for f in frames if f["event"] == "answer") == cid
    assert (await status(backend, cid, "source"))["status"] == "registered"
    with pytest.raises(InvalidRequestError):
        await status(backend, cid, "second")
    async with backend.session_factory() as db:
        assert await count(db, HandoffSessionRow) == 0
        assert await count(db, MessageRow) == 6
    await ask(backend, "second", HANDOFF, "explicit-rejoin")
    assert (await status(backend, cid, "second"))["status"] == "registered"


async def test_concurrent_reentry_has_one_receipt_and_only_matching_read_permissions(backend):
    sessions = ("tablet", "phone", "web")
    replies = await asyncio.gather(*(ask(backend, sid, HANDOFF, sid) for sid in sessions))
    assert len({reply.case_id for reply in replies}) == 1
    assert len({reply.receipt["ticket_id"] for reply in replies}) == 1
    cid = replies[0].case_id
    async with backend.session_factory() as db:
        assert await count(db, TicketRow) == 1
        assert await count(db, HandoffSessionRow) == len(sessions) - 1
        for sid in sessions:
            with pytest.raises(InvalidRequestError):
                await cases.visible_status(
                    db,
                    cid,
                    "other-customer",
                    sid,
                    namespace=backend.settings.qdrant_collection,
                )
    for sid in sessions:
        assert (await status(backend, cid, sid))["ticket_id"] == replies[0].receipt["ticket_id"]


async def test_a_shared_handoff_never_transfers_action_access(backend):
    proposal = await ask(backend, "source", "帮我申请退款 ORD10003", "intent")
    aid = proposal.pending_action.action_id
    first = await ask(backend, "source", "这单转人工", "request")
    second = await ask(backend, "second", "订单 ORD10003 转人工", "join")
    assert first.receipt == second.receipt
    assert (await status(backend, first.case_id, "second"))["status"] == "registered"
    with pytest.raises(InvalidRequestError):
        await backend.chat_service.actions.inspect(aid, USER, "second")
    with pytest.raises(InvalidRequestError):
        await ask(backend, "second", "确认", "wrong-session", action=aid)
    async with backend.session_factory() as db:
        assert await count(db, RefundRow) == 0
        assert (await db.get(PendingActionRow, aid)).status == "handoff"


async def test_grant_is_limited_to_the_exact_case_and_session_owner(backend):
    first = await ask(backend, "source", HANDOFF, "first")
    shared = await ask(backend, "second", HANDOFF, "second")
    assert first.case_id == shared.case_id
    async with backend.session_factory() as db:
        await cases.handle(db, first.receipt["ticket_id"], "staff", None)
        await cases.handle(db, first.receipt["ticket_id"], "staff", "本次咨询已结束")
    second = await ask(backend, "source", HANDOFF, "new-ticket")
    assert second.case_id != first.case_id
    assert (await status(backend, first.case_id, "second"))["result"] == "本次咨询已结束"
    with pytest.raises(InvalidRequestError):
        await status(backend, second.case_id, "second")
    with pytest.raises(InvalidRequestError):
        await status(backend, first.case_id, "second", "anonymous")
    async with backend.session_factory() as db:
        # A stale grant does not follow a session assigned to a different owner.
        (await db.get(SessionRow, "second")).user_id = "other"
        await db.commit()
    with pytest.raises(InvalidRequestError):
        await status(backend, first.case_id, "second")


@pytest.mark.parametrize(
    "change,expected",
    [
        ("expiry", "expired"),
        ("amount", "stale"),
        ("version", "stale"),
        ("missing", "stale"),
        ("duplicate", "stale"),
        ("revocation", "revoked"),
    ],
)
async def test_status_is_a_read_only_projection_of_the_current_card(backend, change, expected):
    quote = await ask(backend, "desk", "帮我申请退款 ORD10003", "quote")
    cid = quote.case_id
    aid = quote.pending_action.action_id
    if change == "revocation":
        await backend.chat_service.actions.inspect(aid, USER, "desk", revoke=True)
    async with backend.session_factory() as db:
        card = await db.get(PendingActionRow, aid)
        if change == "expiry":
            card.expires_at = utcnow() - timedelta(seconds=1)
        elif change == "amount":
            (await db.get(OrderRow, "ORD10003")).total_cents += 100
        elif change == "version":
            card.case_version += 1
        elif change == "missing":
            await db.delete(card)
        elif change == "duplicate":
            data = {
                c.name: getattr(card, c.name)
                for c in PendingActionRow.__table__.columns
                if c.name != "action_id"
            }
            db.add(PendingActionRow(action_id="other-card", **data))
        await db.commit()
        case = await db.get(CaseRow, cid)
        before = (case.version, case.stage)
    view = await status(backend, cid, "desk")
    assert view["status"] == view["stage"] == expected
    assert (await status(backend, cid, "desk")) == view
    with pytest.raises(InvalidRequestError):
        await status(backend, cid, "elsewhere")
    async with backend.session_factory() as db:
        case = await db.get(CaseRow, cid)
        assert (case.version, case.stage) == before
        assert not await count(db, RefundRow)
        if change == "expiry":
            assert (await db.get(PendingActionRow, aid)).status == "pending"


@pytest.mark.parametrize("kind", ["refund", "return", "cancel"])
async def test_distinct_key_same_card_is_an_existing_operation(backend, kind):
    if kind == "return":
        draft = await ask(backend, "desk", "帮我申请退货 ORD10002，定制杯印错了", "draft")
        async with backend.session_factory() as db:
            await cases.evidence(db, draft.case_id, USER, "proof-local")
        text = "继续办理退货 ORD10002"
    else:
        text = "帮我申请退款 ORD10003" if kind == "refund" else "取消订单 ORD10003"
    quote = await ask(backend, "desk", text, "proposal")
    aid = quote.pending_action.action_id
    first = await ask(backend, "desk", "确认", "confirm", action=aid)
    assert first.outcomes[0]["status"] == "submitted"
    assert first.receipt and "reused" not in first.receipt
    async with backend.session_factory() as db:
        initial = (await db.get(PendingActionRow, aid)).result_json
        effects = [await count(db, model) for model in (AuditLogRow, RefundRow, ReturnRow)]
    same = await ask(backend, "desk", "确认", "confirm", action=aid)
    assert first == same
    again = await ask(backend, "desk", "确认", "confirm-again", action=aid)
    assert again.outcomes[0]["status"] == "existing"
    assert "未重复" in again.answer
    if kind == "cancel":
        assert "已取消" in again.answer
    assert again.receipt == first.receipt
    stored = await backend.chat_service.actions.execute(
        aid, session_id="desk", user_id=USER, trace_id="direct-replay"
    )
    assert stored == ToolResult.model_validate_json(initial)
    async with backend.session_factory() as db:
        assert (await db.get(PendingActionRow, aid)).result_json == initial
        assert [await count(db, model) for model in (AuditLogRow, RefundRow, ReturnRow)] == effects
        trace = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == "confirm-again"))
        assert json.loads(trace.details_json)["outcomes"][0]["status"] == "existing"


async def test_replaying_an_unsuccessful_card_does_not_report_existing_success(backend):
    quote = await ask(backend, "desk", "取消订单 ORD10003", "proposal")
    async with backend.session_factory() as db:
        (await db.get(OrderRow, "ORD10003")).status = "shipped"
        await db.commit()
    for key in ("first", "second"):
        failed = await ask(backend, "desk", "确认", key, action=quote.pending_action.action_id)
        assert not failed.receipt and failed.outcomes[0]["status"] == "failed"


def test_migration_0006_roundtrip_adds_only_the_link_table():
    path = Path(__file__).resolve().parents[3] / "alembic" / "versions" / "0006_case_visibility.py"
    migration = runpy.run_path(str(path))
    assert (migration["down_revision"], migration["revision"]) == ("0005", "0006")
    engine = create_engine("sqlite://")
    try:
        with engine.begin() as connection:
            tables = [t for t in Base.metadata.sorted_tables if t.name != "handoff_sessions"]
            Base.metadata.create_all(connection, tables=tables)
            old = set(inspect(connection).get_table_names())
            with Operations.context(MigrationContext.configure(connection)):
                migration["upgrade"]()
                assert set(inspect(connection).get_table_names()) == old | {"handoff_sessions"}
                assert len(inspect(connection).get_foreign_keys("handoff_sessions")) == 3
                assert inspect(connection).get_pk_constraint("handoff_sessions")[
                    "constrained_columns"
                ] == ["case_id", "session_id"]
                migration["downgrade"]()
            assert set(inspect(connection).get_table_names()) == old
    finally:
        engine.dispose()
