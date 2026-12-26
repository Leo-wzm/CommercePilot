"""Session boundaries and scoped amendments against synthetic SQLite data."""

import json

import pytest
from sqlalchemy import func, select

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.memory.context import TurnContext, background_for
from app.memory.focus import live_focus
from app.repositories.models import CaseRow, MessageRow, OrderItemRow, PendingActionRow, SessionRow
from app.schemas.chat import ChatRequest
from app.services import cases
from eval.session.memory_boundaries import (
    BOUNDARIES,
    CORRECTIONS,
    ask,
    boundary,
    case_state,
    correction,
    setup_case,
)


@pytest.mark.parametrize(("sid", "query", "reset"), BOUNDARIES)
async def test_session_transition(backend, sid, query, reset):
    result = await boundary(backend, sid, query, reset)
    assert all(result.values()), result


@pytest.mark.parametrize(("sid", "query", "change", "ambiguous"), CORRECTIONS)
async def test_return_amendment(backend, sid, query, change, ambiguous):
    result = await correction(backend, sid, query, change, ambiguous, "ORD72001")
    assert all(result.values()), result


async def task_for(backend, sid):
    async with backend.session_factory() as db:
        return json.loads((await db.get(SessionRow, sid)).task_json)


async def test_switch_preserves_archive_but_rejects_old_card_and_implicit_case(backend):
    sid = "account-boundary"
    case_id = await setup_case(backend, sid, "ORD72002")
    async with backend.session_factory() as db:
        await cases.evidence(db, case_id, "u_demo", "synthetic-proof")
    original = await ask(backend, sid, "取消订单 ORD10003")
    card = original.pending_action.action_id
    await ask(backend, sid, "切换账号")
    follow = await ask(backend, sid, "继续办理之前的退货")
    assert not follow.pending_action and not follow.receipt and "72002" not in follow.answer
    with pytest.raises(InvalidRequestError):
        await backend.chat_service.chat(
            ChatRequest(message="确认", session_id=sid, user_id="u_demo", confirm_action_id=card),
            trace_id="stale-card",
        )
    async with backend.session_factory() as db:
        assert (await db.get(CaseRow, case_id)).proof_ref == "synthetic-proof"
        assert (await db.get(PendingActionRow, card)).status != "pending"
        assert (
            await db.scalar(
                select(func.count()).select_from(MessageRow).where(MessageRow.session_id == sid)
            )
            == 8
        )
    with pytest.raises(InvalidRequestError):
        await backend.chat_service.chat(
            ChatRequest(message="继续办理退货 ORD72002", session_id=sid, user_id="other"),
            trace_id="different-owner",
        )


@pytest.mark.parametrize("conflict", ["owner", "session", "line", "version", "stage"])
async def test_no_amendment_on_identity_line_or_revision_conflict(backend, conflict):
    sid, oid = "conflict", "ORD72003"
    cid = await setup_case(backend, sid, oid)
    async with backend.session_factory() as db:
        await cases.evidence(db, cid, "u_demo", "verified-original")
    async with backend.session_factory() as db:
        row = await db.get(CaseRow, cid)
        if conflict == "owner":
            row.user_id = "other"
        elif conflict == "session":
            row.session_id = "other"
        elif conflict == "version":
            row.version += 1
        elif conflict == "stage":
            row.stage = "handoff"
        else:
            row.item_id = await db.scalar(
                select(OrderItemRow.id).where(
                    OrderItemRow.order_id == oid, OrderItemRow.sku == "SKU-MUG-CUSTOM"
                )
            )
        await db.commit()
    before = await case_state(backend, cid)
    reply = await ask(backend, sid, "更正，耳机没有质量问题")
    assert not reply.pending_action and not reply.receipt
    assert await case_state(backend, cid) == before
    follow = await ask(backend, sid, f"继续办理退货 {oid}")
    assert not follow.pending_action and not follow.receipt
    assert await case_state(backend, cid) == before
    if conflict in {"line", "version"}:
        retry = await ask(backend, sid, f"帮我申请退货 {oid}")
        assert not retry.pending_action and not retry.receipt
        assert await case_state(backend, cid) == before


async def test_case_binding_is_not_model_background_and_expires_with_focus(backend):
    sid = "limited-binding"
    await setup_case(backend, sid, "ORD72004")
    task = await task_for(backend, sid)
    assert task["case_line"]["sku"] == "SKU-HEADSET"
    for stage in ("answer", "verify", "intent", "route", "retrieval", "tools"):
        projected = background_for(TurnContext(stage=stage, task=task)).get("task", {})
        assert not {"case_id", "case_line", "case_version", "proof_ref"} & projected.keys()
    expired = live_focus(
        task, backend.settings, utcnow().timestamp() + backend.settings.focus_ttl_seconds
    )
    assert not expired
    await ask(backend, sid, "查订单 ORD10003")
    changed = await task_for(backend, sid)
    assert changed["active_order_id"] == "ORD10003"
    assert not {"case_line", "case_id", "case_version"} & changed.keys()


async def test_lookup_between_correction_and_proof_preserves_open_return(backend):
    sid, oid = "read-interruption", "ORD72005"
    cid = await setup_case(backend, sid, oid)
    await ask(backend, sid, "更正，耳机是损坏了")
    await ask(backend, sid, "这单付过钱吗？")
    assert (await task_for(backend, sid))["stage"] == "needs_information"
    async with backend.session_factory() as db:
        await cases.evidence(db, cid, "u_demo", "verified-after-change")
    corrected = await ask(backend, sid, "更正，耳机没有质量问题")
    assert corrected.case_id == cid and not corrected.pending_action
    current = await case_state(backend, cid)
    assert not current["proof_ref"] and current["reason"] == "没有质量问题"
    follow = await ask(backend, sid, f"继续办理退货 {oid}")
    assert not follow.pending_action and not follow.receipt
