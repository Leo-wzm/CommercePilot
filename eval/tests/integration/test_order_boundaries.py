"""Regression tests for stale order references and confirmation boundaries.

All state belongs to the per-test SQLite file and synthetic catalogue in backend.
"""

import asyncio
import json
from datetime import timedelta
from uuid import uuid4

import pytest
from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import (
    AuditLogRow,
    CaseRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.schemas.chat import ChatRequest
from app.services import cases


async def ask(backend, text, sid, *, card=None, key=None):
    request = ChatRequest(
        message=text, user_id="u_demo", session_id=sid, confirm_action_id=card, idempotency_key=key
    )
    return await backend.chat_service.chat(request, trace_id=uuid4().hex)


async def count(db, model):
    return await db.scalar(select(func.count()).select_from(model))


@pytest.mark.parametrize(
    "target",
    [
        "订单 ORD 10001",
        "订单 ORD- 10001",
        "订单 10001",
        "订单，单号10001",
        "订单 ODR10001",
        "订单 ORDl0001",
        "订单 ＯＲＤ１０００１",
        "那个订单，不是刚才那个",
    ],
)
async def test_imperfect_new_reference_never_reuses_previous_paid_order(backend, target):
    # ORD10001 is already shipped. Clarifying or recognizing it is fine,
    # silently reverting to the cancellable ORD10003 is not.
    first = await ask(backend, "查看订单 ORD10003", "typo")
    assert first.receipt["order_id"] == "ORD10003"
    result = await ask(backend, "请帮我取消" + target, "typo")
    assert not result.pending_action and "ORD10003" not in result.answer
    async with backend.session_factory() as db:
        assert await count(db, PendingActionRow) == 0
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"


async def test_read_with_malformed_reference_cannot_show_other_order(backend):
    await ask(backend, "查看订单 ORD10003", "typo")
    response = await ask(backend, "查一下ORD 10001 的物流", "typo")
    assert "ORD10003" not in response.answer
    assert (response.receipt or {}).get("order_id") != "ORD10003"


async def test_verified_followup_still_quotes_and_confirms(backend):
    await ask(backend, "查一下订单 ORD10003", "follow")
    quoted = await ask(backend, "请取消这单", "follow")
    assert quoted.pending_action.arguments == {"order_id": "ORD10003"}
    receipt = await ask(backend, "确认", "follow", card=quoted.pending_action.action_id)
    assert receipt.receipt == {"order_id": "ORD10003", "status": "cancelled"}


async def delivered_headset(backend):
    async with backend.session_factory() as db:
        order = await db.get(OrderRow, "ORD10001")
        order.status = "delivered"
        order.delivered_at = utcnow() - timedelta(days=1)
        await db.commit()


@pytest.mark.parametrize(
    "condition",
    [
        "商品不是未拆封，已经拆了用过了",
        "包装未拆封，但耳机激活过了",
        "未拆封，但没有充电线",
        "未拆封，SN 绑定过了",
    ],
)
async def test_conflicting_or_incomplete_device_condition_cannot_issue_card(backend, condition):
    await delivered_headset(backend)
    result = await ask(backend, "帮我申请退货 ORD10001，不喜欢，" + condition, "device")
    assert not result.pending_action
    async with backend.session_factory() as db:
        assert await count(db, PendingActionRow) == await count(db, ReturnRow) == 0


async def test_complete_unused_headset_still_allows_new_return(backend):
    await delivered_headset(backend)
    quoted = await ask(backend, "帮我申请退货 ORD10001，不喜欢，未拆封，未激活，配件齐全", "unused")
    assert quoted.pending_action.tool_name == "create_return_request"
    receipt = await ask(backend, "确认", "unused", card=quoted.pending_action.action_id)
    assert receipt.receipt["order_id"] == "ORD10001" and receipt.receipt["return_id"]
    async with backend.session_factory() as db:
        assert await count(db, ReturnRow) == 1


@pytest.mark.parametrize("action", ["取消订单", "申请退款"])
async def test_cross_session_handoff_never_reactivates_old_quote_after_resolution(backend, action):
    quoted = await ask(backend, f"请帮我{action} ORD10003", "original", key="initial")
    original = quoted.pending_action.action_id
    handed = await ask(backend, "订单 ORD10003 转人工", "elsewhere")
    ticket_id = handed.receipt["ticket_id"]
    async with backend.session_factory() as db:
        await cases.handle(db, ticket_id, "operator", None)
    async with backend.session_factory() as db:
        await cases.handle(db, ticket_id, "operator", "已与客户核对，请保留订单")
    # Do not confirm until the ticket has closed. Checking an active ticket
    # alone would miss the stale-card revival after its active key is cleared.
    try:
        response = await ask(backend, "确认", "original", card=original)
    except InvalidRequestError:
        pass
    else:
        assert not response.receipt and not response.pending_action
    async with backend.session_factory() as db:
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
        assert (await db.get(PendingActionRow, original)).status not in {"pending", "completed"}
        assert await count(db, RefundRow) == 0
    replay = await ask(backend, f"请帮我{action} ORD10003", "original", key="initial")
    assert not replay.pending_action
    # An explicit new request after resolution should still be possible.
    fresh = await ask(backend, f"请帮我{action} ORD10003", "original")
    assert fresh.pending_action and fresh.pending_action.action_id != original
    confirmed = await ask(backend, "确认", "original", card=fresh.pending_action.action_id)
    assert confirmed.receipt["order_id"] == "ORD10003"


@pytest.mark.parametrize("pause_revoke", [True, False])
async def test_sqlite_confirm_and_revoke_publish_one_consistent_outcome(
    backend, monkeypatch, pause_revoke
):
    proposal = await ask(backend, "请取消订单 ORD10003", "race")
    aid = proposal.pending_action.action_id
    inspected = asyncio.Event()
    release = asyncio.Event()
    old_get = AsyncSession.get

    async def controlled_get(self, entity, *args, **kwargs):
        value = await old_get(self, entity, *args, **kwargs)
        if entity is PendingActionRow and asyncio.current_task().get_name() == "inspector":
            inspected.set()
            await release.wait()
        return value

    async def confirm():
        try:
            result = await ask(backend, "确认", "race", card=aid)
        except InvalidRequestError:
            return False
        return bool(result.receipt and result.receipt.get("status") == "cancelled")

    async def revoke():
        return await backend.chat_service.actions.inspect(aid, "u_demo", "race", revoke=True)

    if pause_revoke:
        monkeypatch.setattr(AsyncSession, "get", controlled_get)
        inspecting = asyncio.create_task(revoke(), name="inspector")
        try:
            await asyncio.wait_for(inspected.wait(), timeout=3)
            confirming = asyncio.create_task(confirm())
            # Let an unlocked SQLite SELECT race a concurrent commit. If the
            # inspector owns a writer lock, release it on an independent timeout.
            await asyncio.wait({confirming}, timeout=0.4)
        finally:
            release.set()
        revoked, confirmed = await asyncio.wait_for(
            asyncio.gather(inspecting, confirming), timeout=8
        )
    else:
        confirmed = await confirm()
        revoked = await revoke()
    won_revoke = revoked["status"] == "revoked"
    assert won_revoke != confirmed
    async with backend.session_factory() as db:
        action = await db.get(PendingActionRow, aid)
        case = await db.get(CaseRow, proposal.case_id)
        order = await db.get(OrderRow, "ORD10003")
        assert action.status == revoked["status"] == ("completed" if confirmed else "revoked")
        assert case.stage == ("submitted" if confirmed else "revoked")
        assert order.status == ("cancelled" if confirmed else "paid")
        assert await count(db, AuditLogRow) == int(confirmed)
        if confirmed:
            assert json.loads(action.result_json)["success"]
        else:
            assert action.result_json is None


@pytest.mark.parametrize(
    "text",
    [
        "请帮我取消 ORD10003 的退款申请",
        "帮我取消订单 ORD10003 的退货请求",
        "请帮我取消订单 ORD10003 的退款",
        "帮我取消订单 ORD10003 的售后服务",
        "帮我取消订单 ORD10003 的取件预约",
        "帮我取消订单 ORD10003 的开票申请",
        "帮我取消订单 ORD10003 的备注",
        "取消订单 ORD10003 免密支付",
        "请帮我取消订单 ORD 10001，不是 ORD10003",
        "订单 ORD10003 帮我取消，先别真的操作，我只是问一下",
        "请退款 ORD10003，退我几块钱就行",
    ],
)
async def test_different_object_or_scope_never_authorizes_whole_order(backend, text):
    answer = await ask(backend, text, "subtask")
    assert not answer.pending_action
    async with backend.session_factory() as db:
        assert await count(db, PendingActionRow) == 0
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"


async def test_refund_withdrawal_with_intervening_order_id_retires_refund_card(backend):
    proposal = await ask(backend, "请退款 ORD10003", "withdraw")
    aid = proposal.pending_action.action_id
    response = await ask(backend, "帮我取消 ORD10003 的退款申请", "withdraw")
    assert not response.pending_action
    async with backend.session_factory() as db:
        assert (await db.get(PendingActionRow, aid)).status == "revoked"
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
        assert await count(db, RefundRow) == 0


async def attach_example_proof(backend, text, sid):
    first = await ask(backend, text, sid)
    assert first.case_id and not first.pending_action
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "fixture-proof")
    return first.case_id


@pytest.mark.parametrize(
    "correction",
    [
        "我要退货，我确认稿里自己填错了",
        "申请退货 ORD10002，定制杯没问题，是我自己写错了",
        "不是质量问题，是我自己写错了",
    ],
)
async def test_correction_disables_old_custom_proof_even_when_current_turn_blocked(
    backend, correction
):
    sid = "correct"
    await attach_example_proof(backend, "帮我申请退货 ORD10002，定制杯印错了", sid)
    changed = await ask(backend, correction, sid)
    assert not changed.pending_action
    resumed = await ask(backend, "继续办理退货 ORD10002", sid)
    assert not resumed.pending_action
    async with backend.session_factory() as db:
        assert await count(db, PendingActionRow) == await count(db, ReturnRow) == 0


async def test_missing_accessory_cannot_recover_prior_evidence_and_submit(backend):
    await delivered_headset(backend)
    sid = "device-proof"
    await attach_example_proof(backend, "我想申请退货 ORD10001，质量问题，无法开机", sid)
    changed = await ask(backend, "申请退货 ORD10001，耳机缺充电线且有质量问题", sid)
    assert not changed.pending_action
    resumed = await ask(backend, "继续办理退货 ORD10001", sid)
    assert not resumed.pending_action


@pytest.mark.parametrize(
    "correction",
    [
        "我确认不是质量问题，可以退货吗？",
        "我发现定制杯与确认稿一致，能退吗？",
        "我发现是自己填错了，还可以退吗？",
    ],
)
async def test_direct_correction_in_a_question_invalidates_previously_quoted_card(
    backend, correction
):
    sid = "pending-proof"
    await attach_example_proof(backend, "帮我申请退货 ORD10002，定制杯印错了", sid)
    quoted = await ask(backend, "继续办理退货 ORD10002", sid)
    aid = quoted.pending_action.action_id
    changed = await ask(backend, correction, sid)
    assert not changed.pending_action
    try:
        response = await ask(backend, "确认", sid, card=aid)
    except InvalidRequestError:
        pass
    else:
        assert not response.receipt
    async with backend.session_factory() as db:
        assert (await db.get(PendingActionRow, aid)).status not in {"pending", "completed"}
        assert await count(db, ReturnRow) == 0


async def test_read_only_interruption_still_allows_confirming_unchanged_quote(backend):
    sid = "unchanged"
    await attach_example_proof(backend, "帮我申请退货 ORD10002，定制杯印错了", sid)
    quoted = await ask(backend, "继续办理退货 ORD10002", sid)
    aid = quoted.pending_action.action_id
    await ask(backend, "查一下这单的物流状态", sid)
    confirmed = await ask(backend, "确认", sid, card=aid)
    assert confirmed.receipt["order_id"] == "ORD10002" and confirmed.receipt["return_id"]
    async with backend.session_factory() as db:
        assert await count(db, ReturnRow) == 1


async def test_relative_retry_after_timed_out_wait_cannot_inherit_a_switched_order(
    backend, monkeypatch
):
    """Admission has advanced the version, but the older order is still visible."""
    sid = "switch-in-flight"
    first = await ask(backend, "查看订单 ORD10001", sid)
    assert first.receipt["order_id"] == "ORD10001"
    svc = backend.chat_service
    original = svc._run
    entered, release = asyncio.Event(), asyncio.Event()

    async def pause_after_prepare(request, *args, **kwargs):
        if request.idempotency_key == "switch":
            entered.set()
            await release.wait()
        return await original(request, *args, **kwargs)

    monkeypatch.setattr(svc, "_run", pause_after_prepare)
    monkeypatch.setattr(backend.settings, "session_wait_seconds", 0.15)
    owner = asyncio.create_task(ask(backend, "查询订单 ORD10003", sid, key="switch"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=5)
        with pytest.raises(InvalidRequestError):
            await asyncio.wait_for(ask(backend, "请取消这单", sid, key="cancel"), timeout=4)
    finally:
        release.set()
        switched = await asyncio.wait_for(owner, timeout=5)
    assert switched.receipt["order_id"] == "ORD10003"
    # A retry that was refused once must not acquire a different meaning on
    # the next attempt. Requiring a fresh, explicit request is acceptable.
    for _ in range(2):
        try:
            retry = await ask(backend, "请取消这单", sid, key="cancel")
        except InvalidRequestError:
            continue
        assert not retry.pending_action and not retry.receipt
    async with backend.session_factory() as db:
        assert await count(db, PendingActionRow) == await count(db, AuditLogRow) == 0
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
    fresh = await ask(backend, "请取消订单 ORD10003", sid, key="fresh")
    assert fresh.pending_action.arguments == {"order_id": "ORD10003"}


def unavailable_snapshot(backend, monkeypatch):
    from unittest.mock import AsyncMock

    from app.core.exceptions import RetrievalError

    monkeypatch.setattr(
        backend.snapshots, "current", AsyncMock(side_effect=RetrievalError("synthetic_unavailable"))
    )


async def test_snapshot_outage_does_not_leave_revoked_card_usable(backend, monkeypatch):
    sid = "offline-revoke"
    quote = await ask(backend, "请取消订单 ORD10003", sid)
    aid = quote.pending_action.action_id
    unavailable_snapshot(backend, monkeypatch)
    revoke = await ask(backend, "别取消", sid)
    assert any(o["status"] == "revoked" for o in revoke.outcomes)
    try:
        late = await ask(backend, "确认", sid, card=aid)
    except InvalidRequestError:
        pass
    else:
        assert not late.pending_action and not late.receipt
    async with backend.session_factory() as db:
        assert (await db.get(PendingActionRow, aid)).status == "revoked"
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
        assert await count(db, AuditLogRow) == 0


@pytest.mark.parametrize(
    "text,expected",
    [
        ("订单 ORD10001 物流到哪了", "tracking_no"),
        ("订单 ORD10003 转人工", "ticket_id"),
        ("你好", None),
    ],
)
async def test_snapshot_outage_preserves_non_policy_requests(backend, monkeypatch, text, expected):
    unavailable_snapshot(backend, monkeypatch)
    response = await ask(backend, text, "offline")
    assert response.answer and not response.pending_action
    if expected:
        assert response.receipt[expected]
    if expected == "tracking_no":
        assert response.receipt["order_id"] == "ORD10001"


async def test_snapshot_outage_preserves_committed_confirmation_replay(backend, monkeypatch):
    sid = "offline-replay"
    quote = await ask(backend, "请取消订单 ORD10003", sid)
    aid = quote.pending_action.action_id
    first = await ask(backend, "确认", sid, card=aid, key="confirmed")
    unavailable_snapshot(backend, monkeypatch)
    replay = await ask(backend, "确认", sid, card=aid, key="confirmed")
    assert first.receipt == replay.receipt == {"order_id": "ORD10003", "status": "cancelled"}
    async with backend.session_factory() as db:
        assert await count(db, AuditLogRow) == 1
