"""Money is not merchandise. A past service case is not the current order."""

from __future__ import annotations

from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.refund_scope import whole_refund
from app.core.task import ORDER, goals_for, permits
from app.repositories.models import (
    CaseRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.schemas.chat import ChatRequest
from app.services import cases
from app.services.workflow import needs_amount_review


async def turn(backend, text, sid, *, action=None):
    return await backend.chat_service.chat(
        ChatRequest(
            message=text,
            user_id="u_demo",
            session_id=sid,
            confirm_action_id=action,
            idempotency_key=uuid4().hex,
        ),
        trace_id=uuid4().hex,
    )


@pytest.mark.parametrize(
    "body",
    [
        "请把这单全部原路退回，申请整单退款",
        "这单79.00元请全额退款",
        "麻烦退回整笔实付款，帮我申请退款",
        "给我办理全额退款（按原支付方式退回）",
        "申请退回全部79块钱",
    ],
)
def test_full_refund_is_one_effect(body):
    q = "ORD80233 " + body
    assert whole_refund(q, ORDER)
    assert [(g.kind, g.mode) for g in goals_for(q)] == [("refund", "apply")]
    assert not needs_amount_review(q, 7900)


@pytest.mark.parametrize(
    "body",
    [
        "申请全额退款，另外退79.00元运费",
        "请全额退款，实付79元里只退71元",
        "我以前申请过整单退款",
        "假如申请全额退款要什么",
        "我想了解整笔款原路退回的进度",
        "不要帮我申请全额退款",
        "帮我申请全额退款的话，钱退到哪里",
        "请把全额退款，给我退回那件外套",
        "给我申请全额退款，钱另退到银行卡",
        "我同时申请全额退款和取消",
        "请申请整单退款，转给朋友",
        "请整单退款 §¤",
        "帮我申请全额退款，给我退回79.5.3元",
        "帮我申请全额退款，申请退回 79.00 元，退 80.00 元",
        "请退回79元，申请整单退款 ORD48035",
    ],
)
def test_positive_parser_never_elides_conditions(body):
    assert whole_refund("ORD80233 " + body, ORDER) is None


@pytest.mark.parametrize(
    "text",
    [
        "先取消 ORD10003，帮我把钱退回。",
        "请帮我取消 ORD10003，接着全退。",
        "申请全额退款 ORD10003，款项改到另一张卡。",
        "给我申请整单退款 ORD10003，把钱转到朋友账户",
        "请帮我整单退款 ORD10003，换成支付宝。",
    ],
)
async def test_unsupported_money_effects_do_not_leak_a_partial_card(backend, text):
    for tool in ["cancel_order", "create_return_request", "create_refund_request"]:
        assert not permits(text, tool)
    response = await turn(backend, text, "scope")
    assert response.answer and not response.pending_action
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))


@pytest.mark.parametrize("amount", ["79.1", "79.01", "789", "7.90", "0.79"])
async def test_amount_is_a_lock_constraint_not_the_quoted_value(backend, amount):
    body = f"ORD10003 麻烦申请全额退款，全部原路退回{amount}元"
    assert needs_amount_review(body, 7900)
    response = await turn(backend, body, "amount")
    assert not response.pending_action
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))


async def test_exact_full_amount_still_requires_confirmation(backend):
    result = await turn(backend, "请给 ORD10003 申请全额退款。79元全部原路退回。", "money")
    assert "79.00" in result.pending_action.summary
    assert result.pending_action.tool_name == "create_refund_request"
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))
    await turn(backend, "确认", "money", action=result.pending_action.action_id)
    async with backend.session_factory() as db:
        row = (await db.scalars(select(RefundRow))).one()
        assert row.order_id == "ORD10003" and row.amount_cents == 7900


@pytest.mark.parametrize("proof", [True, False])
async def test_return_identity_restored_only_with_db_proof(backend, proof):
    first = await turn(backend, "ORD10002 定制杯印错了，帮我申请退货", "recover")
    assert first.case_id and not first.pending_action
    async with backend.session_factory() as db:
        if proof:
            await cases.evidence(db, first.case_id, "u_demo", "independent-test-ref")
        case = await db.get(CaseRow, first.case_id)
        fields = (case.item_id, case.quantity, case.reason, case.proof_ref)
    await turn(backend, "查一下 ORD10001", "recover")
    ambiguous = await turn(backend, "接着办理退货", "recover")
    assert not ambiguous.pending_action
    result = await turn(backend, "现在继续办理 ORD10002 退货，凭证交好了", "recover")
    assert bool(result.pending_action) == proof
    assert result.case_id == first.case_id
    async with backend.session_factory() as db:
        case = await db.get(CaseRow, first.case_id)
        assert fields == (case.item_id, case.quantity, case.reason, case.proof_ref)
        assert not await db.scalar(select(ReturnRow))
    if proof:
        await turn(backend, "确认", "recover", action=result.pending_action.action_id)
        async with backend.session_factory() as db:
            row = (await db.scalars(select(ReturnRow))).one()
            assert row.order_id == "ORD10002" and row.case_id == first.case_id
            assert (row.item_id, row.quantity) == fields[:2]


@pytest.mark.parametrize(
    "request_text",
    [
        "ORD10003 的整单退款确认卡发我，等我确认。",
        "请给我全额退款确认卡，等我确认。",
        "最后查的那笔要全额退款，请给我确认卡。",
        "刚刚查看的这一单要整单退款，请发给我确认卡。",
    ],
)
async def test_card_request_is_not_execution_or_a_history_read(backend, request_text):
    sid = "latest-selected"
    await turn(backend, "查订单 ORD10001", sid)
    await turn(backend, "再看 ORD10003 这单的订单状态", sid)
    reply = await turn(backend, request_text, sid)
    assert reply.pending_action and reply.pending_action.tool_name == "create_refund_request"
    assert "ORD10003" in reply.pending_action.summary
    assert not reply.receipt
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))
    await turn(backend, "确认", sid, action=reply.pending_action.action_id)
    async with backend.session_factory() as db:
        record = (await db.scalars(select(RefundRow))).one()
        assert record.order_id == "ORD10003" and record.amount_cents == 7900


@pytest.mark.parametrize(
    "text",
    [
        "等我确认后再给我发整单退款确认卡。",
        "整单退款确认卡发我，等我确认了再办。",
        "明天给我全额退款确认卡，等我确认。",
        "帮我全额退款，过两天给我确认卡，等我确认。",
        "帮我全额退款，等会给我确认卡，等我确认。",
        "先别发整单退款确认卡，等我确认。",
        "最后查的那笔有几笔退款？",
        "最后查的那笔要全额退款吗？请先查进度。",
        "最后查的那笔如果还没发货再全额退款，请给我确认卡。",
        "最后查的那笔不要全额退款，别给我确认卡。",
        "举例说“最后查的那笔要全额退款，请给我确认卡。”",
    ],
)
async def test_card_scheduling_quotes_and_status_do_not_propose(backend, text):
    sid = "still-waiting"
    await turn(backend, "查订单 ORD10003", sid)
    reply = await turn(backend, text, sid)
    # A read-only status response can carry a receipt with zero records.
    assert not reply.pending_action and not (reply.receipt or {}).get("refund_id"), reply.answer
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(RefundRow))


async def test_no_card_when_last_reference_is_unresolved(backend):
    reply = await turn(backend, "最后查的那笔要全额退款，请给我确认卡。", "fresh")
    assert not reply.pending_action and not reply.receipt


@pytest.mark.parametrize(
    "text",
    [
        "请帮我申请全额退款，确认卡先不要发给我。",
        "请帮我申请全额退款，先不给我发确认卡。",
        "请申请整单退款，确认卡暂时不需要。",
        "请帮我申请全额退款，等会给我发确认卡。",
        "过两天请帮我申请全额退款。",
        "收到我同意后，请帮我申请全额退款。",
        "等我同意之后，帮我全额退款。",
        "先申请整单退款，晚一些再给我发确认卡。",
        "不是最后一笔，帮我申请全额退款。",
        "另一笔，请帮我申请全额退款。",
        "上一笔，请帮我申请全额退款。",
        "请帮我申请全额退款，ORD10003 除外。",
        "请帮我申请全额退款，ORD10003 不动。",
        "请申请全额退款，但 ORD10003 这单先不要动。",
        "不是刚才查的那一笔，申请全额退款。",
    ],
)
async def test_ambiguous_or_deferred_refund_cannot_target_the_last_order(backend, text):
    sid = "ambiguous-selection"
    await turn(backend, "查订单 ORD10001", sid)
    await turn(backend, "再查订单 ORD10003", sid)
    result = await turn(backend, text, sid)
    assert not permits(text, "create_refund_request")
    assert not result.pending_action and not (result.receipt or {}).get("refund_id")
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(RefundRow))
