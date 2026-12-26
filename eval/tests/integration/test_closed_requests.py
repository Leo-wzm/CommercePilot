"""Mentioning a historical order does not grant a fresh lookup after an opt-out."""

import re
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import event

from app.core.request_intent import scope_turn
from app.repositories.models import PendingActionRow
from app.schemas.chat import ChatRequest
from eval.session.call_budget_study import service_for
from eval.session.memory_boundaries import ask

PREVIOUS = "我刚说要退 ORD10001 那双鞋，"


@pytest.mark.parametrize(
    "ending",
    [
        "售后这边先到这里，辛苦了。",
        "想了下不退了。",
        "还是留着吧，谢谢。",
        "想了下还是留下。售后这边先到这里，辛苦了。",
    ],
)
async def test_completed_conversation_does_not_read_account(backend, ending):
    model = AsyncMock()
    model.generate.side_effect = AssertionError("A closed request has no model work")
    service = service_for(backend, backend.settings, model)
    reads = []

    def observe(conn, cursor, statement, params, context, many):
        if re.search(
            r"\b(?:from|join)\s+(?:orders|order_items|refunds|returns)\b", statement, re.I
        ):
            reads.append(statement.split()[0])

    event.listen(backend.engine.sync_engine, "before_cursor_execute", observe)
    try:
        reply = await service.chat(
            ChatRequest(message=PREVIOUS + ending, user_id="u_demo"), trace_id="no-lookup"
        )
    finally:
        event.remove(backend.engine.sync_engine, "before_cursor_execute", observe)
    assert not reads and not reply.receipt and not reply.pending_action
    assert "本轮不再查询" in reply.answer and "ORD10001" not in reply.answer
    model.generate.assert_not_awaited()


@pytest.mark.parametrize(
    "text",
    [
        "如果不退了，手续费要多少？",
        "先查物流，想了下不退了。",
        "不退了，帮我查实付金额。",
        "怎么撤销确认卡？",
        "我没说不退了。",
        "ORD10001，ORD10002 不退了",
        "另外帮我退货 ORD10002。",
        "先别申请，麻烦看下物流",
        "我不是说不退了",
    ],
)
def test_not_a_terminal_statement(text):
    result = scope_turn(text)
    assert not (result.reply or "").startswith("好的，本轮不再查询")


@pytest.mark.parametrize("ending", ["不退了", "还是留着吧", "售后这边先到这里，辛苦了。"])
async def test_pending_card_is_revoked_not_submitted(backend, ending):
    sid = "close-after-proposal"
    offered = await ask(backend, sid, "帮我申请退款 ORD10003")
    assert offered.pending_action
    result = await ask(backend, sid, ending)
    assert not result.pending_action and not result.receipt
    async with backend.session_factory() as db:
        saved = await db.get(PendingActionRow, offered.pending_action.action_id)
        assert saved.status == "revoked"
