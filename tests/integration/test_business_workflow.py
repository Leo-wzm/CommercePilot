"""Observable business effects including cross-instance PostgreSQL races."""

import asyncio
import json
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.enums import ToolRisk
from app.core.exceptions import InvalidRequestError
from app.core.ids import new_trace_id
from app.core.task import goals_for, resolve_task
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    CaseRow,
    MessageRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
)
from app.repositories.order_repository import OrderRepository
from app.schemas.chat import ActionProposal, ChatRequest
from app.services.actions import ActionStore
from app.services.cases import evidence, handle
from app.services.eligibility import return_rule
from app.tools.factory import build_tool_registry


async def ask(backend, message, session=None, **kwargs):
    return await backend.chat_service.chat(
        ChatRequest(message=message, user_id="u_demo", session_id=session, **kwargs),
        trace_id=new_trace_id(),
    )


@pytest.mark.parametrize(
    "q",
    [
        "不要取消订单",
        "先别帮我取消",
        "我不想取消",
        "可以取消吗",
        "取消会有什么后果",
        "不要退款",
        "只查退款进度",
        "先不要退货",
        "取消订单后怎么恢复",
        "可以申请退款吗",
    ],
)
def test_no_write(q):
    assert all(g.mode != "apply" for g in goals_for(q))


def test_focus():
    task, _, _ = resolve_task(
        "查订单ORD10002的物流",
        {"active_order_id": "ORD10001", "active_sku": "SKU-1", "case_id": "old"},
    )
    assert task["active_order_id"] == "ORD10002"
    assert "active_sku" not in task and "case_id" not in task


@pytest.mark.asyncio
async def test_switch_then_ambiguous(backend):
    a = await ask(backend, "查订单ORD10003")
    b = await ask(backend, "改查ORD10001的物流", a.session_id)
    assert "SF1234567890" in b.answer
    c = await ask(backend, "那帮我取消这单", a.session_id)
    assert not c.pending_action and c.outcomes[0]["status"] == "blocked"
    d = await ask(backend, "取消ORD10003和ORD10001", a.session_id)
    assert not d.pending_action and "明确" in d.answer
    assert not (await ask(backend, "取消这单", a.session_id)).pending_action
    await ask(backend, "查订单ORD10003", a.session_id)
    await ask(backend, "查订单ORD00000", a.session_id)
    assert not (await ask(backend, "取消这单", a.session_id)).pending_action


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("oid", "expected"),
    [
        ("ORD10003", ["pending", "excluded", "skipped"]),
        ("ORD10001", ["skipped", "excluded", "completed"]),
    ],
)
async def test_conditions(backend, oid, expected):
    res = await ask(backend, oid + "如果没发货就取消，已经发货就帮我查物流，别退款")
    assert [o["status"] for o in res.outcomes] == expected
    assert bool(res.pending_action) == ("pending" in expected)
    if res.pending_action:
        assert res.pending_action.tool_name == "cancel_order"


@pytest.mark.asyncio
async def test_cup_and_proof(backend):
    first = await ask(backend, "ORD10002 这个杯子不喜欢，能退吗？")
    sid = first.session_id
    assert "定制" in first.answer and not first.pending_action
    second = await ask(backend, "实物印错了，和确认稿不一样，帮我退。", sid)
    assert second.case_id and second.outcomes[0]["next"] == "proof"
    third = await ask(backend, "材料交好了，帮我提交。", sid)
    assert not third.pending_action and third.case_id == second.case_id
    async with backend.session_factory() as db:
        with pytest.raises(InvalidRequestError):
            await evidence(db, second.case_id, "other", "proof01")
        await evidence(db, second.case_id, "u_demo", "proof01")
    proposed = await ask(backend, "材料交好了，帮我提交。", sid)
    assert proposed.pending_action and proposed.case_id == second.case_id
    confirmed = await ask(backend, "确认", sid, confirm_action_id=proposed.pending_action.action_id)
    assert confirmed.receipt["return_id"] in confirmed.answer
    read = await ask(backend, "这单的退货申请到哪一步了", sid)
    assert not read.pending_action and confirmed.receipt["return_id"] in read.answer
    async with backend.session_factory() as db:
        r = await db.get(ReturnRow, confirmed.receipt["return_id"])
        assert (r.case_id, r.action_id, r.quantity) == (
            second.case_id,
            proposed.pending_action.action_id,
            1,
        )
        assert not await db.scalar(select(RefundRow))
        assert (await db.get(CaseRow, r.case_id)).stage == "submitted"


@pytest.mark.asyncio
async def test_natural_day_boundaries(backend):
    async with backend.session_factory() as db:
        order = await OrderRepository(db).get_order("ORD10002")
        order.items[0].customized = False
        now = utcnow()
        for days, status in [(7, "eligible"), (8, "blocked")]:
            order.delivered_at = now - timedelta(days=days)
            assert return_rule(order, "不喜欢，未拆封", None, now).status == status
        for days, status in [(15, "eligible"), (16, "blocked")]:
            order.delivered_at = now - timedelta(days=days)
            assert return_rule(order, "破损", now, now).status == status


@pytest.mark.asyncio
async def test_request_reuse_and_conflict(backend):
    a = await ask(backend, "帮我申请退款 ORD10003", idempotency_key="once")
    b = await ask(backend, "帮我申请退款 ORD10003", idempotency_key="once")
    assert (
        a.pending_action and a.pending_action == b.pending_action and a.session_id == b.session_id
    )
    with pytest.raises(InvalidRequestError):
        await ask(backend, "帮我取消订单 ORD10001", idempotency_key="once")
    async with backend.session_factory() as db:
        assert await db.scalar(select(func.count()).select_from(MessageRow)) == 2
        traces = list(await db.scalars(select(AgentRunRow)))
        assert (
            len(traces) == 1
            and json.loads(traces[0].details_json)["outcomes"][0]["status"] == "pending"
        )


@pytest.mark.asyncio
async def test_revocation_and_state_change(backend):
    a = await ask(backend, "取消订单ORD10003")
    action = a.pending_action.action_id
    store = backend.chat_service.actions
    with pytest.raises(InvalidRequestError):
        await store.inspect(action, "notme", a.session_id, revoke=True)
    assert (await store.inspect(action, "u_demo", a.session_id, revoke=True))["status"] == "revoked"
    with pytest.raises(InvalidRequestError):
        await ask(backend, "确认", a.session_id, confirm_action_id=action)
    b = await ask(backend, "帮我退款 ORD10003")
    async with backend.session_factory() as db:
        (await db.get(OrderRow, "ORD10003")).total_cents = 1
        await db.commit()
    outcome = await ask(backend, "确认", b.session_id, confirm_action_id=b.pending_action.action_id)
    assert not outcome.receipt
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))


@pytest.mark.asyncio
async def test_handoff_freezes_card(backend):
    res = await ask(backend, "取消订单ORD10003")
    sid = res.session_id
    ticket = await ask(backend, "这单转人工", sid)
    ticket_id = ticket.receipt["ticket_id"]
    same = await ask(backend, "这单转人工", sid)
    assert same.receipt == ticket.receipt
    async with backend.session_factory() as db:
        await handle(db, ticket_id, "staff", None)
    assert not (
        await ask(backend, "确认", sid, confirm_action_id=res.pending_action.action_id)
    ).receipt
    assert not (await ask(backend, "帮我申请退款 ORD10003")).pending_action
    async with backend.session_factory() as db:
        with pytest.raises(InvalidRequestError):
            await handle(db, ticket_id, "other", "ok")
        await handle(db, ticket_id, "staff", "已联系")
    assert (await ask(backend, "取消订单ORD10003")).pending_action
    async with backend.session_factory() as db:
        assert (await db.get(TicketRow, ticket_id)).status == "resolved"


@pytest.mark.asyncio
async def test_refund_progress_no_second_write(backend):
    a = await ask(backend, "帮我退款 ORD10003")
    done = await ask(backend, "确认", a.session_id, confirm_action_id=a.pending_action.action_id)
    for text in ("再帮我退款 ORD10003", "查一下ORD10003退款进度"):
        retry = await ask(backend, text)
        assert not retry.pending_action and done.receipt["refund_id"] in retry.answer
    async with backend.session_factory() as db:
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
        assert await db.scalar(select(func.sum(RefundRow.amount_cents))) == 7900


@pytest.mark.asyncio
async def test_cross_card_two_stores(postgres_factory):
    settings = Settings(
        _env_file=None, database_url="postgresql+asyncpg://unused", app_env="testing"
    )
    stores = [ActionStore(postgres_factory, build_tool_registry(None), settings) for _ in range(2)]
    async with postgres_factory() as db:
        for i in range(2):
            await stores[i].save(
                db,
                ActionProposal(
                    action_id=f"a{i}",
                    tool_name="create_refund_request",
                    risk=ToolRisk.DESTRUCTIVE,
                    summary="refund",
                    arguments={"order_id": "ORD10003", "reason": "不想要了"},
                ),
                session_id=str(i),
                user_id="u_demo",
            )
        await db.commit()
    results = await asyncio.gather(
        *(
            stores[i % 2].execute(
                f"a{i%2}", user_id="u_demo", session_id=str(i % 2), trace_id=str(i)
            )
            for i in range(12)
        )
    )
    assert len({r.output["refund_id"] for r in results}) == 1
    async with postgres_factory() as db:
        assert await db.scalar(select(func.sum(RefundRow.amount_cents))) == 7900


@pytest.mark.asyncio
async def test_revoke_confirm_race(postgres_factory):
    store = ActionStore(
        postgres_factory,
        build_tool_registry(None),
        Settings(_env_file=None, database_url="postgresql+asyncpg://unused", app_env="testing"),
    )
    async with postgres_factory() as db:
        await store.save(
            db,
            ActionProposal(
                action_id="race",
                tool_name="cancel_order",
                risk=ToolRisk.DESTRUCTIVE,
                summary="cancel",
                arguments={"order_id": "ORD10003"},
            ),
            session_id="s",
            user_id="u_demo",
        )
        await db.commit()
    await asyncio.gather(
        store.inspect("race", "u_demo", "s", revoke=True),
        store.execute("race", session_id="s", user_id="u_demo", trace_id="tr"),
        return_exceptions=True,
    )
    async with postgres_factory() as db:
        card = await db.get(PendingActionRow, "race")
        order = await db.get(OrderRow, "ORD10003")
        assert (card.status, order.status) in {("revoked", "paid"), ("completed", "cancelled")}
