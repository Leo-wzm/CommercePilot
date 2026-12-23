import asyncio
from datetime import timedelta

import pytest
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.enums import OrderStatus, ToolRisk
from app.core.exceptions import InvalidRequestError, ToolExecutionError
from app.core.request_scope import get_db_session
from app.core.time import utcnow
from app.repositories.models import AuditLogRow, OrderRow, PendingActionRow, RefundRow
from app.repositories.order_repository import OrderRepository
from app.schemas.chat import ActionProposal, ChatRequest
from app.services.actions import ActionStore
from app.tools.factory import build_tool_registry


def proposal(id="act_test", name="create_refund_request"):
    args = {"order_id": "ORD10003"}
    if name == "create_refund_request":
        args["reason"] = "不想要了"
    return ActionProposal(
        action_id=id,
        tool_name=name,
        arguments=args,
        risk=ToolRisk.DESTRUCTIVE,
        summary="请确认订单 ORD10003",
    )


async def save(store, action):
    async with store.factory() as db:
        await store.save(db, action, session_id="session", user_id="u_demo")
        await db.commit()


@pytest.mark.asyncio
async def test_restart_and_concurrent_confirmations_share_one_result(backend):
    first = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    await save(first, proposal())
    second = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    results = await asyncio.gather(
        *[
            store.execute("act_test", session_id="session", user_id="u_demo", trace_id=f"trace_{i}")
            for i, store in enumerate([first, second, first, second])
        ]
    )
    assert all(result.success for result in results)
    assert len({result.output["refund_id"] for result in results}) == 1
    async with backend.session_factory() as db:
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        assert await db.scalar(select(func.count()).select_from(AuditLogRow)) == 1
        row = await db.get(PendingActionRow, "act_test")
        assert row.status == "completed"


@pytest.mark.asyncio
async def test_expiry_rejects_execution_but_completed_retry_survives_expiry(backend):
    store = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    await save(store, proposal("expired"))
    async with backend.session_factory() as db:
        row = await db.get(PendingActionRow, "expired")
        row.expires_at = utcnow() - timedelta(seconds=1)
        await db.commit()
    with pytest.raises(InvalidRequestError, match="过期"):
        await store.execute("expired", session_id="session", user_id="u_demo", trace_id="t")
    await save(store, proposal("done"))
    result = await store.execute("done", session_id="session", user_id="u_demo", trace_id="t")
    async with backend.session_factory() as db:
        (await db.get(PendingActionRow, "done")).expires_at = utcnow() - timedelta(seconds=1)
        await db.commit()
    assert (
        await store.execute("done", session_id="session", user_id="u_demo", trace_id="retry")
        == result
    )


@pytest.mark.asyncio
async def test_latest_order_state_and_parameter_fingerprint_are_checked(backend):
    store = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    await save(store, proposal("changed", "cancel_order"))
    async with backend.session_factory() as db:
        (await db.get(OrderRow, "ORD10003")).status = "shipped"
        await db.commit()
    result = await store.execute("changed", session_id="session", user_id="u_demo", trace_id="t")
    assert not result.success
    async with backend.session_factory() as db:
        assert (await db.get(OrderRow, "ORD10003")).status == "shipped"
        assert (await db.get(PendingActionRow, "changed")).status == "failed"
    await save(store, proposal("tampered", "cancel_order"))
    async with backend.session_factory() as db:
        (await db.get(PendingActionRow, "tampered")).arguments_json = '{"order_id":"ORD10001"}'
        await db.commit()
    with pytest.raises(InvalidRequestError, match="参数"):
        await store.execute("tampered", session_id="session", user_id="u_demo", trace_id="t")


@pytest.mark.asyncio
async def test_pg_row_locks_prevent_multi_instance_duplicate_effects(postgres_factory):
    settings = Settings(
        _env_file=None, database_url="postgresql+asyncpg://unused", app_env="testing"
    )
    registry = build_tool_registry(None)
    first = ActionStore(postgres_factory, registry, settings)
    second = ActionStore(postgres_factory, registry, settings)
    await save(first, proposal())
    results = await asyncio.gather(
        *[
            (first if i % 2 else second).execute(
                "act_test", session_id="session", user_id="u_demo", trace_id=str(i)
            )
            for i in range(12)
        ]
    )
    assert len({result.output["refund_id"] for result in results}) == 1
    async with postgres_factory() as db:
        assert await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        assert await db.scalar(select(func.count()).select_from(AuditLogRow)) == 1


@pytest.mark.asyncio
async def test_followup_proposal_and_confirmation_restore_session_state(backend):
    chat = backend.chat_service
    first = await chat.chat(
        ChatRequest(message="查订单 ORD10003", user_id="u_demo"), trace_id="first"
    )
    assert "ORD10003" in first.answer
    async with backend.session_factory() as db:
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
    followup = await chat.chat(
        ChatRequest(message="那帮我取消这单", user_id="u_demo", session_id=first.session_id),
        trace_id="second",
    )
    assert followup.pending_action.arguments == {"order_id": "ORD10003"}
    confirmed = ChatRequest(
        message="确认执行",
        user_id="u_demo",
        session_id=first.session_id,
        confirm_action_id=followup.pending_action.action_id,
    )
    assert "已取消" in (await chat.chat(confirmed, trace_id="third")).answer
    assert "已取消" in (await chat.chat(confirmed, trace_id="retry")).answer
    with pytest.raises(InvalidRequestError, match="会话"):
        await chat.chat(
            ChatRequest(message="你好", user_id="other", session_id=first.session_id),
            trace_id="other",
        )


@pytest.mark.asyncio
async def test_transient_failure_rolls_back_effect_and_keeps_action_retryable(backend, monkeypatch):
    store = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    await save(store, proposal("rollback", "cancel_order"))
    tool = store.registry.get("cancel_order")
    original = tool.execute

    async def fail_after_write(parsed, context):
        db = get_db_session()
        await OrderRepository(db).update_status(parsed.order_id, OrderStatus.CANCELLED)
        await db.flush()
        raise ToolExecutionError("transient outage after a database write")

    monkeypatch.setattr(tool, "execute", fail_after_write)
    with pytest.raises(ToolExecutionError):
        await store.execute("rollback", session_id="session", user_id="u_demo", trace_id="fail")
    async with backend.session_factory() as db:
        assert (await db.get(OrderRow, "ORD10003")).status == "paid"
        assert (await db.get(PendingActionRow, "rollback")).status == "pending"
    monkeypatch.setattr(tool, "execute", original)
    result = await store.execute(
        "rollback", session_id="session", user_id="u_demo", trace_id="retry"
    )
    assert result.success
