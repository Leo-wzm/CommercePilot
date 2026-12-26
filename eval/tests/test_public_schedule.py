"""Public store reads are isolated from private verification and transaction lifetime."""

import asyncio
import json
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.core.enums import ToolRisk
from app.core.request_scope import get_db_session, request_session
from app.mcp.adapter import merge_mcp_tools
from app.mcp.runtime import LOCAL_CATALOG
from app.repositories.models import AgentRunRow, MessageRow, PendingActionRow, SessionLease
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import operations
from app.tools.registry import ToolRegistry

STORE = "mcp_store_hours"
WAREHOUSE = "mcp_warehouse_cutoff"
MIXED = "查 ORD10001 的物流，周末客服几点上班？仓库几点截单？"


def sample():
    registry = merge_mcp_tools(ToolRegistry(), LOCAL_CATALOG)
    state = {
        "operational_facts": ("cutoff", "night", "hours", "night"),
        "user_id": "u_demo",
        "session_id": "private",
        "trace_id": "test-trace",
        "idempotency_key": "private-key",
        "tool_results": [],
    }
    reply = ChatResponse(
        answer="物流已核对。",
        trace_id=state["trace_id"],
        session_id=state["session_id"],
        receipt={"order_id": "ORD10001"},
        outcomes=[{"goal": "logistics", "status": "completed"}],
    )
    return registry, state, reply


@pytest.mark.parametrize("mode", ["serial", "parallel"])
async def test_order_dedupe_and_context_isolation(backend, monkeypatch, mode):
    registry, state, reply = sample()
    finished = []
    seen = []
    warehouse_done = asyncio.Event()

    def wrap(tool):
        run = tool.run

        async def observe(args, ctx):
            with pytest.raises(RuntimeError, match="request-scoped"):
                get_db_session()
            seen.append((args, ctx))
            if tool.name == STORE and mode == "parallel":
                await warehouse_done.wait()
            if tool.name == WAREHOUSE:
                warehouse_done.set()
            finished.append(tool.name)
            return await run(args, ctx)

        return observe

    for tool in registry.all():
        monkeypatch.setattr(tool, "run", wrap(tool))
    async with request_session(backend.session_factory) as db:
        batch = await operations.prepare(state, reply, registry, 2, mode=mode, timeout_seconds=1)
        assert get_db_session() is db
        assert state["step_count"] == 2
        assert not state["tool_results"] and reply.answer == "物流已核对。"
        event = await operations.append(state, reply, registry, 2, batch=batch)
    assert finished == ([STORE, WAREHOUSE] if mode == "serial" else [WAREHOUSE, STORE])
    assert len(seen) == 2 and seen[0][1] is not seen[1][1]
    for args, ctx in seen:
        assert args == {} and ctx.model_dump(exclude_none=True) == {
            "user_id": "anonymous",
            "session_id": "public",
            "trace_id": state["trace_id"],
        }
    assert [t["name"] for t in event["tools"]] == [STORE, WAREHOUSE]
    assert [r.name for r in state["tool_results"]] == [STORE, WAREHOUSE]
    assert [o["goal"] for o in reply.outcomes] == ["logistics", "hours", "night", "cutoff"]
    assert all(o["status"] == "completed" for o in reply.outcomes)
    assert reply.outcomes[1]["checked_at"] == reply.outcomes[2]["checked_at"]


@pytest.mark.parametrize("mode", ["serial", "parallel"])
@pytest.mark.parametrize("fault", ["error", "timeout", "cancelled", "unverified"])
async def test_failure_is_local_and_preserves_receipt(monkeypatch, mode, fault):
    registry, state, reply = sample()

    async def bad_call(*_args):
        if fault == "timeout":
            await asyncio.Event().wait()
        if fault == "cancelled":
            raise asyncio.CancelledError
        if fault == "unverified":
            return ToolResult(name="submit_refund", success=True, output={"weekday": "sensitive"})
        raise RuntimeError("sensitive")

    monkeypatch.setattr(registry.get(STORE), "run", bad_call)
    batch = await operations.prepare(state, reply, registry, 2, mode=mode, timeout_seconds=0.05)
    event = await operations.append(state, reply, registry, 2, batch=batch)
    assert state["step_count"] == 2
    assert [x["status"] for x in event["tools"]] == [fault, "ok"]
    assert [o["status"] for o in reply.outcomes] == [
        "completed",
        "incomplete",
        "incomplete",
        "completed",
    ]
    assert reply.receipt == {"order_id": "ORD10001"} and "16:00" in reply.answer
    assert [r.name for r in state["tool_results"]] == [WAREHOUSE]
    assert "sensitive" not in reply.model_dump_json() + json.dumps(event)
    assert not reply.pending_action


@pytest.mark.parametrize(
    "attribute,value",
    [
        ("name", "submit_refund"),
        ("name", WAREHOUSE),
        ("risk", ToolRisk.WRITE),
        ("risk", ToolRisk.DESTRUCTIVE),
        ("read_only", False),
        ("transport", "http"),
    ],
)
async def test_untrusted_proxy_never_runs_or_consumes_slot(monkeypatch, attribute, value):
    registry, state, reply = sample()
    tool = registry.get(STORE)
    monkeypatch.setattr(tool, attribute, value)
    spy = AsyncMock()
    monkeypatch.setattr(tool, "run", spy)
    batch = await operations.prepare(state, reply, registry, 1, mode="parallel", timeout_seconds=1)
    event = await operations.append(state, reply, registry, 1, batch=batch)
    spy.assert_not_called()
    assert [item["status"] for item in event["tools"]] == ["denied", "ok"]
    assert state["step_count"] == 1


@pytest.mark.parametrize("skip", ["refused", "confirm_action_id", "empty"])
async def test_no_call_on_confirmation_refusal_or_no_facts(monkeypatch, skip):
    registry, state, reply = sample()
    if skip == "refused":
        reply.refused = True
    elif skip == "empty":
        state["operational_facts"] = ()
    else:
        state["confirm_action_id"] = "act"
    spy = AsyncMock()
    for tool in registry.all():
        monkeypatch.setattr(tool, "run", spy)
    batch = await operations.prepare(state, reply, registry, 2, mode="parallel", timeout_seconds=1)
    await operations.append(state, reply, registry, 2, batch=batch)
    spy.assert_not_called()
    assert not state.get("step_count") and reply.answer == "物流已核对。"


@pytest.mark.parametrize(
    "kind", ["product", "recommendation", "logistics", "return_status", "refund_status"]
)
async def test_loop_attempts_and_pending_workflow_get_first_claim(kind):
    registry, state, reply = sample()
    state.update(
        step_count=1,
        workflow=True,
        task_context={
            "goals": [{"kind": kind}],
            "active_order_id": "ORD10001",
            "source": "explicit",
        },
    )
    batch = await operations.prepare(state, reply, registry, 3, mode="parallel", timeout_seconds=1)
    event = await operations.append(state, reply, registry, 3, batch=batch)
    assert event["private_reserve"] == 1 and state["step_count"] == 2
    assert [item["status"] for item in event["tools"]] == ["ok", "budget_exhausted"]


async def audit(backend, trace):
    async with backend.session_factory() as db:
        details = await db.scalar(
            select(AgentRunRow.details_json).where(AgentRunRow.trace_id == trace)
        )
    return json.loads(details)


@pytest.mark.parametrize("mode", ["legacy", "serial", "parallel"])
@pytest.mark.parametrize("budget", [1, 2, 3])
async def test_mixed_turn_keeps_private_priority_and_replay(backend, monkeypatch, mode, budget):
    backend.settings.public_read_schedule = mode
    backend.settings.max_tool_calls = budget
    calls = []

    def wrap(tool):
        run = tool.run

        async def observe(args, ctx):
            calls.append(tool.name)
            return await run(args, ctx)

        return observe

    for name in [STORE, WAREHOUSE]:
        tool = backend.chat_service.registry.get(name)
        monkeypatch.setattr(tool, "run", wrap(tool))
    request = ChatRequest(
        user_id="u_demo", message=MIXED, session_id="priority", idempotency_key="retry"
    )
    result = await backend.chat_service.chat(request, trace_id="budget")
    replay = await backend.chat_service.chat(request, trace_id="again")
    assert replay == result and result.receipt["order_id"] == "ORD10001"
    assert not result.pending_action
    assert [o["goal"] for o in result.outcomes] == ["logistics", "hours", "cutoff"]
    assert [o["status"] for o in result.outcomes] == ["completed"] * budget + ["incomplete"] * (
        3 - budget
    )
    assert calls == [STORE, WAREHOUSE][: budget - 1]
    details = await audit(backend, "budget")
    assert details["tool_attempts"] == budget
    event = next(e for e in details["events"] if e["stage"] == "public_reads")
    assert event["mode"] == mode


@pytest.mark.parametrize("mode", ["serial", "parallel"])
async def test_other_sqlite_writer_can_start_while_public_tool_waits(backend, monkeypatch, mode):
    backend.settings.public_read_schedule = mode
    entered, release = asyncio.Event(), asyncio.Event()
    tool = backend.chat_service.registry.get(STORE)
    run = tool.run

    async def pause(*args):
        entered.set()
        await release.wait()
        return await run(*args)

    monkeypatch.setattr(tool, "run", pause)
    request = ChatRequest(user_id="u_demo", message=MIXED, session_id="free-writer")
    turn = asyncio.create_task(backend.chat_service.chat(request, trace_id="lock"))
    try:
        await asyncio.wait_for(entered.wait(), timeout=3)
        async with backend.engine.connect() as conn:
            await conn.exec_driver_sql("PRAGMA busy_timeout=0")
            await conn.exec_driver_sql("BEGIN IMMEDIATE")
            await conn.rollback()
    finally:
        release.set()
        result = await turn
    assert all(o["status"] == "completed" for o in result.outcomes)


async def test_turn_cancellation_drains_children_and_releases_lease(backend, monkeypatch):
    backend.settings.public_read_schedule = "parallel"
    started, stopped = set(), set()
    ready = asyncio.Event()

    def block(name):
        async def pause(*args):
            started.add(name)
            if len(started) == 2:
                ready.set()
            try:
                await asyncio.Event().wait()
            finally:
                stopped.add(name)

        return pause

    for name in [STORE, WAREHOUSE]:
        monkeypatch.setattr(backend.chat_service.registry.get(name), "run", block(name))
    request = ChatRequest(user_id="u_demo", message=MIXED, session_id="cancelled")
    turn = asyncio.create_task(backend.chat_service.chat(request, trace_id="cancel"))
    try:
        await asyncio.wait_for(ready.wait(), timeout=3)
    finally:
        turn.cancel()
        with pytest.raises(asyncio.CancelledError):
            await turn
    assert stopped == {STORE, WAREHOUSE}
    async with backend.session_factory() as db:
        assert await db.get(SessionLease, "cancelled") is None
        assert await db.scalar(select(MessageRow)) is None
        assert await db.scalar(select(PendingActionRow)) is None
    assert (await audit(backend, "cancel"))["status"] == "cancelled"


@pytest.mark.parametrize(
    "field,bad",
    [
        ("risk", "read"),
        ("success", "yes"),
        ("truncated", None),
        ("output", []),
    ],
)
async def test_malformed_tool_metadata_cannot_break_audit(monkeypatch, field, bad):
    registry, state, reply = sample()
    result = ToolResult(
        name=STORE,
        success=True,
        output={"weekday": "03:01-10:59", "weekend": "08:05-14:40", "night_refund_review": True},
    ).model_copy(update={field: bad})
    monkeypatch.setattr(registry.get(STORE), "run", AsyncMock(return_value=result))
    batch = await operations.prepare(state, reply, registry, 2, mode="parallel", timeout_seconds=1)
    event = await operations.append(state, reply, registry, 2, batch=batch)
    assert [item["status"] for item in event["tools"]] == ["unverified", "ok"]
    assert [r.name for r in state["tool_results"]] == [WAREHOUSE]
    assert "03:01" not in reply.answer and "16:00" in reply.answer


async def test_revoked_handler_rechecked_before_serial_execution(monkeypatch):
    registry, state, reply = sample()
    warehouse = registry.get(WAREHOUSE)
    store = registry.get(STORE)
    first = store.run
    spy = AsyncMock()
    monkeypatch.setattr(warehouse, "run", spy)

    async def revoke(*args):
        monkeypatch.setattr(warehouse, "transport", "http")
        return await first(*args)

    monkeypatch.setattr(store, "run", revoke)
    batch = await operations.prepare(state, reply, registry, 2, mode="serial", timeout_seconds=1)
    event = await operations.append(state, reply, registry, 2, batch=batch)
    spy.assert_not_called()
    assert [item["status"] for item in event["tools"]] == ["ok", "denied"]
    assert state["step_count"] == 1


async def test_private_refusal_after_prefetch_cannot_publish_public_answers():
    registry, state, reply = sample()
    batch = await operations.prepare(state, reply, registry, 2, mode="parallel", timeout_seconds=1)
    reply.refused = True
    saved = reply.model_dump()
    await operations.append(state, reply, registry, 2, batch=batch)
    assert reply.model_dump() == saved and state["tool_results"] == []
