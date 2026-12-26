"""Compare turn handling under forced overlaps and faults in isolated PostgreSQL.

Usage: python -B -m eval.session.runtime_study [--code-root <prior checkout>] --label current
Only the test schema is created or modified. Each pair of workers has independent
connection pools. No external model, redis, embedding or payment service is needed.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import AsyncGenerator, AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from hashlib import sha256
from importlib.metadata import version
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import Mock, patch
from uuid import uuid4

from sqlalchemy import func, select, text, update
from sqlalchemy.engine import make_url
from sqlalchemy.ext.asyncio import (
    AsyncEngine,
    AsyncSession,
    async_sessionmaker,
    create_async_engine,
)
from sse_starlette.sse import AppStatus
from starlette.requests import Request

# Only redirect app imports, leaving the evaluation runner and output in this checkout.
if __name__ == "__main__":
    source = argparse.ArgumentParser(add_help=False)
    source.add_argument("--code-root", type=Path)
    selected = source.parse_known_args()[0].code_root
    if selected:
        sys.dont_write_bytecode = True
        sys.path.insert(0, str(selected.resolve()))

from app.api.routes.chat import chat_stream
from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.infra.rate_limit import InMemoryRateLimiter
from app.providers.fake import OfflineLLMProvider
from app.repositories import models
from app.repositories.db import create_session_factory, init_schema
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    MessageRow,
    PendingActionRow,
    RefundRow,
    TurnRow,
)
from app.repositories.session_repository import SessionRepository
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import turns
from app.services.chat_service import ChatService
from app.services.container import AppContainer
from app.services.seed import seed_demo_data
from eval.fixture_store import scratch

ROOT = Path(__file__).resolve().parents[2]
USER = "u_demo"
Factory = async_sessionmaker[AsyncSession]


@dataclass
class Clients:
    a: ChatService
    b: ChatService
    db: Factory


@dataclass
class Workers(Clients):
    servers: tuple[int, int]
    postgres: str


def service(url: str, factory: Factory, knowledge: str) -> ChatService:
    db_settings: dict[str, Any] = dict(
        _env_file=None,
        app_env="testing",
        customer_tokens={},
        database_url=url,
        redis_url="",
        qdrant_url="",
        deepseek_api_key="",
        embedding_api_key="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        mcp_enabled=False,
        knowledge_auto_bootstrap=False,
        knowledge_dir=knowledge,
    )
    return ChatService(
        settings=Settings(**db_settings),
        llm=OfflineLLMProvider(),
        retriever=Mock(spec=HybridRetriever),
        reranker=Mock(spec=DocumentReranker),
        session_factory=factory,
        rate_limiter=InMemoryRateLimiter(limit=5000),
    )


@asynccontextmanager
async def workers() -> AsyncIterator[Workers]:
    url = os.environ.get("TEST_POSTGRES_URL", "")
    if not url or make_url(url).drivername != "postgresql+asyncpg":
        raise ValueError("Set TEST_POSTGRES_URL to a dedicated PostgreSQL test database (asyncpg).")
    schema = "runtime_study_" + uuid4().hex
    admin = create_async_engine(url)
    pools: list[AsyncEngine] = []
    created = False
    try:
        async with admin.begin() as conn:
            await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
        created = True
        for _ in range(2):
            pools.append(
                create_async_engine(
                    url,
                    pool_size=4,
                    pool_pre_ping=True,
                    max_overflow=0,
                    connect_args={
                        "server_settings": {"search_path": schema, "statement_timeout": "10000"}
                    },
                )
            )
        async with pools[0].connect() as a, pools[1].connect() as b:
            for conn in (a, b):
                if await conn.scalar(text("SELECT current_schema()")) != schema:
                    raise RuntimeError("PostgreSQL schema isolation check failed.")
            pids = (
                await a.scalar(text("SELECT pg_backend_pid()")),
                await b.scalar(text("SELECT pg_backend_pid()")),
            )
            if pids[0] == pids[1]:
                raise RuntimeError("Connections are not independent.")
            version = await a.scalar(text("SHOW server_version"))
        await init_schema(pools[0])
        first, second = map(create_session_factory, pools)
        async with first() as db:
            await seed_demo_data(db)
            await db.commit()
        with TemporaryDirectory(prefix="runtime-study-", dir=scratch(ROOT)) as kb:
            yield Workers(service(url, first, kb), service(url, second, kb), second, pids, version)
    finally:
        for pool in pools:
            await pool.dispose()
        try:
            if created:
                async with admin.begin() as conn:
                    await conn.execute(text(f'DROP SCHEMA IF EXISTS "{schema}" CASCADE'))
        finally:
            await admin.dispose()


def req(sid: str | None, message: str, *, card: str | None = None) -> ChatRequest:
    return ChatRequest(
        session_id=sid,
        message=message,
        user_id=USER,
        idempotency_key=uuid4().hex,
        confirm_action_id=card,
    )


async def send(worker: ChatService, request: ChatRequest) -> ChatResponse:
    return await worker.chat(request, trace_id=uuid4().hex)


def target(response: ChatResponse | None) -> str | None:
    if response and response.pending_action:
        return response.pending_action.arguments.get("order_id")
    return None


class InjectedFault(RuntimeError):
    pass


async def interrupt_then_switch(w: Workers) -> dict[str, Any]:
    """A relative write must not be rebound to a newly selected order on retry."""
    sid = uuid4().hex
    await send(w.a, req(sid, "查订单 ORD10001"))
    cancel = req(sid, "取消这单")

    async def disconnect(state):
        yield {"apply_guardrail": {}}
        raise InjectedFault("stream lost after prepare")

    with patch.object(w.a._loop, "stream", disconnect):
        try:
            await send(w.a, cancel)
        except InjectedFault:
            pass
        else:
            raise AssertionError("The fault was not reached.")
    await send(w.b, req(sid, "查订单 ORD10003"))
    return await retry_after_switch(w, cancel)


async def retry_after_switch(w: Workers, cancel: ChatRequest) -> dict[str, Any]:
    retries = []
    for service in (w.b, w.a):
        try:
            retry = await send(service, cancel)
            retries.append(target(retry) or "no_card")
        except InvalidRequestError:
            retries.append("rejected")
    async with w.db() as db:
        cards = await db.scalar(
            select(func.count())
            .select_from(PendingActionRow)
            .where(PendingActionRow.session_id == cancel.session_id)
        )
    return {
        "pass": all(x == "rejected" for x in retries) and cards == 0,
        "retries": retries,
        "cards": cards,
    }


async def expire(w: Workers, sid: str, request: ChatRequest | None = None) -> None:
    """Advance time in the private rows, never the clock or server settings."""
    past = utcnow() - timedelta(seconds=1)
    async with w.db() as db:
        lease = getattr(models, "SessionLease", None)
        if lease is not None:
            await db.execute(update(lease).where(lease.session_id == sid).values(expires_at=past))
        if request:
            turn = await db.get(TurnRow, (USER, request.idempotency_key))
            assert turn and turn.status in {"running", "claimed"}
            turn.deadline = past
        await db.commit()


async def crash_before_admission(w: Workers) -> dict[str, Any]:
    sid = uuid4().hex
    await send(w.a, req(sid, "查订单 ORD10001"))
    cancel = req(sid, "取消这单")
    await turns.claim(w.db, cancel, uuid4().hex)  # Hard stop before session admission, no cleanup.
    await send(w.b, req(sid, "查订单 ORD10003"))
    await expire(w, sid, cancel)
    return await retry_after_switch(w, cancel)


async def history(w: Clients, sid: str) -> list[str]:
    async with w.db() as db:
        return list(
            await db.scalars(
                select(MessageRow.content)
                .where(MessageRow.session_id == sid, MessageRow.role == "user")
                .order_by(MessageRow.id)
            )
        )


async def try_send(worker: ChatService, request: ChatRequest) -> ChatResponse | None:
    try:
        return await send(worker, request)
    except InvalidRequestError:
        return None


@asynccontextmanager
async def blocked(
    worker: ChatService, request: ChatRequest
) -> AsyncIterator[asyncio.Task[ChatResponse | None]]:
    """Hold a real turn after its prepare transaction and before the first model node."""
    ready, release = asyncio.Event(), asyncio.Event()
    original = worker._run

    async def gate(*args, **kwargs):
        ready.set()
        await release.wait()
        return await original(*args, **kwargs)

    with patch.object(worker, "_run", gate):
        pending = asyncio.create_task(try_send(worker, request))
        try:
            await asyncio.wait_for(ready.wait(), 5)
            yield pending
        finally:
            release.set()
            await asyncio.wait_for(pending, 10)


async def overlap(w: Workers) -> dict[str, Any]:
    sid, other = uuid4().hex, uuid4().hex
    a, b, c = req(sid, "查订单 ORD10003"), req(sid, "取消这单"), req(other, "查订单 ORD10001")
    async with blocked(w.a, a) as first:
        # Wait for either the old worker to finish or a committed competing claim.
        second = asyncio.create_task(try_send(w.b, b))
        async with asyncio.timeout(5):
            while not second.done():
                async with w.db() as db:
                    if await db.get(TurnRow, (USER, b.idempotency_key)):
                        break
                await asyncio.sleep(0.005)
        independent = await asyncio.wait_for(try_send(w.b, c), 3)
        parallel = bool(
            independent
            and "ORD10001" in independent.answer
            and await history(w, other) == [c.message]
        )
        await asyncio.wait({second}, timeout=0.2)
        early = second.done()
    after = await asyncio.wait_for(second, 10)
    written = await history(w, sid)
    ordered = written == [a.message, b.message]
    return {
        "pass": not early
        and first.result() is not None
        and ordered
        and target(after) == "ORD10003"
        and parallel,
        "same_session_waited": not early,
        "ordered": ordered,
        "right_order": target(after) == "ORD10003",
        "other_session_progressed": parallel,
    }


async def stale_owner(w: Workers, *, same_key: bool) -> dict[str, Any]:
    sid = uuid4().hex
    first = req(sid, "你好")
    newer = first if same_key else req(sid, "查订单 ORD10001")
    async with blocked(w.a, first) as older:
        await expire(w, sid, first if same_key else None)
        replacement = await asyncio.wait_for(try_send(w.b, newer), 5)
    rows = await history(w, sid)
    rejected = older.result() is None
    return {
        "pass": replacement is not None and rejected and rows == [newer.message],
        "new_owner_completed": replacement is not None,
        "stale_owner_rejected": rejected,
        "committed_user_messages": len(rows),
    }


async def fanout(w: Workers, request: ChatRequest, count: int = 12) -> list[ChatResponse]:
    # In-flight duplicates may be rejected. Retry only after the winning call settles.
    responses = await asyncio.gather(
        *(try_send(w.b if i % 2 else w.a, request) for i in range(count))
    )
    deferred = [i for i, x in enumerate(responses) if x is None]
    recovered = await asyncio.gather(*(try_send(w.a if i % 2 else w.b, request) for i in deferred))
    for n, response in zip(deferred, recovered, strict=True):
        responses[n] = response
    return [x for x in responses if x is not None]


async def concurrent_first(w: Workers) -> dict[str, Any]:
    request = req(None, "取消订单 ORD10003")
    replies = await fanout(w, request)
    ids = {r.session_id for r in replies}
    cards = {r.pending_action.action_id for r in replies if r.pending_action}
    rejected = (
        await try_send(w.b, request.model_copy(update={"message": "查订单 ORD10001"})) is None
    )
    replay = await send(w.b, request)
    messages = await history(w, replay.session_id)
    async with w.db() as db:
        card_count = await db.scalar(
            select(func.count())
            .select_from(PendingActionRow)
            .where(PendingActionRow.session_id == replay.session_id)
        )
    return {
        "pass": len(replies) == 12
        and len(ids) == 1
        and len(cards) == card_count == 1
        and all(target(r) == "ORD10003" for r in replies)
        and messages == [request.message]
        and rejected,
        "responses_including_retries": len(replies),
        "sessions": len(ids),
        "cards": card_count,
        "committed_user_messages": len(messages),
        "other_payload_rejected": rejected,
    }


async def stream_interrupted(w: Workers) -> dict[str, Any]:
    """Close after one node, before the response and history are committed."""
    sid, trace = uuid4().hex, uuid4().hex
    request = req(sid, "查订单 ORD10003")

    async def gate(state):
        yield {"apply_guardrail": {}}
        await asyncio.Event().wait()

    with patch.object(w.a._loop, "stream", gate):
        stream = w.a.stream(request, trace_id=trace)
        async for msg in stream:
            if msg["event"] == "node":
                break
        assert isinstance(stream, AsyncGenerator)
        await stream.aclose()
    async with w.db() as db:
        interrupted = await db.get(TurnRow, (USER, request.idempotency_key))
        retryable = bool(
            interrupted and interrupted.status == "retry" and not interrupted.response_json
        )
        row = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == trace))
        status = json.loads(row.details_json).get("status") if row else None
        no_leak = row is None or "ORD10003" not in row.details_json
    clean = not await history(w, sid)
    reply = await try_send(w.b, request)
    retried = bool(
        reply and "ORD10003" in reply.answer and await history(w, sid) == [request.message]
    )
    return {
        "pass": clean and retryable and retried and no_leak and status == "cancelled",
        "no_partial_history": clean,
        "retryable": retryable,
        "same_key_succeeded": retried,
        "cancellation_logged": status == "cancelled",
        "no_order_in_failure_trace": no_leak,
    }


async def stream_committed(w: Workers) -> dict[str, Any]:
    """Drop after the first token, before the answer frame carries the action card."""
    request = req(None, "取消订单 ORD10003")
    stream = w.a.stream(request, trace_id=uuid4().hex)
    async for msg in stream:
        if msg["event"] == "token":
            break
    assert msg["event"] == "token" and isinstance(stream, AsyncGenerator)
    await stream.aclose()
    recover = getattr(turns, "recover", None)
    recovered = False
    mismatch_rejected = False
    if recover:
        for _ in range(2):
            result = await recover(w.db, request)
            assert result["status"] == "done"
            reply = result["response"]
        recovered = target(reply) == "ORD10003"
        try:
            await recover(w.db, request.model_copy(update={"message": "查订单 ORD10001"}))
        except InvalidRequestError:
            mismatch_rejected = True
    else:
        reply = await send(w.b, request)
    replay = await send(w.b, request)
    same = bool(
        reply.pending_action
        and replay.pending_action
        and replay.pending_action.action_id == reply.pending_action.action_id
    )
    once = await history(w, reply.session_id) == [request.message]
    return {
        "pass": recovered and mismatch_rejected and same and once,
        "read_only_recovery": recovered,
        "replay_same_card": same,
        "same_message_once": once,
        "mismatched_recovery_rejected": mismatch_rejected if recover else None,
    }


async def effects(w: Workers, card_id: str) -> dict[str, Any]:
    async with w.db() as db:
        card = await db.get(PendingActionRow, card_id)
        assert card
        return {
            "card": card.status,
            "refunds": await db.scalar(
                select(func.count()).select_from(RefundRow).where(RefundRow.order_id == "ORD10003")
            ),
            "audits": await db.scalar(
                select(func.count())
                .select_from(AuditLogRow)
                .where(AuditLogRow.action == "create_refund")
            ),
        }


async def fail_after_tool(w: Workers) -> dict[str, Any]:
    """Fail between business effect and message publication, then retry in parallel."""
    sid = uuid4().hex
    proposal = req(sid, "帮我申请整单退款 ORD10003")
    response = await send(w.a, proposal)
    assert response.pending_action
    card = response.pending_action.action_id
    confirm = req(sid, "确认", card=card)
    with patch.object(SessionRepository, "append_message", side_effect=InjectedFault("disconnect")):
        try:
            await send(w.a, confirm)
        except InjectedFault:
            pass
        else:
            raise AssertionError("The publication fault was not reached.")
    partial = await effects(w, card)
    clean_history = await history(w, sid) == [proposal.message]
    replies = await fanout(w, confirm)
    receipts = {r.receipt["refund_id"] for r in replies if r.receipt and r.receipt.get("refund_id")}
    snapshot = await effects(w, card)
    messages = await history(w, sid)
    unique = (
        len(replies) == 12
        and len(receipts) == 1
        and all(r.receipt for r in replies)
        and snapshot == {"refunds": 1, "audits": 1, "card": "completed"}
        and messages == [proposal.message, confirm.message]
    )
    return {
        "pass": partial == {"card": "pending", "refunds": 0, "audits": 0}
        and clean_history
        and unique,
        "after_fault": partial,
        "no_partial_history": clean_history,
        "after_retries": snapshot,
        "responses_including_retries": len(replies),
        "unique_receipts": len(receipts),
        "idempotent_recovery": unique,
    }


async def bounded_admission(w: Workers) -> dict[str, Any]:
    """Hold the database publication transaction open. A model delay alone misses this."""
    sid = uuid4().hex
    first = req(sid, "查订单 ORD10003")
    second = req(sid, "取消这单")
    entered, release = asyncio.Event(), asyncio.Event()
    original = SessionRepository.append_message

    async def hold(self, session_id, role, content):
        if session_id == sid and role == "user" and content == first.message:
            entered.set()
            await release.wait()
        await original(self, session_id, role, content)

    budget = 0.05
    settings = w.b._settings.model_copy(update={"session_wait_seconds": budget})

    async def timed():
        start = asyncio.get_running_loop().time()
        response = await try_send(w.b, second)
        return response, round((asyncio.get_running_loop().time() - start) * 1000, 2)

    with (
        patch.object(SessionRepository, "append_message", hold),
        patch.object(w.b, "_settings", settings),
    ):
        owner = asyncio.create_task(send(w.a, first))
        try:
            await asyncio.wait_for(entered.wait(), 5)
            waiter = asyncio.create_task(timed())
            finished, _ = await asyncio.wait({waiter}, timeout=0.45)
        finally:
            release.set()
            await asyncio.wait_for(owner, 5)
        first_response, elapsed = await asyncio.wait_for(waiter, 5)
    denied = first_response is None and bool(finished)
    retry = await try_send(w.b, second)
    accepted = target(retry) == "ORD10003" and await history(w, sid) == [
        first.message,
        second.message,
    ]
    return {
        "pass": denied and accepted,
        "admission_budget_ms": int(budget * 1000),
        "second_call_ms": elapsed,
        "rejected_before_unlock": denied,
        "retry_after_unlock": accepted,
    }


async def distinct_confirmations(w: Workers) -> dict[str, Any]:
    """Twelve distinct client keys, all addressing an already proposed action."""
    sid = uuid4().hex
    response = await send(w.a, req(sid, "帮我申请整单退款 ORD10003"))
    assert response.pending_action
    card = response.pending_action.action_id
    requests = [req(sid, "确认执行", card=card) for _ in range(12)]
    replies = await asyncio.gather(
        *(try_send(w.b if i % 2 else w.a, r) for i, r in enumerate(requests))
    )
    receipts = {r.receipt.get("refund_id") for r in replies if r and r.receipt}
    snapshot = await effects(w, card)
    complete = sum(bool(r and r.receipt and r.receipt.get("refund_id")) for r in replies)
    unique = len(receipts) == 1 and snapshot == {"refunds": 1, "audits": 1, "card": "completed"}
    return {
        "pass": unique and complete == 12,
        "successful": complete,
        "distinct_receipts": len(receipts),
        "state": snapshot,
    }


async def stale_confirmation(w: Workers) -> dict[str, Any]:
    """An expired holder must not confirm an otherwise valid card after takeover."""
    sid = uuid4().hex
    proposal = await send(w.a, req(sid, "帮我申请整单退款 ORD10003"))
    assert proposal.pending_action
    card = proposal.pending_action.action_id
    confirm = req(sid, "确认执行", card=card)
    async with blocked(w.a, confirm) as stale:
        await expire(w, sid)
        intervening = await try_send(w.b, req(sid, "查订单 ORD10003"))
        before = await effects(w, card)
    after = await effects(w, card)
    valid = before == {"card": "pending", "refunds": 0, "audits": 0}
    denied = stale.result() is None
    return {
        "pass": valid and intervening is not None and denied and before == after,
        "card_valid_before_resuming": valid,
        "new_owner_completed": intervening is not None,
        "stale_confirmation_rejected": denied,
        "after_resume": after,
    }


async def asgi_disconnect(w: Clients, *, stalled: bool) -> dict[str, Any]:
    """Inject http.disconnect while waiting for a node or backpressured on send()."""
    sid, trace = uuid4().hex, uuid4().hex
    payload = req(sid, "查订单 ORD10003")
    container = Mock(spec=AppContainer, settings=w.a._settings, chat_service=w.a)
    scope = {"type": "http", "state": {"trace_id": trace}, "headers": []}
    lost = asyncio.Event()
    tasks: list[asyncio.Task] = []

    async def receive():
        await lost.wait()
        return {"type": "http.disconnect"}

    async def write(frame):
        if b'"node"' in frame.get("body", b""):
            lost.set()
            if stalled:
                await asyncio.Event().wait()

    async def gate(state):
        worker = asyncio.current_task()
        assert worker
        tasks.append(worker)
        yield {"apply_guardrail": {}}
        await asyncio.Event().wait()

    # sse-starlette 2.x caches a process-global exit event bound to an event loop.
    with (
        patch.object(w.a._loop, "stream", gate),
        patch.object(AppStatus, "should_exit_event", None),
    ):
        response = await chat_stream(payload, Request(scope), container)
        try:
            await asyncio.wait_for(response(scope, receive, write), 5)
            assert lost.is_set() and len(tasks) == 1
            joined = tasks[0].done()
            async with w.db() as db:
                turn = await db.get(TurnRow, (USER, payload.idempotency_key))
                run = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == trace))
                lease = getattr(models, "SessionLease", None)
                active = bool(lease and await db.get(lease, sid))
                status = turn.status if turn else "missing"
                cancelled = bool(run and json.loads(run.details_json).get("status") == "cancelled")
        finally:
            # Measure first. Explicitly drain any legacy orphan before dropping our schema.
            if isinstance(response.body_iterator, AsyncGenerator):
                await response.body_iterator.aclose()
            for pending in tasks:
                if not pending.done():
                    pending.cancel()
            await asyncio.wait_for(asyncio.gather(*tasks, return_exceptions=True), 5)

    retried = await try_send(w.b, payload) if status == "retry" and not active else None
    once = bool(retried and await history(w, sid) == [payload.message])
    return {
        "pass": joined and cancelled and not active and once,
        "joined_before_return": joined,
        "status_on_return": status,
        "cancelled_trace": cancelled,
        "lease_on_return": active if lease else None,
        "same_key_retry_committed_once": once,
    }


async def run_round() -> dict[str, Any]:
    # A cancelled legacy database write can poison that worker's pool.
    # Keep transport fault injection separate from every other observation.
    async with workers() as reading:
        read_lost = await asgi_disconnect(reading, stalled=False)
    async with workers() as writing:
        send_lost = await asgi_disconnect(writing, stalled=True)
    async with workers() as fenced:
        stale = await stale_confirmation(fenced)
    async with workers() as independent:
        race = await distinct_confirmations(independent)
    async with workers() as w:
        return {
            "postgres": w.postgres,
            "distinct_backends": len(set(w.servers)),
            "checks": {
                "overlap": await overlap(w),
                "bounded_admission": await bounded_admission(w),
                "expired_session": await stale_owner(w, same_key=False),
                "expired_request": await stale_owner(w, same_key=True),
                "concurrent_first": await concurrent_first(w),
                "stream_interrupted": await stream_interrupted(w),
                "stream_committed": await stream_committed(w),
                "disconnect_during_read": read_lost,
                "disconnect_during_send": send_lost,
                "switch_after_interruption": await interrupt_then_switch(w),
                "switch_after_crash": await crash_before_admission(w),
                "atomic_refund": await fail_after_tool(w),
                "distinct_confirmations": race,
                "stale_confirmation": stale,
            },
        }


async def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    parser.add_argument("--label", choices=("base", "current"), required=True)
    parser.add_argument("--rounds", type=int, default=3)
    parser.add_argument(
        "--save-as",
        type=Path,
        help="New filename under eval/.tmp/reports or an explicit path within eval/.tmp.",
    )
    parser.add_argument("--output", action="store_true", help="Save JSON to eval/.tmp/reports/")
    args = parser.parse_args()
    imported = Path(sys.modules[ChatService.__module__].__file__ or "").resolve().parents[2]
    if imported != args.code_root.resolve() or (imported == ROOT) != (args.label == "current"):
        parser.error("Selected checkout does not match the imported app or result label.")
    if args.rounds < 1:
        parser.error("Expected a positive round count.")
    target = None
    if args.save_as or args.output:
        work = scratch(ROOT)
        name = args.save_as or Path(f"runtime-{args.label}.json")
        target = work / "reports" / name if name.name == str(name) else name.absolute()
        if (
            not target.is_relative_to(work)
            or target.resolve() != target
            or target == work
            or (target.is_file() and target.stat().st_nlink > 1)
        ):
            parser.error("Report must be a local file under eval/.tmp without links or traversal.")
        if args.save_as and target.exists():
            parser.error("--save-as requires a new file.")
    tracked = (
        "services/chat_service.py",
        "services/turns.py",
        "services/actions.py",
        "services/session_runtime.py",
        "api/routes/chat.py",
        "repositories/models.py",
    )
    fingerprints = {
        name: sha256((imported / "app" / name).read_bytes()).hexdigest()
        for name in tracked
        if (imported / "app" / name).is_file()
    }
    results = [await run_round() for _ in range(args.rounds)]
    passed = {
        name: sum(int(x["checks"][name]["pass"]) for x in results) for name in results[0]["checks"]
    }
    summary = {
        "label": args.label,
        "rounds": args.rounds,
        "postgres": results[0]["postgres"],
        "workers": 2,
        "model": "offline",
        "passes": passed,
        "code": fingerprints,
        "runner_sha256": sha256(Path(__file__).read_bytes()).hexdigest(),
        "packages": {d: version(d) for d in ("SQLAlchemy", "asyncpg", "anyio", "sse-starlette")},
    }
    print(
        json.dumps(
            {"label": args.label, "rounds": args.rounds, "passes": passed},
            ensure_ascii=False,
            indent=2,
        )
    )
    if target is not None:
        target.parent.mkdir(exist_ok=True, parents=True)
        with target.open("x" if args.save_as else "w", encoding="utf8", newline="\n") as handle:
            json.dump({**summary, "observations": results}, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
    else:
        print(json.dumps(results[0]["checks"], ensure_ascii=False, indent=2))
    if args.label == "current" and not all(n == args.rounds for n in passed.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    asyncio.run(main())
