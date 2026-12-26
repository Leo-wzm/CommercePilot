"""Exercise both suspended SSE states, plus two distinct PostgreSQL worker pools."""

import asyncio
import os
from unittest.mock import patch

import pytest

from app.repositories.models import SessionLease, TurnRow
from app.services import session_runtime, turns
from eval.session.runtime_study import (
    Clients,
    asgi_disconnect,
    history,
    req,
    run_round,
    send,
    workers,
)


@pytest.mark.parametrize("stalled", [False, True], ids=["waiting-for-node", "blocked-in-send"])
async def test_asgi_disconnect_joins_worker_before_return(backend, stalled):
    """The default SQLite run covers the transport path even without PostgreSQL."""
    pair = Clients(backend.chat_service, backend.chat_service, backend.session_factory)
    result = await asgi_disconnect(pair, stalled=stalled)
    assert result["pass"], result
    assert result["status_on_return"] == "retry"
    assert result["lease_on_return"] is False


@pytest.mark.skipif(
    not os.getenv("TEST_POSTGRES_URL"), reason="Needs the isolated PostgreSQL test DB"
)
async def test_two_postgres_workers_handle_faults_and_overlap():
    result = await run_round()
    assert result["distinct_backends"] == 2
    failed = {name: detail for name, detail in result["checks"].items() if not detail["pass"]}
    assert not failed, failed


@pytest.mark.parametrize("stage", ["claim", "acquire"])
@pytest.mark.parametrize("database", ["sqlite", "postgres"])
async def test_cancel_right_after_admission_commit(stage, database, backend):
    """The DB has committed, but the caller has not received the return value."""
    if database == "postgres":
        if not os.getenv("TEST_POSTGRES_URL"):
            pytest.skip("Needs the isolated PostgreSQL test DB")
        async with workers() as pair:
            await check_commit_window(pair, stage)
    else:
        await check_commit_window(
            Clients(backend.chat_service, backend.chat_service, backend.session_factory), stage
        )


async def check_commit_window(pair: Clients, stage: str) -> None:
    payload = req(None, "查订单 ORD10003")
    module = turns if stage == "claim" else session_runtime
    original = getattr(module, stage)
    committed = asyncio.Event()

    async def after_commit(*args, **kwargs):
        await original(*args, **kwargs)
        committed.set()
        await asyncio.Event().wait()

    with patch.object(module, stage, after_commit):
        task = asyncio.create_task(send(pair.a, payload))
        try:
            await asyncio.wait_for(committed.wait(), timeout=5)
        finally:
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=5)
    recovered = await turns.recover(pair.db, payload)
    assert recovered == {"status": "retry", "response": None}
    async with pair.db() as db:
        row = await db.get(TurnRow, (payload.user_id, payload.idempotency_key))
        assert row
        sid = row.session_id
        assert await db.get(SessionLease, sid) is None
    reply = await send(pair.b, payload)
    assert reply.session_id == sid
    assert await history(pair, sid) == [payload.message]
