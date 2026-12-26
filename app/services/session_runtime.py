"""Cross-worker admission and failure records for one conversation.

A short transaction claims a session. No connection is held during inference.
Only the unexpired owner can commit domain effects and publish a response.
"""

from __future__ import annotations

import asyncio
import json
from datetime import timedelta
from time import monotonic

from sqlalchemy import delete, select, text, update
from sqlalchemy.dialects.postgresql import insert as pg_insert
from sqlalchemy.dialects.sqlite import insert as sqlite_insert
from sqlalchemy.exc import DBAPIError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.repositories.models import AgentRunRow, SessionLease, SessionRow


async def _try_acquire(
    db: AsyncSession,
    sid: str,
    uid: str,
    owner: str,
    ttl: int,
    timeout_ms: int,
    deadline: float | None,
) -> bool:
    """Bound database lock waits too. A locked row can block ON CONFLICT."""
    connection = await db.connection()
    sqlite = connection.dialect.name == "sqlite"
    if sqlite:
        previous = (await connection.exec_driver_sql("PRAGMA busy_timeout")).scalar_one()
        await connection.exec_driver_sql(f"PRAGMA busy_timeout={timeout_ms:d}")
    else:
        await db.execute(
            text("SELECT set_config('lock_timeout', :budget, true)"), {"budget": f"{timeout_ms}ms"}
        )
    try:
        now = utcnow()
        expires = now + timedelta(seconds=ttl)
        insert = sqlite_insert if sqlite else pg_insert
        claim = insert(SessionLease).values(session_id=sid, owner=owner, expires_at=expires)
        won = await db.scalar(
            claim.on_conflict_do_update(
                index_elements=[SessionLease.session_id],
                set_={"owner": owner, "expires_at": expires},
                where=SessionLease.expires_at <= now,
            ).returning(SessionLease.owner)
        )
        if won != owner:
            return False
        user = await db.scalar(select(SessionRow.user_id).where(SessionRow.session_id == sid))
        if user is not None and user != uid:
            raise InvalidRequestError("会话不属于当前用户。")
    except DBAPIError as exc:
        if (
            getattr(exc.orig, "sqlstate", None) == "55P03"
            or sqlite
            and getattr(exc.orig, "sqlite_errorcode", None) in {5, 6}
        ):
            return False
        raise
    finally:
        if sqlite and not connection.invalidated:
            await connection.exec_driver_sql(f"PRAGMA busy_timeout={int(previous)}")
    if deadline is not None and monotonic() > deadline:
        return False
    await db.commit()
    return True


async def acquire(factory, sid: str, uid: str, owner: str, *, ttl: int, wait: float) -> None:
    """One non-blocking attempt at wait=0, otherwise fail busy after a bounded wait."""
    deadline = monotonic() + wait
    pause = 0.015
    while True:
        async with factory() as db:
            budget = max(1, int(1000 * (deadline - monotonic())))
            if await _try_acquire(db, sid, uid, owner, ttl, budget, deadline if wait else None):
                return
        remaining = deadline - monotonic()
        if remaining <= 0:
            raise InvalidRequestError("同一会话还有请求在处理，请稍后用原请求编号重试。")
        await asyncio.sleep(min(remaining, pause))
        pause = min(pause * 1.6, 0.18)


async def fence(db: AsyncSession, sid: str, owner: str) -> None:
    """Obtain the physical write lock before any nested SAVEPOINT, also on SQLite."""
    held = await db.scalar(
        update(SessionLease)
        .where(
            SessionLease.session_id == sid,
            SessionLease.owner == owner,
            SessionLease.expires_at > utcnow(),
        )
        .values(owner=owner)
        .returning(SessionLease.owner)
    )
    if held != owner:
        raise InvalidRequestError("本轮会话已过期或被接管，请核对最新状态后重试。")


async def release(db: AsyncSession, sid: str, owner: str) -> None:
    await db.execute(
        delete(SessionLease).where(SessionLease.session_id == sid, SessionLease.owner == owner)
    )


async def interrupted(
    factory, sid: str, owner: str, trace: str, items: list[dict], error: BaseException
) -> None:
    """Persist stage metadata only. Never copy exception text, arguments or customer input."""
    async with factory() as db:
        await release(db, sid, owner)
        if await db.get(AgentRunRow, owner) is None:
            db.add(
                AgentRunRow(
                    run_id=owner,
                    trace_id=trace,
                    session_id=sid,
                    details_json=json.dumps(
                        {
                            "status": "cancelled"
                            if isinstance(error, asyncio.CancelledError)
                            else "failed",
                            "error_type": type(error).__name__,
                            "events": items,
                            "last_stage": items[-1]["stage"] if items else "prepare",
                        }
                    ),
                )
            )
        await db.commit()
