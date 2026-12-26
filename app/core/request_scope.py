"""Request-scoped resources via contextvars.

The harness is built once at process start. Tools still need the current
SQLAlchemy session; storing the session on the shared harness would leak
connections across requests. Contextvars keep the binding request-local
and async-safe.
"""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar, Token

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.core.exceptions import InvalidRequestError

_db_session: ContextVar[AsyncSession | None] = ContextVar("db_session", default=None)


def get_db_session() -> AsyncSession:
    session = _db_session.get()
    if session is None:
        raise RuntimeError("no request-scoped database session")
    return session


@asynccontextmanager
async def request_session(
    factory: async_sessionmaker[AsyncSession],
) -> AsyncIterator[AsyncSession]:
    async with factory() as session:
        token: Token = _db_session.set(session)
        try:
            yield session
        finally:
            _db_session.reset(token)


async def begin_local_write(db: AsyncSession) -> None:
    """Reserve SQLite writer before reading data that will be changed by this transaction."""
    if db.get_bind().dialect.name == "sqlite":
        # sqlite3 legacy transaction control does not start a physical transaction
        # on SELECT. A standalone SAVEPOINT would commit on RELEASE.
        connection = await db.connection()
        raw_connection = await connection.get_raw_connection()
        driver = raw_connection.driver_connection
        if driver is None:
            raise InvalidRequestError("无法确认本次事务状态，请重试。")
        if not driver.in_transaction:
            await connection.exec_driver_sql("BEGIN IMMEDIATE")
