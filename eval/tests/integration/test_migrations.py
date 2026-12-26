import os
import subprocess
import sys
from pathlib import Path

import pytest
from sqlalchemy import text
from sqlalchemy.ext.asyncio import create_async_engine


@pytest.mark.asyncio
async def test_upgrade_existing_0002_preserves_history_and_adds_defaults(tmp_path):
    url = f"sqlite+aiosqlite:///{(tmp_path / 'migration.db').as_posix()}"
    env = {**os.environ, "DATABASE_URL": url}

    def migrate(revision):
        subprocess.run(
            [sys.executable, "-m", "alembic", "upgrade", revision],
            env=env,
            cwd=Path(__file__).resolve().parents[3],
            check=True,
            capture_output=True,
            text=True,
        )

    import asyncio

    await asyncio.to_thread(migrate, "0002")
    engine = create_async_engine(url)
    async with engine.begin() as connection:
        await connection.execute(
            text(
                "INSERT INTO sessions (session_id,user_id,summary,created_at,updated_at) VALUES ('s','u','old summary',CURRENT_TIMESTAMP,CURRENT_TIMESTAMP)"
            )
        )
        await connection.execute(
            text(
                "INSERT INTO messages (session_id,role,content,created_at) VALUES ('s','user','old question',CURRENT_TIMESTAMP)"
            )
        )
    await engine.dispose()
    await asyncio.to_thread(migrate, "head")
    await asyncio.to_thread(migrate, "head")  # Repeated migration is harmless.
    engine = create_async_engine(url)
    async with engine.connect() as connection:
        row = (
            await connection.execute(
                text(
                    "SELECT summary,summary_through,summary_revision,task_json FROM sessions WHERE session_id='s'"
                )
            )
        ).one()
        assert tuple(row) == ("old summary", 0, 0, "{}")
        assert await connection.scalar(text("SELECT content FROM messages")) == "old question"
        assert await connection.scalar(text("SELECT version_num FROM alembic_version")) == "0007"
        await connection.execute(
            text("SELECT review_ticket,review_digest FROM knowledge_versions LIMIT 1")
        )
        assert await connection.scalar(text("SELECT task_version FROM sessions")) == 0
        for table in (
            "turn_requests",
            "handoff_tickets",
            "handoff_sessions",
            "service_cases",
            "session_leases",
        ):
            assert await connection.scalar(text(f"SELECT count(*) FROM {table}")) == 0
    await engine.dispose()
