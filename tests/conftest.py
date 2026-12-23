"""pytest bootstrap: never call real LLM/DB from developer .env."""

import os
import uuid

os.environ["APP_ENV"] = "testing"
os.environ["DEEPSEEK_API_KEY"] = ""
os.environ["CROSS_ENCODER_FORCE"] = "false"
os.environ["LOCAL_EMBEDDING_FORCE"] = "false"
os.environ["UNSTRUCTURED_FORCE"] = "false"
os.environ["EMBEDDING_API_KEY"] = ""
os.environ["DATABASE_URL"] = f"sqlite+aiosqlite:///./data/local/test_{uuid.uuid4().hex}.db"
os.environ["REDIS_URL"] = ""
os.environ["QDRANT_URL"] = ""
os.environ["LOG_LEVEL"] = "WARNING"

from pathlib import Path

Path("data/local").mkdir(parents=True, exist_ok=True)

import pytest  # noqa: E402

from app.config.settings import Settings  # noqa: E402
from app.services.container import build_container  # noqa: E402


@pytest.fixture
async def backend(tmp_path):
    knowledge = tmp_path / "knowledge"
    knowledge.mkdir()
    (knowledge / "return_policy.md").write_text(
        "# 退货政策\n普通商品七天内可以申请退货。定制商品不支持无理由退货。", encoding="utf-8"
    )
    settings = Settings(
        _env_file=None,
        app_env="testing",
        deepseek_api_key="",
        database_url=f"sqlite+aiosqlite:///{(tmp_path / 'app.db').as_posix()}",
        knowledge_dir=str(knowledge),
        redis_url="",
        qdrant_url="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
    )
    container = await build_container(settings, seed=True)
    yield container
    await container.aclose()


@pytest.fixture
async def postgres_factory():
    """Real PG, isolated random schema. Explicit opt-in URL; never delete public data."""
    url = os.environ.get("TEST_POSTGRES_URL")
    if not url:
        pytest.skip("TEST_POSTGRES_URL is required for the PostgreSQL integration tests")
    from sqlalchemy import text
    from sqlalchemy.ext.asyncio import async_sessionmaker, create_async_engine

    from app.repositories.db import init_schema
    from app.services.seed import seed_demo_data

    schema = "agent_test_" + uuid.uuid4().hex
    admin = create_async_engine(url)
    async with admin.begin() as conn:
        await conn.execute(text(f'CREATE SCHEMA "{schema}"'))
    engine = create_async_engine(url, connect_args={"server_settings": {"search_path": schema}})
    await init_schema(engine)
    factory = async_sessionmaker(engine, expire_on_commit=False)
    async with factory() as db:
        await seed_demo_data(db)
        await db.commit()
    yield factory
    await engine.dispose()
    async with admin.begin() as conn:
        await conn.execute(text(f'DROP SCHEMA "{schema}" CASCADE'))
    await admin.dispose()
