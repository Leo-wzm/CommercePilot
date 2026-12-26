"""Explicit migration/bootstrap and knowledge synchronization commands."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path

import httpx

from app.config.settings import get_settings
from app.providers.embeddings import build_embedding_provider
from app.repositories.db import create_engine, create_session_factory
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.review import candidate
from app.retrieval.snapshots import SnapshotManager
from app.services.seed import seed_demo_data


def migrate() -> None:
    from alembic import command
    from alembic.config import Config

    root = Path(__file__).resolve().parents[2]
    config = Config(str(root / "alembic.ini"))
    config.set_main_option("script_location", str(root / "alembic"))
    command.upgrade(config, "head")


async def maintenance_main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description="数据库初始化与版本化知识维护")
    commands = parser.add_subparsers(dest="command", required=True)
    init = commands.add_parser("init")
    init.add_argument("--seed", action="store_true", help="补齐本地演示订单，不覆盖已有订单")
    knowledge = commands.add_parser("knowledge")
    knowledge.add_argument("operation", choices=["sync", "status", "cleanup", "candidate"])
    knowledge.add_argument("--maintenance", action="store_true", help="确认所有 API 流量已停止")
    args = parser.parse_args(argv)
    settings = get_settings()
    if args.command == "knowledge" and args.operation == "candidate":
        print(
            json.dumps(await asyncio.to_thread(candidate, settings), ensure_ascii=False, indent=2)
        )
        return 0
    if args.command == "init":
        await asyncio.to_thread(migrate)
    engine = create_engine(settings)
    factory = create_session_factory(engine)
    manager = None
    try:
        if args.command == "init" and args.seed:
            async with factory() as db:
                await seed_demo_data(db)
                await db.commit()
        if settings.qdrant_url and (args.command == "init" or args.operation == "sync"):
            async with httpx.AsyncClient(timeout=2) as client:
                for attempt in range(30):
                    try:
                        response = await client.get(settings.qdrant_url.rstrip("/") + "/readyz")
                        response.raise_for_status()
                        break
                    except httpx.HTTPError:
                        if attempt == 29:
                            raise
                        await asyncio.sleep(1)
        manager = SnapshotManager(
            settings,
            factory,
            build_embedding_provider(settings),
            MemoryRetrievalCache(ttl_seconds=60),
        )
        if args.command == "init" or args.operation == "sync":
            result = await manager.sync()
        elif args.operation == "status":
            snapshot = await manager.current()
            result = {
                "version": snapshot.version_id,
                "chunks": len(snapshot.chunks),
                "namespace": manager.namespace,
                "mode": settings.knowledge_publication_mode,
            }
        else:
            result = await manager.cleanup(maintenance=args.maintenance)
        print(json.dumps(result, ensure_ascii=False, indent=2))
        return 0
    finally:
        if manager is not None:
            await manager.aclose()
        await engine.dispose()
