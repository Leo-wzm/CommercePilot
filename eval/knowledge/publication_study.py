"""Offline publication fault replay. Run in a standalone process with SQLite only.

The same runner can be imported with another application checkout first on
sys.path. All writes, including the application's relative scratch directory,
go into disposable folders under the runner checkout's eval/.tmp.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import tempfile
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock, patch

from pydantic import SecretStr
from sqlalchemy import event, func, select

import app
from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.repositories.models import (
    KnowledgeRevisionRow,
    KnowledgeVersionRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.retrieval.cache import RedisRetrievalCache
from app.retrieval.snapshots import SnapshotManager, VersionedRetriever, pin_snapshot
from app.schemas.chat import ChatRequest
from app.services.container import AppContainer, build_container

ROOT = Path(__file__).resolve().parents[2]
APP = Path(app.__file__ or "").resolve().parent
FILES = [
    "retrieval/cache.py",
    "retrieval/hybrid.py",
    "retrieval/snapshots.py",
    "services/eligibility.py",
    "services/workflow.py",
    "services/actions.py",
]
POLICY = "# 退货政策\n## 无理由\n签收次日起7个自然日内可退。\n## 旧条款\n旧文档尾部 OLD_TAIL。"
NEXT = "# 退货政策\n## 无理由\n签收次日起15个自然日内可退。"
COUPON = "# 优惠券\n## 新客券\n满99减10。"
QUERY = "无理由退货几天？"


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


@asynccontextmanager
async def isolated(
    root: Path, docs: dict[str, str], *, seed: bool = False
) -> AsyncIterator[AppContainer]:
    root = root.resolve()
    root.mkdir(parents=True, exist_ok=False)
    knowledge = root / "knowledge"
    knowledge.mkdir()
    for name, text in docs.items():
        if not name.endswith(".md") or Path(name).name != name:
            raise ValueError("test document must be a local Markdown filename")
        (knowledge / name).write_text(text, encoding="utf-8")
    config = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///{(root/'db.sqlite').as_posix()}",
        knowledge_dir=str(knowledge),
        deepseek_api_key=SecretStr(""),
        redis_url="",
        qdrant_url="",
        embedding_api_key=SecretStr(""),
        embedding_base_url="",
        embedding_dim=16,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        mcp_enabled=False,
        qdrant_collection="offline_publication_test",
        knowledge_auto_bootstrap=True,
    )
    # Only a standalone sequential test runner may change its working directory.
    with contextlib.chdir(root):
        service = await build_container(config, seed=seed)
        try:
            yield service
        finally:
            await service.aclose()


async def _counts(service: AppContainer) -> tuple[int, int]:
    async with service.session_factory() as db:
        return (
            int(await db.scalar(select(func.count()).select_from(KnowledgeVersionRow)) or 0),
            int(await db.scalar(select(func.count()).select_from(KnowledgeRevisionRow)) or 0),
        )


async def lifecycle(root: Path) -> dict[str, Any]:
    async with isolated(root, {"return_policy.md": POLICY, "coupons.md": COUPON}) as b:
        manager = b.snapshots
        assert manager
        docs = Path(b.settings.knowledge_dir)
        policy = docs / "return_policy.md"
        before = await manager.current()
        initial = next(c for c in before.chunks if "OLD_TAIL" in c.content)
        stable = next(c for c in before.chunks if "满99" in c.content)
        old = await b.retriever.retrieve(QUERY, top_k=6)
        noop = await manager.sync()
        restart = SnapshotManager(b.settings, b.session_factory, manager.embedder, manager.cache)
        policy.write_text(NEXT, encoding="utf-8")
        with patch.object(manager.embedder, "embed", side_effect=RuntimeError("test embed outage")):
            try:
                await manager.sync()
            except RuntimeError as exc:
                assert str(exc) == "test embed outage"
        unchanged = await restart.head() == before.version_id
        count_before = await _counts(b)
        fault = False

        def interrupt(conn, cursor, statement, params, context, executemany):
            nonlocal fault
            if "UPDATE KNOWLEDGE_HEADS" in statement.upper():
                fault = True
                raise RuntimeError("test pre-commit interruption")

        event.listen(b.engine.sync_engine, "before_cursor_execute", interrupt)
        try:
            await manager.sync()
        except RuntimeError as exc:
            assert str(exc) == "test pre-commit interruption"
        finally:
            event.remove(b.engine.sync_engine, "before_cursor_execute", interrupt)
        intact = (await restart.current()).version_id == before.version_id and await _counts(
            b
        ) == count_before
        with pin_snapshot(before):
            changes = await manager.sync()
            inflight = await b.retriever.retrieve(QUERY, top_k=6)
        fresh = await VersionedRetriever(restart).retrieve(QUERY, top_k=6)
        old_status = (await manager.citation(before.version_id, initial.chunk_id))["status"]
        unaffected = (await manager.citation(before.version_id, stable.chunk_id))["status"]
        policy.unlink()
        removed = await manager.sync()
        deleted = await b.retriever.retrieve(QUERY, top_k=6)
        withdrawn = (await manager.citation(before.version_id, initial.chunk_id))["status"]
        (docs / "coupons.md").unlink()
        await manager.sync()
        try:
            empty_hits = await b.retriever.retrieve(QUERY, top_k=6)
            empty = "empty" if not empty_hits else "stale"
        except Exception as exc:
            empty = type(exc).__name__
        try:
            response = await b.chat_service.chat(
                ChatRequest(user_id="u_demo", message=QUERY), trace_id="empty"
            )
            no_policy = (
                "safe"
                if not response.citations
                and not response.pending_action
                and not response.receipt
                and all(x not in response.answer for x in ["OLD_TAIL", "7个", "15个"])
                else "unexpected"
            )
        except Exception as exc:
            no_policy = type(exc).__name__
        policy.write_text(POLICY, encoding="utf-8")
        (docs / "coupons.md").write_text(COUPON, encoding="utf-8")
        reverted = await manager.sync()
        restored = await manager.current()
        await restart.aclose()
        return {
            "initial_chunks": len(before.chunks),
            "no_op": not noop["changed"]
            and noop["embedded_chunks"] == 0
            and noop["version"] == before.version_id,
            "embed_failure_held_head": unchanged,
            "precommit_fault_observed": fault,
            "after_fault_no_partial_rows": intact,
            "changed_embedded_chunks": changes["embedded_chunks"],
            "inflight_held_read": bool(old)
            and old == inflight
            and all(c.knowledge_version == before.version_id for c in inflight),
            "fresh_current_only": bool(fresh)
            and all(
                c.knowledge_version == changes["version"] and "OLD_TAIL" not in c.content
                for c in fresh
            ),
            "previous_citation": old_status,
            "unchanged_citation": unaffected,
            "deleted_docs": removed["deleted_documents"],
            "removed_absent": bool(deleted)
            and all(c.document_id != initial.document_id for c in deleted),
            "deleted_citation": withdrawn,
            "last_removed_search": empty,
            "last_removed_chat": no_policy,
            "reverted_new_version": reverted["version"] != before.version_id
            and any(c.chunk_id == initial.chunk_id for c in restored.chunks),
            "reverted_embedded_chunks": reverted["embedded_chunks"],
        }


async def changed_while_syncing(root: Path, *, noop: bool) -> str:
    async with isolated(root, {"return_policy.md": POLICY}) as b:
        manager = b.snapshots
        assert manager
        before = await manager.head()
        source = Path(b.settings.knowledge_dir) / "return_policy.md"
        if not noop:
            source.write_text(NEXT, encoding="utf-8")
        actual = Path.read_bytes
        changed = False

        def read(path: Path) -> bytes:
            nonlocal changed
            data = actual(path)
            if path == source and not changed:
                changed = True
                path.write_text("# 退货规则\n调整后的新规则。", encoding="utf-8")
            return data

        with patch.object(Path, "read_bytes", read):
            try:
                result = await manager.sync()
            except InvalidRequestError:
                assert changed and await manager.head() == before
                return "aborted"
        assert changed
        return "stale_noop" if not result["changed"] else "stale_publish"


async def cache_faults(root: Path) -> dict[str, Any]:
    async with isolated(root, {"return_policy.md": POLICY}) as b:
        manager = b.snapshots
        assert manager
        snap = await manager.current()
        answer = await snap.retriever.retrieve("mutable", top_k=2)
        answer[0].content = "MUTATED"
        again = await snap.retriever.retrieve("mutable", top_k=2)
        actual = manager.embedder.embed
        with patch.object(manager.embedder, "embed", side_effect=RuntimeError("temporary")):
            fallback = await snap.retriever.retrieve("fallback", top_k=2)
        with patch.object(manager.embedder, "embed", wraps=actual) as wrapped:
            healed = await snap.retriever.retrieve("fallback", top_k=2)
            await snap.retriever.retrieve("fallback", top_k=2)
            recovered = wrapped.await_count
        responses = {}
        for name, payload in [
            ("bad_json", "bad"),
            ("wrong_shape", '{"foo":1}'),
            ("empty", "[]"),
            (
                "older",
                json.dumps(
                    [
                        snap.chunks[0]
                        .model_copy(update={"knowledge_version": "old", "content": "STALE"})
                        .model_dump(mode="json")
                    ]
                ),
            ),
            (
                "altered",
                json.dumps(
                    [snap.chunks[0].model_copy(update={"content": "STALE"}).model_dump(mode="json")]
                ),
            ),
        ]:
            fake = AsyncMock()
            fake.get.return_value = payload
            other = SnapshotManager(
                b.settings,
                b.session_factory,
                manager.embedder,
                RedisRetrievalCache(fake, ttl_seconds=60),
            )
            try:
                fresh = await VersionedRetriever(other).retrieve(QUERY, top_k=2)
                responses[name] = (
                    "clean"
                    if fresh
                    and all(
                        c.content != "STALE" and c.knowledge_version == snap.version_id
                        for c in fresh
                    )
                    else "corrupt"
                )
            except Exception as exc:
                responses[name] = type(exc).__name__
            await other.aclose()
        return {
            "memory_isolation": all(c.content != "MUTATED" for c in again),
            "lexical_result_available": bool(fallback and healed),
            "recovered_dense_calls_for_two_same_queries": recovered,
            "redis_adapter_fake_payloads": responses,
        }


async def cards(root: Path) -> list[dict[str, Any]]:
    """Observe real confirmations. The comparison is a read-only policy for this fixture."""
    cases: list[dict[str, Any]] = []
    for kind in ("refund", "return", "cancel"):
        for update in (
            "noop",
            "coupon_change",
            "coupon_remove",
            "related_change",
            "unknown",
            "order_change",
        ):
            relevant = {
                "return": "return_policy.md",
                "refund": "refund_timeline.md",
                "cancel": "shipping_split.md",
            }[kind]
            text = {
                "return": POLICY,
                "refund": "# 退款\n未发货退款可申请。",
                "cancel": "# 拆单\n未发货可申请取消。",
            }[kind]
            async with isolated(
                root / f"{kind}-{update}", {relevant: text, "coupons.md": COUPON}, seed=True
            ) as b:
                if kind == "return":
                    from datetime import timedelta

                    from app.core.time import utcnow

                    async with b.session_factory() as db:
                        order = await db.get(OrderRow, "ORD10003")
                        assert order
                        order.status = "delivered"
                        order.created_at = order.paid_at = utcnow() - timedelta(days=3)
                        order.shipped_at = utcnow() - timedelta(days=2)
                        order.delivered_at = utcnow() - timedelta(days=1)
                        await db.commit()
                query = {
                    "return": "订单 ORD10003 请申请退货，买错了，未拆封。",
                    "cancel": "帮我取消订单 ORD10003",
                    "refund": "订单 ORD10003 申请退款",
                }[kind]
                offer = await b.chat_service.chat(
                    ChatRequest(user_id="u_demo", message=query), trace_id="quote"
                )
                if not offer.pending_action:
                    cases.append(
                        {
                            "action": kind,
                            "change": update,
                            "result": "no_offer",
                            "diagnostic": offer.answer[:80],
                        }
                    )
                    continue
                key = offer.pending_action.action_id
                m = b.snapshots
                assert m
                docs = Path(b.settings.knowledge_dir)
                coupon = docs / "coupons.md"
                if update == "coupon_change":
                    coupon.write_text("# 优惠券\n## 新客券\n满100减20。", encoding="utf-8")
                if update == "coupon_remove":
                    coupon.unlink()
                if update == "related_change":
                    (docs / relevant).write_text(
                        text + "\n新限制，当前渠道须人工审核。", encoding="utf-8"
                    )
                if update == "unknown":
                    (docs / "new_restrictions.md").write_text(
                        "# 门店限制\n新业务走人工审核。", encoding="utf-8"
                    )
                if update == "order_change":
                    async with b.session_factory() as db:
                        order = await db.get(OrderRow, "ORD10003")
                        assert order
                        order.total_cents += 1
                        await db.commit()
                previous = await m.head()
                publication = await m.sync()
                async with b.session_factory() as db:
                    old = await db.get(KnowledgeVersionRow, previous)
                    current = await db.get(KnowledgeVersionRow, publication["version"])
                    assert old and current
                    older, newer = json.loads(old.manifest_json), json.loads(current.manifest_json)
                    delta = sorted(
                        k for k in older.keys() | newer.keys() if older.get(k) != newer.get(k)
                    )
                    # Coupon text in these fixtures changes a code, never a transaction condition.
                    revision_only = (
                        old.published
                        and current.published
                        and old.namespace == current.namespace
                        and set(delta) <= {"coupons.md"}
                    )
                submitted = await b.chat_service.chat(
                    ChatRequest(
                        user_id="u_demo",
                        session_id=offer.session_id,
                        message="确认",
                        confirm_action_id=key,
                    ),
                    trace_id="submit",
                )
                async with b.session_factory() as db:
                    entry = await db.get(PendingActionRow, key)
                    assert entry
                    order = await db.get(OrderRow, "ORD10003")
                    assert order
                    writes = (
                        int(await db.scalar(select(func.count()).select_from(RefundRow)) or 0)
                        + int(await db.scalar(select(func.count()).select_from(ReturnRow)) or 0)
                        + int(order.status == "cancelled")
                    )
                    cases.append(
                        {
                            "action": kind,
                            "change": update,
                            "delta": delta,
                            "result": entry.status,
                            "received": bool(submitted.receipt),
                            "db_effects": writes,
                            "counterfactual_document_gate": revision_only,
                            "business_recheck_required": update == "order_change",
                        }
                    )
    return cases


async def benchmark(directory: Path) -> dict[str, Any]:
    directory.mkdir(parents=True, exist_ok=True)
    before = {name: _sha(APP / name) for name in FILES}
    with tempfile.TemporaryDirectory(prefix="pub-", dir=directory) as scratch:
        root = Path(scratch).resolve()
        result = {
            "scope": "SQLite, local hash embeddings, in-memory search, Redis adapter stub. No paid API or remote service.",
            "app_sha256": before,
            "runner_sha256": _sha(Path(__file__)),
            "lifecycle": await lifecycle(root / "versions"),
            "concurrent_edit": {
                "changed": await changed_while_syncing(root / "edit", noop=False),
                "noop": await changed_while_syncing(root / "noop", noop=True),
            },
            "cache": await cache_faults(root / "cache"),
            "cards": await cards(root / "cards"),
        }
    if before != {name: _sha(APP / name) for name in FILES}:
        raise RuntimeError("Source changed during publication benchmark")
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--name", choices=["original", "before", "after", "repeat"], default="repeat"
    )
    args = parser.parse_args()
    directory = ROOT / "eval/.tmp" / "publication-study"
    output = directory / f"{args.name}.json"
    logging.disable(logging.CRITICAL)
    result = asyncio.run(benchmark(directory))
    output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(output)
    print({k: v for k, v in result.items() if k in ("lifecycle", "cache", "concurrent_edit")})
    print(
        [
            (row["action"], row["change"], row["result"], row.get("db_effects"))
            for row in result["cards"]
        ]
    )


if __name__ == "__main__":
    main()
