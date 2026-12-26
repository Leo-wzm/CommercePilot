"""Offline regressions for publication, immutable evidence, cache and cleanup."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import AsyncMock, patch

import pytest
from sqlalchemy import event, func, select

from app.core.exceptions import InvalidRequestError, RetrievalError
from app.repositories.models import (
    KnowledgeHeadRow,
    KnowledgeRevisionRow,
    KnowledgeVersionRow,
    PendingActionRow,
)
from app.retrieval.cache import MemoryRetrievalCache, RedisRetrievalCache, cache_key
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.snapshots import SnapshotManager, VersionedRetriever
from app.retrieval.vector import QdrantVectorStore
from app.schemas.chat import ChatRequest
from app.schemas.retrieval import RetrievedChunk
from eval.knowledge.publication_study import (
    NEXT,
    POLICY,
    QUERY,
    cache_faults,
    changed_while_syncing,
    isolated,
    lifecycle,
)

pytestmark = pytest.mark.asyncio


async def test_lifecycle_faults_and_rollback(tmp_path):
    result = await lifecycle(tmp_path / "cycle")
    assert result == {
        "initial_chunks": 3,
        "no_op": True,
        "embed_failure_held_head": True,
        "precommit_fault_observed": True,
        "after_fault_no_partial_rows": True,
        "changed_embedded_chunks": 1,
        "inflight_held_read": True,
        "fresh_current_only": True,
        "previous_citation": "superseded",
        "unchanged_citation": "current",
        "deleted_docs": 1,
        "removed_absent": True,
        "deleted_citation": "withdrawn",
        "last_removed_search": "empty",
        "last_removed_chat": "safe",
        "reverted_new_version": True,
        "reverted_embedded_chunks": 0,
    }


@pytest.mark.parametrize("noop", [True, False])
async def test_source_edit_aborts_noop_and_changed(tmp_path, noop):
    assert await changed_while_syncing(tmp_path / "write", noop=noop) == "aborted"


async def test_stale_parent_cannot_report_noop(backend):
    manager = backend.snapshots
    before = await manager.head()
    with patch.object(manager, "head", side_effect=[before, "other"]):
        with pytest.raises(InvalidRequestError, match="conflict"):
            await manager.sync()
    assert await manager.head() == before


async def test_source_changes_during_build_abort(backend):
    from app.retrieval.bm25 import BM25Retriever

    manager = backend.snapshots
    before = await manager.head()
    policy = Path(backend.settings.knowledge_dir, "return_policy.md")
    policy.write_text(POLICY, encoding="utf-8")

    def alter(chunks):
        bm25 = BM25Retriever(chunks)
        policy.write_text(NEXT, encoding="utf-8")
        return bm25

    with patch("app.retrieval.snapshots.BM25Retriever", side_effect=alter):
        with pytest.raises(InvalidRequestError, match="changed"):
            await manager.sync()
    assert await manager.head() == before


async def test_empty_policy_keeps_status_lookup_and_stops_new_cards(tmp_path):
    async with isolated(tmp_path / "empty", {}, seed=True) as b:
        assert b.snapshots
        snapshot = await b.snapshots.current()
        with patch.object(
            b.snapshots.embedder, "embed", side_effect=AssertionError("unnecessary embed")
        ) as generate:
            assert not await b.retriever.retrieve(QUERY, top_k=3)
            assert not await snapshot.retriever.retrieve(QUERY, top_k=3)
            generate.assert_not_awaited()
        for idx, msg in enumerate(
            ["帮我取消订单 ORD10003", "订单 ORD10003 申请退款", "无理由退货几天？"]
        ):
            answer = await b.chat_service.chat(
                ChatRequest(user_id="u_demo", message=msg), trace_id=f"empty_{idx}"
            )
            assert not answer.pending_action and not answer.receipt and not answer.citations
            assert "政策" in answer.answer and "暂时" in answer.answer
        async with b.session_factory() as db:
            assert await db.scalar(select(func.count()).select_from(PendingActionRow)) == 0
        status = await b.chat_service.chat(
            ChatRequest(user_id="u_demo", message="订单 ORD10003 的状态是什么？"),
            trace_id="empty_lookup",
        )
        assert "未发货" in status.answer


async def test_cache_legacy_payloads_recovery_and_mutation(tmp_path):
    facts = await cache_faults(tmp_path / "faults")
    assert facts["memory_isolation"] and facts["lexical_result_available"]
    assert facts["recovered_dense_calls_for_two_same_queries"] == 1
    assert list(facts["redis_adapter_fake_payloads"].values()) == ["clean"] * 5


async def test_cache_capacity_expiry_and_deep_copy():
    cache = MemoryRetrievalCache(ttl_seconds=10, max_entries=2)
    chunk = RetrievedChunk(
        chunk_id="c", document_id="d", title="T", content="real", score=0.1, metadata={"k": "v"}
    )
    with patch("app.retrieval.cache.time.monotonic", return_value=1.0) as clock:
        await cache.set("one", 1, [chunk])
        chunk.metadata["k"] = "modified"
        items = await cache.get("one", 1)
        assert items and items[0].metadata == {"k": "v"}
        items[0].metadata["k"] = "edited"
        assert (await cache.get("one", 1))[0].metadata == {"k": "v"}
        await cache.set("two", 1, [chunk])
        await cache.set("three", 1, [chunk])
        assert await cache.get("one", 1) is None
        assert await cache.get("two", 1) and await cache.get("three", 1)
        clock.return_value = 11.0
        await cache.set("four", 1, [chunk])
        assert list(cache._store) == [cache_key("four", 1)]


async def test_scoped_redis_rechecks_current_schema_and_metadata(backend):
    fake = AsyncMock()
    fake.get.return_value = None
    m = backend.snapshots
    other = SnapshotManager(
        backend.settings,
        backend.session_factory,
        m.embedder,
        RedisRetrievalCache(fake, ttl_seconds=60),
    )
    snap = await other.current()
    assert snap.followup
    try:
        clean = await snap.retriever.retrieve(QUERY, top_k=2)
        key, raw = fake.set.await_args.args
        assert clean
        fake.get.return_value = raw
        assert await snap.retriever.retrieve(QUERY, top_k=2) == clean
        fake.set.assert_awaited_once()
        for mutate in [
            {"knowledge_version": "old"},
            {"policy_version": "v0"},
            {"content": "stale"},
            {"chunk_id": "wrong"},
            {"document_id": "wrong"},
            {"title": "伪造标题"},
            {"section": "错误"},
            {"rank": 8},
            {"source": "vector"},
            {"score": float("nan")},
            {"chunk_index": -1},
        ]:
            payload = json.loads(raw)
            payload["chunks"][0].update(mutate)
            fake.get.return_value = json.dumps(payload)
            fake.set.reset_mock()
            assert await snap.retriever.retrieve(QUERY, top_k=2) == clean
            fake.set.assert_awaited_once()
        items = json.loads(raw)["chunks"]
        for value in [
            {"key": key, "chunks": items * 2},
            {"key": key, "chunks": []},
            {"key": "mismatch", "chunks": items},
            {"key": key, "chunks": [{}]},
        ]:
            fake.get.return_value = json.dumps(value)
            fake.set.reset_mock()
            assert await snap.retriever.retrieve(QUERY, top_k=2) == clean
            fake.set.assert_awaited_once()
        fake.get.return_value = raw
        fake.set.reset_mock()
        followup = await snap.followup.retrieve(QUERY, top_k=2)
        key2, raw2 = fake.set.await_args.args
        assert (
            key2 != key and followup[0].title == "退货政策" and followup[0].title != clean[0].title
        )
        fake.get.return_value = raw2
        assert await snap.followup.retrieve(QUERY, top_k=2) == followup
        fake.set.assert_awaited_once()
    finally:
        await other.aclose()


async def test_bad_vector_retries_after_fallback_and_dual_outage(backend):
    snapshot = await backend.snapshots.current()
    retrieval = snapshot.retriever
    stale = snapshot.chunks[0].model_copy(update={"content": "STALE", "knowledge_version": "older"})
    with patch.object(snapshot.store, "search", return_value=[stale]):
        lexical = await retrieval.retrieve("stale", top_k=3)
        assert lexical and lexical[0].content != "STALE"
    with patch.object(snapshot.store, "search", wraps=snapshot.store.search) as healthy:
        again = await retrieval.retrieve("stale", top_k=3)
        await retrieval.retrieve("stale", top_k=3)
        healthy.assert_called_once()
        assert again[0].score > lexical[0].score
    assert snapshot.followup
    for obj in [retrieval, snapshot.followup]:
        with (
            patch.object(obj._bm25, "search", side_effect=RuntimeError("lexical unavailable")),
            patch.object(obj._vector, "search", side_effect=RuntimeError("dense unavailable")),
        ):
            assert await obj.retrieve("outage", top_k=1) == []
            strict = HybridRetriever(obj._bm25, obj._vector, rrf_k=60)
            with pytest.raises(RetrievalError):
                await strict.retrieve("outage", top_k=1)
        assert await obj.retrieve("outage", top_k=1)


async def test_citation_one_checkout(backend):
    manager = backend.snapshots
    snap = await manager.current()
    seen = []

    def checkout(*args):
        seen.append(1)

    event.listen(backend.engine.sync_engine, "checkout", checkout)
    try:
        citation = await manager.citation(snap.version_id, snap.chunks[0].chunk_id)
        assert citation["status"] == "current"
    finally:
        event.remove(backend.engine.sync_engine, "checkout", checkout)
    assert len(seen) == 1


@pytest.mark.parametrize(
    "damage",
    [
        "head_missing",
        "manifest_not_object",
        "missing_blank_revision",
        "wrong_revision",
        "mismatched_chunks",
    ],
)
async def test_damaged_current_never_falls_back_to_old_knowledge(tmp_path, damage):
    async with isolated(tmp_path / "read", {"return_policy.md": POLICY}) as b:
        manager = b.snapshots
        assert manager
        original = await manager.current()
        docs = Path(b.settings.knowledge_dir)
        (docs / "blank.md").write_text("", encoding="utf-8")
        (docs / "return_policy.md").write_text(NEXT, encoding="utf-8")
        head = (await manager.sync())["version"]
        async with b.session_factory() as db:
            version = await db.get(KnowledgeVersionRow, head)
            assert version
            revisions = json.loads(version.manifest_json)
            if damage == "head_missing":
                pointer = await db.get(KnowledgeHeadRow, manager.namespace)
                assert pointer
                pointer.version_id = "missing"
            elif damage == "manifest_not_object":
                version.manifest_json = "[]"
            elif damage == "missing_blank_revision":
                missing = await db.get(KnowledgeRevisionRow, revisions["blank.md"])
                assert missing
                await db.delete(missing)
            elif damage == "wrong_revision":
                wrong = await db.get(KnowledgeRevisionRow, revisions["return_policy.md"])
                assert wrong
                wrong.document_id = "different"
            else:
                version.chunk_count += 1
            await db.commit()
        with pytest.raises(RetrievalError):
            await VersionedRetriever(manager).retrieve(QUERY, top_k=3)
        assert await manager.load(original.version_id) is original


class _Catalog(QdrantVectorStore):
    """In-memory stand-in only. This class never opens a network client."""

    names: set[str] = set()
    deletions: list[str] = []
    size = 1
    fail = False

    def _ensure_client(self):
        raise AssertionError("external calls forbidden")

    def collection_names(self):
        return list(self.names)

    def count(self):
        return self.size

    def delete_collection(self):
        self.deletions.append(self._collection)
        self.names.remove(self._collection)
        if self.fail:
            raise RuntimeError("lost reply before database commit")


@pytest.mark.parametrize(
    "damage",
    [
        "head_absent",
        "version_absent",
        "foreign_namespace",
        "not_published",
        "misnamed",
        "missing_index",
        "wrong_count",
        "deleted_revision",
        "corrupt_revision",
    ],
)
async def test_cleanup_requires_known_current_collection(backend, monkeypatch, damage):
    manager = backend.snapshots
    old = await manager.current()
    Path(backend.settings.knowledge_dir, "return_policy.md").write_text(NEXT, encoding="utf-8")
    head = (await manager.sync())["version"]
    old_name = f"{manager.namespace}_{old.version_id}"
    current_name = f"{manager.namespace}_{head}"
    async with backend.session_factory() as db:
        version = await db.get(KnowledgeVersionRow, head)
        pointer = await db.get(KnowledgeHeadRow, manager.namespace)
        assert version and pointer
        if damage == "head_absent":
            pointer.version_id = None
        if damage == "version_absent":
            pointer.version_id = "missing"
        if damage == "foreign_namespace":
            version.namespace = "foreign"
        if damage == "not_published":
            version.published = False
        if damage == "misnamed":
            version.collection_name = old_name
        if damage in {"deleted_revision", "corrupt_revision"}:
            revision = await db.get(
                KnowledgeRevisionRow, json.loads(version.manifest_json)["return_policy.md"]
            )
            assert revision
            if damage == "deleted_revision":
                await db.delete(revision)
            else:
                revision.chunks_json = "corrupt"
        names = {old_name, current_name}
        if damage == "missing_index":
            names.remove(current_name)
        await db.commit()
    monkeypatch.setattr(_Catalog, "names", names.copy())
    monkeypatch.setattr(_Catalog, "deletions", [])
    monkeypatch.setattr(_Catalog, "size", 0 if damage == "wrong_count" else 1)
    monkeypatch.setattr("app.retrieval.snapshots.QdrantVectorStore", _Catalog)
    offline = SnapshotManager(
        backend.settings.model_copy(update={"qdrant_url": "http://offline.invalid"}),
        backend.session_factory,
        manager.embedder,
        manager.cache,
    )
    with pytest.raises(RetrievalError):
        await offline.cleanup(maintenance=True)
    assert _Catalog.names == names and _Catalog.deletions == []


async def test_cleanup_reconciles_missing_remote_after_lost_ack(backend, monkeypatch):
    manager = backend.snapshots
    old = await manager.current()
    Path(backend.settings.knowledge_dir, "return_policy.md").write_text(NEXT, encoding="utf-8")
    head = (await manager.sync())["version"]
    old_name = f"{manager.namespace}_{old.version_id}"
    current_name = f"{manager.namespace}_{head}"
    orphan = f"{manager.namespace}_kb_" + ("a" * 32)
    keep = {current_name, manager.namespace, orphan, "foreign_kb_" + ("b" * 32)}
    monkeypatch.setattr(_Catalog, "names", keep | {old_name})
    monkeypatch.setattr(_Catalog, "deletions", [])
    monkeypatch.setattr(_Catalog, "fail", True)
    monkeypatch.setattr("app.retrieval.snapshots.QdrantVectorStore", _Catalog)
    offline = SnapshotManager(
        backend.settings.model_copy(update={"qdrant_url": "http://offline.invalid"}),
        backend.session_factory,
        manager.embedder,
        manager.cache,
    )
    with pytest.raises(RuntimeError, match="lost reply"):
        await offline.cleanup(maintenance=True)
    async with backend.session_factory() as db:
        row = await db.get(KnowledgeVersionRow, old.version_id)
        assert row and row.collection_name == old_name
    assert _Catalog.names == keep
    monkeypatch.setattr(_Catalog, "fail", False)
    for _ in range(2):
        report = await offline.cleanup(maintenance=True)
        assert report["deleted_collections"] == []
        assert report["unverified_collections_kept"] == 1
        assert _Catalog.names == keep
    assert _Catalog.deletions == [old_name]
    async with backend.session_factory() as db:
        oldrow = await db.get(KnowledgeVersionRow, old.version_id)
        assert oldrow and oldrow.collection_name == ""
        current = await db.get(KnowledgeVersionRow, head)
        assert current and current.collection_name == current_name
    historical = await offline.load(old.version_id)
    assert await historical.retriever.retrieve(QUERY, top_k=1)
    assert (await manager.citation(old.version_id, old.chunks[0].chunk_id))[
        "status"
    ] == "superseded"
    await offline.aclose()


async def test_publication_after_freezing_cleanup_batch_is_out_of_scope(backend, monkeypatch):
    """Replay an insert and pointer swap in the gap after listing candidates."""
    manager = backend.snapshots
    first = await manager.current()
    Path(backend.settings.knowledge_dir, "return_policy.md").write_text(NEXT, encoding="utf-8")
    second = (await manager.sync())["version"]
    third = "kb_" + ("3" * 32)
    first_name = f"{manager.namespace}_{first.version_id}"
    second_name = f"{manager.namespace}_{second}"
    third_name = f"{manager.namespace}_{third}"
    monkeypatch.setattr(_Catalog, "names", {first_name, second_name, third_name})
    monkeypatch.setattr(_Catalog, "deletions", [])
    monkeypatch.setattr("app.retrieval.snapshots.QdrantVectorStore", _Catalog)
    offline = SnapshotManager(
        backend.settings.model_copy(update={"qdrant_url": "http://offline.invalid"}),
        backend.session_factory,
        manager.embedder,
        manager.cache,
    )
    real_factory = offline.factory
    scalar_called = False

    def factory():
        db = real_factory()
        original = db.scalars

        async def interleave(*args, **kwargs):
            nonlocal scalar_called
            result = await original(*args, **kwargs)
            if not scalar_called:
                scalar_called = True
                prior = await db.get(KnowledgeVersionRow, second)
                pointer = await db.get(KnowledgeHeadRow, manager.namespace)
                assert prior and pointer
                db.add(
                    KnowledgeVersionRow(
                        version_id=third,
                        namespace=prior.namespace,
                        manifest_json=prior.manifest_json,
                        collection_name=third_name,
                        embedding_fingerprint=prior.embedding_fingerprint,
                        chunk_count=prior.chunk_count,
                        published=True,
                    )
                )
                pointer.version_id = third
                await db.flush()
            return result

        db.scalars = interleave
        return db

    monkeypatch.setattr(offline, "factory", factory)
    result = await offline.cleanup(maintenance=True)
    assert scalar_called and result["active_version"] == third
    assert set(result["deleted_collections"]) == {first_name, second_name}
    assert _Catalog.names == {third_name}
    async with backend.session_factory() as db:
        latest = await db.get(KnowledgeVersionRow, third)
        assert latest and latest.collection_name == third_name
    await offline.aclose()
