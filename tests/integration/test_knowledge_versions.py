import asyncio
import os
import uuid
from pathlib import Path

import pytest

from app.core.exceptions import InvalidRequestError
from app.providers.fake import FakeEmbeddingProvider
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.snapshots import SnapshotManager, VersionedRetriever, pin_snapshot


class CountingEmbedding(FakeEmbeddingProvider):
    def __init__(self):
        super().__init__(dim=16)
        self.texts = []
        self.fail = False

    async def embed(self, texts):
        if self.fail:
            raise RuntimeError("embedding temporarily unavailable")
        self.texts.extend(texts)
        return await super().embed(texts)


def manager(backend, *, qdrant=""):
    settings = backend.settings.model_copy(
        update={"qdrant_collection": "test_" + uuid.uuid4().hex, "qdrant_url": qdrant}
    )
    embedder = CountingEmbedding()
    return SnapshotManager(
        settings, backend.session_factory, embedder, MemoryRetrievalCache(ttl_seconds=3600)
    ), embedder


@pytest.mark.asyncio
async def test_incremental_noop_update_delete_and_versioned_citations(backend):
    service, embedding = manager(backend)
    root = Path(backend.settings.knowledge_dir)
    policy = root / "return_policy.md"
    policy.write_text(
        "# 政策\n普通商品七天退货。\n# 旧附加规定\n旧政策唯一暗号 ORPHAN_OLD。", encoding="utf-8"
    )
    first = await service.sync()
    before = await service.current()
    old = next(c for c in before.chunks if "ORPHAN_OLD" in c.content)
    embedding.texts.clear()
    assert (await service.sync())["changed"] is False
    assert embedding.texts == []
    policy.write_text("# 政策\n普通商品十五天退货。", encoding="utf-8")
    second = await service.sync()
    after = await service.current()
    assert first["version"] != second["version"]
    assert len(embedding.texts) == 1
    assert all("ORPHAN_OLD" not in c.content for c in after.chunks)
    assert (await service.citation(before.version_id, old.chunk_id))["status"] == "superseded"
    policy.unlink()
    removed = await service.sync()
    assert removed["deleted_documents"] == 1
    assert (await service.current()).chunks == []
    assert (await service.citation(before.version_id, old.chunk_id))["status"] == "withdrawn"


@pytest.mark.asyncio
async def test_inflight_snapshot_and_cache_are_isolated_from_publication(backend):
    service, _ = manager(backend)
    await service.sync()
    before = await service.current()
    facade = VersionedRetriever(service)
    with pin_snapshot(before):
        old_hits = await facade.retrieve("退货政策", top_k=1)
        Path(backend.settings.knowledge_dir, "return_policy.md").write_text(
            "# 退货政策\n新版政策十五天内退货。", encoding="utf-8"
        )
        await service.sync()
        inflight = await facade.retrieve("退货政策", top_k=1)
        assert inflight[0].knowledge_version == before.version_id
        assert inflight[0].content == old_hits[0].content
    fresh = await facade.retrieve("退货政策", top_k=1)
    assert fresh[0].knowledge_version != before.version_id
    assert "十五天" in fresh[0].content


@pytest.mark.asyncio
async def test_failed_sync_keeps_previous_head_and_corpus(backend):
    service, embedding = manager(backend)
    await service.sync()
    before = await service.head()
    Path(backend.settings.knowledge_dir, "return_policy.md").write_text(
        "# 政策\n修改后的政策", encoding="utf-8"
    )
    embedding.fail = True
    with pytest.raises(RuntimeError):
        await service.sync()
    assert await service.head() == before
    assert "修改后" not in (await service.current()).chunks[0].content
    with pytest.raises(InvalidRequestError, match="maintenance"):
        await service.cleanup(maintenance=False)


@pytest.mark.asyncio
async def test_directory_location_does_not_change_document_identity(backend, tmp_path):
    service, _ = manager(backend)
    await service.sync()
    before = await service.current()
    relocated = tmp_path / "relocated"
    relocated.mkdir()
    source = Path(backend.settings.knowledge_dir, "return_policy.md")
    (relocated / source.name).write_bytes(source.read_bytes())
    settings = service.settings.model_copy(update={"knowledge_dir": str(relocated)})
    moved = SnapshotManager(settings, backend.session_factory, service.embedder, service.cache)
    assert (await moved.sync())["changed"] is False
    assert (await moved.current()).chunks[0].document_id == before.chunks[0].document_id


@pytest.mark.asyncio
async def test_real_qdrant_publication_removes_old_chunks_from_current_search(backend):
    url = os.environ.get("TEST_QDRANT_URL")
    if not url:
        pytest.skip("TEST_QDRANT_URL required for real Qdrant integration")
    from qdrant_client import QdrantClient

    from app.retrieval.vector import QdrantVectorStore

    service, _ = manager(backend, qdrant=url)
    client = QdrantClient(url=url)
    try:
        policy = Path(backend.settings.knowledge_dir, "return_policy.md")
        policy.write_text(
            "# 第一条\n普通商品七天退货。\n# 第二条\nOLD_TAIL 残留片段", encoding="utf-8"
        )
        await service.sync()
        old = await service.current()
        assert old.store.count() == 2
        policy.write_text("# 新政策\n普通商品十五天退货。", encoding="utf-8")
        await service.sync()
        new = await service.current()
        assert new.store.count() == 1
        hits = await new.retriever.retrieve("OLD_TAIL 退货", top_k=4)
        assert all("OLD_TAIL" not in hit.content for hit in hits)
        assert all(hit.knowledge_version == new.version_id for hit in hits)
        assert old.store.count() == 2  # Kept only for pinned in-flight work.
        cleaned = await service.cleanup(maintenance=True)
        assert cleaned["deleted_collections"]
        assert new.store.count() == 1
    finally:
        for item in client.get_collections().collections:
            if item.name.startswith(service.namespace + "_"):
                QdrantVectorStore(url, item.name, 16).delete_collection()
        client.close()


@pytest.mark.asyncio
async def test_pg_concurrent_publishers_cannot_overwrite_a_new_head(postgres_factory, tmp_path):
    from app.config.settings import Settings

    root = tmp_path / "documents"
    root.mkdir()
    policy = root / "policy.md"
    policy.write_text("# 政策\n原文", encoding="utf-8")
    settings = Settings(
        _env_file=None,
        app_env="testing",
        knowledge_dir=str(root),
        qdrant_collection="test_" + uuid.uuid4().hex,
        qdrant_url="",
        unstructured_enabled=False,
    )
    baseline = SnapshotManager(
        settings, postgres_factory, CountingEmbedding(), MemoryRetrievalCache(ttl_seconds=10)
    )
    await baseline.sync()
    policy.write_text("# 政策\n更新后的原文", encoding="utf-8")
    gate = asyncio.Event()

    class SynchronizedEmbedding(CountingEmbedding):
        joined = 0

        async def embed(self, texts):
            self.joined += 1
            if self.joined == 2:
                gate.set()
            await asyncio.wait_for(gate.wait(), 5)
            return await super().embed(texts)

    embedding = SynchronizedEmbedding()
    writers = [
        SnapshotManager(settings, postgres_factory, embedding, MemoryRetrievalCache(ttl_seconds=10))
        for _ in range(2)
    ]
    results = await asyncio.gather(*(writer.sync() for writer in writers), return_exceptions=True)
    winners = [result for result in results if isinstance(result, dict)]
    failures = [result for result in results if isinstance(result, Exception)]
    assert len(winners) == len(failures) == 1
    assert isinstance(failures[0], InvalidRequestError)
    assert await baseline.head() == winners[0]["version"]
    assert "更新后" in (await baseline.current()).chunks[0].content
