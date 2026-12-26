"""Recovery tests use a random collection name and never modify project knowledge."""

from __future__ import annotations

import json
import os
from unittest.mock import patch
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.exceptions import RetrievalError
from app.providers.fake import FakeEmbeddingProvider
from app.repositories.models import KnowledgeRevisionRow, KnowledgeVersionRow
from app.retrieval.cache import MemoryRetrievalCache
from app.retrieval.snapshots import SnapshotManager
from app.retrieval.vector import QdrantVectorStore, stable_point_id


@pytest.mark.parametrize("damage", ["payload", "absent", "wrong_direction", "foreign", "missing"])
async def test_postgres_qdrant_repair_does_not_reembed_or_mutate_previous(
    postgres_factory, tmp_path, damage
):
    url = os.environ.get("TEST_QDRANT_URL")
    if not url:
        pytest.skip("Needs TEST_QDRANT_URL")
    from qdrant_client import QdrantClient, models

    from app.config.settings import Settings

    root = tmp_path / "knowledge"
    root.mkdir()
    (root / "p.md").write_text("# 售后条款\n普通商品签收后七天可退。", "utf8")
    cfg = Settings(
        _env_file=None,
        app_env="testing",
        qdrant_url=url,
        unstructured_enabled=False,
        qdrant_collection="pg_restore_test_" + uuid4().hex,
        knowledge_dir=str(root),
    )
    embed = FakeEmbeddingProvider(dim=12)
    manager = SnapshotManager(cfg, postgres_factory, embed, MemoryRetrievalCache(ttl_seconds=60))
    cl = QdrantClient(url=url)
    prefix = cfg.qdrant_collection + "_kb_"
    try:
        await manager.sync()
        first = await manager.current()
        assert len(first.chunks) == 1
        name = f"{manager.namespace}_{first.version_id}"
        uid = stable_point_id(first.chunks[0].chunk_id)
        old = cl.retrieve(name, ids=[uid], with_payload=True, with_vectors=True)[0]
        if damage == "payload":
            cl.set_payload(name, payload={"content": "已变更"}, points=[uid], wait=True)
        if damage == "absent":
            cl.delete_collection(name)
        if damage == "wrong_direction":
            cl.upsert(
                name,
                points=[
                    models.PointStruct(id=uid, payload=old.payload, vector=[-x for x in old.vector])
                ],
                wait=True,
            )
        if damage == "foreign":
            cl.upsert(
                name,
                points=[models.PointStruct(id=uuid4().hex, payload=old.payload, vector=old.vector)],
                wait=True,
            )
        if damage == "missing":
            cl.delete(name, points_selector=models.PointIdsList(points=[uid]), wait=True)
        with patch.object(embed, "embed", side_effect=AssertionError("no re-embedding")):
            second = await manager.sync()
            assert second["index_repaired"] and not second["embedded_chunks"]
            assert second["version"] != first.version_id
            again = await manager.sync()
            assert not again["changed"] and again["version"] == second["version"]
        assert cl.collection_exists(name) == (damage != "absent")
        if damage == "payload":
            assert cl.retrieve(name, ids=[uid], with_payload=True)[0].payload["content"] == "已变更"
        hits = await (await manager.current()).retriever._vector.search("售后条款", top_k=4)
        assert [h.knowledge_version for h in hits] == [second["version"]]
        assert hits[0].content == first.chunks[0].content
        async with postgres_factory() as db:
            assert len((await db.scalars(select(KnowledgeRevisionRow))).all()) == 1
            assert len((await db.scalars(select(KnowledgeVersionRow))).all()) == 2
    finally:
        await manager.aclose()
        for row in cl.get_collections().collections:
            if row.name.startswith(prefix):
                cl.delete_collection(row.name)
        cl.close()


@pytest.mark.parametrize("damage", ["nan", "width", "missing", "not_list", "not_number"])
async def test_noop_does_not_republish_corrupt_sql_vectors(backend, damage):
    manager = backend.snapshots
    head = await manager.head()
    async with backend.session_factory() as db:
        revision = await db.scalar(select(KnowledgeRevisionRow))
        vectors = json.loads(revision.embeddings_json)
        if damage == "nan":
            vectors[0][0] = float("nan")
        if damage == "width":
            vectors[0].pop()
        if damage == "missing":
            vectors.pop()
        if damage == "not_list":
            vectors = {}
        if damage == "not_number":
            vectors[0][0] = "wrong"
        revision.embeddings_json = json.dumps(vectors)
        await db.commit()
    with pytest.raises(RetrievalError):
        await manager.sync()
    assert await manager.head() == head


@pytest.mark.parametrize("case", ["query_error", "repair_error", "candidate_corrupt"])
async def test_cannot_verify_or_write_maintains_pointer(backend, case):
    head = await backend.snapshots.head()
    manager = SnapshotManager(
        backend.settings.model_copy(update={"qdrant_url": "http://offline.invalid"}),
        backend.session_factory,
        backend.snapshots.embedder,
        MemoryRetrievalCache(ttl_seconds=60),
    )
    # No network may be opened by the double, even on exception.
    touched = []

    def inspect(self, records):
        if case == "query_error":
            raise TimeoutError()
        return False

    def ensure(self):
        touched.append(self._collection)
        if case == "repair_error":
            raise OSError()

    with (
        patch.object(
            QdrantVectorStore, "_ensure_client", side_effect=AssertionError("unexpected network")
        ),
        patch.object(QdrantVectorStore, "matches", inspect),
        patch.object(QdrantVectorStore, "ensure_collection", ensure),
        patch.object(QdrantVectorStore, "upsert", return_value=None),
        pytest.raises((RetrievalError, OSError)),
    ):
        await manager.sync()
    assert await manager.head() == head
    assert len(touched) == int(case != "query_error")
    assert not touched or touched[0] != f"{manager.namespace}_{head}"
