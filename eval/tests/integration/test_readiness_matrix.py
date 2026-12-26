"""Readiness must distinguish optional fallbacks without fetching new models."""

from unittest.mock import patch

import pytest

from app.api.routes.health import readiness
from app.providers.reranker import CrossEncoderRerankProvider
from app.repositories.models import KnowledgeVersionRow
from app.retrieval.snapshots import SnapshotManager
from app.retrieval.vector import QdrantVectorStore


async def test_offline_dependencies_are_visible_and_probe_never_loads_weights(backend):
    provider = backend.chat_service.rerank_provider
    assert isinstance(provider, CrossEncoderRerankProvider)
    with patch.object(provider, "_ensure_model", side_effect=AssertionError("no model load")):
        status = await readiness(backend)
        detail = {e.name: e for e in status.dependencies}
        assert status.ready and detail["database"].ready
        assert not detail["llm"].ready and detail["llm"].detail == "offline"
        assert not detail["embedding"].ready and detail["embedding"].detail == "hash"
        assert detail["reranker"].detail == "disabled"
        assert detail["vector_store"].detail == "in_memory"
        provider._settings.cross_encoder_enabled = True
        provider._settings.cross_encoder_force = True
        assert provider.load_state == "cold"
        provider._load_error = "sensitive-debug-value"
        assert provider.load_state == "lexical_fallback"
        assert "sensitive" not in (await readiness(backend)).model_dump_json()
        provider._model = object()
        assert provider.load_state == "loaded"


@pytest.mark.parametrize("fault", ["normal", "network", "count", "missing", "moved", "embedding"])
async def test_status_tracks_published_head_and_not_the_boot_store(backend, fault):
    first = backend.snapshots
    head = await first.head()
    async with first.factory() as db:
        row = await db.get(KnowledgeVersionRow, head)
        n = row.chunk_count
        if fault == "moved":
            row.collection_name = "other"
        if fault == "embedding":
            row.embedding_fingerprint = "other"
        await db.commit()
    manager = SnapshotManager(
        first.settings.model_copy(update={"qdrant_url": "http://offline.invalid"}),
        first.factory,
        first.embedder,
        first.cache,
    )
    name = manager.namespace + "_" + head
    with (
        patch.object(backend, "snapshots", manager),
        patch.object(QdrantVectorStore, "_ensure_client", side_effect=AssertionError("network")),
        patch.object(QdrantVectorStore, "count", return_value=n + int(fault == "count")),
        patch.object(
            QdrantVectorStore,
            "collection_names",
            return_value=[] if fault == "missing" else [name],
            side_effect=ConnectionError("private") if fault == "network" else None,
        ),
    ):
        status = await readiness(backend)
        dep = next(i for i in status.dependencies if i.name == "vector_store")
    assert status.ready
    assert dep.ready == (fault == "normal")
    assert (
        dep.detail
        == {
            "normal": "qdrant_count_ok",
            "network": "unavailable",
            "moved": "collection_mismatch",
            "embedding": "embedding_changed",
            "count": "count_mismatch",
            "missing": "collection_missing",
        }[fault]
    )
