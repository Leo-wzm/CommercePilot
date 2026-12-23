"""Incremental document processing with immutable, atomically published snapshots.

The DB pointer is the publication boundary. Every request pins one snapshot;
BM25, dense retrieval, cache and citations therefore share the same corpus.
"""

from __future__ import annotations

import asyncio
import hashlib
import importlib.metadata
import json
import re
import tempfile
from collections import OrderedDict
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError, RetrievalError
from app.core.ids import new_id
from app.providers.base import EmbeddingProvider
from app.repositories.models import KnowledgeHeadRow, KnowledgeRevisionRow, KnowledgeVersionRow
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import RetrievalCache
from app.retrieval.cleaning import dedupe_chunks
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import category_for_stem
from app.retrieval.unstructured_parser import list_knowledge_files, parse_path
from app.retrieval.vector import (
    InMemoryVectorStore,
    QdrantVectorStore,
    VectorRecord,
    VectorRetriever,
)
from app.schemas.retrieval import RetrievedChunk


def digest(value: object) -> str:
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


def package_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "absent"


def embedding_fingerprint(settings: Settings, embedder: EmbeddingProvider) -> str:
    return json.dumps(
        {
            "backend": getattr(embedder, "backend", type(embedder).__name__),
            "model": settings.embedding_model
            if settings.embedding_configured
            else settings.local_embedding_model,
            "dim": embedder.dim,
            "base": settings.embedding_base_url,
        },
        sort_keys=True,
    )


class ScopedCache(RetrievalCache):
    def __init__(self, inner: RetrievalCache, namespace: str) -> None:
        self.inner, self.namespace = inner, namespace

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        return await self.inner.get(f"{self.namespace}:{query}", top_k)

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        await self.inner.set(f"{self.namespace}:{query}", top_k, chunks)


class UnavailableVector(VectorRetriever):
    def __init__(self) -> None:
        pass

    async def search(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        raise RetrievalError("snapshot embedding backend is unavailable; using BM25")


@dataclass
class KnowledgeSnapshot:
    version_id: str
    chunks: list[RetrievedChunk]
    retriever: HybridRetriever
    store: InMemoryVectorStore | QdrantVectorStore


_pinned: ContextVar[KnowledgeSnapshot | None] = ContextVar("knowledge_snapshot", default=None)


@contextmanager
def pin_snapshot(snapshot: KnowledgeSnapshot) -> Iterator[None]:
    token = _pinned.set(snapshot)
    try:
        yield
    finally:
        _pinned.reset(token)


def current_snapshot() -> KnowledgeSnapshot | None:
    return _pinned.get()


class VersionedRetriever(HybridRetriever):
    def __init__(self, manager: SnapshotManager) -> None:
        self.manager = manager

    async def retrieve(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        snapshot = _pinned.get() or await self.manager.current()
        return await snapshot.retriever.retrieve(query, top_k=top_k)


class SnapshotManager:
    def __init__(
        self,
        settings: Settings,
        factory: async_sessionmaker[AsyncSession],
        embedder: EmbeddingProvider,
        cache: RetrievalCache,
    ) -> None:
        self.settings, self.factory, self.embedder, self.cache = settings, factory, embedder, cache
        self.namespace = settings.qdrant_collection
        self.embedding_key = embedding_fingerprint(settings, embedder)
        self._loaded: OrderedDict[str, KnowledgeSnapshot] = OrderedDict()

    async def head(self) -> str | None:
        async with self.factory() as db:
            row = await db.get(KnowledgeHeadRow, self.namespace)
            return row.version_id if row else None

    async def _ensure_head(self) -> None:
        async with self.factory() as db:
            statement: Any
            if db.bind is not None and db.bind.dialect.name == "postgresql":
                from sqlalchemy.dialects.postgresql import insert as pg_insert

                statement = pg_insert(KnowledgeHeadRow)
            else:
                from sqlalchemy.dialects.sqlite import insert as sqlite_insert

                statement = sqlite_insert(KnowledgeHeadRow)
            await db.execute(
                statement.values(name=self.namespace, version_id=None).on_conflict_do_nothing()
            )
            await db.commit()

    async def sync(self) -> dict:
        root = Path(self.settings.knowledge_dir).resolve()
        if not root.is_dir():
            raise InvalidRequestError(f"knowledge directory does not exist: {root}")
        await self._ensure_head()
        parent = await self.head()
        async with self.factory() as db:
            previous = await db.get(KnowledgeVersionRow, parent) if parent else None
            old_manifest = json.loads(previous.manifest_json) if previous else {}
        parser_key = {
            "index_text": "title-section-content-v2",
            "chunker": "heading-500-overlap60-v2",
            "cleaning": "v1",
            "unstructured": package_version("unstructured")
            if self.settings.unstructured_configured
            else "disabled",
            "strategy": self.settings.unstructured_strategy,
            "languages": self.settings.unstructured_ocr_languages,
            "embedding": self.embedding_key,
        }
        manifest: dict[str, str] = {}
        revisions: dict[str, KnowledgeRevisionRow] = {}
        embedded = 0
        source_hashes: dict[str, str] = {}
        for path in list_knowledge_files(root):
            resolved = path.resolve()
            if not resolved.is_relative_to(root):
                raise InvalidRequestError("knowledge symlink escapes configured directory")
            relative = path.relative_to(root).as_posix()
            content = await asyncio.to_thread(path.read_bytes)
            source_hashes[relative] = hashlib.sha256(content).hexdigest()
            revision_id = digest([relative, hashlib.sha256(content).hexdigest(), parser_key])
            manifest[relative] = revision_id
            async with self.factory() as db:
                existing = await db.get(KnowledgeRevisionRow, revision_id)
            if existing is not None:
                revisions[revision_id] = existing
                continue
            document_id = f"{path.stem.lower().replace(' ', '_')[:64]}_{digest(relative)[:12]}"
            chunks = await asyncio.to_thread(
                self._parse_bytes, content, path, document_id, revision_id
            )
            if content.strip() and not chunks:
                raise InvalidRequestError(
                    f"no usable chunks parsed from {relative}; publication aborted"
                )
            chunks = dedupe_chunks(
                chunks
            )  # Per-document dedupe preserves cross-document provenance.
            for index, chunk in enumerate(chunks):
                chunk.chunk_id = f"{document_id}_{revision_id[:12]}_{index:04d}"
                chunk.metadata["source"] = relative
            embeddings = await self.embedder.embed([c.index_text for c in chunks]) if chunks else []
            self._validate_vectors(chunks, embeddings)
            embedded += len(chunks)
            revisions[revision_id] = KnowledgeRevisionRow(
                revision_id=revision_id,
                document_id=document_id,
                relative_path=relative,
                chunks_json=json.dumps(
                    [c.model_dump(mode="json") for c in chunks], ensure_ascii=False
                ),
                embeddings_json=json.dumps(embeddings),
            )
        if manifest == old_manifest and parent:
            return {
                "version": parent,
                "changed": False,
                "embedded_chunks": 0,
                "deleted_documents": 0,
            }
        final_files = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in list_knowledge_files(root)
        }
        if final_files != source_hashes:
            raise InvalidRequestError(
                "knowledge source changed during sync; retry after editing has stopped"
            )
        version_id = new_id("kb_")
        collection = f"{self.namespace}_{version_id}"
        records = self._records(revisions.values(), version_id)
        if self.settings.qdrant_url:
            store = QdrantVectorStore(self.settings.qdrant_url, collection, self.embedder.dim)
            try:
                await asyncio.to_thread(store.ensure_collection)
                await asyncio.to_thread(store.upsert, records)
                count = await asyncio.to_thread(store.count)
                if count != len(records):
                    raise RetrievalError("candidate collection count mismatch; publication aborted")
            finally:
                await asyncio.to_thread(store.close)
        # Build BM25 before making the DB pointer visible.
        await asyncio.to_thread(BM25Retriever, [r.chunk for r in records])
        async with self.factory() as db:
            for revision in revisions.values():
                if db.bind is not None and db.bind.dialect.name == "postgresql":
                    from sqlalchemy.dialects.postgresql import insert as pg_insert

                    statement: Any = pg_insert(KnowledgeRevisionRow)
                else:
                    from sqlalchemy.dialects.sqlite import insert as sqlite_insert

                    statement = sqlite_insert(KnowledgeRevisionRow)
                await db.execute(
                    statement.values(
                        revision_id=revision.revision_id,
                        document_id=revision.document_id,
                        relative_path=revision.relative_path,
                        chunks_json=revision.chunks_json,
                        embeddings_json=revision.embeddings_json,
                    ).on_conflict_do_nothing()
                )
            version = KnowledgeVersionRow(
                version_id=version_id,
                namespace=self.namespace,
                manifest_json=json.dumps(manifest),
                collection_name=collection,
                embedding_fingerprint=self.embedding_key,
                chunk_count=len(records),
                published=False,
            )
            db.add(version)
            await db.flush()
            condition = (
                KnowledgeHeadRow.version_id == parent
                if parent
                else KnowledgeHeadRow.version_id.is_(None)
            )
            result = await db.execute(
                update(KnowledgeHeadRow)
                .where(KnowledgeHeadRow.name == self.namespace, condition)
                .values(version_id=version_id)
                .returning(KnowledgeHeadRow.name)
            )
            if result.scalar_one_or_none() is None:
                await db.rollback()
                raise InvalidRequestError(
                    "knowledge publication conflict; retry sync against the latest version"
                )
            version.published = True
            await db.commit()
        return {
            "version": version_id,
            "changed": True,
            "embedded_chunks": embedded,
            "chunks": len(records),
            "deleted_documents": len(set(old_manifest) - set(manifest)),
        }

    def _parse_bytes(
        self, content: bytes, path: Path, document_id: str, revision_id: str
    ) -> list[RetrievedChunk]:
        # Parsers see a frozen input, never a file that an editor may change mid-read.
        scratch = Path("data/local/ingest")
        scratch.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=scratch) as temporary:
            frozen = Path(temporary) / path.name
            frozen.write_bytes(content)
            return parse_path(
                frozen,
                document_id=document_id,
                title=path.stem,
                category=category_for_stem(path.stem),
                settings=self.settings,
                policy_version=revision_id,
            )

    def _validate_vectors(
        self, chunks: list[RetrievedChunk], embeddings: list[list[float]]
    ) -> None:
        import math

        if len(chunks) != len(embeddings) or any(
            len(vector) != self.embedder.dim or not all(math.isfinite(v) for v in vector)
            for vector in embeddings
        ):
            raise RetrievalError("invalid embeddings; publication aborted")

    @staticmethod
    def _records(revisions, version_id: str) -> list[VectorRecord]:
        records = []
        for revision in revisions:
            chunks = [RetrievedChunk.model_validate(c) for c in json.loads(revision.chunks_json)]
            vectors = json.loads(revision.embeddings_json)
            for chunk, vector in zip(chunks, vectors, strict=True):
                chunk.knowledge_version = version_id
                records.append(VectorRecord(chunk, vector))
        return records

    async def current(self) -> KnowledgeSnapshot:
        version_id = await self.head()
        if version_id is None:
            raise RetrievalError("no published knowledge version; run knowledge sync first")
        return await self.load(version_id)

    async def load(self, version_id: str) -> KnowledgeSnapshot:
        if version_id in self._loaded:
            self._loaded.move_to_end(version_id)
            return self._loaded[version_id]
        async with self.factory() as db:
            version = await db.get(KnowledgeVersionRow, version_id)
            if version is None or not version.published or version.namespace != self.namespace:
                raise InvalidRequestError("unknown knowledge version")
            manifest = json.loads(version.manifest_json)
            revisions = (
                list(
                    (
                        await db.scalars(
                            select(KnowledgeRevisionRow).where(
                                KnowledgeRevisionRow.revision_id.in_(list(manifest.values()))
                            )
                        )
                    ).all()
                )
                if manifest
                else []
            )
        records = self._records(revisions, version_id)
        if len(records) != version.chunk_count:
            raise RetrievalError("published knowledge snapshot is incomplete")
        store: InMemoryVectorStore | QdrantVectorStore
        if self.settings.qdrant_url and version.collection_name:
            store = QdrantVectorStore(
                self.settings.qdrant_url, version.collection_name, self.embedder.dim
            )
        else:
            store = InMemoryVectorStore()
            store.upsert(records)
        vector = (
            VectorRetriever(store, self.embedder)
            if version.embedding_fingerprint == self.embedding_key
            else UnavailableVector()
        )
        chunks = [r.chunk for r in records]
        bm25 = await asyncio.to_thread(BM25Retriever, chunks)
        scope = f"{version_id}:{digest([self.settings.rrf_k, 'hybrid-v1'])[:12]}"
        snapshot = KnowledgeSnapshot(
            version_id,
            chunks,
            HybridRetriever(
                bm25, vector, rrf_k=self.settings.rrf_k, cache=ScopedCache(self.cache, scope)
            ),
            store,
        )
        self._loaded[version_id] = snapshot
        while len(self._loaded) > 3:
            self._loaded.popitem(last=False)
        return snapshot

    async def citation(self, version_id: str, chunk_id: str) -> dict:
        async with self.factory() as db:
            version = await db.get(KnowledgeVersionRow, version_id)
            if version is None or not version.published or version.namespace != self.namespace:
                raise InvalidRequestError("引用版本不存在。")
            manifest = json.loads(version.manifest_json)
            revisions = (
                (
                    await db.scalars(
                        select(KnowledgeRevisionRow).where(
                            KnowledgeRevisionRow.revision_id.in_(list(manifest.values()))
                        )
                    )
                ).all()
                if manifest
                else []
            )
            head_id = await self.head()
            head = await db.get(KnowledgeVersionRow, head_id) if head_id else None
            active = json.loads(head.manifest_json) if head else {}
            for revision in revisions:
                for item in json.loads(revision.chunks_json):
                    if item["chunk_id"] == chunk_id:
                        status = (
                            "current"
                            if active.get(revision.relative_path) == revision.revision_id
                            else (
                                "withdrawn"
                                if revision.relative_path not in active
                                else "superseded"
                            )
                        )
                        return {**item, "knowledge_version": version_id, "status": status}
        raise InvalidRequestError("该片段不属于引用的知识版本。")

    async def cleanup(self, *, maintenance: bool) -> dict:
        if not maintenance:
            raise InvalidRequestError(
                "cleanup requires --maintenance after all API traffic has stopped"
            )
        head = await self.head()
        async with self.factory() as db:
            versions = (
                await db.scalars(
                    select(KnowledgeVersionRow).where(
                        KnowledgeVersionRow.namespace == self.namespace,
                        KnowledgeVersionRow.version_id != head,
                    )
                )
            ).all()
            deleted = []
            if self.settings.qdrant_url:
                active = await db.get(KnowledgeVersionRow, head) if head else None
                keep = active.collection_name if active else None
                catalog = QdrantVectorStore(self.settings.qdrant_url, "unused", self.embedder.dim)
                try:
                    names = await asyncio.to_thread(catalog.collection_names)
                finally:
                    await asyncio.to_thread(catalog.close)
                pattern = re.compile(re.escape(self.namespace) + r"_kb_[0-9a-f]{32}$")
                for name in names:
                    if name != keep and (pattern.fullmatch(name) or name == self.namespace):
                        store = QdrantVectorStore(self.settings.qdrant_url, name, self.embedder.dim)
                        try:
                            await asyncio.to_thread(store.delete_collection)
                        finally:
                            await asyncio.to_thread(store.close)
                        deleted.append(name)
                for version in versions:
                    if version.collection_name in deleted:
                        version.collection_name = ""
                await db.commit()
        for snapshot in self._loaded.values():
            if isinstance(snapshot.store, QdrantVectorStore):
                await asyncio.to_thread(snapshot.store.close)
        self._loaded.clear()
        return {
            "deleted_collections": deleted,
            "active_version": head,
            "historical_citations_preserved": True,
        }

    async def aclose(self) -> None:
        for snapshot in list(self._loaded.values()):
            if isinstance(snapshot.store, QdrantVectorStore):
                await asyncio.to_thread(snapshot.store.close)
        self._loaded.clear()
        client = getattr(self.embedder, "_client", None)
        if client is not None and hasattr(client, "aclose"):
            await client.aclose()
