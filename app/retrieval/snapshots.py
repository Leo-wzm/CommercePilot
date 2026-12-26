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
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from app.agents.nodes.retail_scope import RetailScope

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError, RetrievalError
from app.core.ids import new_id
from app.guardrails.public_material import policy_text_issue, public_clause
from app.providers.base import EmbeddingProvider
from app.repositories.models import KnowledgeHeadRow, KnowledgeRevisionRow, KnowledgeVersionRow
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.cache import RetrievalCache
from app.retrieval.cleaning import dedupe_chunks
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import category_for_stem
from app.retrieval.review import check_release, preflight, source_bytes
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


def citation_location(manifest: dict[str, str], chunk_id: str) -> tuple[str, str, str]:
    """Validate the publication path and full document ID before any lookup."""
    match = re.fullmatch(r"(.+)_([0-9a-f]{12})_([0-9]{4,})", chunk_id)
    if not match or len(chunk_id) > 160:
        raise InvalidRequestError("无效的引用定位。")
    document, prefix, _ = match.groups()
    matches = [
        (path, rev)
        for path, rev in manifest.items()
        if rev.startswith(prefix)
        and document == f"{Path(path).stem.lower().replace(' ', '_')[:64]}_{digest(path)[:12]}"
    ]
    if len(matches) != 1:
        raise InvalidRequestError("该片段不属于引用的知识版本。")
    path, rev = matches[0]
    return path, rev, document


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


def _validated_hit(
    hit: RetrievedChunk, corpus: dict[str, RetrievedChunk], *, headings: bool = False
) -> RetrievedChunk | None:
    """Ranks may come from another store. Policy text always comes from the pinned snapshot."""
    known = corpus.get(hit.chunk_id)
    if (
        known is None
        or hit.knowledge_version != known.knowledge_version
        or hit.document_id != known.document_id
        or hit.policy_version != known.policy_version
        or hit.section != known.section
        or hit.content != known.content
        or hit.chunk_index != known.chunk_index
        or (
            hit.title != known.title
            and not (headings and hit.title == known.metadata.get("heading"))
        )
    ):
        return None
    return known.model_copy(
        deep=True,
        update={"score": hit.score, "rank": hit.rank, "source": hit.source, "title": hit.title},
    )


class ScopedCache(RetrievalCache):
    def __init__(
        self,
        inner: RetrievalCache,
        namespace: str,
        *,
        corpus: dict[str, RetrievedChunk],
        headings: bool = False,
    ) -> None:
        self.inner, self.namespace = inner, namespace
        self.corpus, self.headings = corpus, headings

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        hits = await self.inner.get(f"{self.namespace}:{query}", top_k)
        if not hits or len(hits) > top_k:
            return None
        # Drop the entire ranking if any hit cannot be verified; never mix
        # a stale result with new evidence.
        clean = []
        for rank, hit in enumerate(hits, start=1):
            chunk = _validated_hit(hit, self.corpus, headings=self.headings)
            if not chunk or hit.source != "rrf" or hit.rank != rank:
                return None
            clean.append(chunk)
        return clean

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        await self.inner.set(f"{self.namespace}:{query}", top_k, chunks)


class SnapshotVector(VectorRetriever):
    """A stale or damaged vector payload must not become evidence or enter the cache."""

    def __init__(
        self,
        store: InMemoryVectorStore | QdrantVectorStore,
        embedder: EmbeddingProvider,
        corpus: dict[str, RetrievedChunk],
    ) -> None:
        super().__init__(store, embedder)
        self.corpus = corpus

    async def search(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        if not self.corpus:
            return []
        clean = []
        for hit in await super().search(query, top_k=top_k):
            chunk = _validated_hit(hit, self.corpus)
            if not chunk:
                raise RetrievalError("vector payload differs from current snapshot")
            clean.append(chunk)
        return clean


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
    followup: HybridRetriever | None = None

    @cached_property
    def retail(self) -> RetailScope:
        from app.agents.nodes.retail_scope import RetailScope

        return RetailScope(self.chunks)


class HeadingRetriever(HybridRetriever):
    """Read a second lexical view of the SAME revision, sharing the vector store."""

    def __init__(
        self,
        chunks: list[RetrievedChunk],
        vector: VectorRetriever,
        *,
        rrf_k: int,
        cache: RetrievalCache,
    ) -> None:
        self.headings = {
            h.document_id: h.metadata["heading"] for h in chunks if h.metadata.get("heading")
        }
        variants = [self.titled(h) for h in chunks]
        super().__init__(
            BM25Retriever(variants), vector, rrf_k=rrf_k, cache=cache, empty_on_outage=True
        )

    @property
    def uses_hash_embeddings(self) -> bool:
        embedder = getattr(self._vector, "embedder", None)
        return getattr(embedder, "backend", None) == "hash"

    def search_lexical(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        """Return private copies of title-index hits without invoking dense retrieval."""
        return self._bm25.search(query, top_k=top_k)

    def titled(self, h: RetrievedChunk) -> RetrievedChunk:
        title = self.headings.get(h.document_id)
        return h.model_copy(update={"title": title}) if title else h

    async def retrieve(self, query: str, *, top_k: int) -> list[RetrievedChunk]:
        # Vector-only hits carry the original, file-based title.
        return [self.titled(h) for h in await super().retrieve(query, top_k=top_k)]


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
        if not snapshot.chunks:
            return []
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
        self.namespace = settings.knowledge_namespace
        self.embedding_key = embedding_fingerprint(settings, embedder)
        self._loaded: OrderedDict[str, KnowledgeSnapshot] = OrderedDict()

    async def vector_status(self) -> tuple[bool, str]:
        """Read the live pointer without warming a model or loading the corpus.

        Checks availability and count. Content and vector validation run at sync.
        """
        async with self.factory() as db:
            current = await db.scalar(
                select(KnowledgeVersionRow)
                .join(
                    KnowledgeHeadRow, KnowledgeVersionRow.version_id == KnowledgeHeadRow.version_id
                )
                .where(
                    KnowledgeHeadRow.name == self.namespace,
                    KnowledgeVersionRow.namespace == self.namespace,
                    KnowledgeVersionRow.published.is_(True),
                )
            )
            if not current:
                return False, "unpublished"
            self._verify_approval(current)
            if current.embedding_fingerprint != self.embedding_key:
                return False, "embedding_changed"
            if not current.chunk_count:
                return False, "empty"
            if not self.settings.qdrant_url:
                return True, "in_memory"
            if current.collection_name != f"{self.namespace}_{current.version_id}":
                return False, "collection_mismatch"
            count, name = current.chunk_count, current.collection_name

        def check() -> tuple[bool, str]:
            store = QdrantVectorStore(self.settings.qdrant_url, name, self.embedder.dim)
            try:
                if name not in store.collection_names():
                    return False, "collection_missing"
                if store.count() != count:
                    return False, "count_mismatch"
                return True, "qdrant_count_ok"
            finally:
                store.close()

        return await asyncio.to_thread(check)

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

    _source_bytes = staticmethod(source_bytes)

    @classmethod
    def _assert_unchanged(cls, root: Path, expected: dict[str, str]) -> None:
        if not root.is_dir():
            raise InvalidRequestError("knowledge directory unavailable during sync")
        observed = {
            p.relative_to(root).as_posix(): hashlib.sha256(cls._source_bytes(root, p)).hexdigest()
            for p in list_knowledge_files(root)
        }
        if observed != expected:
            raise InvalidRequestError(
                "knowledge source changed during sync; retry after editing has stopped"
            )

    @staticmethod
    def _manifest(version: KnowledgeVersionRow) -> dict[str, str]:
        try:
            result = json.loads(version.manifest_json)
        except (ValueError, RecursionError) as exc:
            raise RetrievalError("invalid knowledge manifest") from exc
        if not isinstance(result, dict) or any(
            not key or not isinstance(value, str) or not value for key, value in result.items()
        ):
            raise RetrievalError("invalid knowledge manifest")
        return result

    manifest = _manifest

    def _records_for_publication(self, revisions, version_id: str) -> list[VectorRecord]:
        try:
            records = self._records(revisions, version_id)
            if len({r.chunk.chunk_id for r in records}) != len(records):
                raise RetrievalError("duplicate policy chunk ID")
            self._validate_vectors([r.chunk for r in records], [r.embedding for r in records])
            return records
        except (TypeError, ValueError, RecursionError, OverflowError) as exc:
            raise RetrievalError("invalid stored policy vectors") from exc

    async def _intact(self, version: KnowledgeVersionRow, records: list[VectorRecord]) -> bool:
        if not self.settings.qdrant_url:
            return True
        if version.collection_name != f"{self.namespace}_{version.version_id}":
            return False
        store = QdrantVectorStore(
            self.settings.qdrant_url, version.collection_name, self.embedder.dim
        )
        try:
            return await asyncio.to_thread(store.matches, records)
        except Exception as exc:
            raise RetrievalError("cannot verify current Qdrant publication; retry sync") from exc
        finally:
            await asyncio.to_thread(store.close)

    async def sync(self) -> dict:
        root = Path(self.settings.knowledge_dir).resolve()
        if not root.is_dir():
            raise InvalidRequestError(f"knowledge directory does not exist: {root}")
        reviewed = await asyncio.to_thread(preflight, self.settings, root)
        await self._ensure_head()
        parent = await self.head()
        async with self.factory() as db:
            previous = await db.get(KnowledgeVersionRow, parent) if parent else None
            old_manifest = self._manifest(previous) if previous else {}
        parser_key = {
            "index_text": "title-section-content-v2",
            "chunker": "heading-500-overlap60-v3",
            "cleaning": "v1",
            "unstructured": package_version("unstructured")
            if self.settings.unstructured_configured
            else "disabled",
            "strategy": self.settings.unstructured_strategy,
            "languages": self.settings.unstructured_ocr_languages,
            "embedding": self.embedding_key,
        }
        if reviewed:
            # A parser change or an unreviewed legacy revision must not supply
            # a reused payload under the new release. Tickets may change alone.
            parser_key["review_protocol"] = "editorial-v1"
        manifest: dict[str, str] = {}
        revisions: dict[str, KnowledgeRevisionRow] = {}
        embedded = 0
        reused = 0
        source_hashes: dict[str, str] = {}
        for path in list_knowledge_files(root):
            relative = path.relative_to(root).as_posix()
            content = await asyncio.to_thread(self._source_bytes, root, path)
            source_hashes[relative] = hashlib.sha256(content).hexdigest()
            if reviewed:
                reviewed.check_file(relative, source_hashes[relative])
            # Markdown is decoded from the very bytes used for the revision.
            # Do this before a cache/no-op shortcut and before the embedder.
            if policy_text_issue(relative) or (
                path.suffix.lower() in {".md", ".markdown"}
                and policy_text_issue(content.decode("utf-8-sig"))
            ):
                raise InvalidRequestError("政策文件含非公开字段或操作指令，请编辑复核后再发布。")
            revision_id = digest([relative, source_hashes[relative], parser_key])
            manifest[relative] = revision_id
            async with self.factory() as db:
                existing = await db.get(KnowledgeRevisionRow, revision_id)
            if existing is not None:
                if existing.relative_path != relative:
                    raise RetrievalError("stored knowledge revision path mismatch")
                if not all(
                    public_clause(RetrievedChunk.model_validate(stored))
                    for stored in json.loads(existing.chunks_json)
                ):
                    raise RetrievalError("stored article requires editorial review")
                reused += 1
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
            if not all(public_clause(c) for c in chunks):
                raise InvalidRequestError("内容不适合作为公开客服资料，请编辑复核后再发布。")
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
        repairing = False
        if (
            previous
            and previous.published
            and previous.namespace == self.namespace
            and previous.embedding_fingerprint == self.embedding_key
            and previous.review_ticket == (reviewed.ticket if reviewed else None)
            and manifest == old_manifest
            and reused == len(manifest)
            and previous.review_digest == (reviewed.digest if reviewed else None)
        ):
            active = await asyncio.to_thread(
                self._records_for_publication, revisions.values(), previous.version_id
            )
            if len(active) != previous.chunk_count:
                raise RetrievalError("stored revision count differs from active publication")
            if await self._intact(previous, active):
                await asyncio.to_thread(self._assert_unchanged, root, source_hashes)
                await asyncio.to_thread(check_release, self.settings, root, reviewed, source_hashes)
                if await self.head() != parent:
                    raise InvalidRequestError("knowledge publication conflict; retry sync")
                return {
                    "version": parent,
                    "changed": False,
                    "embedded_chunks": 0,
                    "deleted_documents": 0,
                }
            # Never rewrite the published collection in place. CAS publication
            # protects concurrent publishers and invalidates the old cache scope.
            repairing = True
        await asyncio.to_thread(check_release, self.settings, root, reviewed, source_hashes)
        version_id = new_id("kb_")
        collection = f"{self.namespace}_{version_id}"
        records = await asyncio.to_thread(
            self._records_for_publication, revisions.values(), version_id
        )
        if self.settings.qdrant_url:
            store = QdrantVectorStore(self.settings.qdrant_url, collection, self.embedder.dim)
            try:
                await asyncio.to_thread(store.ensure_collection)
                await asyncio.to_thread(store.upsert, records)
                if not await asyncio.to_thread(store.matches, records):
                    raise RetrievalError(
                        "candidate collection differs from snapshot; publication aborted"
                    )
            finally:
                await asyncio.to_thread(store.close)
        # Build BM25 before making the DB pointer visible.
        await asyncio.to_thread(BM25Retriever, [r.chunk for r in records])
        await asyncio.to_thread(self._assert_unchanged, root, source_hashes)
        await asyncio.to_thread(check_release, self.settings, root, reviewed, source_hashes)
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
                review_digest=reviewed.digest if reviewed else None,
                review_ticket=reviewed.ticket if reviewed else None,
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
            **({"index_repaired": True} if repairing else {}),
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
            parsed = parse_path(
                frozen,
                document_id=document_id,
                title=path.stem,
                category=category_for_stem(path.stem),
                settings=self.settings,
                policy_version=revision_id,
            )
            if path.suffix.lower() in {".md", ".markdown"}:
                first = content[:1024].decode("utf-8-sig", errors="ignore").strip().splitlines()
                match = re.fullmatch(r"#\s+(.{1,80})", first[0]) if first else None
                if match:
                    for chunk in parsed:
                        chunk.metadata["heading"] = match[1].strip()
            return parsed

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
            raw = json.loads(revision.chunks_json)
            vectors = json.loads(revision.embeddings_json)
            if not isinstance(raw, list) or not isinstance(vectors, list):
                raise RetrievalError("invalid stored revision payload")
            for item, vector in zip(raw, vectors, strict=True):
                chunk = RetrievedChunk.model_validate(item)
                if (
                    chunk.document_id != revision.document_id
                    or chunk.policy_version != revision.revision_id
                ):
                    raise RetrievalError("stored knowledge revision mismatch")
                if not public_clause(chunk):
                    raise RetrievalError("published material requires editorial review")
                chunk.knowledge_version = version_id
                records.append(VectorRecord(chunk, vector))
        return records

    def _verify_approval(self, version: KnowledgeVersionRow) -> None:
        if self.settings.knowledge_publication_mode == "reviewed" and not (
            version.review_ticket and re.fullmatch("[0-9a-f]{64}", version.review_digest or "")
        ):
            raise RetrievalError("publication lacks an approval record")

    async def _published_records(
        self, db: AsyncSession, version: KnowledgeVersionRow
    ) -> list[VectorRecord]:
        self._verify_approval(version)
        manifest = self._manifest(version)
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
        if {r.relative_path: r.revision_id for r in revisions} != manifest:
            raise RetrievalError("published knowledge manifest is incomplete")
        try:
            records = self._records(revisions, version.version_id)
        except (ValueError, TypeError, RecursionError) as exc:
            raise RetrievalError("invalid stored knowledge revision") from exc
        if len(records) != version.chunk_count or len({r.chunk.chunk_id for r in records}) != len(
            records
        ):
            raise RetrievalError("published knowledge snapshot is incomplete")
        return records

    async def current(self) -> KnowledgeSnapshot:
        version_id = await self.head()
        if version_id is None:
            raise RetrievalError("no published knowledge version; run knowledge sync first")
        try:
            return await self.load(version_id)
        except (InvalidRequestError, ValueError, TypeError, RecursionError) as exc:
            # A broken active pointer is an availability failure, never a
            # reason to silently serve a withdrawn revision.
            raise RetrievalError("active snapshot unavailable") from exc

    async def load(self, version_id: str) -> KnowledgeSnapshot:
        if version_id in self._loaded:
            self._loaded.move_to_end(version_id)
            return self._loaded[version_id]
        async with self.factory() as db:
            version = await db.get(KnowledgeVersionRow, version_id)
            if version is None or not version.published or version.namespace != self.namespace:
                raise InvalidRequestError("unknown knowledge version")
            records = await self._published_records(db, version)
        chunks = [r.chunk for r in records]
        corpus = {chunk.chunk_id: chunk for chunk in chunks}
        store: InMemoryVectorStore | QdrantVectorStore
        if self.settings.qdrant_url and version.collection_name:
            store = QdrantVectorStore(
                self.settings.qdrant_url, version.collection_name, self.embedder.dim
            )
        else:
            store = InMemoryVectorStore()
            store.upsert(records)
        vector = (
            SnapshotVector(store, self.embedder, corpus)
            if version.embedding_fingerprint == self.embedding_key
            else UnavailableVector()
        )
        bm25 = await asyncio.to_thread(BM25Retriever, chunks)
        scope = f"{version_id}:{digest([self.settings.rrf_k, 'hybrid-v2'])[:12]}"
        followup = (
            await asyncio.to_thread(
                HeadingRetriever,
                chunks,
                vector,
                rrf_k=self.settings.rrf_k,
                cache=ScopedCache(self.cache, scope + ":heading-v1", corpus=corpus, headings=True),
            )
            if any(c.metadata.get("heading") for c in chunks)
            else None
        )
        snapshot = KnowledgeSnapshot(
            version_id,
            chunks,
            HybridRetriever(
                bm25,
                vector,
                rrf_k=self.settings.rrf_k,
                cache=ScopedCache(self.cache, scope, corpus=corpus),
                empty_on_outage=True,
            ),
            store,
            followup,
        )
        self._loaded[version_id] = snapshot
        while len(self._loaded) > 3:
            self._loaded.popitem(last=False)
        return snapshot

    async def citation(self, version_id: str, chunk_id: str) -> dict:
        """Look up one immutable revision without fetching vectors or other documents.

        Use the turn's published snapshot, when pinned. Stand-alone API requests
        resolve against the live head. Never return withdrawn content.
        """
        snapshot = current_snapshot()
        async with self.factory() as db:
            version = await db.get(KnowledgeVersionRow, version_id)
            if version is None or not version.published or version.namespace != self.namespace:
                raise InvalidRequestError("引用版本不存在。")
            self._verify_approval(version)
            manifest = self._manifest(version)
            path, revision, document = citation_location(manifest, chunk_id)
            if snapshot is None:
                pointer = await db.get(KnowledgeHeadRow, self.namespace)
                head_id = pointer.version_id if pointer else None
            else:
                head_id = snapshot.version_id
            head = await db.get(KnowledgeVersionRow, head_id) if head_id else None
            if not head or not head.published or head.namespace != self.namespace:
                raise RetrievalError("cannot verify current citation status")
            self._verify_approval(head)
            active = self._manifest(head)
            raw = await db.scalar(
                select(KnowledgeRevisionRow.chunks_json).where(
                    KnowledgeRevisionRow.revision_id == revision,
                    KnowledgeRevisionRow.relative_path == path,
                    KnowledgeRevisionRow.document_id == document,
                )
            )
        try:
            items = json.loads(raw) if raw else []
            if not isinstance(items, list) or not all(isinstance(c, dict) for c in items):
                raise ValueError
            hits = [c for c in items if c.get("chunk_id") == chunk_id]
        except (ValueError, RecursionError, TypeError) as exc:
            raise RetrievalError("invalid citation data") from exc
        if (
            len(hits) != 1
            or hits[0].get("document_id") != document
            or hits[0].get("policy_version") != revision
        ):
            raise InvalidRequestError("该片段不属于引用的知识版本。")
        if path not in active:
            return {
                "knowledge_version": version_id,
                "chunk_id": chunk_id,
                "status": "withdrawn",
                "content": "该资料已撤下，暂时无法展示原文。",
            }
        try:
            view = RetrievedChunk.model_validate(hits[0])
        except ValueError as exc:
            raise RetrievalError("invalid citation data") from exc
        if not public_clause(view):
            raise RetrievalError("source requires editorial review")
        # Do not return parser metadata (HTML, filesystem source, scratch data)
        # or fields injected by an adapter. Only expose the cited article.
        public = view.model_dump(
            mode="json",
            include={
                "document_id",
                "chunk_id",
                "title",
                "section",
                "content",
                "policy_version",
                "category",
                "chunk_index",
            },
        )
        public["metadata"] = {
            k: view.metadata[k] for k in ("heading", "page_number") if k in view.metadata
        }
        return {
            **public,
            "knowledge_version": version_id,
            "document_version": revision,
            "status": "current" if active[path] == revision else "superseded",
        }

    async def cleanup(self, *, maintenance: bool) -> dict:
        if not maintenance:
            raise InvalidRequestError(
                "cleanup requires --maintenance after all API traffic has stopped"
            )
        async with self.factory() as db:
            # Freeze the eligible version list BEFORE reading the current
            # pointer. A publication always inserts a fresh version ID, so
            # subsequent publications cannot enter this cleanup batch.
            versions = (
                await db.scalars(
                    select(KnowledgeVersionRow).where(
                        KnowledgeVersionRow.namespace == self.namespace,
                        KnowledgeVersionRow.published.is_(True),
                        KnowledgeVersionRow.collection_name != "",
                    )
                )
            ).all()
            pointer = await db.get(KnowledgeHeadRow, self.namespace)
            head = pointer.version_id if pointer else None
            deleted = []
            unowned = 0
            if self.settings.qdrant_url:
                active = await db.get(KnowledgeVersionRow, head) if head else None
                if (
                    not active
                    or not active.published
                    or active.namespace != self.namespace
                    or active.collection_name != f"{self.namespace}_{head}"
                ):
                    raise RetrievalError("cleanup aborted: invalid active pointer")
                await self._published_records(db, active)
                catalog = QdrantVectorStore(
                    self.settings.qdrant_url, active.collection_name, self.embedder.dim
                )
                try:
                    names = set(await asyncio.to_thread(catalog.collection_names))
                    if (
                        active.collection_name not in names
                        or await asyncio.to_thread(catalog.count) != active.chunk_count
                    ):
                        raise RetrievalError("cleanup aborted: active collection incomplete")
                finally:
                    await asyncio.to_thread(catalog.close)
                # A matching prefix alone cannot establish ownership. An unlisted
                # candidate might still be in flight or belong to another database.
                pattern = re.compile(re.escape(self.namespace) + r"_kb_[0-9a-f]{32}$")
                candidates = {
                    n for n in names if pattern.fullmatch(n) and n != active.collection_name
                }
                for version in versions:
                    name = version.collection_name
                    if (
                        version.version_id == head
                        or not pattern.fullmatch(name)
                        or name != f"{self.namespace}_{version.version_id}"
                    ):
                        continue
                    if name in candidates:
                        store = QdrantVectorStore(self.settings.qdrant_url, name, self.embedder.dim)
                        try:
                            await asyncio.to_thread(store.delete_collection)
                        finally:
                            await asyncio.to_thread(store.close)
                        deleted.append(name)
                        candidates.remove(name)
                    # A previous cleanup may have stopped after the remote
                    # deletion but before its DB commit. Reconcile on retry.
                    version.collection_name = ""
                unowned = len(candidates)
                await db.commit()
        for snapshot in self._loaded.values():
            if isinstance(snapshot.store, QdrantVectorStore):
                await asyncio.to_thread(snapshot.store.close)
        self._loaded.clear()
        return {
            "deleted_collections": deleted,
            "unverified_collections_kept": unowned,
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
