"""Short-TTL cache for static policy retrieval only.

Never cache order/user-specific tool results. Cache key is query + top_k.
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import time
from collections import OrderedDict

from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


def _looks_like_order_query(query: str) -> bool:
    compact = query.upper().replace(" ", "")
    return "ORD" in compact or "订单" in query


def cache_key(query: str, top_k: int) -> str:
    digest = hashlib.sha256(f"{query}|{top_k}".encode()).hexdigest()[:32]
    return f"ret:{digest}"


class RetrievalCache:
    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        return None

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        return None


def _valid(chunks: list[RetrievedChunk], top_k: int) -> bool:
    return (
        0 < len(chunks) <= top_k
        and len({chunk.chunk_id for chunk in chunks}) == len(chunks)
        and all(chunk.chunk_id and math.isfinite(chunk.score) for chunk in chunks)
    )


class MemoryRetrievalCache(RetrievalCache):
    def __init__(self, *, ttl_seconds: int, max_entries: int = 1024) -> None:
        self._ttl = ttl_seconds
        self._capacity = max_entries
        self._store: OrderedDict[str, tuple[float, list[RetrievedChunk]]] = OrderedDict()

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        if _looks_like_order_query(query):
            return None
        item = self._store.get(cache_key(query, top_k))
        if item is None:
            return None
        expires_at, chunks = item
        if time.monotonic() >= expires_at:
            self._store.pop(cache_key(query, top_k), None)
            return None
        return [c.model_copy(deep=True) for c in chunks]

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        if (
            self._ttl <= 0
            or self._capacity <= 0
            or _looks_like_order_query(query)
            or not _valid(chunks, top_k)
        ):
            return
        now = time.monotonic()
        key = cache_key(query, top_k)
        self._store.pop(key, None)
        # Equal TTLs in write order. Purge expired keys even after a version
        # switch, when no caller will ever re-read those cache entries.
        while self._store and (
            len(self._store) >= self._capacity or next(iter(self._store.values()))[0] <= now
        ):
            self._store.popitem(last=False)
        self._store[key] = (now + self._ttl, [c.model_copy(deep=True) for c in chunks])


class RedisRetrievalCache(RetrievalCache):
    def __init__(self, redis, *, ttl_seconds: int) -> None:
        self._redis = redis
        self._ttl = ttl_seconds

    async def get(self, query: str, top_k: int) -> list[RetrievedChunk] | None:
        if _looks_like_order_query(query):
            return None
        try:
            key = cache_key(query, top_k)
            raw = await self._redis.get(key)
        except Exception:
            logger.warning("retrieval_cache_redis_get_failed")
            return None
        if not isinstance(raw, bytes | str) or not raw or len(raw) > 1_048_576:
            return None
        try:
            value = json.loads(raw)
            if not isinstance(value, dict) or value.get("key") != key:
                return None
            payload = value.get("chunks")
            if not isinstance(payload, list) or not 0 < len(payload) <= top_k:
                return None
            chunks = [RetrievedChunk.model_validate(item) for item in payload]
            return chunks if _valid(chunks, top_k) else None
        except (ValueError, TypeError, RecursionError, OverflowError):
            logger.warning("retrieval_cache_invalid_payload")
            return None

    async def set(self, query: str, top_k: int, chunks: list[RetrievedChunk]) -> None:
        if self._ttl <= 0 or _looks_like_order_query(query) or not _valid(chunks, top_k):
            return
        try:
            key = cache_key(query, top_k)
            value = json.dumps(
                {"key": key, "chunks": [c.model_dump(mode="json") for c in chunks]},
                ensure_ascii=False,
            )
            if len(value.encode("utf-8")) <= 1_048_576:
                await self._redis.set(key, value, ex=self._ttl)
        except Exception:
            logger.warning("retrieval_cache_redis_set_failed")
