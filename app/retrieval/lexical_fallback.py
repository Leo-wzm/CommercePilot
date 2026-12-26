"""Policy fallback when both learned retrieval components are missing.

Hash embeddings tokenize on whitespace, so a whole Chinese sentence can be
assigned to a single arbitrary dimension. In this specific mode, score real
text from the pinned heading index and do not fuse a random dense rank.
"""

from __future__ import annotations

import logging
import re

from app.retrieval.evidence import _VERSION_LINE
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker
from app.retrieval.snapshots import HeadingRetriever
from app.retrieval.verification import _terms
from app.schemas.retrieval import RetrievedChunk

logger = logging.getLogger(__name__)


_VALIDITY = re.compile(r"有效期|有效时长|有效多久|多久有效|能用多久|能用几个月|什么时候过期")
_PERIOD_EVIDENCE = re.compile(
    r"(?:\d+\s*(?:天|个?月|年)\s*有效|有效期.{0,12}\d+\s*(?:天|个?月|年))"
)
_OTHER_SCOPE = re.compile(
    r"不|别|没|除了|排除|如果|假如|还要|另外|顺便|以及|同时|[。；;，,、]|[?？].+|延长|续期|重算|补发|叠加|退[款货]|过期后|过期了|失效后|(?:优惠|包邮)券|卡密"
)


def _duration_match(query: str, pool: list[RetrievedChunk]) -> RetrievedChunk | None:
    # A lifespan is often in a denomination/definition section. Do not
    # substitute a different product just because its heading says 'expiry'.
    if len(query) > 42 or not _VALIDITY.search(query) or _OTHER_SCOPE.search(query):
        return None
    exact = {c.document_id for c in pool if len(c.title) >= 2 and c.title in query}
    if len(exact) != 1:
        return None
    candidates = [c for c in pool if c.document_id in exact and _PERIOD_EVIDENCE.search(c.content)]
    return candidates[0] if len(candidates) == 1 else None


def lexical_fallback(
    query: str,
    heading: HybridRetriever,
    reranker: DocumentReranker,
    *,
    candidate_limit: int,
    top_n: int,
) -> list[RetrievedChunk] | None:
    """Return None to keep ordinary retrieval, including negative IDF on tiny corpora."""
    if (
        "版本" in query
        or candidate_limit <= 0
        or top_n <= 0
        or not isinstance(heading, HeadingRetriever)
        or not heading.uses_hash_embeddings
        or not isinstance(reranker, DocumentReranker)
        or not reranker.lexical_only
    ):
        return None
    try:
        # Overfetch before removing standalone version rows. Match the caller's
        # maximum search depth after filtering. Do not cache as a hybrid result.
        depth = candidate_limit * 2
        if _VALIDITY.search(query) and not _OTHER_SCOPE.search(query):
            depth = max(depth, 12)
        lexical = heading.search_lexical(query, top_k=depth)
    except Exception:
        logger.warning("heading_lexical_unavailable", exc_info=True)
        return None
    eligible = [
        hit for hit in lexical if hit.score > 0 and not _VERSION_LINE.fullmatch(hit.content)
    ]
    pool = eligible[:candidate_limit]
    duration = _duration_match(query, eligible)
    if duration and duration not in pool and pool:
        pool[-1] = duration
    if not pool:
        return None

    chars = set(query.lower())
    tokens = _terms(query)
    for hit in pool:
        text = hit.index_text
        char_coverage = len(chars.intersection(text.lower())) / max(1, len(chars))
        term_coverage = len(tokens & _terms(text)) / max(1, len(tokens))
        hit.score = (char_coverage + term_coverage) / 2
        hit.source = "lexical"
    # Keep the BM25 order on ties. Each hit is a fresh copy from the pinned index.
    pool.sort(key=lambda c: (c is duration, c.score), reverse=True)
    for rank, hit in enumerate(pool, start=1):
        hit.rank = rank
    return pool[:top_n]
