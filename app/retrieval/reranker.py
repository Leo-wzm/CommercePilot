"""Document reranking over fused retrieval results."""

from __future__ import annotations

from app.providers.base import RerankProvider
from app.schemas.retrieval import RetrievedChunk


class DocumentReranker:
    def __init__(self, provider: RerankProvider) -> None:
        self._provider = provider

    @property
    def provider(self) -> RerankProvider:
        return self._provider

    @property
    def lexical_only(self) -> bool:
        """True only for a provider explicitly running the character-overlap fallback."""
        return getattr(self._provider, "backend", None) == "lexical"

    async def rerank(
        self,
        query: str,
        chunks: list[RetrievedChunk],
        *,
        top_n: int,
    ) -> list[RetrievedChunk]:
        if not chunks:
            return []
        documents = [chunk.index_text for chunk in chunks]
        ranked = await self._provider.rerank(query, documents, top_n=min(top_n, len(chunks)))
        results: list[RetrievedChunk] = []
        for new_rank, (original_index, score) in enumerate(ranked, start=1):
            chunk = chunks[original_index].model_copy(deep=True)
            chunk.score = score
            chunk.rank = new_rank
            chunk.source = "rerank"
            results.append(chunk)
        return results
