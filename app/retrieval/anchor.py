"""Compose a short policy evidence list inside one immutable publication.

Keep the strongest retrieval result first (including literal promotion rules).
Use commerce-specific obligations and adjacent terms before unrelated near hits.
Coverage is not permission to answer, nor permission to execute an operation.
"""

from __future__ import annotations

from app.retrieval.snapshots import KnowledgeSnapshot, _validated_hit
from app.schemas.retrieval import RetrievedChunk


def anchored_evidence(
    query: str, hits: list[RetrievedChunk], snap: KnowledgeSnapshot, *, limit: int = 5
) -> list[RetrievedChunk]:
    if limit < 1 or not hits:
        return []
    validated: list[RetrievedChunk] = []
    for hit in hits[:6]:
        found = _validated_hit(hit, snap.retail.by_id, headings=True)
        if not found or found.knowledge_version != snap.version_id:
            return []
        validated.append(found)
    initial = {hit.chunk_id: hit for hit in validated}
    if len(initial) != len(validated):
        return []
    # The scope index only looks at trusted policy text. Missing fields and
    # user-visible refusal are decided separately by the answer path.
    support = snap.retail.resolve(query, validated, gaps=False)
    ready: dict[str, RetrievedChunk] = {}
    for row in (validated[0], *support.clauses[:3], *validated[1:]):
        if (
            not row.policy_version
            or row.knowledge_version != snap.version_id
            or not _validated_hit(row, snap.retail.by_id, headings=True)
        ):
            return []
        ready.setdefault(row.chunk_id, initial.get(row.chunk_id, row))
        if len(ready) >= min(limit, 6):
            break
    return [
        row.model_copy(deep=True, update={"rank": n}) for n, row in enumerate(ready.values(), 1)
    ]
