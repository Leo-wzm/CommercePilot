"""Snapshot-bound citations and bounded extracts used by generation and review."""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.agents.state import AgentState
from app.core.exceptions import GuardrailError
from app.guardrails.injection import detect_prompt_injection
from app.guardrails.public_material import public_clause
from app.schemas.retrieval import RetrievedChunk


class AnswerPayload(BaseModel):
    answer: str
    citation_chunk_ids: list[str] = Field(default_factory=list)
    refused: bool = False


def _quote(chunks: list[RetrievedChunk]) -> AnswerPayload:
    """Preserve headings and clause boundaries. No generated claims survive."""
    selected: list[str] = []
    parts: list[str] = []
    for chunk in chunks:
        text = chunk.index_text.strip()
        if (
            not public_clause(chunk)
            or not text
            or len(text) > 900
            or sum(map(len, parts)) + len(text) > 1800
        ):
            return AnswerPayload(
                answer="暂时无法完整展示相关条款，请补充条件或联系人工。", refused=True
            )
        try:
            detect_prompt_injection(text)
        except GuardrailError:
            return AnswerPayload(answer="暂时无法核对政策，请稍后重试或联系人工。", refused=True)
        parts.append("\n".join("> " + line for line in text.splitlines()))
        selected.append(chunk.chunk_id)
    if not selected:
        return AnswerPayload(answer="暂时无法核对政策，请稍后重试或联系人工。", refused=True)
    return AnswerPayload(
        answer="暂时无法完整核对答复。以下是相关政策原文，请留意适用条件。\n\n"
        + "\n\n".join(parts),
        citation_chunk_ids=selected,
    )


def _eligible_chunks(state: AgentState) -> list[RetrievedChunk]:
    """Match the exact generation window, then remove stale or ambiguous revisions."""
    from app.retrieval.snapshots import current_snapshot

    visible = (state.get("retrieved_chunks") or [])[:6]
    snapshot = current_snapshot()
    version = state.get("knowledge_version")
    if snapshot:
        if version and snapshot.version_id != version:
            return []
        version = snapshot.version_id
    revisions = {c.knowledge_version for c in visible if c.knowledge_version}
    if not version and len(revisions) > 1:
        return []
    if len(visible) != len({c.chunk_id for c in visible}):
        return []
    if version:
        visible = [c for c in visible if c.knowledge_version == version]
    if snapshot and visible:
        ids = {c.chunk_id for c in visible}
        known = {c.chunk_id: c for c in snapshot.chunks if c.chunk_id in ids}
        visible = [
            c
            for c in visible
            if c.chunk_id in known
            and c.title in {known[c.chunk_id].title, known[c.chunk_id].metadata.get("heading")}
            and (c.document_id, c.policy_version, c.section, c.content)
            == (
                known[c.chunk_id].document_id,
                known[c.chunk_id].policy_version,
                known[c.chunk_id].section,
                known[c.chunk_id].content,
            )
        ]
    return visible if all(public_clause(c) for c in visible) else []


def fallback_clause(state: AgentState) -> AnswerPayload:
    """Publish only complete top-ranked clauses, preserving named sections.

    Never skip over a discarded leading result. A replacement from an unrelated
    section can be misleading even when its text is verbatim.
    """
    raw = (state.get("retrieved_chunks") or [])[:6]
    selected = _eligible_chunks(state)
    if not selected or not raw or selected[0] != raw[0]:
        return _quote([])
    same_doc = [c for c in raw[:3] if c.document_id == raw[0].document_id]
    if any(c not in selected for c in same_doc):
        return _quote([])
    return _quote(same_doc)
