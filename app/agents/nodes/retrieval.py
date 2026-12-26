"""Document retrieval node."""

from __future__ import annotations

import time

from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.retrieval.anchor import anchored_evidence
from app.retrieval.evidence import policy_bundle, policy_depth
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.lexical_fallback import lexical_fallback
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.self_rag import SelfRAGLoop
from app.retrieval.snapshots import KnowledgeSnapshot, current_snapshot
from app.retrieval.verification import choose_depth
from app.schemas.common import LatencyBreakdown
from app.schemas.retrieval import RetrievedChunk


async def retrieval_node(
    state: AgentState,
    *,
    retriever: HybridRetriever,
    reranker: DocumentReranker,
    rewriter: QueryRewriter,
    self_rag: SelfRAGLoop,
    settings: Settings,
) -> dict:
    started = time.perf_counter()
    query = state.get("resolved_query") or state["user_query"]
    strategy = state.get("strategy")
    followup = state.get("task_context", {}).get("subject_use") == "followup"
    snapshot = current_snapshot()
    if strategy == RetrievalStrategy.MULTI:
        chunks = await self_rag.retrieve(query, top_k=settings.retrieval_top_k_complex)
        rewritten = [query]
    else:
        if followup and snapshot and snapshot.followup:
            retriever = snapshot.followup
        # A resolved policy reference already supplies the missing noun.
        suggestions = [query] if followup else await rewriter.rewrite(query)
        rewritten = list(dict.fromkeys([query, *suggestions]))[:2]
        # The second variant already contributes a separate pool of candidates.
        # Expand only a single original query with multiple independent questions.
        top_k = settings.retrieval_top_k_simple
        fallback = None
        if len(rewritten) == 1:
            top_k = policy_depth(query, simple=top_k, expanded=settings.retrieval_top_k_complex)
            if not followup and snapshot and snapshot.followup:
                fallback = lexical_fallback(
                    query,
                    snapshot.followup,
                    reranker,
                    candidate_limit=settings.retrieval_top_k_complex,
                    top_n=settings.rerank_top_n,
                )
                if fallback is None and settings.verify_policy_depth:
                    top_k, use_heading = choose_depth(
                        query,
                        top_k,
                        expanded=settings.retrieval_top_k_complex,
                        headings=getattr(snapshot.followup, "headings", {}).values(),
                    )
                    if use_heading:
                        retriever = snapshot.followup
        if fallback is not None:
            chunks = fallback
        else:
            by_id: dict[str, RetrievedChunk] = {}
            for search_query in rewritten:
                for candidate in await retriever.retrieve(search_query, top_k=top_k):
                    by_id.setdefault(candidate.chunk_id, candidate)
            chunks = await reranker.rerank(query, list(by_id.values()), top_n=settings.rerank_top_n)
    chunks = policy_bundle(query, chunks)
    selector, chunks = select_evidence(state, query, rewritten, chunks, snapshot, settings)
    latency = state.get("latency") or LatencyBreakdown()
    latency.retrieval_ms = (time.perf_counter() - started) * 1000
    return {
        "retrieved_chunks": chunks,
        "rewritten_queries": rewritten,
        "evidence_selection": selector,
        "latency": latency,
    }


def select_evidence(
    state: AgentState,
    query: str,
    rewritten: list[str],
    chunks: list[RetrievedChunk],
    snapshot: KnowledgeSnapshot | None,
    settings: Settings,
) -> tuple[str, list[RetrievedChunk]]:
    """Choose an evidence window only after common retrieval and policy promotion."""
    strategy = state.get("strategy")
    followup = state.get("task_context", {}).get("subject_use") == "followup"
    selector = "current"
    if (
        settings.policy_evidence_mode == "anchor"
        and settings.policy_answer_mode == "synthesis"
        and strategy == RetrievalStrategy.SINGLE
        and not followup
        and snapshot
        and state.get("knowledge_version") == snapshot.version_id
        and rewritten == [query]
        and query == state["user_query"]
        and not any(
            state.get(k)
            for k in (
                "tool_results",
                "workflow",
                "pending_action",
                "business_plan",
                "confirm_action_id",
                "receipt",
                "reference_candidate",
                "operational_facts",
                "clarification",
                "refused",
            )
        )
        and not (state.get("extra") or {}).get("missing_order_id")
    ):
        # The paired generation study used exactly three slots, shared with
        # the control. Do not expand inputs on other routes or stale sessions.
        selector = "anchor"
        chunks = anchored_evidence(query, chunks, snapshot, limit=min(3, settings.rerank_top_n))
    return selector, chunks
