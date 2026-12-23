"""Self-RAG faithfulness check and answer self-correction."""

from __future__ import annotations

from app.agents.nodes.generate import AnswerPayload, _extractive_fallback, _offline_answer
from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.guardrails.hallucination import FaithfulnessChecker, FaithfulnessResult
from app.observability.metrics import HALLUCINATION_FLAGS
from app.prompts.faithfulness import SELF_CORRECT_SYSTEM, SELF_CORRECT_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.schemas.retrieval import Citation, RetrievedChunk


async def _correct_payload(
    *,
    llm: LLMProvider,
    checker: FaithfulnessChecker,
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
    tool_results_text: str,
    first_result: FaithfulnessResult,
) -> tuple[AnswerPayload, FaithfulnessResult, bool]:
    """LLM rewrite once, then extractive fallback. Returns (answer, judge, corrected)."""
    evidence = (
        "\n\n".join(f"[{c.chunk_id}] {c.title}\n{c.content}" for c in chunks[:6]) or "(无检索结果)"
    )
    try:
        response = await llm.generate(
            [
                {"role": "system", "content": SELF_CORRECT_SYSTEM},
                {
                    "role": "user",
                    "content": SELF_CORRECT_USER.format(
                        query=query,
                        answer=answer,
                        critique=first_result.rationale
                        or ",".join(first_result.hallucinated_spans),
                        evidence=evidence,
                        tool_results=tool_results_text or "(无)",
                    ),
                },
            ],
            temperature=0.0,
            max_tokens=500,
            response_format={"type": "json_object"},
        )
        payload = parse_model(response.content, AnswerPayload)
        rewritten = payload.answer
        cited = [c for c in chunks[:6] if c.chunk_id in payload.citation_chunk_ids]
        if payload.refused:
            return payload, first_result, True
        if chunks and not cited:
            raise LLMOutputError("no verifiable citations")
        judged = await checker.check(
            query=query,
            answer=rewritten,
            chunks=cited,
            tool_results_text=tool_results_text,
        )
        if judged.supported:
            payload.citation_chunk_ids = [c.chunk_id for c in cited]
            return payload, judged, True
    except (LLMProviderError, LLMOutputError):
        pass
    if chunks:
        chunks = chunks[:1]
        evidence = f"[{chunks[0].chunk_id}] {chunks[0].title}\n{chunks[0].content}"
    patched = _extractive_fallback(query, evidence, tool_results_text)
    judged = await checker.check(
        query=query,
        answer=patched,
        chunks=chunks,
        tool_results_text=tool_results_text,
    )
    return (
        AnswerPayload(answer=patched, citation_chunk_ids=[c.chunk_id for c in chunks]),
        judged,
        True,
    )


async def self_correct_answer(**kwargs) -> tuple[str, FaithfulnessResult, bool]:
    """Text-only compatibility API for the offline evaluation runner."""
    payload, judged, corrected = await _correct_payload(**kwargs)
    return payload.answer, judged, corrected


async def faithfulness_node(
    state: AgentState, checker: FaithfulnessChecker, llm: LLMProvider
) -> dict:
    answer = state.get("final_answer") or ""
    if (
        state.get("refused")
        or state.get("pending_action")
        or (state.get("extra") or {}).get("missing_order_id")
    ):
        return {}
    chunks = state.get("retrieved_chunks") or []
    tools = state.get("tool_results") or []
    if isinstance(llm, OfflineLLMProvider) or state.get("strategy") == RetrievalStrategy.DIRECT:
        return {}
    if state.get("strategy") in {RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI} and not chunks:
        return {
            "final_answer": "现有资料不足，暂时无法可靠回答。请补充具体商品或政策信息。",
            "citations": [],
            "refused": True,
        }
    tool_text = str([t.model_dump() for t in tools])
    chunks = chunks[:6]
    cited_ids = {c.chunk_id for c in state.get("citations", [])}
    cited = [c for c in chunks if c.chunk_id in cited_ids]
    result = await checker.check(
        query=state["user_query"],
        answer=answer,
        chunks=cited or chunks,
        tool_results_text=tool_text,
    )
    extra = {"faithfulness": result.model_dump(), "self_corrected": False}
    if result.supported and (
        not chunks or cited or (tools and not any(t.name == "search_knowledge" for t in tools))
    ):
        return {"extra": extra}
    HALLUCINATION_FLAGS.inc()
    if result.rationale == "checker_unavailable":
        fallback_answer, citation_ids = _offline_answer(state)
        citations = [
            Citation(
                document_id=chunk.document_id,
                title=chunk.title,
                chunk_id=chunk.chunk_id,
                section=chunk.section,
                knowledge_version=chunk.knowledge_version,
                document_version=chunk.policy_version,
            )
            for chunk in chunks
            if chunk.chunk_id in citation_ids
        ]
        return {
            "final_answer": fallback_answer,
            "citations": citations,
            "extra": extra,
        }
    patched, judged, corrected = await _correct_payload(
        llm=llm,
        checker=checker,
        query=state["user_query"],
        answer=answer,
        chunks=chunks,
        tool_results_text=tool_text,
        first_result=result,
    )
    extra = {"faithfulness": judged.model_dump(), "self_corrected": corrected}
    if patched.refused or not judged.supported:
        return {
            "final_answer": "现有证据不足，暂时无法给出可靠答复。请补充信息或转人工。",
            "citations": [],
            "refused": True,
            "extra": extra,
        }
    from app.retrieval.evidence import citation

    citations = [citation(c) for c in chunks if c.chunk_id in patched.citation_chunk_ids]
    return {
        "final_answer": patched.answer,
        "citations": citations,
        "refused": patched.refused,
        "extra": extra,
    }
