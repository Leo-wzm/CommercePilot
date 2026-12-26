"""Self-RAG faithfulness check and answer self-correction."""

from __future__ import annotations

from app.agents.nodes.generate import _extractive_fallback, _offline_answer
from app.agents.nodes.policy_evidence import (
    AnswerPayload,
    _eligible_chunks,
    _quote,
    fallback_clause,
)
from app.agents.state import AgentState
from app.core.enums import RetrievalStrategy
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.guardrails.aligned_facts import check_aligned_facts
from app.guardrails.hallucination import FaithfulnessChecker, FaithfulnessResult
from app.guardrails.policy_facts import check_policy_facts
from app.memory.context import render_observations
from app.observability.metrics import HALLUCINATION_FLAGS
from app.prompts.faithfulness import SELF_CORRECT_SYSTEM, SELF_CORRECT_USER
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.json_parser import parse_model
from app.retrieval.evidence import citation
from app.schemas.retrieval import Citation, RetrievedChunk


def _policy_review(
    answer: str,
    cited: list[RetrievedChunk],
    query: str,
    judge: FaithfulnessResult,
    audit: dict[str, int | bool],
    *,
    rewrite: bool = False,
    verifier: str = "anchored",
) -> FaithfulnessResult:
    """A model may reject a value match. A model pass cannot erase a conflict."""
    check = check_aligned_facts if verifier == "aligned" else check_policy_facts
    report = check(answer, cited, query=query)
    prefix = "rewrite_" if rewrite else ""
    audit[prefix + "claims"] = len(report.claims)
    audit[prefix + "conflicts"] = len(report.conflicts)
    if not report.conflicts or (judge.rationale == "checker_unavailable" and not judge.supported):
        return judge
    kinds = ", ".join(sorted({report.claims[i].unit for i in report.conflicts}))
    # Never echo raw source text, user identifiers or model instructions into the critique.
    return FaithfulnessResult(
        supported=False,
        rationale=f"引用条款不支持以下数值类型（{kinds}）。请对照具体适用对象、单位、范围及券码，使用正确条款并重新标注引用。",
    )


def _is_cited(c: RetrievedChunk, refs: list[Citation]) -> bool:
    return any(
        item.chunk_id == c.chunk_id
        and item.document_id == c.document_id
        and item.knowledge_version in (None, c.knowledge_version)
        and item.document_version in (None, c.policy_version)
        for item in refs
    )


async def _correct_payload(
    *,
    llm: LLMProvider,
    checker: FaithfulnessChecker,
    query: str,
    answer: str,
    chunks: list[RetrievedChunk],
    tool_results_text: str,
    first_result: FaithfulnessResult,
    policy_audit: dict[str, int | bool] | None = None,
    preferred: list[RetrievedChunk] | None = None,
    verifier: str = "anchored",
) -> tuple[AnswerPayload, FaithfulnessResult, bool]:
    """LLM rewrite once, then extractive fallback. Returns (answer, judge, corrected)."""
    evidence = "\n\n".join(f"[{c.chunk_id}] {c.index_text}" for c in chunks[:6]) or "(无检索结果)"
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
        if policy_audit is not None:
            judged = _policy_review(
                rewritten, cited, query, judged, policy_audit, rewrite=True, verifier=verifier
            )
        if judged.supported:
            payload.citation_chunk_ids = [c.chunk_id for c in cited]
            return payload, judged, True
    except (LLMProviderError, LLMOutputError):
        pass
    if policy_audit is not None:
        policy_audit["fallback"] = True
        source = preferred or chunks[:1]
        quote = _quote(source)
        if quote.refused:
            return quote, first_result, True
        checked = await checker.check(
            query=query,
            answer=quote.answer,
            chunks=[c for c in source if c.chunk_id in quote.citation_chunk_ids],
            tool_results_text=tool_results_text,
        )
        return quote, checked, True
    if chunks:
        chunks = chunks[:1]
        evidence = f"[{chunks[0].chunk_id}] {chunks[0].index_text}"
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
    state: AgentState, checker: FaithfulnessChecker, llm: LLMProvider, *, verifier: str = "anchored"
) -> dict:
    answer = state.get("final_answer") or ""
    if state.get("pending_action") or (state.get("extra") or {}).get("missing_order_id"):
        return {}
    chunks = state.get("retrieved_chunks") or []
    tools = state.get("tool_results") or []
    if isinstance(llm, OfflineLLMProvider) or state.get("strategy") == RetrievalStrategy.DIRECT:
        return {}
    policy = (
        state.get("strategy") in {RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI} or bool(tools)
    ) and all(t.name == "search_knowledge" for t in tools)
    if state.get("refused"):
        if policy:
            # Unverified text in a model-declared refusal is not a safe output channel.
            return {
                "final_answer": "现有资料不足，暂时无法可靠回答。请补充具体商品或政策信息。",
                "citations": [],
                "refused": True,
            }
        return {}
    if policy:
        chunks = _eligible_chunks(state)
    if policy and not chunks:
        return {
            "final_answer": "现有资料不足，暂时无法可靠回答。请补充具体商品或政策信息。",
            "citations": [],
            "refused": True,
        }
    tool_text = (
        ""
        if policy
        else render_observations(
            [t.model_dump(mode="json") for t in tools],
            state.get("resolved_query") or state["user_query"],
        )
    )
    chunks = chunks[:6]
    refs = state.get("citations") or []
    cited = [c for c in chunks if _is_cited(c, refs)]
    query = state.get("resolved_query") or state["user_query"]
    if policy and cited and answer.startswith("暂时无法完整核对答复。"):
        # Byte-for-byte equality to a locally reconstructed extract is a much
        # narrower claim than semantic support for a generated answer.
        exact = fallback_clause(state)
        if (
            not exact.refused
            and exact.answer == answer
            and refs == [citation(c) for c in cited]
            and exact.citation_chunk_ids == [c.chunk_id for c in cited]
        ):
            return {
                "extra": {
                    "verbatim": True,
                    "self_corrected": False,
                    "policy_facts": {"fallback": True, "exact_clauses": len(cited)},
                }
            }
    if policy and not cited:
        result = FaithfulnessResult(
            supported=False, rationale="缺少有效引用，请按本轮条款重新标注引用。"
        )
    else:
        result = await checker.check(
            query=query,
            answer=answer,
            chunks=cited or chunks,
            tool_results_text=tool_text,
        )
    audit: dict[str, int | bool] | None = None
    if policy:
        audit = {
            "claims": 0,
            "conflicts": 0,
            "rewrite_claims": 0,
            "rewrite_conflicts": 0,
            "fallback": False,
        }
        result = _policy_review(answer, cited, query, result, audit, verifier=verifier)
    extra = {"faithfulness": result.model_dump(), "self_corrected": False}
    if audit is not None:
        extra["policy_facts"] = audit
    if result.supported and (
        not chunks or cited or (tools and not any(t.name == "search_knowledge" for t in tools))
    ):
        if policy and refs != [citation(c) for c in cited]:
            return {"extra": extra, "citations": [citation(c) for c in cited]}
        return {"extra": extra}
    HALLUCINATION_FLAGS.inc()
    if result.rationale == "checker_unavailable" and not result.supported:
        if audit is not None:
            audit["fallback"] = True
            quote = _quote(cited or chunks[:1])
            return {
                "final_answer": quote.answer,
                "citations": [
                    citation(c) for c in chunks if c.chunk_id in quote.citation_chunk_ids
                ],
                "refused": quote.refused,
                "extra": extra,
            }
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
        query=state.get("resolved_query") or state["user_query"],
        answer=answer,
        chunks=chunks,
        tool_results_text=tool_text,
        first_result=result,
        policy_audit=audit,
        verifier=verifier,
        preferred=cited,
    )
    extra.update({"faithfulness": judged.model_dump(), "self_corrected": corrected})
    # When the checker goes offline during correction, the bounded, verbatim
    # quotation remains usable. Never release an unchecked model rewrite.
    verified_quote = bool(audit and audit["fallback"] and judged.rationale == "checker_unavailable")
    if patched.refused or (not judged.supported and not verified_quote):
        return {
            "final_answer": "现有证据不足，暂时无法给出可靠答复。请补充信息或转人工。",
            "citations": [],
            "refused": True,
            "extra": extra,
        }
    citations = [citation(c) for c in chunks if c.chunk_id in patched.citation_chunk_ids]
    return {
        "final_answer": patched.answer,
        "citations": citations,
        "refused": patched.refused,
        "extra": extra,
    }
