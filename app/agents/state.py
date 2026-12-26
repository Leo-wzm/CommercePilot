"""Request-local state shared by the native harness stages."""

from typing import Any, TypedDict

from app.core.enums import QueryComplexity, RetrievalStrategy
from app.schemas.agent import AgentPlan, ComplexityResult, IntentResult, ToolResult
from app.schemas.chat import ActionProposal, ChatMessage
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.schemas.retrieval import Citation, RetrievedChunk


class AgentState(TypedDict, total=False):
    """Plain Python state. Updates replace keys; memory compression stays explicit."""

    outcomes: list[dict[str, Any]]
    excluded_writes: tuple[str, ...]
    receipt: dict[str, Any] | None
    case_id: str | None
    selected_case_version: int
    speech_candidate: dict[str, Any]
    speech_review: str
    speech_facts: str
    task_version: int
    owner: str
    business_plan: dict[str, Any]
    workflow: bool
    policy_unavailable: bool
    reference_candidate: dict[str, Any]
    scope_response: dict[str, Any]
    reference_response: dict[str, Any]
    policy_reference: str
    verified_references: bool
    trace_id: str
    session_id: str
    user_id: str
    user_query: str
    original_query: str
    operational_facts: tuple[str, ...]
    operations_only: bool
    resolved_query: str
    task_context: dict[str, Any]
    clarification: str | None
    knowledge_version: str | None
    loop_stop_reason: str
    tool_trace: list[dict[str, Any]]
    messages: list[ChatMessage]
    summary: str
    intent: IntentResult | None
    complexity: ComplexityResult | None
    strategy: RetrievalStrategy | None
    query_complexity: QueryComplexity | None
    rewritten_queries: list[str]
    evidence_selection: str
    section_candidates: list[RetrievedChunk]
    retrieved_chunks: list[RetrievedChunk]
    plan: AgentPlan | None
    tool_results: list[ToolResult]
    pending_action: ActionProposal | None
    confirm_action_id: str | None
    idempotency_key: str | None
    final_answer: str | None
    citations: list[Citation]
    refused: bool
    error: str | None
    step_count: int
    token_usage: TokenUsage
    latency: LatencyBreakdown
    extra: dict[str, Any]
