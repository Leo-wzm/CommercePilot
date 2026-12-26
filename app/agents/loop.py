"""Native async harness: route once, then observe tools until the model stops."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.nodes import section_answer
from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node, refuse_node
from app.agents.nodes.guardrail import guardrail_node
from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.intent_semantic import LocalVote
from app.agents.nodes.planner import Planner
from app.agents.nodes.retrieval import retrieval_node
from app.agents.nodes.router import intent_node, router_node
from app.agents.state import AgentState
from app.agents.tool_loop import ToolLoop
from app.config.settings import Settings
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker
from app.memory.context import set_stage
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.retrieval.adaptive import AdaptiveRouter
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.query_rewrite import QueryRewriter
from app.retrieval.reranker import DocumentReranker
from app.retrieval.self_rag import SelfRAGLoop
from app.schemas.agent import IntentResult
from app.services.speech_review import consider
from app.services.workflow import dispatch
from app.tools.registry import ToolRegistry


class AgentLoop:
    """Shared dependencies, request-local state, and one execution path for JSON/SSE.

    Stage names stay stable for existing SSE clients. No graph compiler, framework
    scheduler, or framework message classes are involved.
    """

    def __init__(
        self,
        *,
        llm: LLMProvider,
        settings: Settings,
        retriever: HybridRetriever,
        reranker: DocumentReranker,
        registry: ToolRegistry,
        local_vote: LocalVote | None = None,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self._llm = llm
        self.speech_reviewer: LLMProvider | None = (
            None if isinstance(llm, OfflineLLMProvider) else llm
        )
        self._settings = settings
        self._retriever = retriever
        self._reranker = reranker
        self._classifier = IntentClassifier(llm, local_vote=local_vote)
        self._router = AdaptiveRouter(llm)
        self._rewriter = QueryRewriter(llm)
        self._self_rag = SelfRAGLoop(retriever, reranker, self._rewriter, llm, settings)
        self._checker = FaithfulnessChecker(llm)
        self._tools = ToolLoop(llm, Planner(llm, registry), registry, settings, session_factory)

    def local_plan(self, state: AgentState) -> dict | None:
        """Determine local business intent without changing focus or calling a tool."""
        candidate = state.copy()
        candidate["task_context"] = dict(state.get("task_context", {}))
        plan = dispatch(
            candidate,
            self._settings.direct_order_workflow
            or isinstance(self._llm, OfflineLLMProvider)
            or bool(state.get("policy_unavailable")),
        )
        if plan and plan.get("workflow"):
            plan["task_context"] = candidate["task_context"]
        return plan

    async def run(self, initial: AgentState) -> AgentState:
        result = initial.copy()
        async for update in self.stream(initial):
            for payload in update.values():
                result.update(cast(AgentState, payload))
        return result

    async def stream(self, initial: AgentState) -> AsyncIterator[dict[str, dict]]:
        state = initial.copy()

        def emit(stage: str, update: dict) -> dict[str, dict]:
            state.update(cast(AgentState, update))
            return {stage: update}

        yield emit("apply_guardrail", await guardrail_node(state))
        if state.get("scope_response") and not state.get("refused"):
            yield emit("resolve_scope", state["scope_response"])
            return
        if state.get("reference_response") and not state.get("refused"):
            yield emit("resolve_reference", state["reference_response"])
            return
        if state.get("operations_only") and not state.get("refused"):
            yield emit(
                "plan_tasks",
                {
                    "final_answer": "好的，本轮不查询营业信息。",
                    "loop_stop_reason": "public_facts",
                    "intent": IntentResult(
                        label=IntentLabel.FAQ_POLICY, confidence=1, prompt_version="operating-v1"
                    ),
                    "strategy": RetrievalStrategy.AGENT,
                    "query_complexity": QueryComplexity.TOOL_REQUIRED,
                },
            )
            return
        if (
            state.get("speech_candidate")
            and not state.get("refused")
            and not state.get("policy_unavailable")
            and self.speech_reviewer is not None
            and self._settings.speech_review_mode != "off"
        ):
            yield emit(
                "review_request",
                await consider(
                    state, self.speech_reviewer, self._settings.speech_review_mode == "paired"
                ),
            )
            return
        if state.get("clarification") and not state.get("refused"):
            set_stage("answer")
            yield emit("generate_answer", await generate_node(state, self._llm))
            return
        if not state.get("refused"):
            business = state.get("business_plan") or self.local_plan(state)
            if business:
                yield emit("plan_tasks", business)
                return
            if state.get("policy_unavailable"):
                yield emit(
                    "generate_answer",
                    {
                        "strategy": RetrievalStrategy.DIRECT,
                        "loop_stop_reason": "knowledge_unavailable",
                        "final_answer": "暂时无法核对当前政策，请稍后再试或转人工。",
                        "outcomes": [{"goal": "policy", "status": "incomplete", "next": "retry"}],
                    },
                )
                return
            set_stage("intent")
            yield emit("classify_intent", await intent_node(state, self._classifier))
            set_stage("route")
            yield emit("route_complexity", await router_node(state, self._router))

        strategy = state.get("strategy") or RetrievalStrategy.SINGLE
        if state.get("refused") or strategy == RetrievalStrategy.REFUSE:
            yield emit("refuse_answer", await refuse_node(state))
        else:
            if strategy in {RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI}:
                set_stage("retrieval")
                yield emit(
                    "retrieve_docs",
                    await retrieval_node(
                        state,
                        retriever=self._retriever,
                        reranker=self._reranker,
                        rewriter=self._rewriter,
                        self_rag=self._self_rag,
                        settings=self._settings,
                    ),
                )
                if section_answer.available(state, self._settings.policy_answer_mode):
                    set_stage("answer")
                    yield emit(
                        "generate_answer",
                        await section_answer.answer_sections(
                            state, self._llm, self._settings.policy_answer_mode
                        ),
                    )
                    set_stage("verify")
                    yield emit(
                        "check_faithfulness",
                        await section_answer.review_sections(
                            state, self._checker, self._llm, verifier=self._settings.policy_verifier
                        ),
                    )
                    return
            elif strategy == RetrievalStrategy.AGENT:
                set_stage("tools")
                async for update in self._tools.stream(state):
                    for stage, payload in update.items():
                        yield emit(stage, payload)
            set_stage("answer")
            yield emit("generate_answer", await generate_node(state, self._llm))
            set_stage("verify")
            yield emit(
                "check_faithfulness",
                await faithfulness_node(
                    state, self._checker, self._llm, verifier=self._settings.policy_verifier
                ),
            )
            if not state.get("pending_action") and state.get("loop_stop_reason") in {
                "no_progress",
                "budget_exhausted",
                "tool_limit",
                "model_unavailable",
                "model_budget_exhausted",
            }:
                reason = (
                    "模型暂时不可用"
                    if state.get("loop_stop_reason") == "model_unavailable"
                    else "达到本轮模型调用预算"
                    if state.get("loop_stop_reason") == "model_budget_exhausted"
                    else "工具未返回新信息"
                    if state.get("loop_stop_reason") == "no_progress"
                    else "达到本轮工具调用上限"
                )
                answer = state.get("final_answer") or ""
                yield emit(
                    "generate_answer",
                    {"final_answer": answer + f"\n\n{reason}，本轮未继续执行其余操作。"},
                )


def build_loop(
    *,
    llm: LLMProvider,
    settings: Settings,
    retriever: HybridRetriever,
    reranker: DocumentReranker,
    registry: ToolRegistry,
    local_vote: LocalVote | None = None,
    session_factory: async_sessionmaker[AsyncSession] | None = None,
) -> AgentLoop:
    return AgentLoop(
        llm=llm,
        settings=settings,
        retriever=retriever,
        reranker=reranker,
        registry=registry,
        session_factory=session_factory,
        local_vote=local_vote,
    )
