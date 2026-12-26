"""Native harness orchestration with short database units of work."""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from collections.abc import AsyncGenerator, Awaitable, Callable
from contextlib import ExitStack
from typing import cast

import anyio
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.loop import build_loop
from app.agents.nodes.generate import _offline_answer
from app.agents.nodes.intent_semantic import LocalVote
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import QueryComplexity, RetrievalStrategy
from app.core.exceptions import (
    ContextOverflow,
    GuardrailError,
    InvalidRequestError,
    LLMOutputError,
    RateLimitError,
    RetrievalError,
)
from app.core.ids import new_id
from app.core.policy_only import public_question
from app.core.request_scope import request_session
from app.core.task import keeps_quote
from app.infra.rate_limit import RateLimiter
from app.memory.context import ContextualLLM, TurnContext, turn_context
from app.memory.focus import focus_for_turn, pause_focus, record_focus
from app.memory.summarizer import ConversationSummarizer
from app.observability.metrics import (
    GOAL_RESULTS,
    REQUEST_LATENCY,
    REQUESTS,
    ROUTING,
    STAGE_LATENCY,
    TOKEN_USAGE,
)
from app.providers.base import LLMProvider
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.fake import OfflineLLMProvider
from app.repositories.models import (
    AgentRunRow,
    MessageRow,
    PendingActionRow,
    SessionRow,
)
from app.repositories.session_repository import SessionRepository
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker
from app.retrieval.snapshots import SnapshotManager, pin_snapshot
from app.schemas.chat import ChatMessage, ChatRequest, ChatResponse
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.services import (
    cases,
    operations,
    order_facts,
    policy_reference,
    session_runtime,
    speech_review,
    turns,
    workflow,
)
from app.services.actions import ActionStore, ExpiredAction, InvalidAction
from app.services.eligibility import changes_facts
from app.tools.factory import build_tool_registry
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


def trace_checks(extra: dict) -> dict:
    """No raw judge critique, spans, user identifiers, tool payloads or receipts."""
    out = {
        k: extra[k]
        for k in ("missing_order_id", "self_corrected", "verbatim", "scope_gap")
        if type(extra.get(k)) is bool
    }
    for field in ("obligations", "expanded_clauses"):
        if type(extra.get(field)) is int and extra[field] >= 0:
            out[field] = extra[field]
    judge = extra.get("faithfulness")
    if isinstance(judge, dict):
        out["faithfulness"] = {
            "supported": bool(judge.get("supported")),
            "span_count": len(judge.get("hallucinated_spans") or []),
            "unavailable": judge.get("rationale") == "checker_unavailable",
        }
    facts = extra.get("policy_facts")
    if isinstance(facts, dict):
        counts = {
            k: facts[k]
            for k in ("claims", "conflicts", "rewrite_claims", "rewrite_conflicts", "exact_clauses")
            if type(facts.get(k)) is int and facts[k] >= 0
        }
        if type(facts.get("fallback")) is bool:
            counts["fallback"] = facts["fallback"]
        out["policy_facts"] = counts
    return out


class ChatService:
    def __init__(
        self,
        *,
        settings: Settings,
        llm: LLMProvider,
        retriever: HybridRetriever,
        reranker: DocumentReranker,
        session_factory: async_sessionmaker[AsyncSession],
        rate_limiter: RateLimiter,
        registry: ToolRegistry | None = None,
        snapshots: SnapshotManager | None = None,
    ) -> None:
        self._settings = settings
        self._session_factory = session_factory
        self._rate_limiter = rate_limiter
        self._snapshots = snapshots
        self.registry = registry or build_tool_registry(retriever)
        self._llm = (
            llm
            if isinstance(llm, OfflineLLMProvider | ContextualLLM)
            else ContextualLLM(llm, settings)
        )
        self._summarizer = ConversationSummarizer()
        self._actions = ActionStore(session_factory, self.registry, settings)
        local = getattr(snapshots, "embedder", None)
        self.rerank_provider = reranker.provider
        self._loop = build_loop(
            local_vote=LocalVote(local)
            if settings.semantic_intent and isinstance(local, BgeM3EmbeddingProvider)
            else None,
            llm=self._llm,
            settings=settings,
            retriever=retriever,
            reranker=reranker,
            registry=self.registry,
            session_factory=session_factory,
        )

    @property
    def actions(self) -> ActionStore:
        return self._actions

    async def _prepare(
        self,
        request: ChatRequest,
        trace_id: str,
        *,
        owner: str | None = None,
        seen: turns.Observation | None = None,
    ) -> tuple[AgentState, TurnContext]:
        if not await self._rate_limiter.allow(f"user:{request.user_id}"):
            raise RateLimitError()
        session_id = request.session_id or new_id("sess_")
        async with self._session_factory() as db:
            if owner:
                await session_runtime.fence(db, session_id, owner)
            sessions = SessionRepository(db)
            row = await sessions.get_or_create(session_id, request.user_id)
            if owner:
                await turns.bind_revision(
                    db,
                    request,
                    owner,
                    row.task_version,
                    seen=seen,
                    namespace=self._settings.knowledge_namespace,
                )
            # Reservations never advance the visible revision. Publish the revision
            # atomically with the focus, messages and any side effects below.
            task_version = row.task_version + 1
            # Only typed slots are input to decision-making. The transcript is archival.
            history: list[ChatMessage] = []
            previous = json.loads(row.task_json)
            plan = (
                operations.for_turn(
                    request.message, enabled=self._settings.operational_facts, previous=previous
                )
                if not request.confirm_action_id and not request.resume_case
                else operations.Split(request.message, ())
            )
            if request.confirm_action_id:
                task, query, clarification = previous, request.message, None
            elif request.resume_case:
                selected = await cases.resume_target(
                    db, request.user_id, session_id, request.resume_case
                )
                if selected is None:
                    raise InvalidAction("服务单状态已变更或不可用，请先刷新服务单进度。")
                task, query, clarification = selected, request.message, None
                record_focus(task, previous, task_version, time.time())
            elif plan.policy_only:
                task, query, clarification = (
                    {**pause_focus(previous, self._settings), "policy_only": True},
                    plan.private,
                    None,
                )
            elif plan.matched and not plan.private:
                task, query, clarification = (
                    pause_focus(previous, self._settings),
                    request.message,
                    None,
                )
            else:
                task, query, clarification = await focus_for_turn(
                    db,
                    sid=session_id,
                    uid=request.user_id,
                    query=plan.private,
                    previous=previous,
                    revision=task_version or 0,
                    settings=self._settings,
                )
                if (
                    request.user_id == "anonymous"
                    and plan.matched
                    and plan.private
                    and (clarification and "订单" in clarification or task.get("active_order_id"))
                ):
                    clarification = "请登录后查询个人订单。"
            review = None
            if (
                self._settings.speech_review_mode != "off"
                and self._loop.speech_reviewer is not None
                and not request.confirm_action_id
                and not request.resume_case
                and not plan.matched
                and plan.private == request.message
                and not previous.get("refund_scope_required")
                and previous.get("stage") != "pending"
                and not previous.get("awaiting_order")
            ):
                review = await speech_review.candidate(
                    db, request.user_id, session_id, request.message, task, task_version
                )
            summary = ""
            await db.commit()
        context = TurnContext(summary=summary, history=history, task=task)
        state: AgentState = {
            "task_version": task_version or 0,
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": request.user_id,
            "user_query": plan.private or request.message,
            "original_query": request.message,
            "operational_facts": plan.facts,
            "excluded_writes": plan.excluded_writes,
            "operations_only": plan.matched and not plan.private,
            "resolved_query": query,
            "task_context": task,
            "clarification": clarification,
            "messages": history,
            "summary": summary,
            "retrieved_chunks": [],
            "tool_results": [],
            "citations": [],
            "refused": False,
            "step_count": 0,
            "token_usage": TokenUsage(),
            "latency": LatencyBreakdown(),
            "confirm_action_id": request.confirm_action_id,
            "idempotency_key": request.idempotency_key,
        }
        if request.resume_case:
            state["selected_case_version"] = request.resume_case.version
        if review:
            state["speech_candidate"] = review
        if plan.reply:
            state["scope_response"] = {
                "final_answer": plan.reply,
                "loop_stop_reason": "scope_stop",
                "strategy": RetrievalStrategy.DIRECT,
                "query_complexity": QueryComplexity.SIMPLE,
                "outcomes": (
                    [{"goal": "policy", "status": "needs_information", "next": "topic"}]
                    if plan.policy_only
                    else [{"goal": "query", "status": "answered"}]
                ),
            }
        if not request.confirm_action_id and not request.resume_case and not plan.matched:
            ref = policy_reference.candidate(
                request.message,
                previous,
                task,
                self._settings,
                authenticated=request.user_id != "anonymous",
            )
            if ref is not None:
                state["reference_candidate"] = ref
        return state, context

    async def _run(
        self,
        request: ChatRequest,
        state: AgentState,
        context: TurnContext,
        emit: Callable[[dict], Awaitable[None]],
        events: list[dict],
        started: float,
    ) -> ChatResponse:
        snapshot = None
        asking_topic = state.get("scope_response") and state.get("task_context", {}).get(
            "policy_only"
        )
        need_snapshot = bool(self._snapshots and not request.confirm_action_id and not asking_topic)
        if (
            need_snapshot
            and self._settings.lazy_knowledge
            and "reference_candidate" not in state
            and "speech_candidate" not in state
        ):
            if state.get("clarification") or state.get("operations_only"):
                need_snapshot = False
            else:
                plan = self._loop.local_plan(state)
                if plan:
                    state["business_plan"] = plan
                need_snapshot = workflow.needs_policy(plan)
            if not need_snapshot:
                events.append({"stage": "knowledge", "result": "not_required"})
        if need_snapshot and self._snapshots:
            try:
                async with asyncio.timeout(self._settings.snapshot_timeout_seconds):
                    snapshot = await self._snapshots.current()
            except (RetrievalError, InvalidRequestError, TimeoutError):
                # Product, order, ticket and revocation commands are still safe.
                # Any new policy-dependent decision will fail closed in workflow.
                state["policy_unavailable"] = True
                events.append({"stage": "knowledge", "result": "unavailable"})
        if snapshot:
            state["knowledge_version"] = snapshot.version_id
            context.knowledge_version = snapshot.version_id
            if not snapshot.chunks:
                state["policy_unavailable"] = True
                events.append({"stage": "knowledge", "result": "empty"})
        with ExitStack() as stack:
            stack.enter_context(turn_context(context))
            if snapshot:
                stack.enter_context(pin_snapshot(snapshot))
            if "reference_candidate" in state:
                reference = await policy_reference.resolve_reference(
                    state, self._snapshots, self._settings
                )
                if reference:
                    context.task = state["task_context"]
                    events.append({"stage": "reference", "result": reference})
            if request.confirm_action_id:
                state["strategy"] = RetrievalStrategy.AGENT
                state["query_complexity"] = QueryComplexity.TOOL_REQUIRED
                await emit({"event": "node", "node": "execute_tools"})
            else:
                try:
                    stage_started = time.perf_counter()
                    async for update in self._loop.stream(state):
                        for stage, payload in update.items():
                            elapsed_ms = (time.perf_counter() - stage_started) * 1000
                            STAGE_LATENCY.labels(stage=stage).observe(elapsed_ms / 1000)
                            state.update(cast(AgentState, payload))
                            event: dict = {"event": "node", "node": stage}
                            if payload.get("intent"):
                                event["intent"] = payload["intent"].label.value
                            if payload.get("strategy"):
                                event["strategy"] = payload["strategy"].value
                            events.append(
                                {
                                    "stage": stage,
                                    "step_count": state.get("step_count", 0),
                                    "latency_ms": elapsed_ms,
                                }
                            )
                            await emit(event)
                            stage_started = time.perf_counter()
                except ContextOverflow:
                    state.update(
                        {
                            "final_answer": "本轮必要信息超出上下文容量，请拆分问题后重试。",
                            "error": "context_overflow",
                            "refused": True,
                            "loop_stop_reason": "context_overflow",
                            "pending_action": None,
                        }
                    )
                except GuardrailError as exc:
                    state.update(
                        {
                            "final_answer": exc.message,
                            "refused": True,
                            "error": exc.error_code.value,
                        }
                    )
        policy_reference.canonicalize(state, snapshot)
        response = self._to_response(state)
        response.token_usage = context.usage
        await self._persist(request, response, state, context, events, started)
        try:
            self._observe(response)
        except Exception:
            # Telemetry failure cannot turn a committed action into a failed request.
            logger.warning("metrics_unavailable", extra={"trace_id": response.trace_id})
        return response

    async def chat(self, request: ChatRequest, *, trace_id: str) -> ChatResponse:
        async def discard(event: dict) -> None:
            pass

        return await self._dispatch(request, trace_id, discard)

    async def _dispatch(
        self, request: ChatRequest, trace_id: str, emit: Callable[[dict], Awaitable[None]]
    ) -> ChatResponse:
        if request.resume_case and (
            not request.session_id
            or not request.idempotency_key
            or request.expected_session_version is None
            or request.confirm_action_id
            or request.user_id == "anonymous"
            or request.message.strip() != "继续办理退货"
        ):
            raise InvalidRequestError("请在当前会话的服务单中单独选择继续办理退货。")
        if request.confirm_action_id and (
            not request.session_id
            or not re.fullmatch(r"确认(?:执行)?[。！!]?", request.message.strip())
        ):
            raise InvalidRequestError("确认卡只能用于明确确认。请核对操作，其他问题请单独发送。")
        started = time.perf_counter()
        owner = new_id("run_")
        try:
            request, cached = await turns.claim(
                self._session_factory, request, owner, namespace=self._settings.knowledge_namespace
            )
        except asyncio.CancelledError:
            # A cancellation can arrive after the request row committed but
            # before the caller received its session ID. CAS only our own row.
            with anyio.CancelScope(shield=True):
                await turns.abandon(self._session_factory, request, owner)
            raise
        if cached:
            return cached
        seen = None
        if (
            request.session_id
            and not (request.idempotency_key or request.confirm_action_id)
            and request.expected_session_version is None
        ):
            async with self._session_factory() as db:
                seen = await turns.observe(db, request)
        sid = request.session_id or new_id("sess_")
        request = request.model_copy(update={"session_id": sid})
        events: list[dict] = []
        admitted = False
        try:
            await session_runtime.acquire(
                self._session_factory,
                sid,
                request.user_id,
                owner,
                ttl=self._settings.session_lease_seconds,
                wait=self._settings.session_wait_seconds,
            )
            admitted = True
            lease_deadline = time.monotonic() + 0.9 * self._settings.session_lease_seconds
            events.append(
                {
                    "stage": "session_admitted",
                    "latency_ms": round((time.perf_counter() - started) * 1000, 2),
                }
            )
            state, context = await self._prepare(request, trace_id, owner=owner, seen=seen)
            context.budget.start(self._settings, lease_deadline=lease_deadline)
            state["owner"] = owner
            return await self._run(request, state, context, emit, events, started)
        except (Exception, asyncio.CancelledError) as error:
            # ASGI disconnect can cancel every await in the parent scope.
            with anyio.CancelScope(shield=True):
                try:
                    if admitted:
                        await session_runtime.interrupted(
                            self._session_factory, sid, owner, trace_id, events, error
                        )
                    elif isinstance(error, asyncio.CancelledError):
                        # Cancellation may have landed during COMMIT of admission.
                        async with self._session_factory() as db:
                            await session_runtime.release(db, sid, owner)
                            await db.commit()
                finally:
                    await turns.abandon(
                        self._session_factory,
                        request,
                        owner,
                        superseded=isinstance(error, turns.SupersededTurn | InvalidAction),
                    )
            raise

    async def stream(self, request: ChatRequest, *, trace_id: str) -> AsyncGenerator[dict, None]:
        yield {"event": "started", "trace_id": trace_id}
        queue: asyncio.Queue = asyncio.Queue(maxsize=64)

        async def run() -> ChatResponse:
            try:
                return await self._dispatch(request, trace_id, queue.put)
            finally:
                current = asyncio.current_task()
                if current is None or not current.cancelling():
                    await queue.put(None)

        task = asyncio.create_task(run())
        try:
            while True:
                event = await queue.get()
                if event is None:
                    break
                yield event
            response = await task
        finally:
            if not task.done():
                with anyio.CancelScope(shield=True):
                    task.cancel()
                    try:
                        await task
                    except asyncio.CancelledError:
                        pass
        for offset in range(0, len(response.answer), 48):
            yield {"event": "token", "text": response.answer[offset : offset + 48]}
        yield {"event": "answer", "data": response.model_dump(mode="json")}
        yield {"event": "done", "trace_id": trace_id}

    async def _confirm(
        self, db: AsyncSession, request: ChatRequest, state: AgentState, response: ChatResponse
    ) -> None:
        action_id = request.confirm_action_id
        assert action_id
        result = await self._actions.execute_in_session(
            db,
            action_id,
            session_id=state["session_id"],
            user_id=request.user_id,
            trace_id=state["trace_id"],
        )
        state.update(
            {
                "tool_results": [result],
                "strategy": RetrievalStrategy.AGENT,
                "query_complexity": QueryComplexity.TOOL_REQUIRED,
                "pending_action": None,
            }
        )
        answer, _ = _offline_answer(state)
        state["final_answer"] = (
            answer if result.success else "操作未完成：" + (result.error or "请重新核对订单状态。")
        )
        reused = result.success and (
            result._completed_replay or result.output.get("reused") is True
        )
        state["receipt"] = result.output if result.success else None
        state["outcomes"] = [
            {
                "goal": result.name,
                "status": "existing" if reused else ("submitted" if result.success else "failed"),
                "receipt": state["receipt"],
                "detail": result.error,
            }
        ]
        if result.success:
            ref = result.output.get("refund_id") or result.output.get("return_id")
            if ref:
                if reused:
                    subject = "退款" if result.output.get("refund_id") else "退货"
                    answer = f"已有关联{subject}申请，本次未重复提交。"
                state["final_answer"] = answer + f" 申请号 {ref}。"
                if result.output.get("sku"):
                    state["final_answer"] = (
                        state["final_answer"] or answer
                    ) + f" 退货商品 {result.output['sku']} × {result.output['quantity']}。"
            elif reused and result.name == "cancel_order":
                state["final_answer"] = "该订单已取消，本次未重复办理。"
        state["loop_stop_reason"] = (
            "existing_application"
            if reused
            else ("confirmed_action_completed" if result.success else "confirmed_action_failed")
        )

        response.receipt = state["receipt"]
        response.answer = state["final_answer"] or "未取得有效回执。"
        response.outcomes = state["outcomes"]

    async def _persist(
        self,
        request: ChatRequest,
        response: ChatResponse,
        state: AgentState,
        context: TurnContext,
        events: list[dict],
        started: float,
    ) -> None:
        public_batch = await operations.prepare(
            state,
            response,
            self.registry,
            self._settings.max_tool_calls,
            mode=self._settings.public_read_schedule,
            timeout_seconds=self._settings.public_read_timeout_seconds,
        )
        async with request_session(self._session_factory) as db:
            await session_runtime.fence(db, response.session_id, state["owner"])
            sessions = SessionRepository(db)
            turn = None
            if request.idempotency_key:
                turn = await turns.lookup(db, request.user_id, request.idempotency_key)
                if not turn or turn.owner != state["owner"]:
                    raise InvalidRequestError("请求已被重试，请读取最新结果。")
            row = await db.get(SessionRow, response.session_id, with_for_update=True)
            if not row or row.user_id != request.user_id:
                raise InvalidRequestError("会话不可用。")
            if row.task_version + 1 != state["task_version"]:
                raise turns.SupersededTurn()
            task = state["task_context"]
            case = None
            previous = json.loads(row.task_json)
            if (
                not response.refused
                and not request.confirm_action_id
                and not task.get("retract")
                and (
                    task.get("reset")
                    or previous.get("active_order_id")
                    and previous.get("active_order_id") != task.get("active_order_id")
                )
            ):
                await workflow.retire_cards(db, request.user_id, response.session_id, "superseded")
            if request.confirm_action_id:
                try:
                    await self._confirm(db, request, state, response)
                except ExpiredAction:
                    await db.commit()
                    raise
                events.append({"stage": "execute_tools", "result": state.get("loop_stop_reason")})
                card = await db.get(PendingActionRow, request.confirm_action_id)
                if card:
                    response.case_id = card.case_id
                    if card.case_id == task.get("case_id"):
                        task.update(stage=card.status, missing=None)
            elif (
                state.get("workflow")
                or response.pending_action
                or (
                    not response.refused
                    and not state.get("clarification")
                    and task.get("verified")
                    and task.get("source") == "reference"
                    and any(g["mode"] == "apply" for g in task.get("goals", []))
                )
            ):
                checked = time.perf_counter()
                case = await workflow.process(
                    db,
                    state,
                    response,
                    self.registry,
                    self._settings.max_tool_calls,
                    namespace=self._settings.knowledge_namespace
                    if self._snapshots is not None
                    else None,
                )
                events.append(
                    {
                        "stage": "check_business_rules",
                        "result": state.get("loop_stop_reason"),
                        "latency_ms": (time.perf_counter() - checked) * 1000,
                    }
                )
            if (
                not request.confirm_action_id
                and not response.outcomes
                and not response.pending_action
            ):
                if await order_facts.verify_reads(db, state, response):
                    events.append(
                        {
                            "stage": "verify_order_observation",
                            "result": response.outcomes[0]["status"],
                        }
                    )
                elif state.get("tool_results") and all(
                    not r.success or r.output.get("fallback_from") for r in state["tool_results"]
                ):
                    response.outcomes = [{"goal": "query", "status": "incomplete", "next": "retry"}]
            if response.refused:
                response.citations = []
            if (
                not request.confirm_action_id
                and not response.pending_action
                and (
                    previous.get("stage") == "pending"
                    or previous.get("active_order_id")
                    or previous.get("case_id")
                )
                # A complete public question describes a category, not this order.
                # Mixed instructions and customer corrections still retire the card.
                and not (task.get("policy_only") and public_question(request.message))
                and (changes_facts(request.message) or not keeps_quote(request.message))
                and not any(o.get("goal") == "handoff" for o in response.outcomes)
            ):
                # Silence, revisions or unrecognised requests cannot keep a stale
                # financial authorization alive. Fresh quotes use fresh IDs.
                n_retired = await workflow.retire_cards(
                    db, request.user_id, response.session_id, "revoked"
                )
                if n_retired:
                    if task.get("stage") == "pending":
                        task.update(stage="revoked", missing=None)
                    events.append({"stage": "retire_quote", "count": n_retired})
                    response.answer += " 原确认卡已失效，如需办理请重新申请。"
            if (
                not request.confirm_action_id
                and not response.pending_action
                and not response.receipt
                and any(
                    x in response.answer
                    for x in (
                        "已为您取消",
                        "已取消订单",
                        "已提交退款申请",
                        "退款申请已提交",
                        "已提交退货申请",
                        "已转人工",
                        "已接入人工",
                        "已为您申请",
                        "已退款到账",
                    )
                )
            ):
                response.answer = "尚无可核实的办理回执，请查看订单或服务单进度。"
                response.citations = []
                response.refused = True
                state["loop_stop_reason"] = "missing_receipt"
            if task.get("reset") and not response.refused and not request.confirm_action_id:
                response.outcomes = [{"goal": "session_memory", "status": "reset"}]
            if not response.outcomes:
                status = (
                    "refused"
                    if response.refused
                    else "needs_information"
                    if state.get("clarification")
                    else "answered"
                )
                if state.get("loop_stop_reason") in {
                    "no_progress",
                    "no_allowed_tools",
                    "tool_limit",
                    "budget_exhausted",
                    "model_unavailable",
                    "model_budget_exhausted",
                }:
                    status = "incomplete"
                response.outcomes = [
                    {
                        "goal": response.intent or "query",
                        "status": status,
                        "next": state.get("clarification"),
                    }
                ]
            if state.get("operational_facts") and not response.refused:
                if state.get("operations_only"):
                    response.answer = ""
                    response.outcomes = []
                clarification = state.get("clarification") or ""
                if not task.get("reset") and ("订单" in clarification or "登录" in clarification):
                    response.outcomes = [
                        {
                            "goal": "order",
                            "status": "needs_information",
                            "next": "login" if "登录" in clarification else "order_id",
                        }
                    ]
                events.append(
                    await operations.append(
                        state,
                        response,
                        self.registry,
                        self._settings.max_tool_calls,
                        batch=public_batch,
                    )
                )
            row.task_version = state["task_version"]
            response.session_version = row.task_version
            if not response.refused:
                # An explicit reset sets a floor for implicit case lookup. Carry
                # it through topic switches and through expiry of short-term focus.
                if previous.get("recall_after"):
                    task.setdefault("recall_after", previous["recall_after"])
                # A clarification is a restriction, never a new order reference.
                # An unrelated lookup must not unlock an ambiguous return.
                # Only a verified return target or a hard reset resolves it.
                if (
                    previous.get("require_return_target")
                    and not task.get("reset")
                    and not (
                        case is not None
                        and case.goal == "return"
                        and case.order_id == task.get("active_order_id")
                        and task.get("verified")
                        and task.get("source") in {"explicit", "case"}
                    )
                ):
                    task["require_return_target"] = True
                task = policy_reference.keep_history(state, previous, response, self._settings)
                row.task_json = json.dumps(task, ensure_ascii=False)
            elif "policy_history_focus" in previous:
                # A quote is a shortcut for exactly the next turn, even when
                # that next turn is refused. Keep the verified history itself.
                previous.pop("policy_history_focus", None)
                row.task_json = json.dumps(previous, ensure_ascii=False)
            if response.pending_action:
                response.pending_action = await self._actions.save(
                    db,
                    response.pending_action,
                    session_id=response.session_id,
                    user_id=request.user_id,
                    case=case,
                )
            response.latency.total_ms = (time.perf_counter() - started) * 1000
            if turn:
                turn.status = "done"
                turn.response_json = response.model_dump_json()
            await sessions.append_message(response.session_id, "user", request.message)
            await sessions.append_message(response.session_id, "assistant", response.answer)
            await db.flush()
            pending = list(
                (
                    await db.scalars(
                        select(MessageRow)
                        .where(
                            MessageRow.session_id == response.session_id,
                            MessageRow.id > row.summary_through,
                        )
                        .order_by(MessageRow.id)
                        .limit(24)
                    )
                ).all()
            )
            old = pending[: min(16, max(0, len(pending) - 8))] if len(pending) >= 12 else []
            revision = row.summary_revision
            historical = [
                ChatMessage.model_validate({"role": m.role, "content": m.content}) for m in old
            ]
            if not response.refused and (task.get("reset") or task.get("subject_reset")):
                row.summary = ""
                row.summary_revision += 1
                row.summary_through = (
                    await db.scalar(
                        select(MessageRow.id)
                        .where(MessageRow.session_id == response.session_id)
                        .order_by(MessageRow.id.desc())
                        .limit(1)
                    )
                    or row.summary_through
                )
            elif historical and not response.refused:
                try:
                    digest = await self._summarizer.summarize(
                        historical, previous_summary=row.summary
                    )
                except (LLMOutputError, ContextOverflow, ValueError, TypeError):
                    logger.warning("summary_deferred", extra={"trace_id": response.trace_id})
                else:
                    await sessions.save_summary_if_revision(
                        response.session_id, revision=revision, through=old[-1].id, summary=digest
                    )
            # The caller receives the operational outcomes only. The trace
            # also explains which explicit denials narrowed the initial scope.
            observed = {o.get("goal") for o in response.outcomes}
            exclusions = [
                {"goal": name, "status": "excluded", "source": "request_scope"}
                for name in state.get("excluded_writes", ())
                if name not in observed
            ]
            db.add(
                AgentRunRow(
                    run_id=state["owner"],
                    trace_id=response.trace_id,
                    session_id=response.session_id,
                    knowledge_version=state.get("knowledge_version"),
                    details_json=json.dumps(
                        {
                            "status": "done",
                            "events": events,
                            "outcomes": exclusions
                            + [
                                {
                                    k: o[k]
                                    for k in (
                                        "goal",
                                        "status",
                                        "source",
                                        "latency_ms",
                                        "checked_at",
                                    )
                                    if k in o
                                }
                                for o in response.outcomes
                            ],
                            "tool_attempts": state.get("step_count", 0),
                            "goal_failures": [
                                o["goal"]
                                for o in response.outcomes
                                if o.get("status") in {"failed", "incomplete"}
                            ],
                            "case_id": response.case_id,
                            "task_version": state.get("task_version"),
                            "object_source": state["task_context"].get("source"),
                            "speech_review": state.get("speech_review"),
                            "evidence_selection": state.get("evidence_selection"),
                            "policy_answer_mode": self._settings.policy_answer_mode
                            if state.get("evidence_selection")
                            else None,
                            "citations": [c.chunk_id for c in response.citations],
                            "checks": trace_checks(state.get("extra", {})),
                            "context": {
                                "policy": "typed-v1",
                                "subject_use": task.get("subject_use"),
                                "subject_turn": (task.get("subject") or {}).get("turn"),
                                "focus_turn": task.get("focus_turn"),
                                "history_rows_model": 0,
                                "summary_revision": row.summary_revision,
                                "summary_through": row.summary_through,
                            },
                            "model_calls": context.calls,
                            "model_budget": context.budget.snapshot(),
                            "usage": context.usage.model_dump(),
                            "stop_reason": state.get("loop_stop_reason"),
                            "tool_results": [
                                {
                                    "name": r.name,
                                    "success": r.success,
                                    "risk": r.risk.value,
                                    "fallback": bool(r.output.get("fallback_from")),
                                }
                                for r in state.get("tool_results") or []
                            ],
                            "tool_trace": [
                                {
                                    "role": m.get("role"),
                                    "tools": [
                                        c.get("function", {}).get("name")
                                        for c in m.get("tool_calls") or []
                                    ],
                                }
                                for m in state.get("tool_trace") or []
                            ],
                        },
                        ensure_ascii=False,
                    ),
                )
            )
            await session_runtime.release(db, response.session_id, state["owner"])
            await db.commit()

    @staticmethod
    def _to_response(state: AgentState) -> ChatResponse:
        intent = state.get("intent")
        return ChatResponse(
            outcomes=state.get("outcomes", []),
            receipt=state.get("receipt"),
            answer=state.get("final_answer") or "暂时无法可靠回答，请补充信息或转人工。",
            session_id=state["session_id"],
            trace_id=state["trace_id"],
            intent=intent.label if intent else None,
            complexity=state.get("query_complexity"),
            strategy=state.get("strategy"),
            citations=state.get("citations") or [],
            pending_action=state.get("pending_action"),
            refused=bool(state.get("refused")),
            error_code=state.get("error"),
            latency=state.get("latency") or LatencyBreakdown(),
        )

    @staticmethod
    def _observe(response: ChatResponse) -> None:
        strategy = response.strategy.value if response.strategy else "unknown"
        REQUESTS.labels(
            strategy=strategy,
            intent=response.intent.value if response.intent else "unknown",
            status="refused" if response.refused else "ok",
        ).inc()
        if response.strategy:
            ROUTING.labels(strategy=strategy).inc()
        for outcome in response.outcomes:
            GOAL_RESULTS.labels(goal=outcome["goal"], status=outcome["status"]).inc()
        REQUEST_LATENCY.observe(response.latency.total_ms / 1000)
        TOKEN_USAGE.labels(kind="total").inc(response.token_usage.total_tokens)
        logger.info(
            "chat_completed",
            extra={
                "trace_id": response.trace_id,
                "strategy": strategy,
                "latency_ms": round(response.latency.total_ms, 1),
            },
        )
