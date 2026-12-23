"""Native harness orchestration with short database units of work."""

from __future__ import annotations

import asyncio
import json
import logging
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import ExitStack
from typing import cast

from sqlalchemy import select, update
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.loop import build_loop
from app.agents.nodes.generate import _offline_answer
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import QueryComplexity, RetrievalStrategy
from app.core.exceptions import (
    ContextOverflow,
    GuardrailError,
    InvalidRequestError,
    LLMOutputError,
    RateLimitError,
)
from app.core.ids import new_id
from app.core.request_scope import request_session
from app.infra.rate_limit import RateLimiter
from app.memory.context import ContextualLLM, TurnContext, resolve_task, turn_context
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
from app.providers.fake import OfflineLLMProvider
from app.repositories.models import (
    AgentRunRow,
    MessageRow,
    OrderRow,
    PendingActionRow,
    SessionRow,
)
from app.repositories.session_repository import SessionRepository
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.reranker import DocumentReranker
from app.retrieval.snapshots import SnapshotManager, pin_snapshot
from app.schemas.chat import ChatMessage, ChatRequest, ChatResponse
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.services import turns, workflow
from app.services.actions import ActionStore
from app.tools.factory import build_tool_registry
from app.tools.registry import ToolRegistry

logger = logging.getLogger(__name__)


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
        self._summarizer = ConversationSummarizer(self._llm)
        self._actions = ActionStore(session_factory, self.registry, settings)
        self._loop = build_loop(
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

    async def _prepare(self, request: ChatRequest, trace_id: str) -> tuple[AgentState, TurnContext]:
        if not await self._rate_limiter.allow(f"user:{request.user_id}"):
            raise RateLimitError()
        session_id = request.session_id or new_id("sess_")
        async with self._session_factory() as db:
            sessions = SessionRepository(db)
            row = await sessions.get_or_create(session_id, request.user_id)
            task_version = await db.scalar(
                update(SessionRow)
                .where(SessionRow.session_id == session_id)
                .values(task_version=SessionRow.task_version + 1)
                .returning(SessionRow.task_version)
            )
            await db.refresh(row)
            history = await sessions.recent_messages(session_id, after=row.summary_through)
            previous = json.loads(row.task_json)
            task, query, clarification = resolve_task(request.message, previous)
            if request.confirm_action_id:
                task = json.loads(row.task_json)
            elif task.get("active_order_id") and task["source"] != "none":
                order = await db.get(OrderRow, task["active_order_id"])
                if not order or order.user_id != request.user_id:
                    task = {"source": "none", "stage": "needs_information"}
                    clarification = "订单不可用，请核对订单号。"
                else:
                    task["verified"] = True
            summary = row.summary
            await db.commit()
        context = TurnContext(summary=summary, history=history, task=task)
        state: AgentState = {
            "task_version": task_version or 0,
            "trace_id": trace_id,
            "session_id": session_id,
            "user_id": request.user_id,
            "user_query": request.message,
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
        return state, context

    async def _run(
        self,
        request: ChatRequest,
        state: AgentState,
        context: TurnContext,
        emit: Callable[[dict], Awaitable[None]],
    ) -> ChatResponse:
        started = time.perf_counter()
        events: list[dict] = []
        snapshot = (
            await self._snapshots.current()
            if self._snapshots and not request.confirm_action_id
            else None
        )
        if snapshot:
            state["knowledge_version"] = snapshot.version_id
            context.knowledge_version = snapshot.version_id
        with ExitStack() as stack:
            stack.enter_context(turn_context(context))
            if snapshot:
                stack.enter_context(pin_snapshot(snapshot))
            if request.confirm_action_id:
                result = await self._actions.execute(
                    request.confirm_action_id,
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
                    answer
                    if result.success
                    else "操作未完成：" + (result.error or "请重新核对订单状态。")
                )
                state["receipt"] = result.output if result.success else None
                state["outcomes"] = [
                    {
                        "goal": result.name,
                        "status": "submitted" if result.success else "failed",
                        "receipt": state["receipt"],
                        "detail": result.error,
                    }
                ]
                if result.success:
                    ref = result.output.get("refund_id") or result.output.get("return_id")
                    if ref:
                        state["final_answer"] = answer + f" 申请号 {ref}。"
                state["loop_stop_reason"] = (
                    "confirmed_action_completed" if result.success else "confirmed_action_failed"
                )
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
        response = self._to_response(state)
        response.token_usage = context.usage
        await self._persist(request, response, state, context, events, started)
        self._observe(response)
        return response

    async def chat(self, request: ChatRequest, *, trace_id: str) -> ChatResponse:
        async def discard(event: dict) -> None:
            pass

        return await self._dispatch(request, trace_id, discard)

    async def _dispatch(
        self, request: ChatRequest, trace_id: str, emit: Callable[[dict], Awaitable[None]]
    ) -> ChatResponse:
        owner = new_id("run_")
        request, cached = await turns.claim(self._session_factory, request, owner)
        if cached:
            return cached
        try:
            state, context = await self._prepare(request, trace_id)
            state["owner"] = owner
            return await self._run(request, state, context, emit)
        except (Exception, asyncio.CancelledError):
            await turns.abandon(self._session_factory, request, owner)
            raise

    async def stream(self, request: ChatRequest, *, trace_id: str) -> AsyncIterator[dict]:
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
                task.cancel()
                try:
                    await task
                except asyncio.CancelledError:
                    pass
        for offset in range(0, len(response.answer), 48):
            yield {"event": "token", "text": response.answer[offset : offset + 48]}
        yield {"event": "answer", "data": response.model_dump(mode="json")}
        yield {"event": "done", "trace_id": trace_id}

    async def _persist(
        self,
        request: ChatRequest,
        response: ChatResponse,
        state: AgentState,
        context: TurnContext,
        events: list[dict],
        started: float,
    ) -> None:
        async with request_session(self._session_factory) as db:
            sessions = SessionRepository(db)
            turn = None
            if request.idempotency_key:
                turn = await turns.lookup(db, request.user_id, request.idempotency_key)
                if not turn or turn.owner != state["owner"]:
                    raise InvalidRequestError("请求已被重试，请读取最新结果。")
            row = await db.get(SessionRow, response.session_id, with_for_update=True)
            if not row or row.user_id != request.user_id:
                raise InvalidRequestError("会话不可用。")
            current = row.task_version == state["task_version"]
            task = state["task_context"]
            case = None
            previous = json.loads(row.task_json)
            if (
                current
                and not response.refused
                and not request.confirm_action_id
                and previous.get("active_order_id")
                and previous.get("active_order_id") != task.get("active_order_id")
            ):
                await workflow.retire_cards(db, request.user_id, response.session_id, "superseded")
            if request.confirm_action_id:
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
                if not current:
                    raise InvalidRequestError("会话已更新，请核对最新订单后重试。")
                checked = time.perf_counter()
                case = await workflow.process(
                    db, state, response, self.registry, self._settings.max_tool_calls
                )
                events.append(
                    {
                        "stage": "check_business_rules",
                        "result": state.get("loop_stop_reason"),
                        "latency_ms": (time.perf_counter() - checked) * 1000,
                    }
                )
            if response.refused:
                response.citations = []
            if not response.outcomes and state.get("tool_results") and not response.pending_action:
                response.outcomes = workflow.verify_results(state, response)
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
                }:
                    status = "incomplete"
                response.outcomes = [
                    {
                        "goal": response.intent or "query",
                        "status": status,
                        "next": state.get("clarification"),
                    }
                ]
            if current and not response.refused:
                row.task_json = json.dumps(task, ensure_ascii=False)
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
                    )
                ).all()
            )
            old = pending[: min(16, max(0, len(pending) - 8))] if len(pending) >= 12 else []
            revision, previous = row.summary_revision, row.summary
            historical = [
                ChatMessage.model_validate({"role": m.role, "content": m.content}) for m in old
            ]
            through = old[-1].id if old else 0
            db.add(
                AgentRunRow(
                    run_id=state["owner"],
                    trace_id=response.trace_id,
                    session_id=response.session_id,
                    knowledge_version=state.get("knowledge_version"),
                    details_json=json.dumps(
                        {
                            "events": events,
                            "outcomes": response.outcomes,
                            "tool_attempts": state.get("step_count", 0),
                            "goal_failures": [
                                o["goal"]
                                for o in response.outcomes
                                if o.get("status") in {"failed", "incomplete"}
                            ],
                            "case_id": response.case_id,
                            "task_version": state.get("task_version"),
                            "object_source": state["task_context"].get("source"),
                            "citations": [c.chunk_id for c in response.citations],
                            "checks": state.get("extra", {}),
                            "model_calls": context.calls,
                            "usage": context.usage.model_dump(),
                            "stop_reason": state.get("loop_stop_reason"),
                            "tool_results": [
                                r.model_dump(mode="json") for r in state.get("tool_results") or []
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
            await db.commit()
        if historical:
            summary_context = TurnContext(stage="summary")
            summary = None
            try:
                with turn_context(summary_context):
                    summary = await self._summarizer.summarize(
                        historical, previous_summary=previous
                    )
            except (LLMOutputError, ContextOverflow):
                logger.warning("summary_deferred", extra={"trace_id": response.trace_id})
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                setattr(
                    context.usage,
                    name,
                    getattr(context.usage, name) + getattr(summary_context.usage, name),
                )
            context.calls.extend(summary_context.calls)
            async with self._session_factory() as accounting:
                run = await accounting.get(AgentRunRow, state["owner"])
                if run:
                    details = json.loads(run.details_json)
                    details.update(model_calls=context.calls, usage=context.usage.model_dump())
                    run.details_json = json.dumps(details, ensure_ascii=False)
                    if request.idempotency_key:
                        saved = await turns.lookup(
                            accounting, request.user_id, request.idempotency_key
                        )
                        if saved and saved.owner == state["owner"]:
                            saved.response_json = response.model_dump_json()
                    await accounting.commit()
            if summary is not None:
                async with self._session_factory() as db:
                    await SessionRepository(db).save_summary_if_revision(
                        response.session_id, revision=revision, through=through, summary=summary
                    )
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
