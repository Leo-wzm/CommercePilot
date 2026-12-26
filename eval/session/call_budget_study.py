"""Offline budget probes. Run python -B -m eval.session.call_budget_study from the project root.

Use the real DeepSeek provider with an injected HTTPX MockTransport. No service
addresses, prompts, generated responses, identifiers or auth headers are exported.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import platform
import tempfile
from collections.abc import AsyncIterator
from contextlib import ExitStack, asynccontextmanager
from dataclasses import asdict, dataclass, field
from pathlib import Path
from time import get_clock_info, perf_counter
from typing import Any, Literal
from unittest.mock import patch
from uuid import uuid4

import httpx
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core import retry
from app.core.exceptions import LLMProviderError, ToolExecutionError
from app.core.time import utcnow
from app.infra.rate_limit import InMemoryRateLimiter
from app.memory.context import ContextualLLM, TurnContext, set_stage, turn_context
from app.prompts.answer import ANSWER_SYSTEM
from app.prompts.complexity import COMPLEXITY_SYSTEM
from app.prompts.faithfulness import FAITHFULNESS_SYSTEM
from app.prompts.intent import INTENT_SYSTEM
from app.prompts.query_rewrite import REWRITE_SYSTEM
from app.providers.base import LLMResponse
from app.providers.deepseek import DeepSeekProvider
from app.providers.fake import FakeLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.repositories.models import (
    AgentRunRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
)
from app.retrieval.reranker import DocumentReranker
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from app.services.container import AppContainer, build_container
from eval.fixture_store import scratch

ROOT = Path(__file__).resolve().parents[2]
REPORT = ROOT / "eval/.tmp/reports/call-budget-stop-reason.json"
Mode = Literal["legacy", "calls", "reserved"]
MODES: tuple[Mode, ...] = ("legacy", "calls", "reserved")
URL = "https://mock.invalid"
# Required by provider validation only. The harness never constructs a default transport.
DUMMY = "synthetic-mock-transport-only"
MESSAGE = [{"role": "user", "content": "请核对积分到期时间。"}]
SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_policy",
            "description": "核对积分条款",
            "parameters": {"type": "object", "properties": {}},
        },
    }
]
FAQ = "积分自入账后多久失效？"
ORDER = "请查一下订单 ORD10001 的物流到哪了？"


def byte_size(messages: list, tools: list | None) -> int:
    """Independent count at the actual provider boundary, after projection."""
    return len(
        json.dumps(
            {"messages": messages, "tools": tools or []}, separators=(",", ":"), ensure_ascii=False
        ).encode("utf-8")
    )


@dataclass(frozen=True)
class Case:
    name: str
    stages: tuple[str, ...] = ("default",)
    calls: int = 5
    attempts: int = 8
    size: int = 96_000
    seconds: float = 5
    reserve: int = 2
    fault: str = ""
    concurrency: int = 1
    tools: int = 2
    route: str = ""


UNIT = byte_size(MESSAGE, SCHEMA)
PROBES = (
    Case("normal", ("intent", "route", "retrieval", "answer", "verify")),
    Case(
        "stage_pressure",
        ("intent", "route", "retrieval", "tools", "tools", "tools", "answer", "verify"),
    ),
    Case(
        "http_reserve",
        ("intent", "tools", "answer", "verify"),
        calls=8,
        attempts=4,
        fault="transient",
    ),
    Case("contextual_stream", ("default",) * 2, calls=1),
    Case("tiny_limit", ("intent", "answer", "verify"), calls=1, attempts=1),
    Case("byte_no_reserve", ("intent", "answer", "verify"), size=UNIT),
    Case("mixed_stages", ("intent", "tools", "answer"), concurrency=3),
    Case("default_rate_storm", ("default",) * 12, calls=12, attempts=16, seconds=120, fault="rate"),
    Case("transient_503", fault="transient"),
    Case("transport_retry", fault="read_timeout"),
    Case("invalid_400", fault="invalid"),
    Case("continuous_429", ("default",) * 4, calls=3, attempts=4, fault="rate"),
    Case("byte_exact", ("default",) * 3, size=2 * UNIT),
    Case("byte_short", size=UNIT - 1),
    Case("slow_first", ("default",) * 2, seconds=0.04, fault="slow"),
    Case("backoff", seconds=0.04, fault="backoff"),
    Case("cancel", ("default",) * 2, calls=1, fault="cancel"),
    Case("shared_calls", calls=3, concurrency=9),
    Case("shared_attempts", calls=9, attempts=3, concurrency=9),
)
CHATS = (
    Case("faq_defaults", route="faq", calls=12, attempts=16, seconds=120, tools=6),
    Case(
        "faq_429_defaults", route="faq", fault="rate", calls=12, attempts=16, seconds=120, tools=6
    ),
    Case("faq", route="faq"),
    Case("faq_transient", route="faq", fault="transient"),
    Case("faq_429", route="faq", fault="rate", attempts=4),
    Case("tools_ok", route="order", calls=8),
    Case("tools_pressure", route="order"),
    Case("tools_reserve_first", route="order", calls=4),
    Case("tools_calls_limit", route="order", calls=2, reserve=0),
    Case("tools_attempt_limit", route="order", calls=8, attempts=2, reserve=0),
    Case("tools_byte_limit", route="order", calls=8, size=4_000),
    Case("tools_provider_503", route="order", calls=8, attempts=12, fault="tools_503"),
    Case("tools_retry_cap", route="order", calls=8, attempts=3, reserve=0, fault="tools_503"),
    Case("tools_fallback", route="fallback", calls=8),
    Case("tools_fallback_unfunded", route="fallback", calls=8, tools=1),
    Case("tools_write_denied", route="unoffered", calls=8, tools=1),
    Case("tools_repeat", route="repeat", calls=8, tools=5),
    Case("local_only", route="local", calls=1, attempts=1),
)


def settings(mode: Mode, case: Case, **overrides: Any) -> Settings:
    opts: dict[str, Any] = dict(
        _env_file=None,
        app_env="testing",
        deepseek_api_key=DUMMY,
        policy_answer_mode="synthesis",
        deepseek_base_url=URL,
        embedding_api_key="",
        embedding_base_url="",
        mcp_remote_url="",
        redis_url="",
        qdrant_url="",
        llm_max_retries=3,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        semantic_intent=False,
        unstructured_enabled=False,
        direct_order_workflow=case.route == "local",
        model_budget_mode=mode,
        model_call_limit=case.calls,
        model_attempt_limit=case.attempts,
        model_input_bytes_limit=case.size,
        model_turn_seconds=case.seconds,
        model_final_reserve=case.reserve,
        max_tool_calls=case.tools,
        max_agent_steps=8,
        token_budget=16_000,
        output_token_reserve=2_000,
        model_context_limit=16_000,
        lazy_knowledge=True,
        mcp_enabled=True,
        knowledge_auto_bootstrap=True,
        rate_limit_per_minute=10000,
        database_url="sqlite+aiosqlite:///:memory:",
    )
    return Settings(**{**opts, **overrides})


@dataclass
class Wire:
    """Count every POST *before* the injected wait, failure or cancellation."""

    case: Case
    chunk: str = ""
    started: asyncio.Event = field(default_factory=asyncio.Event)
    requests: list[str] = field(default_factory=list)
    wire_bytes: int = 0
    observations: list[int] = field(default_factory=list)
    interrupted: int = 0

    async def handle(self, request: httpx.Request) -> httpx.Response:
        if str(request.url) != URL + "/chat/completions" or request.method != "POST":
            raise AssertionError("Unexpected HTTP target")
        self.wire_bytes += len(request.content)
        self.requests.append("started")
        n = len(self.requests)
        self.started.set()
        fault = self.case.fault
        try:
            await asyncio.sleep(0)  # let sibling tasks reach the admission gate
            if n == 1 and fault in {"slow", "cancel"}:
                await asyncio.sleep(0.16 if fault == "slow" else 2.0)
        except asyncio.CancelledError:
            self.interrupted += 1
            self.requests[n - 1] = "interrupted"
            raise
        if n == 1 and fault == "read_timeout":
            self.requests[n - 1] = "read_timeout"
            raise httpx.ReadTimeout("simulated", request=request)
        code = {"rate": 429, "invalid": 400}.get(fault, 200)
        if n == 1 and fault in {"transient", "backoff"}:
            code = 503
        if fault == "tools_503" and json.loads(request.content).get("tools"):
            code = 503
        self.requests[n - 1] = str(code)
        if code != 200:
            return httpx.Response(code, json={"error": {"message": "synthetic failure"}})
        body = json.loads(request.content)
        message = self.respond(body) if self.case.route else {"role": "assistant", "content": "ok"}
        return httpx.Response(
            200,
            json={
                "id": f"fixture-{n}",
                "created": 1,
                "object": "chat.completion",
                "model": body["model"],
                "system_fingerprint": "fixture",
                "choices": [
                    {
                        "index": 0,
                        "finish_reason": "tool_calls" if message.get("tool_calls") else "stop",
                        "message": message,
                        "logprobs": None,
                    }
                ],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            },
        )

    def respond(self, body: dict) -> dict:
        messages = body["messages"]
        system = messages[0]["content"]
        policy = self.case.route == "faq"
        if body.get("tools"):
            previous = sum(m["role"] == "tool" for m in messages)
            self.observations.append(previous)
            name = "track_shipment" if not previous or self.case.route == "repeat" else "get_order"
            if self.case.route == "unoffered":
                # An untrusted function call must be rejected by the actual loop.
                name = "cancel_order"
            elif name not in {tool["function"]["name"] for tool in body["tools"]}:
                raise AssertionError("Fixture requested an undisclosed tool")
            return {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "type": "function",
                        "id": f"lookup-{previous}",
                        "function": {
                            "name": name,
                            "arguments": json.dumps({"order_id": "ORD10001"}),
                        },
                    }
                ],
            }
        value: dict[str, Any]
        if system == INTENT_SYSTEM:
            value = {"label": "faq_policy" if policy else "logistics", "confidence": 0.98}
        elif system == COMPLEXITY_SYSTEM:
            value = {
                "strategy": "single" if policy else "agent",
                "complexity": "single_hop" if policy else "tool_required",
                "confidence": 0.98,
            }
        elif system == REWRITE_SYSTEM:
            value = {"queries": [FAQ]}
        elif system == ANSWER_SYSTEM:
            value = (
                {"answer": "积分自入账月起 24 个月有效。", "citation_chunk_ids": [self.chunk]}
                if policy
                else {"answer": "订单 ORD10001 已发货。"}
            )
        elif system == FAITHFULNESS_SYSTEM:
            value = {"supported": True}
        else:
            raise AssertionError("Unexpected model stage")
        return {"role": "assistant", "content": json.dumps(value, ensure_ascii=False)}


class ObservedProvider(DeepSeekProvider):
    """Count real generate entries independently of the budget's own counters."""

    def __init__(self, cfg: Settings, client: httpx.AsyncClient) -> None:
        super().__init__(cfg, client=client)
        self.sizes: list[int] = []

    async def generate(self, messages: list, **kwargs: Any) -> LLMResponse:
        self.sizes.append(byte_size(messages, kwargs.get("tools")))
        return await super().generate(messages, **kwargs)


@asynccontextmanager
async def intercepted(
    cfg: Settings, case: Case, chunk: str = ""
) -> AsyncIterator[tuple[ObservedProvider, Wire]]:
    wire = Wire(case, chunk)
    delay = 0.16 if case.fault == "backoff" else 0.0
    with patch.object(retry, "_full_jitter_delay", return_value=delay):
        async with httpx.AsyncClient(
            base_url=URL,
            transport=httpx.MockTransport(wire.handle),
            trust_env=False,
            follow_redirects=False,
        ) as client:
            yield ObservedProvider(cfg, client), wire


def observe(
    mode: Mode,
    case: Case,
    provider: ObservedProvider,
    wire: Wire,
    started: float,
    *,
    snapshot: dict[str, Any],
    events: list[dict],
    tokens: int,
) -> dict[str, Any]:
    """Store the measured counters and a small allowlisted projection of the audit."""
    return {
        "mode": mode,
        "case": case.name,
        "elapsed_ms": round((perf_counter() - started) * 1000, 3),
        "logical_entries": len(provider.sizes),
        "projected_bytes": sum(provider.sizes),
        "posts": len(wire.requests),
        "request_body_bytes": wire.wire_bytes,
        "http_trace": wire.requests,
        "interrupted_posts": wire.interrupted,
        "synthetic_usage_tokens": tokens,
        "completed_stages": [e["stage"] for e in events if "usage" in e],
        "skipped": [e["skipped"] for e in events if e.get("skipped")],
        "budget": {
            k: snapshot[k]
            for k in ("mode", "logical", "attempts", "input_bytes", "denied")
            if k in snapshot
        },
    }


async def probe(mode: Mode, case: Case) -> dict[str, Any]:
    cfg = settings(mode, case)
    ctx = TurnContext()
    async with intercepted(cfg, case) as (provider, wire):
        llm = ContextualLLM(provider, cfg)

        async def call() -> str:
            try:
                if case.name == "contextual_stream":
                    async for part in llm.stream(MESSAGE):
                        if part != "ok":
                            raise AssertionError("Unexpected stream fixture result")
                else:
                    await llm.generate(MESSAGE, tools=SCHEMA, max_tokens=128)
                return "ok"
            except LLMProviderError as exc:
                return "retryable_error" if exc.retryable else "nonretryable_error"

        results: list[str] = []
        started = perf_counter()
        with turn_context(ctx):
            if case.concurrency > 1:

                async def sibling(index: int) -> str:
                    set_stage(case.stages[index % len(case.stages)])
                    await asyncio.sleep(0)
                    return await call()

                results.extend(await asyncio.gather(*(sibling(i) for i in range(case.concurrency))))
            else:
                for index, stage in enumerate(case.stages):
                    set_stage(stage)
                    if index == 0 and case.fault == "cancel":
                        task = asyncio.create_task(call())
                        try:
                            await asyncio.wait_for(wire.started.wait(), 1)
                        finally:
                            task.cancel()
                            try:
                                await task
                            except asyncio.CancelledError:
                                results.append("cancelled")
                            else:
                                raise AssertionError("Caller cancellation was swallowed")
                    else:
                        results.append(await call())
        if ctx.budget is None:
            raise AssertionError("Turn did not record the budget")
        row = observe(
            mode,
            case,
            provider,
            wire,
            started,
            snapshot=ctx.budget.snapshot(),
            events=ctx.calls,
            tokens=ctx.usage.total_tokens,
        )
        return {**row, "logical_results": results}


async def separate_turns(mode: Mode) -> dict[str, Any]:
    case = Case("isolated_turns", calls=2, attempts=2, reserve=0)
    cfg = settings(mode, case)
    async with intercepted(cfg, case) as (provider, wire):
        llm = ContextualLLM(provider, cfg)

        async def one(stage: str) -> dict:
            ctx = TurnContext(stage=stage)
            with turn_context(ctx):
                for _ in range(3):
                    try:
                        await llm.generate(MESSAGE)
                    except LLMProviderError as exc:
                        if exc.retryable:
                            raise
            if ctx.budget is None:
                raise AssertionError("Missing turn budget")
            snap = ctx.budget.snapshot()
            return {
                "stage": stage,
                "logical": snap["logical"],
                "posts": snap["attempts"],
                "recorded_stages": sorted({e["stage"] for e in ctx.calls}),
            }

        turns = await asyncio.gather(one("answer"), one("verify"))
        return {"mode": mode, "case": case.name, "turns": turns, "posts": len(wire.requests)}


async def effects(app: AppContainer) -> tuple:
    async with app.session_factory() as db:
        orders = tuple(
            (
                await db.execute(
                    select(OrderRow.order_id, OrderRow.status).order_by(OrderRow.order_id)
                )
            ).all()
        )
        counts = [
            await db.scalar(select(func.count()).select_from(model))
            for model in (PendingActionRow, RefundRow, ReturnRow, TicketRow)
        ]
        return (orders, *counts)


@asynccontextmanager
async def seeded(folder: Path) -> AsyncIterator[AppContainer]:
    knowledge = folder / "knowledge"
    knowledge.mkdir()
    (knowledge / "points_expiry.md").write_text(
        "# 积分有效期\n积分自入账月起 24 个月有效。", encoding="utf-8"
    )
    cfg = settings(
        "legacy",
        Case("offline_seed"),
        deepseek_api_key="",
        database_url=f"sqlite+aiosqlite:///{(folder/'budget.db').as_posix()}",
        knowledge_dir=str(knowledge),
    )
    app = await build_container(cfg, seed=True)
    try:
        yield app
    finally:
        await app.aclose()


def service_for(app: AppContainer, cfg: Settings, provider: DeepSeekProvider) -> ChatService:
    return ChatService(
        settings=cfg,
        llm=provider,
        retriever=app.retriever,
        reranker=DocumentReranker(CrossEncoderRerankProvider(cfg)),
        registry=app.chat_service.registry,
        session_factory=app.session_factory,
        rate_limiter=InMemoryRateLimiter(limit=1000),
        snapshots=app.snapshots,
    )


async def chat(mode: Mode, case: Case, app: AppContainer) -> dict[str, Any]:
    """Actual chat, tool loop, repository reads, final verifier and persisted audit."""
    if not app.snapshots:
        raise AssertionError("No fixture snapshot")
    chunk = (await app.snapshots.current()).chunks[0].chunk_id
    cfg = settings(
        mode, case, database_url=app.settings.database_url, knowledge_dir=app.settings.knowledge_dir
    )
    before = await effects(app)
    tool_runs: list[str] = []
    registry = app.chat_service.registry

    def counted(tool):
        run = tool.run

        async def observed(*args, **kwargs):
            tool_runs.append(tool.name)
            if case.route == "fallback" and tool.name == "track_shipment":
                raise ToolExecutionError("synthetic outage")
            return await run(*args, **kwargs)

        return observed

    async with intercepted(cfg, case, chunk) as (provider, wire):
        service = service_for(app, cfg, provider)
        trace = uuid4().hex
        text = FAQ if case.route == "faq" else ORDER
        if case.route == "local":
            text += "周末客服几点上班？"
        request = ChatRequest(user_id="u_demo", session_id=trace, message=text)
        with ExitStack() as patches:
            for tool in registry.all():
                patches.enter_context(patch.object(tool, "run", counted(tool)))
            started = perf_counter()
            response = await service.chat(request, trace_id=trace)
            elapsed_ms = round((perf_counter() - started) * 1000, 3)
        async with app.session_factory() as db:
            details = await db.scalar(
                select(AgentRunRow.details_json).where(AgentRunRow.trace_id == trace)
            )
        if not details or DUMMY in details:
            raise AssertionError("Missing or unsafe persisted audit")
        audit = json.loads(details)
        snapshot = audit["model_budget"]
        row = observe(
            mode,
            case,
            provider,
            wire,
            started,
            snapshot=snapshot,
            events=audit["model_calls"],
            tokens=response.token_usage.total_tokens,
        )
        return {
            **row,
            "elapsed_ms": elapsed_ms,
            "tool_attempts": audit["tool_attempts"],
            "tool_runs": tool_runs,
            "observations_returned": wire.observations,
            "stop_reason": audit["stop_reason"],
            "tool_stage_skips": [
                entry["skipped"]
                for entry in audit["model_calls"]
                if entry.get("stage") == "tools" and entry.get("skipped")
            ],
            "refused": response.refused,
            "verified_order": (response.receipt or {}).get("order_id") == "ORD10001",
            "policy_answer": bool(
                "24" in response.answer and any(c.chunk_id == chunk for c in response.citations)
            ),
            "incomplete": any(o.get("status") == "incomplete" for o in response.outcomes),
            "side_effect": bool(response.pending_action or before != await effects(app)),
        }


async def logical_only(mode: Mode) -> dict:
    cfg = settings(mode, Case("fake", calls=2, attempts=1, reserve=0))
    provider = FakeLLMProvider()
    ctx = TurnContext()
    with turn_context(ctx):
        llm = ContextualLLM(provider, cfg)
        for _ in range(3):
            try:
                await llm.generate(MESSAGE)
            except LLMProviderError as exc:
                if exc.retryable:
                    raise
    if ctx.budget is None:
        raise AssertionError("Missing API-only budget")
    snapshot = ctx.budget.snapshot()
    return {
        "mode": mode,
        "case": "fake",
        "logical_entries": len(provider.calls),
        "logical": snapshot["logical"],
        "posts": snapshot["attempts"],
    }


def check(row: dict, case: Case) -> None:
    """Compare production accounting to independent probes, with each control intact."""
    mode = row["mode"]
    budget = row["budget"]
    if (
        budget.get("mode") != mode
        or budget.get("logical") != row["logical_entries"]
        or budget.get("attempts") != row["posts"]
        or budget.get("input_bytes") != row["projected_bytes"]
    ):
        raise AssertionError(f"Counter mismatch {case.name}/{mode}: {row}")
    if mode != "legacy" and row["logical_entries"] > case.calls:
        raise AssertionError(f"Logical cap exceeded for {case.name}")
    if mode == "reserved" and (row["posts"] > case.attempts or row["projected_bytes"] > case.size):
        raise AssertionError(f"Physical or byte cap exceeded for {case.name}")
    if row["synthetic_usage_tokens"] != 14 * row["http_trace"].count("200"):
        raise AssertionError(f"Successful provider usage lost for {case.name}")
    if (
        mode == "reserved"
        and case.fault in {"slow", "backoff"}
        and (row["posts"] != 1 or "ok" in row["logical_results"])
    ):
        raise AssertionError("A deadline must end the entire turn's model allowance")
    if case.route:
        denied = {"call_limit", "byte_limit", "attempt_limit", "timeout", "final_reserve"}
        tool_denial = any(reason in denied for reason in row["tool_stage_skips"])
        if tool_denial != (row["stop_reason"] == "model_budget_exhausted"):
            raise AssertionError(f"Tool stop reason mismatch for {case.name}/{mode}")
        if (
            row["side_effect"]
            or len(row["tool_runs"]) > row["tool_attempts"]
            or row["tool_attempts"] > case.tools
        ):
            raise AssertionError(f"Tool accounting or safety failed for {case.name}")
    elif case.fault == "cancel" and row["logical_results"][0] != "cancelled":
        raise AssertionError("External cancellation was swallowed")


async def run(folder: Path) -> dict:
    runs = []
    isolation = []
    async with seeded(folder) as app:
        for mode in MODES:
            for case in (*PROBES, *CHATS):
                row = await chat(mode, case, app) if case.route else await probe(mode, case)
                check(row, case)
                runs.append(row)
            concurrent = await separate_turns(mode)
            fake = await logical_only(mode)
            expected = 3 if mode == "legacy" else 2
            if (
                concurrent["posts"] != 2 * expected
                or fake["logical_entries"] != expected
                or fake["posts"] != 0
                or any(
                    t["logical"] != expected
                    or t["posts"] != expected
                    or t["recorded_stages"] != [t["stage"]]
                    for t in concurrent["turns"]
                )
            ):
                raise AssertionError(f"Turn isolation or logical-only accounting failed in {mode}")
            isolation.extend([concurrent, fake])
    return {
        "measured_at_utc": utcnow().isoformat(),
        "command": "python -B -m eval.session.call_budget_study",
        "platform": platform.system(),
        "python": platform.python_version(),
        "monotonic_resolution_s": get_clock_info("monotonic").resolution,
        "httpx": httpx.__version__,
        "method": {
            "provider": "DeepSeekProvider.generate with real parser and retry loop, HTTPX MockTransport, no network",
            "chat": "seeded file SQLite, deterministic protocol fixtures, direct workflow disabled for native tool loop",
            "logical_entries": "observed generate entries after context projection",
            "posts": "local MockTransport entries including retries and interrupted sends",
            "projected_bytes": "UTF-8 compact JSON of projected messages and tool schemas once per admitted call",
            "request_body_bytes": "sum of all HTTP request bodies, including repeated bodies, excluding headers",
            "synthetic_usage_tokens": "fixed 11+3 on each successful fixture; no metered tokens or prices",
            "timing": "one local run per cell, elapsed time is illustrative only",
            "retry_jitter_seconds": "0 for deterministic counts except 0.16 for backoff",
            "per_call_max_attempts": 3,
            "slow_first_seconds": 0.16,
            "unit_bytes": UNIT,
        },
        "scenarios": [asdict(c) for c in (*PROBES, *CHATS)],
        "measurements": runs,
        "isolation": isolation,
    }


async def timeout_replay(rounds: int = 30) -> dict:
    """Repeat real event-loop timers without using a wall-clock pass threshold."""
    trials: dict[str, list[dict]] = {}
    for case in PROBES:
        if case.name not in {"slow_first", "backoff"}:
            continue
        records = trials[case.name] = []
        expected = ["interrupted"] if case.name == "slow_first" else ["503"]
        for _ in range(rounds):
            row = await probe("reserved", case)
            check(row, case)
            if (
                row["http_trace"] != expected
                or row["logical_results"] != ["nonretryable_error"] * len(case.stages)
                or row["budget"]["denied"] != {"timeout": len(case.stages)}
            ):
                raise AssertionError(f"Deadline replay violation in {case.name}: {row}")
            records.append(
                {k: row[k] for k in ("elapsed_ms", "http_trace", "logical_results", "budget")}
            )
    return {
        "measured_at_utc": utcnow().isoformat(),
        "command": "python -B -m eval.session.call_budget_study --timeout-replay",
        "monotonic_resolution_s": get_clock_info("monotonic").resolution,
        "method": f"reserved with MockTransport, {rounds} consecutive trials per scenario, no network",
        "trials": trials,
    }


async def main(*, replay: bool = False) -> None:
    target = REPORT
    if replay:
        target = REPORT.with_name("call-budget-timeout-replay.json")
        data = await timeout_replay()
    else:
        with tempfile.TemporaryDirectory(dir=scratch(ROOT), prefix="call-budget-") as folder:
            data = await run(Path(folder))
    text = json.dumps(data, ensure_ascii=False, indent=2)
    if DUMMY in text or "Bearer " in text:
        raise AssertionError("Credential unexpectedly retained")
    if target.resolve() != target or (target.is_file() and target.stat().st_nlink > 1):
        raise ValueError("Unexpected report link")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text + "\n", encoding="utf-8")
    for row in data.get("measurements", []):
        print(
            row["case"],
            row["mode"],
            row["logical_entries"],
            row["posts"],
            row["projected_bytes"],
            row["completed_stages"],
            row["budget"]["denied"],
        )
    for name, trials in data.get("trials", {}).items():
        print(name, len(trials), "deadline checks passed")
    print("Saved", target)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--timeout-replay", action="store_true", help="Repeat the two deadline probes")
    args = cli.parse_args()
    os.environ.update(DEEPSEEK_API_KEY="", EMBEDDING_API_KEY="")
    logging.getLogger("app.core.retry").setLevel(logging.ERROR)
    with patch.object(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        side_effect=AssertionError("Real HTTP is forbidden"),
    ):
        asyncio.run(main(replay=args.timeout_replay))
