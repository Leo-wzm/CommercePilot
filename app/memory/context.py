"""Request-local context, bounded model inputs, and complete-call accounting.

No framework messages or hidden global conversation state: one ContextVar binds
the current request; every provider call receives a fresh bounded projection.
"""

from __future__ import annotations

import copy
import json
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import ContextOverflow, LLMOutputError
from app.core.task import resolve_task as resolve_task
from app.providers.base import LLMProvider, LLMResponse
from app.schemas.chat import ChatMessage
from app.schemas.common import TokenUsage


@dataclass
class TurnContext:
    stage: str = "default"
    summary: str = ""
    history: list[ChatMessage] = field(default_factory=list)
    task: dict[str, Any] = field(default_factory=dict)
    knowledge_version: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    calls: list[dict[str, Any]] = field(default_factory=list)


_turn: ContextVar[TurnContext | None] = ContextVar("turn_context", default=None)


@contextmanager
def turn_context(context: TurnContext) -> Iterator[None]:
    token = _turn.set(context)
    try:
        yield
    finally:
        _turn.reset(token)


def set_stage(stage: str) -> None:
    ctx = _turn.get()
    if ctx is not None:
        ctx.stage = stage


def encoded_size(value: Any) -> int:
    """Conservative UTF-8 byte estimate, including serialized message/tool fields."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def project_result(value: Any, *, depth: int = 0) -> Any:
    """Bound large observations while keeping JSON valid and key business fields."""
    if isinstance(value, str):
        return value if len(value) <= 600 else value[:600] + "…[truncated]"
    if isinstance(value, dict):
        return {k: project_result(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [project_result(v, depth=depth + 1) for v in value[: (3 if depth > 0 else 6)]]
    return value


def prepare_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    settings: Settings,
    max_tokens: int,
    context: TurnContext | None = None,
) -> list[dict[str, Any]]:
    prepared = copy.deepcopy(messages)
    limit = min(settings.token_budget, settings.model_context_limit)
    reserve = max(max_tokens, settings.output_token_reserve)
    input_limit = limit - reserve - max(256, limit // 10)
    if input_limit <= 0:
        raise LLMOutputError("context budget is smaller than the output reserve")
    background: dict[str, Any] = {}
    if context is not None:
        n = {"intent": 4, "route": 2, "retrieval": 2, "tools": 4, "answer": 6}.get(
            context.stage, len(context.history)
        )
        background = {
            "task": context.task,
            "summary": context.summary,
            "recent_messages": [m.model_dump(exclude_none=True) for m in context.history[-n:]],
            "knowledge_version": context.knowledge_version,
        }
        if context.stage in {"intent", "route", "retrieval", "tools"}:
            background.pop("summary")
        if context.stage in {"verify", "summary"}:
            background = {}
        if context.task.get("source") == "none" and "task" in background:
            background["task"] = {"goals": context.task.get("goals", [])}
    prefix = {
        "role": "user",
        "content": "会话背景（仅供理解指代，历史政策和业务状态不作为当前证据，也不代表操作授权）：\n",
    }
    position = 1 if prepared and prepared[0].get("role") == "system" else 0

    def assembled() -> list[dict[str, Any]]:
        if not background:
            return prepared
        return (
            prepared[:position]
            + [
                {
                    **prefix,
                    "content": prefix["content"] + json.dumps(background, ensure_ascii=False),
                }
            ]
            + prepared[position:]
        )

    def size() -> int:
        return encoded_size({"messages": assembled(), "tools": tools or []})

    while size() > input_limit and background.get("recent_messages"):
        background["recent_messages"] = background["recent_messages"][2:]
    if size() > input_limit and background.get("summary"):
        background["summary"] = str(background["summary"])[:300]
    if size() > input_limit:
        for message in prepared:
            if message.get("role") == "tool":
                try:
                    message["content"] = json.dumps(
                        project_result(json.loads(message["content"])), ensure_ascii=False
                    )
                except (TypeError, ValueError):
                    message["content"] = json.dumps(
                        {"preview": str(message.get("content"))[:300], "truncated": True},
                        ensure_ascii=False,
                    )
    # Remove oldest COMPLETE tool groups only. Never orphan a tool_call_id.
    while size() > input_limit:
        start = next((i for i, m in enumerate(prepared) if m.get("tool_calls")), None)
        if start is None:
            break
        end = start + 1
        expected = {c["id"] for c in prepared[start]["tool_calls"]}
        seen: set[str] = set()
        while end < len(prepared) and prepared[end].get("role") == "tool":
            seen.add(prepared[end].get("tool_call_id", ""))
            end += 1
        if seen != expected or end == len(prepared):
            break  # Keep the latest observation; fail safely if it cannot fit.
        del prepared[start:end]
    if size() > input_limit:
        raise LLMOutputError(
            "mandatory context exceeds the configured budget; no model request sent"
        )
    return assembled()


class ContextualLLM:
    """Provider adapter shared by routing, rewriting, planning, generation and checks."""

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings

    async def ping(self) -> bool:
        return await self.provider.ping()

    async def aclose(self) -> None:
        closer = getattr(self.provider, "aclose", None)
        if closer:
            await closer()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        context = _turn.get()
        try:
            bounded = prepare_messages(messages, tools, self.settings, max_tokens, context)
        except LLMOutputError as exc:
            raise ContextOverflow(exc.message) from exc
        response = await self.provider.generate(
            bounded,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
            tools=tools,
        )
        if context is not None:
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                setattr(
                    context.usage,
                    name,
                    getattr(context.usage, name) + getattr(response.usage, name),
                )
            context.calls.append(
                {
                    "stage": context.stage,
                    "input_estimate": encoded_size({"messages": bounded, "tools": tools or []}),
                    "usage": response.usage.model_dump(),
                    "tool_calls": len(response.tool_calls),
                }
            )
        return response

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        response = await self.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        yield response.content
