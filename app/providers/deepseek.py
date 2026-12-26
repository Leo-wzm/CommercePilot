"""DeepSeek chat-completion provider."""

from __future__ import annotations

import json
import logging
from collections.abc import AsyncIterator
from typing import Any

import httpx

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.core.model_budget import claim_attempt
from app.core.retry import is_retryable_status, with_exponential_backoff
from app.providers.base import LLMResponse, ToolCall
from app.schemas.common import TokenUsage

logger = logging.getLogger(__name__)


class DeepSeekProvider:
    """OpenAI-compatible DeepSeek chat completions client.

    Timeouts are split so a hung connect does not block a worker forever.
    400/401/403 are not retried.
    """

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self._settings = settings
        self._owns_client = client is None
        self._client = client or httpx.AsyncClient(
            base_url=settings.deepseek_base_url.rstrip("/"),
            timeout=httpx.Timeout(
                connect=3.0,
                read=settings.llm_timeout_seconds,
                write=10.0,
                pool=5.0,
            ),
        )

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    async def ping(self) -> bool:
        """Do not call chat completions here — readiness must stay cheap."""
        return bool(self._settings.deepseek_api_key.get_secret_value())

    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        api_key = self._settings.deepseek_api_key.get_secret_value()
        if not api_key:
            raise LLMProviderError("DeepSeek API key is not configured")

        payload: dict[str, object] = {
            "model": self._settings.deepseek_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            # Structured routing/tool nodes use small output budgets. The API's
            # default thinking mode can consume them before producing an answer.
            "thinking": {"type": "disabled"},
        }
        if response_format is not None:
            payload["response_format"] = response_format
        if tools:
            payload["tools"] = tools
            payload["tool_choice"] = "auto"

        async def _call() -> LLMResponse:
            claim_attempt()
            try:
                response = await self._client.post(
                    "/chat/completions",
                    headers={"Authorization": f"Bearer {api_key}"},
                    json=payload,
                )
            except httpx.TimeoutException as exc:
                raise LLMProviderError("DeepSeek request timed out", timeout=True) from exc
            except httpx.HTTPError as exc:
                raise LLMProviderError("DeepSeek transport error") from exc

            if response.status_code in {400, 401, 403, 404, 422}:
                raise LLMProviderError(
                    f"DeepSeek HTTP {response.status_code}",
                    retryable=False,
                )
            if response.status_code == 429:
                raise LLMProviderError("DeepSeek rate limited", rate_limited=True)
            if is_retryable_status(response.status_code):
                raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
            if response.status_code >= 400:
                raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")

            try:
                body = response.json()
                choice = body["choices"][0]
                if choice.get("finish_reason") == "length":
                    raise LLMProviderError(
                        "DeepSeek response exceeded the output token budget", retryable=False
                    )
                message = choice["message"]
                content = message.get("content")
                reasoning = message.get("reasoning_content")
                if (content is not None and not isinstance(content, str)) or (
                    reasoning is not None and not isinstance(reasoning, str)
                ):
                    raise ValueError("invalid content")
                tool_calls = [
                    ToolCall(
                        id=call["id"],
                        name=call["function"]["name"],
                        arguments=call["function"]["arguments"],
                    )
                    for call in message.get("tool_calls") or []
                ]
                if any(
                    not isinstance(call.id, str)
                    or not call.id
                    or not isinstance(call.name, str)
                    or not call.name
                    or not isinstance(call.arguments, str)
                    for call in tool_calls
                ) or len({call.id for call in tool_calls}) != len(tool_calls):
                    raise ValueError("invalid tool calls")
                usage_raw = body.get("usage") or {}
                usage = TokenUsage(
                    prompt_tokens=int(usage_raw.get("prompt_tokens") or 0),
                    completion_tokens=int(usage_raw.get("completion_tokens") or 0),
                    total_tokens=int(usage_raw.get("total_tokens") or 0),
                )
            except (AttributeError, KeyError, IndexError, TypeError, ValueError) as exc:
                raise LLMProviderError("DeepSeek response has invalid message") from exc
            return LLMResponse(
                content=content or "",
                usage=usage,
                model=self._settings.deepseek_model,
                tool_calls=tool_calls,
                reasoning_content=reasoning,
            )

        return await with_exponential_backoff(
            _call,
            max_attempts=self._settings.llm_max_retries,
            operation_name="deepseek.generate",
        )

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        api_key = self._settings.deepseek_api_key.get_secret_value()
        if not api_key:
            raise LLMProviderError("DeepSeek API key is not configured")

        payload: dict[str, object] = {
            "model": self._settings.deepseek_model,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "stream": True,
            "thinking": {"type": "disabled"},
        }
        if response_format is not None:
            payload["response_format"] = response_format

        try:
            claim_attempt()
            async with self._client.stream(
                "POST",
                "/chat/completions",
                headers={"Authorization": f"Bearer {api_key}"},
                json=payload,
            ) as response:
                if response.status_code in {400, 401, 403, 404, 422}:
                    raise LLMProviderError(
                        f"DeepSeek HTTP {response.status_code}",
                        retryable=False,
                    )
                if response.status_code == 429:
                    raise LLMProviderError("DeepSeek rate limited", rate_limited=True)
                if is_retryable_status(response.status_code):
                    raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
                if response.status_code >= 400:
                    raise LLMProviderError(f"DeepSeek HTTP {response.status_code}")
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if not data or data == "[DONE]":
                        continue
                    try:
                        chunk = json.loads(data)
                        choice = chunk["choices"][0]
                        if choice.get("finish_reason") == "length":
                            raise LLMProviderError(
                                "DeepSeek response exceeded the output token budget",
                                retryable=False,
                            )
                        delta = choice.get("delta", {}).get("content") or ""
                    except (json.JSONDecodeError, KeyError, IndexError, TypeError):
                        continue
                    if delta:
                        yield delta
        except httpx.TimeoutException as exc:
            raise LLMProviderError("DeepSeek stream timed out", timeout=True) from exc
        except httpx.HTTPError as exc:
            raise LLMProviderError("DeepSeek stream transport error") from exc
