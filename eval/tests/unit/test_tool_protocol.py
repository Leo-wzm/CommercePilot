import json

import httpx
import pytest

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.memory.context import ContextualLLM, TurnContext, turn_context
from app.providers.deepseek import DeepSeekProvider


@pytest.mark.asyncio
async def test_provider_roundtrip_preserves_tool_ids_and_reasoning_and_accounts_usage():
    sent = []

    def handle(request):
        body = json.loads(request.content)
        sent.append(body)
        message = (
            {
                "content": None,
                "reasoning_content": "opaque provider reasoning",
                "tool_calls": [
                    {
                        "id": "native_123",
                        "type": "function",
                        "function": {"name": "get_order", "arguments": '{"order_id":"ORD10003"}'},
                    }
                ],
            }
            if len(sent) == 1
            else {"content": "done"}
        )
        return httpx.Response(
            200,
            json={
                "choices": [{"message": message}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 5, "total_tokens": 25},
            },
        )

    settings = Settings(_env_file=None, deepseek_api_key="test", llm_max_retries=1)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://model.test"
    ) as client:
        model = ContextualLLM(DeepSeekProvider(settings, client), settings)
        context = TurnContext(summary="订单是 ORD10003")
        with turn_context(context):
            result = await model.generate(
                [{"role": "user", "content": "查订单"}],
                tools=[
                    {
                        "type": "function",
                        "function": {"name": "get_order", "parameters": {"type": "object"}},
                    }
                ],
            )
            await model.generate(
                [
                    {"role": "user", "content": "查订单"},
                    result.as_message(),
                    {
                        "role": "tool",
                        "tool_call_id": result.tool_calls[0].id,
                        "content": '{"status":"paid"}',
                    },
                ]
            )
    assistant = next(m for m in sent[1]["messages"] if m["role"] == "assistant")
    assert assistant["reasoning_content"] == "opaque provider reasoning"
    assert assistant["tool_calls"][0]["id"] == "native_123"
    assert sent[1]["messages"][-1]["tool_call_id"] == "native_123"
    assert context.usage.total_tokens == 50
    assert all(payload["thinking"] == {"type": "disabled"} for payload in sent)


@pytest.mark.asyncio
async def test_truncated_tool_call_is_rejected_without_retry():
    calls = []

    def handle(request):
        calls.append(request)
        return httpx.Response(
            200,
            json={
                "choices": [
                    {
                        "finish_reason": "length",
                        "message": {
                            "content": None,
                            "tool_calls": [
                                {
                                    "id": "partial",
                                    "type": "function",
                                    "function": {
                                        "name": "cancel_order",
                                        "arguments": '{"order_id":',
                                    },
                                }
                            ],
                        },
                    }
                ],
            },
        )

    settings = Settings(_env_file=None, deepseek_api_key="test", llm_max_retries=3)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://model.test"
    ) as client:
        with pytest.raises(LLMProviderError, match="output token budget"):
            await DeepSeekProvider(settings, client).generate(
                [{"role": "user", "content": "cancel"}]
            )
    assert len(calls) == 1


@pytest.mark.asyncio
async def test_stream_disables_thinking_and_reports_truncation():
    def handle(request):
        assert json.loads(request.content)["thinking"] == {"type": "disabled"}
        return httpx.Response(
            200,
            text='data: {"choices":[{"delta":{},"finish_reason":"length"}]}\n\n',
            headers={"content-type": "text/event-stream"},
        )

    settings = Settings(_env_file=None, deepseek_api_key="test", llm_max_retries=1)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://model.test"
    ) as client:
        with pytest.raises(LLMProviderError, match="output token budget"):
            _ = [
                part
                async for part in DeepSeekProvider(settings, client).stream(
                    [{"role": "user", "content": "hello"}]
                )
            ]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "body",
    [
        b"not json",
        b'{"choices": []}',
        b'{"choices": [{"message": {"content": 5}}]}',
        b'{"choices": [{"message": {"content": "ok"}}], "usage": {"total_tokens": "invalid"}}',
    ],
)
async def test_malformed_upstream_is_a_provider_error(body):
    settings = Settings(_env_file=None, deepseek_api_key="test", llm_max_retries=1)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: httpx.Response(200, content=body)),
        base_url="https://model.test",
    ) as client:
        with pytest.raises(LLMProviderError, match="invalid message"):
            await DeepSeekProvider(settings, client).generate([{"role": "user", "content": "hi"}])
