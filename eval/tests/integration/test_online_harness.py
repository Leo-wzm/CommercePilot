import asyncio
import json

import httpx
import pytest
from pydantic import SecretStr
from sqlalchemy import select

from app.core.constants import PROMPT_VERSION_INTENT
from app.providers.deepseek import DeepSeekProvider
from app.repositories.models import OrderRow, PendingActionRow
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService


@pytest.mark.asyncio
async def test_full_online_protocol_routes_observes_generates_and_checks(backend):
    """Real provider adapter and business tools; only the remote LLM is scripted."""
    decisions = [
        {
            "content": json.dumps(
                {
                    "label": "logistics",
                    "confidence": 1,
                    "rationale": "test",
                    "prompt_version": PROMPT_VERSION_INTENT,
                }
            )
        },
        {
            "content": json.dumps(
                {
                    "strategy": "agent",
                    "complexity": "tool_required",
                    "confidence": 1,
                    "rationale": "test",
                }
            )
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "order",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": '{"order_id":"ORD10001"}'},
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "shipment",
                    "type": "function",
                    "function": {"name": "track_shipment", "arguments": '{"order_id":"ORD10001"}'},
                }
            ],
        },
        {"content": "已获得所需结果"},
        {
            "content": json.dumps(
                {
                    "answer": "订单 ORD10001 已发货，物流信息已查询。",
                    "citation_chunk_ids": [],
                    "refused": False,
                }
            )
        },
        {
            "content": json.dumps(
                {"supported": True, "hallucinated_spans": [], "rationale": "tool results"}
            )
        },
    ]
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if len(requests) == 4:
            assert payload["messages"][-1]["role"] == "tool"
            assert payload["messages"][-1]["tool_call_id"] == "order"
            assert json.loads(payload["messages"][-1]["content"])["output"]["status"] == "shipped"
        return httpx.Response(
            200, json={"choices": [{"message": decisions.pop(0)}], "usage": {"total_tokens": 10}}
        )

    settings = backend.settings.model_copy(
        update={
            "deepseek_api_key": SecretStr("test-key"),
            "llm_max_retries": 1,
            "direct_order_workflow": False,
        }
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://model.test"
    ) as client:
        service = ChatService(
            settings=settings,
            llm=DeepSeekProvider(settings, client),
            retriever=backend.retriever,
            reranker=backend.chat_service._loop._reranker,
            session_factory=backend.session_factory,
            rate_limiter=backend.chat_service._rate_limiter,
            registry=backend.chat_service.registry,
            snapshots=backend.snapshots,
        )
        response = await service.chat(
            ChatRequest(message="查订单 ORD10001 的物流", user_id="u_demo"), trace_id="online"
        )
    assert not decisions
    assert "已发货" in response.answer
    assert response.token_usage.total_tokens == 70
    assert len(requests) == 7


@pytest.mark.asyncio
async def test_online_followup_proposes_before_confirming_write(backend):
    first = await backend.chat_service.chat(
        ChatRequest(message="查订单 ORD10003", user_id="u_demo"), trace_id="lookup"
    )
    decisions = [
        {
            "content": json.dumps(
                {
                    "label": "cancel_order",
                    "confidence": 1,
                    "rationale": "followup",
                    "prompt_version": PROMPT_VERSION_INTENT,
                }
            )
        },
        {
            "content": json.dumps(
                {
                    "strategy": "agent",
                    "complexity": "tool_required",
                    "confidence": 1,
                    "rationale": "cancel",
                }
            )
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "read",
                    "type": "function",
                    "function": {"name": "get_order", "arguments": '{"order_id":"ORD10003"}'},
                }
            ],
        },
        {
            "content": None,
            "tool_calls": [
                {
                    "id": "propose",
                    "type": "function",
                    "function": {"name": "cancel_order", "arguments": '{"order_id":"ORD10003"}'},
                }
            ],
        },
    ]
    requests = []

    def handle(request):
        payload = json.loads(request.content)
        requests.append(payload)
        if "tools" in payload:
            write = next(
                t["function"] for t in payload["tools"] if t["function"]["name"] == "cancel_order"
            )
            assert "只创建待确认提案" in write["description"]
            assert "ORD10003" in payload["messages"][2]["content"]
        return httpx.Response(200, json={"choices": [{"message": decisions.pop(0)}]})

    settings = backend.settings.model_copy(
        update={
            "deepseek_api_key": SecretStr("test-key"),
            "llm_max_retries": 1,
            "direct_order_workflow": False,
        }
    )
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(handle), base_url="https://model.test"
    ) as client:
        service = ChatService(
            settings=settings,
            llm=DeepSeekProvider(settings, client),
            retriever=backend.retriever,
            reranker=backend.chat_service._loop._reranker,
            session_factory=backend.session_factory,
            rate_limiter=backend.chat_service._rate_limiter,
            registry=backend.chat_service.registry,
            snapshots=backend.snapshots,
        )
        proposal = await service.chat(
            ChatRequest(message="那帮我取消这单", user_id="u_demo", session_id=first.session_id),
            trace_id="propose",
        )
        assert proposal.pending_action is not None
        assert proposal.pending_action.arguments == {"order_id": "ORD10003"}
        async with backend.session_factory() as db:
            assert (await db.get(OrderRow, "ORD10003")).status == "paid"
            pending = await db.scalar(
                select(PendingActionRow).where(
                    PendingActionRow.action_id == proposal.pending_action.action_id
                )
            )
            assert pending is not None and pending.status == "pending"
        confirmed = await service.chat(
            ChatRequest(
                message="确认执行",
                user_id="u_demo",
                session_id=first.session_id,
                confirm_action_id=proposal.pending_action.action_id,
            ),
            trace_id="confirm",
        )
        assert "已取消" in confirmed.answer
        assert not decisions and len(requests) == 4


@pytest.mark.asyncio
async def test_sse_close_cancels_worker_without_hanging(backend, monkeypatch):
    stopped = asyncio.Event()

    async def slow_stream(state):
        try:
            yield {"apply_guardrail": {}}
            await asyncio.Event().wait()
        finally:
            stopped.set()

    monkeypatch.setattr(backend.chat_service._loop, "stream", slow_stream)
    stream = backend.chat_service.stream(
        ChatRequest(message="你好", user_id="u_demo"), trace_id="cancel"
    )
    assert (await anext(stream))["event"] == "started"
    assert (await anext(stream))["event"] == "node"
    await asyncio.wait_for(stream.aclose(), timeout=2)
    assert stopped.is_set()
