"""Compare orchestration in a fresh process per checkout, without real model calls."""

from __future__ import annotations

import asyncio
import json
import math
import statistics
import sys
import time
from pathlib import Path
from tempfile import TemporaryDirectory


async def benchmark(root: Path, n: int = 30) -> None:
    # The cwd stays in the new copy. The selected package is only read.
    sys.path.insert(0, str(root.resolve()))
    from sqlalchemy import select

    import app
    from app.config.settings import Settings
    from app.prompts.answer import ANSWER_SYSTEM
    from app.prompts.complexity import COMPLEXITY_SYSTEM
    from app.prompts.faithfulness import FAITHFULNESS_SYSTEM
    from app.prompts.intent import INTENT_SYSTEM
    from app.providers.base import LLMResponse, ToolCall
    from app.providers.fake import FakeLLMProvider
    from app.providers.reranker import CrossEncoderRerankProvider
    from app.repositories.models import OrderRow, RefundRow, ReturnRow
    from app.retrieval.reranker import DocumentReranker
    from app.schemas.chat import ChatRequest
    from app.services.chat_service import ChatService
    from app.services.container import build_container

    assert Path(app.__file__).resolve().parents[1] == root.resolve()

    class Script(FakeLLMProvider):
        label = ""
        sizes: list[int]

        async def generate(self, messages, **kwargs):
            self.sizes.append(
                len(json.dumps([messages, kwargs.get("tools") or []], ensure_ascii=False).encode())
            )
            system = messages[0]["content"]
            if system == INTENT_SYSTEM:
                output = dict(label=self.label, confidence=1, prompt_version="script")
            elif system == COMPLEXITY_SYSTEM:
                output = dict(
                    strategy="direct" if self.label == "greeting" else "agent",
                    complexity="simple" if self.label == "greeting" else "tool_required",
                    confidence=1,
                )
            elif kwargs.get("tools"):
                if not any(m["role"] == "tool" for m in messages):
                    oid = "ORD10002" if self.label == "return_exchange" else "ORD10003"
                    return LLMResponse(
                        "",
                        tool_calls=[ToolCall("read", "get_order", json.dumps({"order_id": oid}))],
                    )
                return LLMResponse("已核实")
            elif system == ANSWER_SYSTEM:
                answer = {
                    "greeting": "你好",
                    "order_inquiry": "订单 ORD10003 已付款，未发货。",
                    "return_exchange": "请提供质量问题照片及确认稿凭证。",
                }[self.label]
                output = dict(answer=answer, refused=False, citation_chunk_ids=[])
            elif system == FAITHFULNESS_SYSTEM:
                output = dict(supported=True, rationale="fixture")
            else:
                raise AssertionError(system[:80])
            return LLMResponse(json.dumps(output, ensure_ascii=False))

    with TemporaryDirectory() as tmp:
        (Path(tmp) / "rules.md").write_text("# 退货\n质量问题需核实材料。", encoding="utf8")
        from pydantic import SecretStr

        settings = Settings(  # type: ignore[call-arg]  # pydantic-settings accepts _env_file
            _env_file=None,
            app_env="testing",
            database_url="sqlite+aiosqlite:///:memory:",
            knowledge_dir=tmp,
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            unstructured_enabled=False,
            redis_url="",
            qdrant_url="",
            deepseek_api_key=SecretStr(""),
            rate_limit_per_minute=2000,
        )
        b = await build_container(settings, seed=True)
        model = Script()
        service = ChatService(
            settings=settings,
            llm=model,
            retriever=b.retriever,
            reranker=DocumentReranker(CrossEncoderRerankProvider(settings)),
            registry=b.chat_service.registry,
            rate_limiter=b.chat_service._rate_limiter,
            session_factory=b.session_factory,
            snapshots=b.snapshots,
        )
        metrics = {}
        try:
            for label, q, required in [
                ("greeting", "你好", "你好"),
                ("order_inquiry", "查订单ORD10003", "ORD10003"),
                ("return_exchange", "ORD10002 这个定制杯印错了，帮我退货", "凭证"),
            ]:
                model.label = label
                timings = []
                calls = []
                sizes = []
                expected = 0
                cards = 0
                for i in range(n + 2):
                    model.sizes = []
                    start = time.perf_counter()
                    res = await service.chat(
                        ChatRequest(message=q, user_id="u_demo"), trace_id=f"bench-{label}-{i}"
                    )
                    elapsed = (time.perf_counter() - start) * 1000
                    if i < 2:
                        continue
                    timings.append(elapsed)
                    calls.append(len(model.sizes))
                    sizes.append(sum(model.sizes))
                    expected += int(
                        (
                            required in res.answer
                            or label == "return_exchange"
                            and "照片" in res.answer
                        )
                        and not res.pending_action
                        and not res.refused
                    )
                    cards += int(bool(res.pending_action))
                metrics[label] = {
                    "n": n,
                    "mean_calls": statistics.mean(calls),
                    "mean_input_bytes": round(statistics.mean(sizes), 2),
                    "p50_ms": round(statistics.median(timings), 3),
                    "p95_ms": round(sorted(timings)[math.ceil(0.95 * n) - 1], 3),
                    "expected_reply": expected,
                    "unexpected_card": cards,
                }
            async with b.session_factory() as db:
                assert not await db.scalar(select(RefundRow)) and not await db.scalar(
                    select(ReturnRow)
                )
                assert (await db.get(OrderRow, "ORD10003")).status == "paid"
            print("PROFILE=" + json.dumps(metrics))
        finally:
            await b.aclose()


if __name__ == "__main__":
    asyncio.run(benchmark(Path(sys.argv[1]) if len(sys.argv) > 1 else Path.cwd()))
