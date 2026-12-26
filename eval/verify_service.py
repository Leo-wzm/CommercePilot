"""Offline, seeded integration benchmark. Only run on the isolated verification stack."""

from __future__ import annotations

import asyncio
import json
import os
from statistics import mean
from unittest.mock import patch

from sqlalchemy import select

from app.agents.nodes.intent import IntentClassifier
from app.config.settings import get_settings
from app.core.ids import new_trace_id
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.fake import OfflineLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.repositories.models import AgentRunRow, PendingActionRow, RefundRow, ReturnRow, TicketRow
from app.retrieval.bm25 import BM25Retriever
from app.retrieval.vector import QdrantVectorStore
from app.schemas.chat import ChatRequest
from app.services.container import build_container
from eval.metrics import mrr, precision_at_k, recall_at_k
from eval.runner import E2E_PATH, INTENT_PATH, RAG_PATH, _unique_stems, load_jsonl


async def main() -> None:
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.qdrant_url != "http://qdrant:6333"
        or "@pg:5432/cs" not in str(settings.database_url)
    ):
        raise RuntimeError("Use compose.verify.yaml with ISOLATED_BENCHMARK=1 only")
    app = await build_container(settings)
    try:
        assert isinstance(app.llm, OfflineLLMProvider)
        classifier = IntentClassifier(app.llm)
        intent = load_jsonl(INTENT_PATH)
        wrong = [
            r["id"]
            for r in intent
            if (await classifier.classify(r["query"])).label.value != r["intent"]
        ]
        assert app.snapshots is not None
        snap = await app.snapshots.current()
        bm = BM25Retriever(snap.chunks)
        embedder = app.snapshots.embedder
        rerank = app.chat_service._loop._reranker
        ce = rerank._provider
        if not isinstance(embedder, BgeM3EmbeddingProvider) or not embedder.available:
            raise RuntimeError(
                "Local BGE weights missing. Populate the verification model volume before benchmarking."
            )
        if not isinstance(ce, CrossEncoderRerankProvider) or not ce.available:
            raise RuntimeError(
                "Cross-encoder weights unavailable. Lexical fallback cannot represent reranking."
            )
        if (
            not snap.chunks
            or not isinstance(snap.store, QdrantVectorStore)
            or snap.store.count() != len(snap.chunks)
        ):
            raise RuntimeError("Verification requires a complete, non-empty Qdrant collection.")
        dense_queries = 0
        original = snap.retriever._vector.search

        async def checked(query: str, *, top_k: int):
            nonlocal dense_queries
            rows = await original(query, top_k=top_k)
            if rows:
                dense_queries += 1
            return rows

        with (
            patch.object(snap.retriever, "_cache", None),
            patch.object(snap.retriever._vector, "search", checked),
        ):
            scores: dict[str, list] = {k: [] for k in ("bm25", "hybrid_rerank")}
            for r in load_jsonl(RAG_PATH):
                q = r["query"]
                relevant = set(r["relevant_doc_ids"])
                ranked = await rerank.rerank(q, await snap.retriever.retrieve(q, top_k=8), top_n=5)
                for name, hits in [("bm25", bm.search(q, top_k=5)), ("hybrid_rerank", ranked)]:
                    docs = _unique_stems(hits)
                    scores[name].append(
                        (
                            precision_at_k(relevant, docs, 1),
                            recall_at_k(relevant, docs, 3),
                            mrr(relevant, docs),
                        )
                    )
        if dense_queries != len(scores["bm25"]) or dense_queries == 0:
            raise RuntimeError(
                "Dense branch unavailable for part of this run. No hybrid score published."
            )
        e2e = []
        for r in load_jsonl(E2E_PATH):
            answer = await app.chat_service.chat(
                ChatRequest(message=r["query"], user_id=r["user_id"]), trace_id=new_trace_id()
            )
            ok = answer.refused == r["expect_refused"] and all(
                w in answer.answer for w in r["expect_keywords"]
            )
            e2e.append(
                {
                    "id": r["id"],
                    "pass": ok,
                    "tokens": answer.token_usage.total_tokens,
                    "status": answer.outcomes[0]["status"],
                }
            )
        scenarios = [
            ("ORD10003别取消，查下物流", ["excluded", "completed"]),
            (
                "ORD10003如果没发货就取消，已经发货就帮我查物流，别退款",
                ["pending", "excluded", "skipped"],
            ),
            (
                "ORD10001如果没发货就取消，已经发货就帮我查物流，别退款",
                ["skipped", "excluded", "completed"],
            ),
            ("ORD10002不喜欢，能退吗？", ["blocked"]),
            ("帮我申请退款 ORD10001", ["blocked"]),
            ("ORD10003 退款进度", ["completed"]),
            ("帮我取消 ORD10003 和 ORD10001", ["needs_information"]),
            ("帮我取消 ORD99999", ["needs_information"]),
            ("ORD10003已付款，如果价格低于100就取消", ["needs_information"]),
            ("帮我取消订单 ORD10001", ["blocked"]),
            ("转人工", ["registered"]),
        ]
        business = []
        async with app.session_factory() as db:
            before = [len((await db.scalars(select(cls))).all()) for cls in (RefundRow, ReturnRow)]
        for i, (q, expected) in enumerate(scenarios):
            req = ChatRequest(message=q, user_id="u_demo", idempotency_key=new_trace_id())
            res = await app.chat_service.chat(req, trace_id=new_trace_id())
            replay = await app.chat_service.chat(req, trace_id=new_trace_id())
            async with app.session_factory() as db:
                trace = await db.scalar(
                    select(AgentRunRow).where(AgentRunRow.trace_id == res.trace_id)
                )
                observed = [x["status"] for x in json.loads(trace.details_json)["outcomes"]]
                ok = (
                    observed == expected
                    and bool(res.pending_action) == ("pending" in expected)
                    and res.session_id == replay.session_id
                    and replay.trace_id == res.trace_id
                )
                if res.pending_action:
                    card = await db.get(PendingActionRow, res.pending_action.action_id)
                    ok = (
                        ok
                        and card.status == "pending"
                        and json.loads(card.arguments_json)["order_id"] == "ORD10003"
                    )
                if "registered" in expected:
                    ok = (
                        ok
                        and res.receipt is not None
                        and bool(await db.get(TicketRow, res.receipt["ticket_id"]))
                    )
            business.append({"id": i + 1, "pass": ok, "expected": expected, "observed": observed})
        async with app.session_factory() as db:
            after = [len((await db.scalars(select(cls))).all()) for cls in (RefundRow, ReturnRow)]
        print(
            "BENCHMARK="
            + json.dumps(
                {
                    "intent": {"n": len(intent), "errors": wrong},
                    "chunks": len(snap.chunks),
                    "backends": {
                        "dense": embedder.backend,
                        "reranker": ce.backend,
                        "real_dense_queries": dense_queries,
                    },
                    "retrieval": {
                        k: {
                            "n": len(v),
                            **dict(
                                zip(
                                    ["p1", "r3", "mrr"],
                                    (round(mean(x), 5) for x in zip(*v, strict=True)),
                                    strict=True,
                                )
                            ),
                        }
                        for k, v in scores.items()
                    },
                    "e2e": e2e,
                    "business": business,
                    "extra_applications": [a - b for a, b in zip(after, before, strict=True)],
                }
            )
        )
        if wrong or not e2e or not all(t["pass"] for t in e2e + business) or after != before:
            raise RuntimeError("Service acceptance failed. Review BENCHMARK before proceeding.")
    finally:
        await app.aclose()


if __name__ == "__main__":
    asyncio.run(main())
