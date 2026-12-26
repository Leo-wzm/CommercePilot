"""The 65-query generation comparison, retaining disjoint evidence and keyword checks."""

from __future__ import annotations

import asyncio
from pathlib import Path

from app.agents.nodes.faithfulness import self_correct_answer
from app.config.settings import Settings
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.guardrails.hallucination import FaithfulnessChecker
from app.providers.deepseek import DeepSeekProvider
from app.providers.embeddings import BgeM3EmbeddingProvider, build_embedding_provider
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.ingest import ingest_to_memory
from app.retrieval.vector import VectorRetriever
from eval.acceptance.meter import case
from eval.answers.section_scores import paired
from eval.runner import RAG_PATH, _generate_answer, _keyword_hit, load_jsonl

ARMS = ("naive", "rag", "checked")


def summary(rows: list[dict]) -> dict:
    def results(name: str) -> dict:
        items = [r[name] for r in rows]
        usable = [r for r in items if r["supported"] is not None]
        return {
            "n": len(items),
            "available": len(usable),
            "supported": sum(x["supported"] for x in usable),
            "unsupported": sum(not x["supported"] for x in usable),
            "unavailable": len(items) - len(usable),
            "keywords": sum(x["keyword"] for x in items),
            "both": sum(x["keyword"] and x["supported"] is True for x in items),
        }

    def flags(name: str) -> dict:
        return {r["id"]: r[name]["supported"] is True for r in rows}

    return {
        **{name: results(name) for name in ARMS},
        "naive_to_rag": paired(flags("naive"), flags("rag")),
        "rag_to_checked": paired(flags("rag"), flags("checked")),
    }


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    source = load_jsonl(RAG_PATH)
    embedder = build_embedding_provider(cfg)
    if cfg.local_embedding_force and not isinstance(embedder, BgeM3EmbeddingProvider):
        raise RuntimeError("BGE unavailable")
    bm25, store, _ = await ingest_to_memory(
        str(RAG_PATH.parents[2] / "knowledge"), embedder, settings=cfg
    )
    index = HybridRetriever(bm25, VectorRetriever(store, embedder), rrf_k=60)
    checker = FaithfulnessChecker(provider)
    if len(source) != 65 or any(not r.get("gold_answer_contains") for r in source):
        raise ValueError("Unexpected generation set")

    # Preserve runner.py's five fused chunks and identical evidence in both judges.
    async def one(row: dict) -> dict:
        query = row["query"]
        chunks = await index.retrieve(query, top_k=5)
        evidence = "\n\n".join(f"[{c.chunk_id}] {c.content}" for c in chunks) or "(无检索结果)"
        result: dict = {"id": row["id"], "evidence": [c.chunk_id for c in chunks]}
        for arm in ("naive", "rag"):
            with case("generation", f"{row['id']}-{arm}"):
                try:
                    answer = await _generate_answer(
                        provider, query, evidence if arm == "rag" else "(无检索结果)"
                    )
                except (LLMOutputError, LLMProviderError):
                    result[arm] = {"supported": None, "keyword": False, "invalid": True}
                    if arm == "rag":
                        result["checked"] = result["rag"].copy()
                    continue
                judged = await checker.check(
                    query=query, answer=answer, chunks=chunks, tool_results_text=""
                )
                for target in [arm, "checked"] if arm == "rag" else [arm]:
                    if (
                        target == "checked"
                        and not judged.supported
                        and judged.rationale != "checker_unavailable"
                    ):
                        answer, judged, _ = await self_correct_answer(
                            llm=provider,
                            checker=checker,
                            query=query,
                            answer=answer,
                            chunks=chunks,
                            tool_results_text="",
                            first_result=judged,
                        )
                    result[target] = {
                        "supported": None
                        if judged.rationale == "checker_unavailable"
                        else judged.supported,
                        "keyword": _keyword_hit(answer, row["gold_answer_contains"]),
                        "answer": answer,
                    }
        return result

    async with asyncio.TaskGroup() as tg:
        jobs = [tg.create_task(one(r)) for r in source]
    rows = [j.result() for j in jobs]
    return {"summary": summary(rows), "backend": type(embedder).__name__, "rows": rows}
