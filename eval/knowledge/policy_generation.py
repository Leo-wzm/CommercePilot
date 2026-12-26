"""Frozen retrieval, offline generation and counterfactual judge audits.

Use "prepare" with compose.verify.yaml, and "judge"/"generate" with an offline
Qwen container. Results are comparisons on policy components without account data.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import AnswerPayload, generate_node
from app.agents.nodes.retrieval import retrieval_node
from app.config.settings import Settings, get_settings
from app.core.enums import IntentLabel, RetrievalStrategy
from app.core.exceptions import LLMOutputError
from app.guardrails.hallucination import FaithfulnessChecker, FaithfulnessResult
from app.guardrails.policy_facts import check_policy_facts
from app.memory.context import ContextualLLM, TurnContext, set_stage, turn_context
from app.prompts.answer import ANSWER_SYSTEM
from app.prompts.faithfulness import FAITHFULNESS_SYSTEM, SELF_CORRECT_SYSTEM
from app.providers.base import LLMResponse
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.json_parser import parse_model
from app.retrieval.snapshots import pin_snapshot
from app.retrieval.vector import QdrantVectorStore
from app.schemas.agent import IntentResult
from app.schemas.retrieval import RetrievedChunk
from app.services.container import build_container
from eval.models.local_model_study import ModelProbe, sha
from eval.runner import _doc_stem

HERE = Path(__file__).resolve().parents[1]
JSON_OPTIONS = {"ensure_ascii": False, "separators": (",", ":")}
LENGTHS = {"answer": 192, "verify": 112, "rewrite": 192}
TASKS = {ANSWER_SYSTEM: "answer", FAITHFULNESS_SYSTEM: "verify", SELF_CORRECT_SYSTEM: "rewrite"}


def read(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line]


def jsonl(path, rows):
    path.write_text(
        "".join(json.dumps(row, **JSON_OPTIONS) + "\n" for row in rows), encoding="utf8"
    )


async def prepare(out, dataset=None, *, policy_only=False):
    settings = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or settings.llm_configured
        or settings.embedding_configured
        or settings.knowledge_auto_bootstrap
        or "@pg:5432/cs" not in str(settings.database_url)
        or settings.qdrant_url != "http://qdrant:6333"
    ):
        raise RuntimeError("Use compose.verify.yaml only")
    app = await build_container(settings)
    dataset = dataset or HERE / "dataset/rag_eval.jsonl"
    try:
        assert app.snapshots and isinstance(app.snapshots.embedder, BgeM3EmbeddingProvider)
        snap = await app.snapshots.current()
        assert isinstance(snap.store, QdrantVectorStore) and snap.store.count() == len(snap.chunks)
        engine = app.chat_service._loop
        assert engine._reranker._provider.available
        snap.retriever._cache = None
        rows = []
        with pin_snapshot(snap):
            for item in read(dataset):
                q = item["query"]
                arms = {}
                if not policy_only:
                    bm = snap.retriever._bm25.search(q, top_k=3)
                    hybrid = await snap.retriever.retrieve(q, top_k=3)
                    prior = await engine._reranker.rerank(q, hybrid, top_n=3)
                    arms.update(bm25=bm, fixed_ce=prior)
                result = await retrieval_node(
                    {"user_query": q, "strategy": RetrievalStrategy.SINGLE},
                    retriever=snap.retriever,
                    reranker=engine._reranker,
                    rewriter=engine._rewriter,
                    self_rag=engine._self_rag,
                    settings=settings,
                )
                assert result["rewritten_queries"] == [q]
                arms["policy"] = result["retrieved_chunks"]
                for arm, docs in arms.items():
                    assert all(c.knowledge_version == snap.version_id for c in docs)
                    rows.append(
                        {
                            "id": item["id"],
                            "arm": arm,
                            "query": q,
                            "knowledge_version": snap.version_id,
                            "chunks": [c.model_dump(mode="json") for c in docs[:6]],
                        }
                    )
                if len(rows) % 30 == 0:
                    print("ready", len(rows), flush=True)
        jsonl(out, rows)
        print("Source", sha(dataset), "rows", len(rows), "snapshot", snap.version_id)
    finally:
        await app.aclose()


class Batch:
    """Deduplicate identical offline requests and batch at natural async barriers.

    Keys include the entire model input. The provider observes only what the
    current project nodes pass to it, and does not see labels or dataset rows.
    This batching object must never be used as a server-side cache.
    """

    def __init__(self, probe, path):
        self.probe = probe
        self.path = path
        self.pending = {}
        self.scheduled = False
        self.results = {row["key"]: row for row in read(path)} if path.exists() else {}
        self.meta = json.dumps(
            {
                k: v
                for k, v in probe.meta.items()
                if k not in {"decode_wall_seconds", "max_new_tokens"}
            },
            sort_keys=True,
        )

    def flush(self):
        self.scheduled = False
        jobs, self.pending = self.pending, {}
        try:
            for name, limit in LENGTHS.items():
                work = [
                    (row["tokens"], text, row)
                    for text, row, _ in jobs.values()
                    if row["stage"] == name
                ]
                if work:
                    print("requests", name, len(work), flush=True)
                    # Persistent checkpoints permit resumption between small batches.
                    work.sort(key=lambda row: row[0])
                    step = self.probe.batch * 4
                    for i in range(0, len(work), step):
                        part = work[i : i + step]
                        self.probe.infer(part, limit)
                        with self.path.open("a", encoding="utf8") as stream:
                            for _, _, entry in part:
                                k = entry["key"]
                                stream.write(json.dumps(entry, **JSON_OPTIONS) + "\n")
                                self.results[k] = entry
                                jobs[k][2].set_result(entry)
        except Exception as exc:
            for _, _, future in jobs.values():
                if not future.done():
                    future.set_exception(exc)


def local_budget() -> Settings:
    # The CPU batcher synchronously decodes all peers before resuming a task.
    # A server deadline would charge the entire corpus against each single turn.
    return Settings(_env_file=None, model_budget_mode="reserved", model_turn_seconds=86400.0)  # type: ignore[call-arg]


def ensure_admitted(turn: TurnContext) -> None:
    if turn.budget.denied or any(item.get("skipped") for item in turn.calls):
        raise RuntimeError(
            "Offline model stage skipped. Discard this run, inspect the budget and resume."
        )


class LocalBackend:
    def __init__(self, batch):
        self.batch = batch
        self.calls = []

    async def generate(self, messages, **kwargs):
        batch = self.batch
        stage = TASKS[messages[0]["content"]]
        text, n = batch.probe.format(messages)
        key = hashlib.sha256((batch.meta + str(LENGTHS[stage]) + text).encode()).hexdigest()
        if key in batch.results:
            result = batch.results[key]
        else:
            if key not in batch.pending:
                future = asyncio.get_running_loop().create_future()
                batch.pending[key] = (text, {"stage": stage, "tokens": n, "key": key}, future)
                if not batch.scheduled:
                    batch.scheduled = True
                    asyncio.get_running_loop().call_soon(batch.flush)
            result = await batch.pending[key][2]
        self.calls.append(result)
        return LLMResponse(content=result["raw"], model="local_qwen3")


def valid(payload, model):
    try:
        return parse_model(payload, model)
    except LLMOutputError:
        return None


def evidence(item):
    docs = [RetrievedChunk.model_validate(c) for c in item["chunks"]]
    return [c for c in docs if c.chunk_id in item["citation_chunk_ids"]]


async def check_pair(item, batch):
    llm = LocalBackend(batch)
    chunks = evidence(item)
    assert chunks
    turn = TurnContext(stage="verify")
    with turn_context(turn):
        judge = await FaithfulnessChecker(ContextualLLM(llm, local_budget())).check(
            query=item["query"], answer=item["answer"], chunks=chunks, tool_results_text=""
        )
    ensure_admitted(turn)
    report = check_policy_facts(item["answer"], chunks, query=item["query"])
    parsed = valid(llm.calls[0]["raw"], FaithfulnessResult)
    return {
        **item,
        "judge_supported": judge.supported,
        "parsed": parsed is not None,
        "conflict": bool(report.conflicts),
        "combined": judge.supported and not bool(report.conflicts),
        "judge_tokens": llm.calls[0]["tokens"],
        "call": llm.calls[0]["key"],
    }


def stats_pairs(rows):
    s = {}
    for split in sorted({r["split"] for r in rows}):
        group = [r for r in rows if r["split"] == split]
        s[split] = {
            "total": len(group),
            "valid": sum(r["parsed"] for r in group),
            "supported": sum(r["supported"] for r in group),
        }
        for arm in ("judge_supported", "numeric", "combined"):

            def pred(r, arm=arm):
                return not r["conflict"] if arm == "numeric" else r[arm]

            s[split][arm] = {
                "correct": sum(r["supported"] == pred(r) for r in group),
                "blocked_false": sum(not r["supported"] and not pred(r) for r in group),
                "false_reject": sum(r["supported"] and not pred(r) for r in group),
                "miss_type": dict(
                    Counter(r["error"] for r in group if not r["supported"] and pred(r))
                ),
            }
    return s


async def generate_one(item, batch, verifier="anchored", literal=True):
    llm = LocalBackend(batch)
    wrapped = ContextualLLM(llm, local_budget())
    chunks = [RetrievedChunk.model_validate(c) for c in item["chunks"]]
    state = {
        "user_query": item["query"],
        "knowledge_version": item["knowledge_version"],
        "retrieved_chunks": chunks,
        "strategy": RetrievalStrategy.SINGLE,
        "intent": IntentResult(label=IntentLabel.FAQ_POLICY, confidence=1, prompt_version="study"),
    }
    turn = TurnContext(stage="answer")
    with turn_context(turn):
        result = await generate_node(state, wrapped, literal_fallback=literal)
        state.update(result)
        set_stage("verify")
        checked = await faithfulness_node(
            state, FaithfulnessChecker(wrapped), wrapped, verifier=verifier
        )
        state.update(checked)
    ensure_admitted(turn)
    payload = valid(llm.calls[0]["raw"], AnswerPayload)
    judge_calls = [r for r in llm.calls if r["stage"] == "verify"]
    judge = valid(judge_calls[0]["raw"], FaithfulnessResult) if judge_calls else None
    extra = checked.get("extra", {})
    return {
        **item,
        "id": item["id"] + "-" + item["arm"],
        "question_id": item["id"],
        "answer": result["final_answer"],
        "citation_chunk_ids": [c.chunk_id for c in result["citations"]],
        "refused": result.get("refused", False),
        "judge_supported": judge.supported if judge else None,
        "first_json_valid": payload is not None,
        "unknown_citations": len(set(payload.citation_chunk_ids) - {c.chunk_id for c in chunks})
        if payload
        else 0,
        "final": state["final_answer"],
        "final_citations": [c.chunk_id for c in state["citations"]],
        "final_refused": state.get("refused", False),
        "final_judge": extra.get("faithfulness", {}).get("supported"),
        "verbatim": extra.get("verbatim", False),
        "rewritten": extra.get("self_corrected", False),
        "facts": extra.get("policy_facts", {}),
        "calls": [r["key"] for r in llm.calls],
        "tokens": sum(r["tokens"] for r in llm.calls),
    }


def stats_generation(rows):
    gold = {r["id"]: r for r in read(HERE / "dataset/rag_eval.jsonl")}
    report = {}
    for arm in sorted({r["arm"] for r in rows}):
        group = [r for r in rows if r["arm"] == arm]

        def has_evidence(r, k):
            expected = set(gold[r["question_id"]]["relevant_doc_ids"])
            return any(
                _doc_stem(d["document_id"]) in expected and d["chunk_id"] in r[k]
                for d in r["chunks"]
            )

        def contains(r, k):
            labels = gold[r["question_id"]]["gold_answer_contains"]
            return bool(labels) and all(term in r[k] for term in labels)

        report[arm] = {
            "n": len(group),
            "generated_json": sum(r["first_json_valid"] for r in group),
            "invalid_id": sum(r["unknown_citations"] > 0 for r in group),
            "keyword_n": sum(bool(gold[r["question_id"]]["gold_answer_contains"]) for r in group),
            "first_keywords": sum(contains(r, "answer") for r in group),
            "final_keywords": sum(contains(r, "final") for r in group),
            "first_doc_cited": sum(has_evidence(r, "citation_chunk_ids") for r in group),
            "final_doc_cited": sum(has_evidence(r, "final_citations") for r in group),
            "initial_parseable_judge": sum(r["judge_supported"] is not None for r in group),
            "initial_pass": sum(r["judge_supported"] is True for r in group),
            "final_pass": sum(r["final_judge"] is True for r in group),
            "exact_extracts": sum(bool(r.get("verbatim")) for r in group),
            "rewrites": sum(r["rewritten"] for r in group),
            "final_refusals": sum(r["final_refused"] for r in group),
            "conflicts": sum(bool(r["facts"].get("conflicts")) for r in group),
            "first_strict": sum(
                has_evidence(r, "citation_chunk_ids") and contains(r, "answer") and not r["refused"]
                for r in group
            ),
            "final_strict": sum(
                has_evidence(r, "final_citations")
                and contains(r, "final")
                and not r["final_refused"]
                for r in group
            ),
            "mean_input_tokens": round(mean(r["tokens"] for r in group), 2),
            "logical_calls": sum(len(r["calls"]) for r in group),
        }
    return report


async def run(args):
    if args.task == "prepare":
        await prepare(args.output, args.dataset, policy_only=args.policy_only)
        return
    if os.getenv("HF_HUB_OFFLINE") != "1" or not args.model.is_dir() or not args.input:
        raise RuntimeError("Use local offline model and frozen inputs")
    data = [row for path in args.input for row in read(path)]
    if args.limit:
        data = data[: args.limit]
    starts = perf_counter()
    probe = ModelProbe(args.model, args.batch_size)
    batch = Batch(probe, args.output.with_suffix(".calls.jsonl"))
    prior = len(batch.results)
    from functools import partial

    task = (
        partial(generate_one, verifier=args.verifier, literal=not args.legacy_excerpt)
        if args.task == "generate"
        else check_pair
    )
    results = await asyncio.gather(*(task(item, batch) for item in data))
    jsonl(args.output, results)
    if args.task == "generate" and args.unlabeled:
        stats = {
            "n": len(results),
            "logical_calls": sum(len(row["calls"]) for row in results),
            "mean_input_tokens": round(mean(row["tokens"] for row in results), 2),
            "generated_json": sum(row["first_json_valid"] for row in results),
        }
    else:
        stats = stats_generation(results) if args.task == "generate" else stats_pairs(results)
    meta = {
        k: v for k, v in probe.meta.items() if k not in {"decode_wall_seconds", "max_new_tokens"}
    }
    out = {
        "summary": stats,
        "literal_fallback": not args.legacy_excerpt,
        "verifier": args.verifier,
        "model": meta,
        "token_caps": LENGTHS,
        "sources": {p.name: sha(p) for p in args.input},
        "output": sha(args.output),
        "elapsed": round(perf_counter() - starts, 1),
        "unique_inferences": len(batch.results),
        "resumed": prior,
        "turn_budget": {
            "scope": "offline CPU batch",
            "seconds": local_budget().model_turn_seconds,
            "denied": 0,
        },
    }
    args.output.with_suffix(".json").write_text(
        json.dumps(out, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print(stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path)
    p.add_argument("--policy-only", action="store_true")
    p.add_argument("--unlabeled", action="store_true")
    p.add_argument("--legacy-excerpt", action="store_true")
    p.add_argument("--verifier", choices=["anchored", "aligned"], default="anchored")
    p.add_argument("--task", choices=["prepare", "judge", "generate"], required=True)
    p.add_argument("--model", type=Path, default=Path("/model"))
    p.add_argument("--input", type=Path, nargs="+")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch-size", type=int, default=6)
    p.add_argument("--limit", type=int)
    args = p.parse_args()
    if args.output.suffix != ".jsonl":
        p.error("output path should end in .jsonl")
    asyncio.run(run(args))


if __name__ == "__main__":
    main()
