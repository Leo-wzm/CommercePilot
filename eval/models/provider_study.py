"""Frozen policy inputs, scorers and legacy ledger validation. Live runs use eval.acceptance."""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from contextvars import ContextVar
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, cast

import httpx
from pydantic import SecretStr

from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node
from app.agents.state import AgentState
from app.core.enums import IntentLabel, RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker
from app.memory.context import TurnContext, set_stage, turn_context
from app.providers.base import LLMProvider
from app.retrieval.snapshots import KnowledgeSnapshot
from app.schemas.agent import IntentResult
from app.schemas.retrieval import RetrievedChunk
from eval.answers.evidence_answers import rows
from eval.answers.section_study import digest

Row = dict[str, Any]
HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parent / "eval/reports/persistent/llm-study"
STUDY = HERE / "reports/persistent/provider"
HOST = "https://api.deepseek.com"
MODEL = "deepseek-flash"
# Integer nano USD reserved per token. Caching discounts are ignored for the cap.
MAX_NANO = 400_000_000
LIMIT = 590
DATA = {
    "external-input.jsonl": "9598da8dbc84f778f2de1a355406ac3bf90ce19705b812d8df4a37eb750d5383",
    "gap-corpus.jsonl": "e8db216c4fa72dc7aef7b812aaa28d10896e123c9d816af3feefd8ff507f12df",
    "external-queries.jsonl": "56a1da955688eff24a131eaa2dca271f5333e7c23ddf0753b1c6770fd6d5789e",
}
PRIVATE = re.compile(
    r"(?i)sk-[A-Za-z0-9_-]{16,}|(?<!\d)1[3-9]\d{9}(?!\d)|[\w.+-]+@[\w.-]+\.\w+|(?<!\d)\d{17}[\dx](?!\d)|bearer\s+[0-9a-z._-]{8,}"
)


@dataclass
class Batch:
    arm: str
    ident: str
    calls: list[Row] = field(default_factory=list)
    failures: int = 0
    started: float = field(default_factory=time.perf_counter)


current: ContextVar[Batch] = ContextVar("batch")


def add(path: Path, record: Row) -> None:
    line = json.dumps(record, ensure_ascii=False, separators=(",", ":"))
    if PRIVATE.search(line):
        raise ValueError("sensitive output suppressed")
    with path.open("a", encoding="utf8", newline="\n") as f:
        f.write(line + "\n")
        f.flush()
        os.fsync(f.fileno())


class Meter:
    """One asyncio loop. Reserve before the first await, release on verified usage."""

    def __init__(self, folder: Path):
        self.log = folder / "usage.jsonl"
        ledger = rows(self.log) if self.log.exists() else []
        self.book = {int(i["number"]): int(i["charged_nano"]) for i in ledger}
        self.last = max(self.book, default=0)
        self.errors = 0

    async def pre(self, request: httpx.Request) -> None:
        rec = current.get()
        body = json.loads(request.content)
        if (
            str(request.url) != HOST + "/chat/completions"
            or request.method != "POST"
            or body["model"] != MODEL
            or PRIVATE.search(request.content.decode())
        ):
            raise RuntimeError("unapproved model endpoint or payload")
        if body.get("thinking", {}).get("type") != "disabled" or not (
            0 < int(body["max_tokens"]) <= 1024
        ):
            raise RuntimeError("unbounded request")
        # Count every input byte as a token, with headroom for the vendor template.
        reserve = 300 * (len(request.content) + 1024) + 1200 * int(body["max_tokens"])
        if self.last >= LIMIT or sum(self.book.values()) + reserve > MAX_NANO or self.errors >= 2:
            raise RuntimeError("provider replay paused at hard limit")
        self.last += 1
        self.book[self.last] = reserve
        item = {
            "number": self.last,
            "arm": rec.arm,
            "id": rec.ident,
            "status": "reserved",
            "utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "charged_nano": reserve,
            "prompt_hash": hashlib.sha256(request.content).hexdigest(),
        }
        request.extensions["record"] = item
        request.extensions["started"] = time.perf_counter()
        add(self.log, item)
        rec.calls.append(item)

    async def post(self, response: httpx.Response) -> None:
        req = response.request
        item = req.extensions["record"]
        await response.aread()
        update: Row = {
            "status": response.status_code,
            "ms": round((time.perf_counter() - req.extensions["started"]) * 1000, 2),
        }
        if response.status_code == 200:
            data = response.json()
            u = data.get("usage", {})
            prompt = int(u.get("prompt_tokens", 0))
            completion = int(u.get("completion_tokens", 0))
            hit = u.get(
                "prompt_cache_hit_tokens",
                (u.get("prompt_tokens_details") or {}).get("cached_tokens"),
            )
            miss = u.get("prompt_cache_miss_tokens")
            if (
                prompt <= 0
                or completion < 0
                or prompt + completion != int(u.get("total_tokens", -1))
            ):
                raise ValueError("incomplete token usage")
            if hit is not None and not 0 <= int(hit) <= prompt:
                raise ValueError("invalid cache usage")
            model = data.get("model", "")
            update.update(
                prompt=prompt,
                completion=completion,
                hit=hit,
                miss=miss,
                model=model if re.fullmatch(r"deepseek-[\w.-]+", model, re.I) else "unknown",
                finish=data["choices"][0].get("finish_reason"),
                charged_nano=300 * prompt + 1200 * completion,
            )
        else:
            self.errors += 1
            current.get().failures += 1
        item.update(update)
        self.book[item["number"]] = item["charged_nano"]
        add(self.log, item)


def source(root: Path) -> tuple[list[Row], KnowledgeSnapshot]:
    for name, h in DATA.items():
        if digest(root / name) != h:
            raise ValueError("only frozen synthetic inputs are allowed")
    corpus = [RetrievedChunk.model_validate(c) for c in rows(root / "gap-corpus.jsonl")]
    source = rows(root / "external-input.jsonl")
    if [{"id": s["id"], "query": s["query"]} for s in source] != rows(
        root / "external-queries.jsonl"
    ):
        raise RuntimeError("unaligned input")
    if len(source) != 80 or len(corpus) != 156 or len({r["id"] for r in source}) != 80:
        raise RuntimeError("incomplete grid")
    ver = corpus[0].knowledge_version
    if (
        not ver
        or set(r["knowledge_version"] for r in source) != {ver}
        or any(c.knowledge_version != ver for c in corpus)
    ):
        raise ValueError("mixed head")
    return source, KnowledgeSnapshot(ver, corpus, cast(Any, None), cast(Any, None))


def fresh(source: Row) -> AgentState:
    return {
        "user_query": source["query"],
        "knowledge_version": source["knowledge_version"],
        "retrieved_chunks": [RetrievedChunk.model_validate(c) for c in source["chunks"]],
        "strategy": RetrievalStrategy.SINGLE,
        "intent": IntentResult(label=IntentLabel.FAQ_POLICY, confidence=1, prompt_version="study"),
    }


def compact(state: AgentState) -> Row:
    extra = state.get("extra", {})
    return {
        "answer": state.get("final_answer", ""),
        "refs": [c.chunk_id for c in state.get("citations", [])],
        "refused": state.get("refused", False),
        "reason": state.get("loop_stop_reason"),
        "fallback": extra.get("policy_facts", {}).get("fallback", False),
        "expanded": extra.get("expanded_clauses", 0),
        "verbatim": extra.get("verbatim", False),
        "scope_gap": extra.get("scope_gap", False),
        "corrected": extra.get("self_corrected", False),
        "judge": (extra.get("faithfulness") or {}).get("supported"),
    }


async def evaluate(entry: Row, arm: str, wrapper: LLMProvider) -> Row:
    state = fresh(entry)
    ctx = TurnContext(stage="answer")
    checker = FaithfulnessChecker(wrapper)
    with turn_context(ctx):
        if arm == "synthesis":
            generated = await generate_node(state, wrapper)
            state.update(cast(AgentState, generated))
            before = compact(state)
            set_stage("verify")
            state.update(
                cast(
                    AgentState, await faithfulness_node(state, checker, wrapper, verifier="aligned")
                )
            )
        else:
            from app.agents.nodes.section_answer import answer_sections, review_sections

            generated = await answer_sections(state, wrapper, arm)
            state.update(cast(AgentState, generated))
            before = compact(state)
            set_stage("verify")
            state.update(
                cast(AgentState, await review_sections(state, checker, wrapper, verifier="aligned"))
            )
    return {
        "initial": before,
        "final": compact(state),
        "stages": [c["stage"] for c in ctx.calls],
        "window": [c.chunk_id for c in state["retrieved_chunks"]],
    }


def read_key(path: Path) -> SecretStr:
    keys = set(re.findall(r"(?m)^\s*(sk-[a-zA-Z0-9_-]{20,})\s*$", path.read_text("utf-8-sig")))
    if len(keys) != 1:
        raise ValueError("expected one unique provider credential")
    return SecretStr(keys.pop())
