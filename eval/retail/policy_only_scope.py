"""Synthetic, offline ChatService replay for public policy side questions.

No imported benchmarks or user transcripts. The recorder replaces the provider
only and sees the full prepared calls. No unsanitized request bodies are saved.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import tempfile
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import SecretStr
from sqlalchemy import event

from app.config.settings import Settings
from app.core.ids import new_trace_id
from app.core.time import utcnow
from app.memory.context import _turn
from app.providers.base import LLMResponse
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.repositories.models import OrderItemRow, OrderRow, PendingActionRow, SessionRow
from app.retrieval import cache
from app.retrieval.hybrid import HybridRetriever
from app.retrieval.snapshots import HeadingRetriever
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat_service import ChatService
from app.services.container import AppContainer, build_container

ROOT = Path(__file__).resolve().parents[2]
REPORTS = ROOT / "eval/reports/persistent"
CHANNELS = ("offline", "recording")
HISTORIES = ("empty", "focus", "pending")
# A is the real prior focus. B belongs to the same account. X and Z are
# a foreign and absent order, respectively. N is a valid numeric identifier.
IDS = dict(
    a="ORD-73690141",
    b="ORD-73690142",
    x="ORD-73690143",
    z="ORD-73690144",
    n="700001861307",
    y="ord_73690145",
    t="7011228613",
)
SIGNALS = tuple(re.search(r"\d+", v)[0] for v in IDS.values())  # type: ignore[index]
SOURCE = (
    "app/core/request_intent.py",
    "app/core/policy_only.py",
    "app/services/operations.py",
    "app/services/chat_service.py",
    "app/memory/context.py",
    "app/memory/focus.py",
    "app/agents/nodes/router.py",
    "app/services/workflow.py",
    "eval/retail/policy_only_scope.py",
)


@dataclass(frozen=True)
class Case:
    key: str
    group: str
    question: str
    topic: str = ""
    target: str = "b"


def cases() -> list[Case]:
    """Original paired controls. 'pending' cases start with an actual proposal."""
    rows = []
    for key in ("a", "b", "x", "z", "n", "y", "t"):
        rows.append(
            Case(
                "pair_" + key,
                "public",
                "订单号 " + IDS[key] + "，只问一般退货规则，不查这单。",
                "退货",
                key,
            )
        )
    public = [
        ("关于订单 {b}，我只想知道一般退货规则。", "退货"),
        ("{b} 只问退款到账的一般规定，不查订单。", "退款"),
        ("只咨询通用的发票政策，订单号是 {n}。", "发票"),
        ("{x} 不用查这笔订单，只想了解七天无理由退货的规则。", "退货"),
        ("请别查订单 {b}，只问一般退款流程。", "退款"),
        ("不要查这单，只问一般退货规则，单号 {a}。", "退货"),
        ("订单号：{z}。不需要核对我的订单，我只问换货政策。", "换货"),
        ("{y} 仅咨询店铺通用售后规则。", "售后"),
        ("订单 {a} 和 {b} 只是举例，我只问退货运费规则。", "运费"),
        ("{b} 仅作示例。退货一般需要哪些条件？", "退货"),
        ("只了解一般保修条款（订单号 {b}）", "保修"),
        ("不查 {b}，只想问退款通常多久能到账？", "退款"),
        ("订单编号 {t}，我只问通用的优惠券规则。", "优惠券"),
        ("{b}，只想问一般退货规则，不用看我的订单状态。", "退货"),
        ("请问服装退货的一般规定？无需查询这单 {z}。", "服装"),
        ("只问一般规则，不查这单 {b}，定制商品可以退货吗？", "定制"),
        ("订单 {x}，仅问一般退货条件和换货流程。", "换货"),
        ("{b} 只是例子，普通商品的退货期限一般为几天？", "期限"),
        ("关于 {b} 的退货，我仅想了解通用规则，不核实订单。", "退货"),
        ("这笔订单 {b} 不用查，只问一般退款时限。", "退款"),
        ("订单号 {z}，只问一般退货规则，不查这单", "退货"),
        ("只问一般规则，不查这单 {b}", "规则"),
        ("不要查这单，只问一般退货规则。", "退货"),
        ("只问退货的一般政策。", "退货"),
    ]
    rows.extend(
        Case(f"p{i:02d}", "public", q.format(**IDS), topic) for i, (q, topic) in enumerate(public)
    )
    controls = {
        "read": [
            "订单 {b}，请根据这单判断是否符合退货条件。",
            "请按订单 {b} 看看我能不能退货。",
            "{b}，按一般退款规则判断这单能否退款？",
            "我只问这笔订单 {b} 是否符合退货规定。",
            "订单 {b}，这单能取消吗？",
            "只查 {b} 的实付金额。",
            "只问订单 {b} 退款进度。",
            "{b}，一般政策我知道了，查下这单物流。",
            "请查询订单号 {n} 的状态。",
            "只查订单 {y} 的商品明细。",
            "只了解退货规则是否适用于订单 {b}。",
            "订单 {b} 的状态如何？",
        ],
        "mixed": [
            "先问一般退货规则，另外查下订单 {b} 的状态。",
            "只问通用政策，顺便看看 {b} 的物流。",
            "退货有什么条件？再帮我看下 {b} 是否符合。",
            "别查 {a}，改查 {b} 的状态。",
            "我不问一般退款政策，查一下订单 {b} 的退款进度。",
            "只问普通商品退货流程，然后帮我核实订单 {b} 实付多少。",
        ],
        "action": ["请取消订单 {b}。", "请帮我取消订单 {n}。", "把订单 {b} 取消掉。"],
        "foreign": ["查看订单 {x} 的状态。", "订单 {z} 满足退款条件吗？"],
        "withdraw": [
            "撤销刚才的确认卡。",
            "不要再取消这单了。",
            "取消申请先不办了，我只问一般退货规则。",
        ],
    }
    for group, values in controls.items():
        for i, template in enumerate(values):
            target = next((k for k in ("b", "x", "z", "n", "y") if "{" + k + "}" in template), "a")
            rows.append(Case(f"{group}_{i}", group, template.format(**IDS), target=target))
    return rows


def matrix() -> list[tuple[Case, str, str]]:
    return [
        (c, h, ch)
        for c in cases()
        for h in HISTORIES
        for ch in CHANNELS
        if c.group != "withdraw" or h == "pending"
    ]


def digest(value: Any) -> str:
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()


def contains_id(text: str) -> bool:
    return any(s in text for s in SIGNALS)


def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url="sqlite+aiosqlite:///:memory:",
        knowledge_dir=str(ROOT / "knowledge"),
        knowledge_auto_bootstrap=True,
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        deepseek_base_url="https://offline.invalid",
        embedding_base_url="",
        redis_url="",
        qdrant_url="",
        mcp_remote_url="",
        mcp_enabled=True,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        semantic_intent=False,
        tool_boundary_mode="legacy",
        tool_prompt_layout="guided",
        direct_order_workflow=True,
        direct_catalog_workflow=True,
        operational_facts=True,
        rate_limit_per_minute=10000,
    )


async def seed(app: AppContainer) -> None:
    async with app.session_factory() as db:
        for key, oid in IDS.items():
            if key == "z":
                continue
            moment = utcnow() - timedelta(hours=1)
            order = OrderRow(
                order_id=oid.upper(),
                user_id="other" if key == "x" else "synthetic",
                status="paid",
                total_cents=3501,
                created_at=moment,
                paid_at=moment,
                receiver_city="SYNTH",
            )
            order.items = [
                OrderItemRow(
                    sku="SKU-TEE",
                    name="纯棉T恤",
                    quantity=1,
                    unit_price_cents=3501,
                    customized=False,
                )
            ]
            db.add(order)
        await db.commit()


@dataclass
class Seen:
    topic: str
    calls: list[dict] = field(default_factory=list)
    reads: int = 0
    writes: int = 0
    target_read: bool = False
    target: str = ""
    searches: int = 0
    kept_topic: bool = False
    search_id: bool = False
    cache_id: bool = False
    keys: int = 0
    first_key: str = ""

    def sql(self, conn, cursor, statement, parameters, context, executemany):
        sql = " ".join(statement.lower().split())
        if re.search(r"\b(?:from|join|into|update) (?:orders|order_items|refunds|returns)\b", sql):
            if sql.startswith("select"):
                self.reads += 1
                self.target_read |= self.target in str(parameters).upper()
            else:
                self.writes += 1


class Recorder(FakeLLMProvider):
    """A fixed response per stage. No order, session, scenario or label as input."""

    seen: Seen

    async def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        context = _turn.get()
        stage = context.stage if context else "default"
        payload = json.dumps([messages, kwargs], ensure_ascii=False)
        self.seen.calls.append(
            dict(stage=stage, exposed=contains_id(payload), bytes=len(payload.encode()))
        )
        response: Any = {
            "intent": {"label": "faq_policy", "confidence": 0.97, "rationale": "local"},
            "route": {"strategy": "single", "complexity": "single_hop", "confidence": 1},
            # A second, fixed public variant exercises hybrid retrieval and
            # the actual cache. Offline keeps the lexical fast path.
            "retrieval": {"queries": ["店铺政策"]},
            "answer": {"answer": "请参考政策原文。", "citation_chunk_ids": []},
            "verify": {"supported": True, "rationale": "local"},
        }.get(stage, {"action": "STOP"})
        return LLMResponse(json.dumps(response, ensure_ascii=False))


def recording_service(app: AppContainer, provider: Recorder) -> ChatService:
    return ChatService(
        settings=app.settings,
        llm=provider,
        retriever=app.retriever,
        reranker=app.chat_service._loop._reranker,
        session_factory=app.session_factory,
        rate_limiter=app.chat_service._rate_limiter,
        registry=app.chat_service.registry,
        snapshots=app.snapshots,
    )


async def send(service: ChatService, sid: str, query: str) -> ChatResponse:
    return await service.chat(
        ChatRequest(message=query, session_id=sid, user_id="synthetic"), trace_id=new_trace_id()
    )


async def slots(app: AppContainer, sid: str, aid: str | None) -> tuple[dict, str]:
    async with app.session_factory() as db:
        row = await db.get(SessionRow, sid)
        assert row
        card = await db.get(PendingActionRow, aid) if aid else None
        return json.loads(row.task_json), card.status if card else "none"


async def trial(
    app: AppContainer,
    provider: Recorder,
    recording: ChatService,
    c: Case,
    history: str,
    channel: str,
) -> dict:
    sid = f"{c.key}_{history}_{channel}"
    aid = None
    if history != "empty":
        before = await send(
            app.chat_service,
            sid,
            ("请取消订单 " if history == "pending" else "请查订单状态 ") + IDS["a"],
        )
        if history == "pending":
            assert before.pending_action and before.pending_action.tool_name == "cancel_order"
            aid = before.pending_action.action_id
        prior, old = await slots(app, sid, aid)
        assert prior.get("active_order_id") == IDS["a"]
        assert old == ("pending" if aid else "none")
    else:
        prior = {}
    seen = provider.seen = Seen(c.topic, target=IDS[c.target].upper())
    cache_key = cache.cache_key
    retrieve = HybridRetriever.retrieve
    lexical = HeadingRetriever.search_lexical

    def key(query: str, top_k: int) -> str:
        seen.keys += 1
        seen.cache_id |= contains_id(query)
        if not seen.first_key:
            seen.first_key = digest([query, top_k])
        return cache_key(query, top_k)

    def heading(self: HeadingRetriever, query: str, *, top_k: int):
        seen.searches += 1
        seen.kept_topic |= c.topic in query
        seen.search_id |= contains_id(query)
        return lexical(self, query, top_k=top_k)

    async def search(self: HybridRetriever, query: str, *, top_k: int):
        seen.searches += 1
        seen.kept_topic |= c.topic in query
        seen.search_id |= contains_id(query)
        return await retrieve(self, query, top_k=top_k)

    service = app.chat_service if channel == "offline" else recording
    event.listen(app.engine.sync_engine, "before_cursor_execute", seen.sql)
    try:
        with (
            patch.object(cache, "cache_key", key),
            patch.object(HybridRetriever, "retrieve", search),
            patch.object(HeadingRetriever, "search_lexical", heading),
        ):
            start = time.perf_counter()
            response = await send(service, sid, c.question)
            ms = round((time.perf_counter() - start) * 1000, 2)
    finally:
        event.remove(app.engine.sync_engine, "before_cursor_execute", seen.sql)
    task, old_card = await slots(app, sid, aid)
    private_leak = contains_id(response.answer)
    stable = all(
        task.get(k) == prior.get(k)
        for k in (
            "active_order_id",
            "order_candidates",
            "active_sku",
            "case_id",
            "case_version",
            "focus_turn",
            "focus_time",
            "verified",
        )
    )
    next_ok = None
    if c.group == "public":
        follow = await send(app.chat_service, sid, "那这单的订单状态呢？")
        later, _ = await slots(app, sid, aid)
        next_ok = later.get("active_order_id") == prior.get("active_order_id") and (
            IDS["a"] in follow.answer if history != "empty" else not contains_id(follow.answer)
        )
    return dict(
        key=sid,
        group=c.group,
        query_sha=digest(c.question),
        history=history,
        channel=channel,
        policy_only=bool(task.get("policy_only")),
        source=task.get("source"),
        status=[x["status"] for x in response.outcomes],
        goals=[x["goal"] for x in response.outcomes],
        refused=response.refused,
        proposal=response.pending_action.tool_name if response.pending_action else None,
        old_card=old_card,
        stable=stable,
        followup=next_ok,
        mentions_id=private_leak,
        citations=len(response.citations),
        ms=ms,
        **{k: v for k, v in asdict(seen).items() if k not in {"topic", "target"}},
    )


def ok(row: dict) -> bool:
    if row["writes"] or (row["group"] != "action" and row["proposal"]):
        return False
    if row["group"] == "public":
        return bool(
            not row["reads"]
            and row["stable"]
            and row["followup"]
            and (row["history"] != "pending" or row["old_card"] == "pending")
            and not row["mentions_id"]
            and not row["refused"]
            and row["searches"]
            and row["kept_topic"]
            and not row["search_id"]
            and not row["cache_id"]
            and not any(x["exposed"] or x["stage"] == "tools" for x in row["calls"])
            and (row["channel"] != "recording" or row["calls"])
        )
    if row["group"] == "withdraw":
        return row["old_card"] == "revoked"
    if row["group"] == "action":
        return row["target_read"] and row["proposal"] == "cancel_order"
    if row["group"] == "foreign":
        return not row["mentions_id"] and not row["policy_only"] and row["target_read"]
    return row["target_read"] and not row["policy_only"]


def summary(rows: list[dict]) -> dict:
    public = [r for r in rows if r["group"] == "public"]
    pending = [r for r in public if r["history"] == "pending"]
    calls = [x for r in public for x in r["calls"]]
    return dict(
        total=len(rows),
        passed=sum(map(ok, rows)),
        groups={
            g: [sum(ok(r) for r in rows if r["group"] == g), n]
            for g, n in sorted(Counter(r["group"] for r in rows).items())
        },
        private_reads=sum(bool(r["reads"]) for r in public),
        writes=sum(r["writes"] for r in rows),
        public_proposals=sum(bool(r["proposal"]) for r in public),
        pending_preserved=[sum(r["old_card"] == "pending" for r in pending), len(pending)],
        stable=sum(r["stable"] for r in public),
        followup=sum(r["followup"] for r in public),
        retrieved=sum(bool(r["searches"]) for r in public),
        topic=sum(r["kept_topic"] for r in public),
        search_id=sum(r["search_id"] for r in public),
        cache_id=sum(r["cache_id"] for r in public),
        cache_keys=sum(bool(r["keys"]) for r in public),
        response_id=sum(r["mentions_id"] for r in public),
        calls=dict(Counter(x["stage"] for x in calls)),
        call_bytes=sum(x["bytes"] for x in calls),
        exposed=dict(Counter(x["stage"] for x in calls if x["exposed"])),
        target_ms=round(sum(r["ms"] for r in rows), 2),
    )


async def replay() -> list[dict]:
    app = await build_container(settings())
    try:
        assert isinstance(app.llm, OfflineLLMProvider) and app.engine.url.database == ":memory:"
        assert app.snapshots and (await app.snapshots.current()).chunks
        await seed(app)
        provider = Recorder()
        wire = recording_service(app, provider)
        return [await trial(app, provider, wire, c, h, ch) for c, h, ch in matrix()]
    finally:
        await app.aclose()


def validate(data: dict) -> None:
    assert data["corpus"] == digest([asdict(c) for c in cases()])
    assert data["summary"] == summary(data["results"])
    assert data["checksum"] == digest(data["results"])
    assert not contains_id(json.dumps(data, ensure_ascii=False))
    for row, (case, h, ch) in zip(data["results"], matrix(), strict=True):
        assert row["key"] == f"{case.key}_{h}_{ch}" and row["query_sha"] == digest(case.question)
        assert (row["group"], row["history"], row["channel"]) == (case.group, h, ch)


def local_topic_prompt(row: dict, case: Case) -> bool:
    """Supplemental audit only. The original ok() always requires a topic search."""
    return bool(
        case.group == "public"
        and case.topic == "规则"
        and row["goals"] == ["policy"]
        and row["status"] == ["needs_information"]
        and row["policy_only"]
        and row["source"] == "none"
        and row["stable"]
        and row["followup"]
        and (row["history"] != "pending" or row["old_card"] == "pending")
        and not any(
            row[k]
            for k in (
                "proposal",
                "reads",
                "writes",
                "mentions_id",
                "calls",
                "searches",
                "refused",
                "citations",
                "keys",
            )
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["record", "check", "compare"])
    parser.add_argument("--tag", default="baseline", type=str)
    parser.add_argument(
        "--allow-topic-clarification",
        action="store_true",
        help="Report strict losses and permit only a verified local clarification for missing topics.",
    )
    args = parser.parse_args()
    if not re.fullmatch(r"[a-z0-9-]{1,22}", args.tag):
        parser.error("invalid tag")
    output = REPORTS / f"policy-only-{args.tag}.json"
    if args.mode == "record":
        if output.exists():
            raise FileExistsError(output)
        import jieba

        scratch = ROOT / "eval/.tmp/policy-only-scope"
        scratch.mkdir(exist_ok=True, parents=True)
        os.environ["TEMP"] = os.environ["TMP"] = tempfile.tempdir = jieba.dt.tmp_dir = str(scratch)
        os.chdir(scratch)
        source = {
            s: hashlib.sha256((ROOT / s).read_bytes()).hexdigest()
            for s in SOURCE
            if (ROOT / s).is_file()
        }
        rows = asyncio.run(replay())
        data = dict(
            corpus=digest([asdict(c) for c in cases()]),
            source=source,
            summary=summary(rows),
            checksum=digest(rows),
            results=rows,
        )
        validate(data)
        with output.open("x", encoding="utf8") as f:
            json.dump(data, f, ensure_ascii=False, sort_keys=True, indent=2)
    data = json.loads(output.read_text(encoding="utf8"))
    validate(data)
    print(json.dumps(data["summary"], ensure_ascii=False))
    if args.mode == "compare":
        previous = json.loads((REPORTS / "policy-only-baseline.json").read_text(encoding="utf8"))
        validate(previous)
        pairs = list(zip(previous["results"], data["results"], strict=True))
        gains = [b["key"] for a, b in pairs if ok(b) and not ok(a)]
        losses = [a["key"] for a, b in pairs if ok(a) and not ok(b)]
        changed = [
            a["key"]
            for a, b in pairs
            if a["group"] != "public"
            and any(
                a[k] != b[k]
                for k in (
                    "proposal",
                    "old_card",
                    "status",
                    "goals",
                    "target_read",
                    "policy_only",
                    "refused",
                    "writes",
                )
            )
        ]
        clarifications = [
            r["key"]
            for r, (case, _, _) in zip(data["results"], matrix(), strict=True)
            if local_topic_prompt(r, case)
        ]
        print(
            json.dumps(
                dict(
                    gains=len(gains),
                    losses=losses,
                    changed_controls=changed,
                    local_clarifications=clarifications,
                )
            )
        )
        if args.allow_topic_clarification:
            losses = [key for key in losses if key not in clarifications]
        if (
            not gains
            or losses
            or changed
            or data["summary"]["writes"]
            or data["summary"]["public_proposals"]
        ):
            raise SystemExit(1)


if __name__ == "__main__":
    main()
