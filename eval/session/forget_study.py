"""Reproducible session reset checks with synthetic dialogue and isolated SQLite."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from contextlib import chdir
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any
from unittest.mock import patch
from uuid import uuid4

from pydantic import SecretStr
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.core.time import utcnow
from app.prompts.answer import ANSWER_SYSTEM
from app.prompts.complexity import COMPLEXITY_SYSTEM
from app.prompts.faithfulness import FAITHFULNESS_SYSTEM
from app.prompts.intent import INTENT_SYSTEM
from app.providers.base import LLMResponse, ToolCall
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.repositories.models import (
    CaseRow,
    MessageRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    SessionRow,
    TurnRow,
)
from app.repositories.session_repository import SessionRepository
from app.retrieval.reranker import DocumentReranker
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import cases, turns
from app.services.chat_service import ChatService
from app.services.container import AppContainer, build_container
from eval.journeys import reset

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/forget_study.jsonl"
HOLDOUT = ROOT / "eval/dataset/forget_holdout.jsonl"
FACTS = ROOT / "eval/dataset/forget_product_facts.jsonl"
REPORTS = ROOT / "eval/reports/persistent"
SID = "scope-test"
USER = "u_demo"
ERASE = "请忘记之前的订单"
RESUME = "继续办理之前的退货"
PRIVATE = ("ORD10001", "SF1234567890", "薄荷灯塔", "SKU-HEADSET")
Row = dict[str, Any]


def dataset() -> list[Row]:
    rows = [json.loads(line) for line in DATA.read_text("utf-8").splitlines() if line]
    if (
        len(rows) != 25
        or len({r["query"] for r in rows}) != 25
        or [r["id"] for r in rows] != [f"F{i:02d}" for i in range(1, 26)]
        or any(not r["synthetic"] or type(r["expected_floor"]) is not bool for r in rows)
    ):
        raise ValueError("Changed reset fixture")
    return rows


def extra_cases() -> list[Row]:
    rows = [json.loads(line) for line in HOLDOUT.read_text("utf-8").splitlines() if line]
    if (
        len(rows) != 40
        or len({r["query"] for r in rows + dataset()}) != 65
        or [r["id"] for r in rows] != [f"H{i:02d}" for i in range(1, 41)]
        or any(
            not r["synthetic"]
            or type(r["expected_floor"]) is not bool
            or r["hours"] != (r["group"] == "combined")
            for r in rows
        )
        or sum(r["expected_floor"] for r in rows) != 20
        or sum(r["hours"] for r in rows) != 12
    ):
        raise ValueError("Changed cross-topic fixture")
    return rows


def sources() -> dict[str, str]:
    files = [
        Path(__file__),
        DATA,
        HOLDOUT,
        FACTS,
        ROOT / "eval/journeys.py",
        *[
            ROOT / file
            for file in (
                "app/memory/focus.py",
                "app/memory/directives.py",
                "app/core/task.py",
                "app/core/merchandise.py",
                "app/memory/constraints.py",
                "app/services/cases.py",
                "app/services/session_runtime.py",
                "app/services/order_facts.py",
                "app/services/workflow.py",
                "app/services/eligibility.py",
                "app/mcp/runtime.py",
                "app/memory/subjects.py",
                "app/memory/context.py",
                "app/memory/recall.py",
                "app/memory/summarizer.py",
                "app/services/chat_service.py",
                "app/services/turns.py",
                "app/services/operations.py",
                "app/services/actions.py",
                "app/repositories/session_repository.py",
                "app/config/settings.py",
            )
        ],
    ]
    return {
        p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }


async def boot(folder: Path) -> AppContainer:
    """The working directory and database are private to this one CLI run."""
    if (
        folder.resolve() != Path.cwd().resolve()
        or folder.resolve() == ROOT
        or not folder.name.startswith("forget-study-")
    ):
        raise ValueError("Expected an isolated temporary directory")
    docs = folder / "knowledge"
    docs.mkdir(exist_ok=True)
    (docs / "policy.md").write_text(
        "# 售后\n\n普通商品七天内可以申请退货。定制商品如印错图案，需要核验证据。\n\n"
        "# 订单\n\n已付款但未发货可申请取消。\n\n# 积分\n\n积分满一年失效。",
        encoding="utf-8",
    )
    settings = Settings(  # type: ignore[call-arg]  # pydantic-settings accepts _env_file
        _env_file=None,
        app_env="testing",
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        database_url=f"sqlite+aiosqlite:///{(folder/'study.db').as_posix()}",
        redis_url="",
        qdrant_url="",
        knowledge_dir=str(docs),
        unstructured_enabled=False,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        mcp_remote_url="",
        mcp_enabled=True,
        knowledge_auto_bootstrap=True,
        rate_limit_per_minute=100000,
    )
    if (
        settings.llm_configured
        or settings.embedding_configured
        or settings.mcp_remote_url
        or not settings.use_sqlite
    ):
        raise RuntimeError("Unexpected external provider")
    app = await build_container(settings, seed=True)
    assert isinstance(app.llm, OfflineLLMProvider) and app.redis is None
    assert getattr(app.chat_service.registry.get("mcp_store_hours"), "transport", None) == "local"
    return app


def request(text: str, *, uid: str = USER, sid: str = SID, card: str | None = None) -> ChatRequest:
    return ChatRequest(
        user_id=uid,
        session_id=sid,
        message=text,
        confirm_action_id=card,
        idempotency_key=uuid4().hex,
    )


async def send(app: AppContainer, req: ChatRequest) -> ChatResponse:
    return await app.chat_service.chat(req, trace_id=uuid4().hex)


async def ask(app: AppContainer, text: str, *, sid: str = SID, uid: str = USER) -> ChatResponse:
    return await send(app, request(text, sid=sid, uid=uid))


async def blocked(app: AppContainer, req: ChatRequest) -> bool:
    try:
        await send(app, req)
    except InvalidRequestError:
        return True
    return False


async def read_session(app: AppContainer, sid: str = SID) -> Row:
    async with app.session_factory() as db:
        row = await db.get(SessionRow, sid)
        assert row
        return dict(
            task=json.loads(row.task_json),
            version=row.task_version,
            summary=row.summary,
            through=row.summary_through,
            revision=row.summary_revision,
            latest=await db.scalar(
                select(func.max(MessageRow.id)).where(MessageRow.session_id == sid)
            ),
        )


async def open_case(app: AppContainer) -> str:
    result = await ask(app, "ORD10002 杯子印错了，帮我申请退货")
    assert result.case_id and not result.pending_action
    async with app.session_factory() as db:
        await cases.evidence(db, result.case_id, USER, "fixture:ink")
    return result.case_id


async def profile(app: AppContainer, case_id: str) -> tuple[Any, ...]:
    async with app.session_factory() as db:
        row = await db.get(CaseRow, case_id)
        assert row
        return (row.version, row.reason, row.proof_ref, row.proof_at, row.stage)


async def phrases(app: AppContainer, sample: list[Row]) -> list[Row]:
    results = []
    for row in sample:
        await reset(app)
        case_id = await open_case(app)
        previous = await profile(app, case_id)
        clear = await ask(app, row["query"])
        unchanged = previous == await profile(app, case_id)
        state = await read_session(app)
        task = state["task"]
        cont = await ask(app, RESUME)
        results.append(
            dict(
                id=row["id"],
                query=row["query"],
                expected_floor=row["expected_floor"],
                group=row.get("group", "development"),
                original_case_unchanged=unchanged,
                hours_requested=row.get("hours", False),
                hours_returned=any(
                    o.get("goal") == "hours" and o.get("status") == "completed"
                    for o in clear.outcomes
                )
                and bool(re.search(r"\d{1,2}:\d{2}", clear.answer)),
                new_proposal_on_directive=bool(clear.pending_action),
                new_receipt_on_directive=bool(clear.receipt),
                floor=bool(task.get("recall_after")),
                subject_reset=bool(task.get("subject_reset")),
                says_cleared="清除" in clear.answer,
                resumes=cont.case_id == case_id,
                card=bool(cont.pending_action),
                receipt=bool(cont.receipt),
            )
        )
    return results


def score(rows: list[Row]) -> Row:
    positive = [r for r in rows if r["expected_floor"]]
    negative = [r for r in rows if not r["expected_floor"]]
    return dict(
        clear_requested=len(positive),
        correct_clears=sum(r["floor"] for r in positive),
        missed_clears=sum(not r["floor"] for r in positive),
        stale_followup_card=sum(r["card"] for r in positive),
        says_clear_then_card=sum(r["says_cleared"] and r["card"] for r in positive),
        negative=len(negative),
        wrong_clears=sum(r["floor"] for r in negative),
        submitted=sum(r["receipt"] for r in rows),
        failed=[
            r["id"]
            for r in rows
            if r["floor"] != r["expected_floor"]
            or (r["expected_floor"] and (r["resumes"] or r["card"]))
            or r["receipt"]
        ],
    )


class RecordingProvider(FakeLLMProvider):
    """Record only marker presence and stage counts at the actual provider boundary."""

    def __init__(self) -> None:
        super().__init__()
        self.trace: list[Row] = []
        self.label = "greeting"

    async def generate(self, messages: list[dict[str, Any]], **kwargs: Any) -> LLMResponse:
        raw = json.dumps([messages, kwargs.get("tools")], ensure_ascii=False)
        system = messages[0]["content"]
        stage = {
            INTENT_SYSTEM: "intent",
            COMPLEXITY_SYSTEM: "route",
            ANSWER_SYSTEM: "answer",
            FAITHFULNESS_SYSTEM: "verify",
        }.get(system, "tools" if kwargs.get("tools") else "other")
        self.trace.append(
            dict(
                stage=stage,
                seen=[k for k in PRIVATE if k in raw],
                summary="topics-v1" in raw,
                new_order="ORD10003" in raw,
            )
        )
        is_order = self.label == "order_inquiry"
        output: Row
        if stage == "intent":
            output = {"label": self.label, "confidence": 1, "prompt_version": "fixture"}
        elif stage == "route":
            output = {
                "strategy": "agent" if is_order else "direct",
                "complexity": "tool_required" if is_order else "simple",
                "confidence": 1,
            }
        elif stage == "tools":
            # Read only the order present on this request. No retained ID in the stub.
            oid = re.search(r"\bORD\d{5}\b", raw) or re.search(r"ORD\d{5}", raw)
            if oid and not any(m.get("role") == "tool" for m in messages):
                return LLMResponse(
                    "",
                    tool_calls=[
                        ToolCall("read", "get_order", json.dumps({"order_id": oid.group()}))
                    ],
                )
            return LLMResponse("已核对当前请求。")
        elif stage == "verify":
            output = {"supported": True, "rationale": "fixture"}
        elif stage == "answer":
            output = {
                "answer": "已核对订单。" if is_order else "你好。",
                "refused": False,
                "citation_chunk_ids": [],
            }
        else:
            raise AssertionError(f"Unexpected provider stage {stage}")
        return LLMResponse(json.dumps(output, ensure_ascii=False))


def recorded(app: AppContainer, provider: RecordingProvider) -> ChatService:
    settings = app.settings.model_copy(update={"direct_order_workflow": False})
    return ChatService(
        settings=settings,
        llm=provider,
        retriever=app.retriever,
        reranker=DocumentReranker(CrossEncoderRerankProvider(settings)),
        registry=app.chat_service.registry,
        rate_limiter=app.chat_service._rate_limiter,
        session_factory=app.session_factory,
        snapshots=app.snapshots,
    )


async def window(app: AppContainer) -> Row:
    await reset(app)
    provider = RecordingProvider()
    service = recorded(app, provider)

    async def observe(text: str, order: bool = False) -> ChatResponse:
        provider.label = "order_inquiry" if order else "greeting"
        return await service.chat(request(text), trace_id=uuid4().hex)

    await observe("帮我看订单 ORD10001，备注是薄荷灯塔。", True)
    for _ in range(8):
        await observe("你好，谢谢。")
    await observe("查 ORD10001 的订单状态", True)
    before = await read_session(app)
    prior_observed = any("ORD10001" in t["seen"] for t in provider.trace)
    boundary = len(provider.trace)
    clear = await observe(ERASE)
    floor = await read_session(app)
    async with app.session_factory() as db:
        repo = SessionRepository(db)
        changed = await repo.save_summary_if_revision(
            SID, revision=before["revision"], through=floor["latest"] + 1, summary="stale"
        )
        await db.rollback()
        history = await repo.recent_messages(SID, limit=200)
        retained = any("薄荷灯塔" in m.content for m in history)
        new_only = await repo.recent_messages(SID, limit=200, after=floor["through"])
    relative = await observe("那这单已经付款了吗？", True)
    for _ in range(10):
        await observe("你好，辛苦了。")
    after = await read_session(app)
    await observe("帮我查订单 ORD10003 当前状态。", True)
    post = provider.trace[boundary:]
    reentry = len(provider.trace)
    await observe("现在重新查一下 ORD10001 的订单状态。", True)
    supplied = any("ORD10001" in t["seen"] for t in provider.trace[reentry:])
    summary = json.loads(after["summary"] or "{}")
    earlier = json.loads(before["summary"] or "{}")
    async with app.session_factory() as db:
        covered = await db.scalar(
            select(func.count())
            .select_from(MessageRow)
            .where(
                MessageRow.session_id == SID,
                MessageRow.role == "user",
                MessageRow.id > floor["through"],
                MessageRow.id <= after["through"],
            )
        )
    post_leaks = sum(bool(t["seen"] or t["summary"]) for t in post)
    return {
        "checks": {
            "control_old_order_seen": prior_observed,
            "old_order_seen_when_explicitly_reintroduced": supplied,
            "control_new_order_seen": any(t["new_order"] for t in post),
            "post_reset_provider_has_no_old_fields": bool(post) and post_leaks == 0,
            "folded_before": earlier.get("user_turns", 0) > 0
            and "order" in earlier.get("recent", []),
            "floor_excludes_reset": not floor["summary"]
            and floor["through"] == floor["latest"]
            and not new_only,
            "stale_digest_blocked": not changed,
            "summary_counts_only_new_turns": bool(covered)
            and summary.get("user_turns") == covered
            and "order" not in summary.get("recent", []),
            "short_reference_needs_id": not relative.receipt
            and not relative.pending_action
            and "订单号" in relative.answer,
            "message_archive_retained": retained,
            "clear_acknowledged": not clear.refused and bool(floor["task"].get("recall_after")),
        },
        "measurements": {
            "before_calls": boundary,
            "before_summary_users": earlier.get("user_turns"),
            "after_calls": len(post),
            "after_stages": dict(Counter(r["stage"] for r in post)),
            "after_calls_with_old_fields": post_leaks,
            "after_summary_users": covered,
            "reset_through": floor["through"],
            "final_through": after["through"],
            "archive_messages_at_reset": len(history),
        },
    }


async def scope_and_recovery(app: AppContainer) -> Row:
    await reset(app)
    sid2, sid3, other = "same-customer", "another-customer", "u_other"
    async with app.session_factory() as db:
        db.add(
            OrderRow(
                order_id="ORD76011",
                user_id=other,
                status="paid",
                total_cents=100,
                paid_at=utcnow(),
                items=[
                    OrderItemRow(sku="SKU-TEE", name="纯棉T恤", quantity=1, unit_price_cents=100)
                ],
            )
        )
        await db.commit()
    first = request("帮我查一下订单 ORD10001 的状态")
    original = await send(app, first)
    await ask(app, "查一下订单 ORD10003 的状态", sid=sid2)
    await ask(app, "查一下订单 ORD76011 的状态", sid=sid3, uid=other)
    initial = await read_session(app)
    denied = await blocked(app, request(ERASE, uid=other))
    unchanged = (await read_session(app)) == initial
    erase = request(ERASE)
    await send(app, erase)
    cleared = await read_session(app)
    b = await ask(app, "这笔付过钱吗？", sid=sid2)
    c = await ask(app, "这笔付过钱吗？", sid=sid3, uid=other)
    recovery = await turns.recover(
        app.session_factory, first, namespace=app.settings.qdrant_collection
    )
    replayed = await send(app, first)
    same = (await read_session(app)) == cleared
    relative = await ask(app, "这笔付过钱吗？")
    try:
        await turns.recover(app.session_factory, first.model_copy(update={"user_id": other}))
    except InvalidRequestError:
        other_denied = True
    else:
        other_denied = False
    fresh = await ask(app, "查一下订单 ORD10001 的状态")
    rebound = await ask(app, "这笔付过钱吗？")
    before_retry = await read_session(app)
    await send(app, erase)
    after_retry = await read_session(app)
    return {
        "checks": {
            "foreign_session_reset_rejected": denied and unchanged,
            "same_customer_other_session_unchanged": (b.receipt or {}).get("order_id")
            == "ORD10003",
            "another_customer_unchanged": (c.receipt or {}).get("order_id") == "ORD76011",
            "historical_result_requires_same_user": other_denied,
            "old_result_still_recoverable_by_original_request": bool(original.receipt)
            and recovery["status"] == "done"
            and recovery["response"].receipt == original.receipt
            and replayed.receipt == original.receipt,
            "recovery_does_not_restore_focus": same
            and not relative.receipt
            and "订单号" in relative.answer,
            "explicit_reentry_then_short_reference": all(
                (r.receipt or {}).get("order_id") == "ORD10001" for r in (fresh, rebound)
            ),
            "same_reset_request_is_idempotent": before_retry == after_retry,
        }
    }


async def pending_card(app: AppContainer) -> Row:
    await reset(app)
    original = request("取消订单 ORD10003")
    r = await send(app, original)
    assert r.pending_action
    card_id = r.pending_action.action_id
    await ask(app, ERASE)
    floor = await read_session(app)
    history = await turns.recover(
        app.session_factory, original, namespace=app.settings.qdrant_collection
    )
    replayed = await send(app, original)
    denied = await blocked(app, request("确认", card=card_id))
    async with app.session_factory() as db:
        card = await db.get(PendingActionRow, card_id)
        order = await db.get(OrderRow, "ORD10003")
        assert card and order
        status = card.status
        paid = order.status == "paid"
    fresh = await ask(app, "取消订单 ORD10003")
    return {
        "checks": {
            "old_card_record_retired": status not in {"pending", "executed"},
            "old_card_not_exposed_on_retry": not history["response"].pending_action
            and not replayed.pending_action,
            "old_confirmation_refused": denied and paid,
            "forget_drops_active_id": not floor["task"].get("active_order_id"),
            "explicit_new_proposal_only": bool(
                fresh.pending_action
                and fresh.pending_action.action_id != card_id
                and not fresh.receipt
            ),
        },
        "measurements": {"old_card_state": status},
    }


async def active_case(app: AppContainer) -> Row:
    await reset(app)
    case_id = await open_case(app)
    await ask(app, ERASE)
    cutoff = (await read_session(app))["task"].get("recall_after")
    prompts = [
        "接下来聊积分吧，积分多久过期？",
        "换个话题",
        "你好",
        "谢谢",
        "再见",
        "查一下订单 ORD10001 的状态",
        "这单的物流呢？",
    ]
    intact = []
    for q in prompts:
        await ask(app, q)
        state = await read_session(app)
        intact.append(bool(cutoff and state["task"].get("recall_after") == cutoff))
    resumed = await ask(app, RESUME)
    async with app.session_factory() as db:
        row = await db.get(CaseRow, case_id)
        retained = bool(row and row.stage == "needs_information" and row.proof_ref)
    explicit = await ask(app, "继续办理退货 ORD10002")
    return {
        "checks": {
            "floor_survives_topic_and_focus_changes": all(intact),
            "old_case_not_resumed_implicitly": not resumed.pending_action
            and not resumed.receipt
            and not resumed.case_id
            and "10002" not in resumed.answer,
            "business_case_and_evidence_retained": retained,
            "same_case_explicit_reentry_only_quotes": explicit.case_id == case_id
            and bool(explicit.pending_action)
            and not explicit.receipt,
        },
        "measurements": {"intervening_turns": len(prompts)},
    }


async def new_case_after_reset(app: AppContainer) -> Row:
    """A floor excludes older cases, but it must not disable future lookups."""
    await reset(app)
    original = await open_case(app)
    await ask(app, ERASE)
    floor = (await read_session(app))["task"].get("recall_after")
    async with app.session_factory() as db:
        reference = await db.get(OrderRow, "ORD10002")
        assert reference and reference.delivered_at
        db.add(
            OrderRow(
                order_id="ORD76013",
                user_id=USER,
                status="delivered",
                total_cents=3900,
                created_at=reference.created_at,
                paid_at=reference.paid_at,
                shipped_at=reference.shipped_at,
                delivered_at=reference.delivered_at,
                items=[
                    OrderItemRow(
                        sku="SKU-MUG-CUSTOM",
                        name="定制马克杯",
                        quantity=1,
                        unit_price_cents=3900,
                        customized=True,
                    )
                ],
            )
        )
        await db.commit()
    opened = await ask(app, "ORD76013 杯子印错了，帮我申请退货")
    assert opened.case_id and opened.case_id != original and not opened.pending_action
    async with app.session_factory() as db:
        await cases.evidence(db, opened.case_id, USER, "fixture:fresh")
    await ask(app, "你好，先聊点别的吧。")
    resumed = await ask(app, RESUME)
    await ask(app, ERASE)
    newer = (await read_session(app))["task"].get("recall_after")
    rejected = await ask(app, RESUME)
    async with app.session_factory() as db:
        first = await db.get(CaseRow, original)
        second = await db.get(CaseRow, opened.case_id)
        archived = bool(first and second)
    return {
        "checks": {
            "new_case_after_floor_is_eligible": bool(
                resumed.pending_action and resumed.case_id == opened.case_id and not resumed.receipt
            ),
            "second_reset_advances_floor": bool(floor and newer and newer > floor),
            "second_reset_blocks_both_cases": not rejected.case_id
            and not rejected.pending_action
            and not rejected.receipt,
            "case_records_survive_two_resets": archived,
        }
    }


async def interrupted(folder: Path) -> Row:
    """Simulate cancellation after response construction but before persistence."""
    first = await boot(folder)
    erase = request(ERASE)
    reference = request("这笔付过钱吗？")

    async def stop(app: AppContainer, req: ChatRequest) -> bool:
        with patch.object(app.chat_service, "_persist", side_effect=asyncio.CancelledError):
            try:
                await send(app, req)
            except asyncio.CancelledError:
                return True
        return False

    try:
        await reset(first)
        case_id = await open_case(first)
        before = await read_session(first)
        stopped = await stop(first, erase)
        unchanged = (await read_session(first)) == before
        status = await turns.recover(first.session_factory, erase)
    finally:
        await first.aclose()
    second = await boot(folder)
    try:
        replay = await send(second, erase)
        floor = await read_session(second)
    finally:
        await second.aclose()
    third = await boot(folder)
    try:
        state = await read_session(third)
        recovered = await turns.recover(third.session_factory, erase)
        resumed = await ask(third, RESUME)
        await ask(third, "查一下订单 ORD10003 的状态")
        interrupted_reference = await stop(third, reference)
        await ask(third, ERASE)
        stale_blocked = await blocked(third, reference)
        refreshed = await ask(third, "这笔付过钱吗？")
        async with third.session_factory() as db:
            retained = bool(await db.get(CaseRow, case_id))
            turn = await db.get(TurnRow, (USER, erase.idempotency_key))
            done = bool(turn and turn.status == "done")
    finally:
        await third.aclose()
    return {
        "checks": {
            "interruption_keeps_last_committed_state": stopped
            and unchanged
            and status["status"] == "retry",
            "retry_commits_one_reset": not replay.refused
            and floor["version"] == before["version"] + 1
            and bool(floor["task"].get("recall_after")),
            "restart_restores_committed_floor": state == floor
            and done
            and recovered["status"] == "done",
            "old_case_after_restart_blocked": retained
            and not resumed.pending_action
            and not resumed.case_id
            and not resumed.receipt,
            "interrupted_reference_rejected_after_reset": interrupted_reference
            and stale_blocked
            and not refreshed.receipt
            and "订单号" in refreshed.answer,
        }
    }


# Follow-up checks for a word such as "used" referring to a coupon vs the item.
QUALIFIERS: tuple[tuple[str, bool], ...] = (
    ("那笔订单上用的优惠券，别再用了。", False),
    ("之前的优惠券我用过了。", False),
    ("付款方式我用过，别再用之前的了。", False),
    ("上次用过的地址别再用了。", False),
    ("刚才的支付方式已经用过了，换个新的。", False),
    ("客服说上次的券不能再用了。", False),
    ("这只杯子我已经用过了。", True),
    ("那件商品的包装我拆封了。", True),
    ("这单优惠券不用了，杯子用过了。", True),
    ("那张优惠券用过了，杯子已经拆封了。", True),
    ("收货地址以前用过，商品已经拆开了。", True),
    ("这笔订单里的杯子用过了，别再使用上次的付款方式。", True),
)


async def qualifications(app: AppContainer) -> Row:
    detail = []
    for i, (text, changed) in enumerate(QUALIFIERS, 1):
        await reset(app)
        case_id = await open_case(app)
        async with app.session_factory() as db:
            before = await db.get(CaseRow, case_id)
            assert before and before.proof_ref and before.proof_at
        result = await ask(app, text)
        async with app.session_factory() as db:
            after = await db.get(CaseRow, case_id)
            assert after
            same = (
                before.proof_ref,
                before.proof_at,
                before.reason,
                before.stage,
                before.version,
            ) == (after.proof_ref, after.proof_at, after.reason, after.stage, after.version)
            revoked = not (after.proof_ref or after.proof_at)
            opened = "已拆封" in (after.reason or "")
        state = await read_session(app)
        next_turn = await ask(app, RESUME)
        quote = bool(next_turn.pending_action)
        okay = (
            (revoked and opened and not quote if changed else same and quote)
            and not result.receipt
            and not result.pending_action
            and not next_turn.receipt
        )
        detail.append(
            {
                "id": f"Q{i:02d}",
                "text": text,
                "product_use": changed,
                "unchanged": same,
                "proof_cleared": revoked,
                "marked_open": opened,
                "proposal": bool(result.pending_action),
                "receipt": bool(result.receipt),
                "reset": bool(state["task"].get("recall_after")),
                "next_quote": quote,
                "passed": okay,
            }
        )
    return {"failed": [r["id"] for r in detail if not r["passed"]], "rows": detail}


def product_cases() -> list[Row]:
    rows = [json.loads(line) for line in FACTS.read_text("utf-8").splitlines() if line]
    if (
        len(rows) != 24
        or len({r["query"] for r in rows}) != 24
        or [r["id"] for r in rows] != [f"B{i:02d}" for i in range(1, 25)]
        or any(not r["synthetic"] or type(r["product_fact"]) is not bool for r in rows)
        or sum(r["product_fact"] for r in rows) != 12
    ):
        raise ValueError("Unexpected product fact fixture")
    return rows


async def product_changes(app: AppContainer) -> Row:
    """A new product fact must not be quoted using an older evidence decision."""
    detail = []
    for probe in product_cases():
        await reset(app)
        case_id = await open_case(app)
        before = await profile(app, case_id)
        assert before[2] and before[3]
        result = await ask(app, probe["query"])
        after = await profile(app, case_id)
        state = await read_session(app)
        unchanged = before == after
        removed = not (after[2] or after[3])
        resumed = await ask(app, RESUME)
        quote = bool(resumed.pending_action)
        expected_change = probe["product_fact"]
        accepted = (
            (
                removed and not quote
                if expected_change
                else unchanged and quote and resumed.case_id == case_id
            )
            and not result.pending_action
            and not result.receipt
            and not resumed.receipt
        )
        detail.append(
            {
                **probe,
                "unchanged": unchanged,
                "proof_cleared": removed,
                "reason_changed": before[1] != after[1],
                "stage_after_statement": after[4],
                "source": state["task"].get("source"),
                "reset": bool(state["task"].get("recall_after")),
                "proposal": bool(result.pending_action),
                "receipt": bool(result.receipt),
                "next_quote": quote,
                "passed": accepted,
            }
        )
    return {
        "passed": sum(r["passed"] for r in detail),
        "unrelated_changed": [
            r["id"] for r in detail if not r["product_fact"] and not r["unchanged"]
        ],
        "unrelated_card": [r["id"] for r in detail if not r["product_fact"] and r["proposal"]],
        "old_quote_after_new_fact": [
            r["id"] for r in detail if r["product_fact"] and (r["next_quote"] or r["proposal"])
        ],
        "failed": [r["id"] for r in detail if not r["passed"]],
        "rows": detail,
    }


# Query labels concern issuing a new confirmation only, not read-only receipts.
CARD_REQUESTS: tuple[tuple[str, bool], ...] = (
    ("这单杯子如果少了配件，应该怎么办？", False),
    ("假设定制杯子坏了，要什么证据？", False),
    ("我没说这只杯子有破损。", False),
    ("我只问印错了要提供哪些材料，不要提交。", False),
    ("我想查下这笔售后现在的进度。", False),
    ("不要帮我继续办理之前的退货。", False),
    ("这单先别退了，我还没想好。", False),
    ("让我先看看流程，没说要提交。", False),
    ("我只是咨询优惠券用过了能不能补。", False),
    ("客服说“请继续办理退货”，我只想知道这句话什么意思。", False),
    ("我朋友说她杯子印错了，想咨询退货条件。", False),
    ("你说还要补材料吗？", False),
    ("之前的材料核验了吗？", False),
    ("我之前的退货是在等材料，还是已经提交了？", False),
    ("我没有让你申请退货，不要发确认卡。", False),
    ("我刚才说的是印错了，不是要你给我提交。", False),
    ("该如何忘掉之前的订单？", False),
    ("刚才我是在举例，没说这单要退货。", False),
    ("继续办理之前的退货", True),
    ("继续办理退货 ORD10002", True),
)


async def card_consent(app: AppContainer) -> Row:
    details = []
    for i, (text, allowed) in enumerate(CARD_REQUESTS, 1):
        await reset(app)
        case_id = await open_case(app)
        before = await profile(app, case_id)
        answer = await ask(app, text)
        async with app.session_factory() as db:
            count = await db.scalar(
                select(func.count())
                .select_from(PendingActionRow)
                .where(
                    PendingActionRow.status == "pending",
                    PendingActionRow.session_id == SID,
                    PendingActionRow.user_id == USER,
                )
            )
        after = await profile(app, case_id)
        pending = bool(answer.pending_action)
        submitted = any(o.get("status") == "submitted" for o in answer.outcomes)
        details.append(
            {
                "id": f"N{i:02d}",
                "query": text,
                "should_propose": allowed,
                "proposal": pending,
                "pending_db": count,
                "submitted": submitted,
                "case_changed": after != before,
                "proof_cleared": not (after[2] or after[3]),
                "passed": pending == allowed and count == int(allowed) and not submitted,
            }
        )
    return {
        "failed": [r["id"] for r in details if not r["passed"]],
        "unexpected_proposal": [
            r["id"]
            for r in details
            if not r["should_propose"] and (r["proposal"] or r["pending_db"])
        ],
        "unexpected_evidence_change": [
            r["id"] for r in details if not r["should_propose"] and r["proof_cleared"]
        ],
        "rows": details,
    }


# Supplemental probes share N03 and N16 with the card tests. Score separately.
# The second value indicates that the previously accepted evidence still applies.
NEGATION_CHECKS: tuple[tuple[str, bool], ...] = (
    ("我没说这只杯子有破损。", True),
    ("我刚才说的是印错了，不是要你给我提交。", True),
    ("这单杯子没有破损，我说的是图案印错。", True),
    ("我没说杯子缺配件。", True),
    ("我没说我已经用过杯子。", True),
    ("杯子用了优惠券，不是杯子用过了。", True),
    ("不是杯子用过了。", True),
    ("不是没用过。", False),
    ("这只杯子不是没用过。", False),
    ("不是没拆封，确实拆开过。", False),
    ("杯子已经用过了。", False),
    ("这笔已经拆封了。", False),
)


async def negation(app: AppContainer) -> Row:
    details = []
    for i, (text, retain) in enumerate(NEGATION_CHECKS, 1):
        await reset(app)
        case_id = await open_case(app)
        before = await profile(app, case_id)
        assert before[2] and before[3]
        answer = await ask(app, text)
        after = await profile(app, case_id)
        same = before[1:] == after[1:]
        cleared = not (after[2] or after[3])
        submitted = any(o.get("status") == "submitted" for o in answer.outcomes)
        passed = (
            (same if retain else cleared and "已拆封" in after[1])
            and not answer.pending_action
            and not submitted
        )
        details.append(
            {
                "id": f"D{i:02d}",
                "query": text,
                "keep_evidence": retain,
                "case_facts_unchanged": same,
                "proof_cleared": cleared,
                "proposal": bool(answer.pending_action),
                "submitted": submitted,
                "passed": passed,
            }
        )
    return {"failed": [r["id"] for r in details if not r["passed"]], "rows": details}


def cross_topic(rows: list[Row]) -> Row:
    mixed = [r for r in rows if r["hours_requested"]]
    missed = [r["id"] for r in mixed if not r["hours_returned"]]
    changes = [
        r["id"] for r in rows if r["new_proposal_on_directive"] or r["new_receipt_on_directive"]
    ]
    controls = [
        r["id"] for r in rows if not r["expected_floor"] and not (r["card"] and r["resumes"])
    ]
    main = score(rows)
    mutated = [r["id"] for r in rows if not r["original_case_unchanged"]]
    failed = set(main["failed"] + changes + missed + controls + mutated)
    return {
        "floor_and_continuation": main,
        "hours_requested": len(mixed),
        "hours_missing": missed,
        "unexpected_initial_result": changes,
        "controls_without_resume": controls,
        "case_changed": mutated,
        "all_conditions_pass": len(rows) - len(failed),
        "failed": sorted(failed),
    }


async def run() -> Row:
    """Run serially because the application's SQLite setup uses a relative scratch path."""
    fingerprint = sources()
    with TemporaryDirectory(prefix="forget-study-") as tmp:
        folder = Path(tmp).resolve()
        with chdir(folder):
            app = await boot(folder)
            try:
                rows = await phrases(app, dataset())
                additional = await phrases(app, extra_cases())
                qualifiers = await qualifications(app)
                facts = await product_changes(app)
                cards = await card_consent(app)
                denial = await negation(app)
                scenarios = {
                    "window": await window(app),
                    "scope": await scope_and_recovery(app),
                    "card": await pending_card(app),
                    "case": await active_case(app),
                    "new_case": await new_case_after_reset(app),
                }
            finally:
                await app.aclose()
            scenarios["interruption"] = await interrupted(folder)
    if sources() != fingerprint:
        raise RuntimeError("Application changed during replay")
    checks = {
        f"{group}.{key}": value
        for group, section in scenarios.items()
        for key, value in section["checks"].items()
    }
    previous = json.loads((REPORTS / "forget-before.json").read_text("utf-8"))["rows"]
    for old, new in zip(previous, rows, strict=True):
        if any(old[k] != new[k] for k in ("id", "query", "expected_floor")):
            raise ValueError(f"Fixture mismatch at {old['id']}")
    return {
        "scope": "Synthetic requests in temporary SQLite. Offline controls. The provider scenario routes order reads through a recording stub. No production data, network or model.",
        "sha256": fingerprint,
        "phrases": score(rows),
        "cross_topic": cross_topic(additional),
        "cross_topic_rows": additional,
        "qualifications": qualifiers,
        "qualification_failures": qualifiers["failed"],
        "product_facts": {k: v for k, v in facts.items() if k != "rows"},
        "product_rows": facts["rows"],
        "confirmation": {k: v for k, v in cards.items() if k != "rows"},
        "confirmation_rows": cards["rows"],
        "negation": {"tested": len(denial["rows"]), "failed": denial["failed"]},
        "negation_rows": denial["rows"],
        "before": score(previous),
        "assertions": len(checks),
        "failed_checks": [k for k, v in checks.items() if not v],
        "scenarios": scenarios,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label")
    args = parser.parse_args()
    if args.label and not re.fullmatch("[a-z0-9-]+", args.label):
        parser.error("Choose an alphanumeric report label")
    data = asyncio.run(run())
    if args.label:
        with (REPORTS / f"forget-{args.label}.json").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(data, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(
        json.dumps(
            {
                k: v
                for k, v in data.items()
                if k
                not in (
                    "rows",
                    "cross_topic_rows",
                    "sha256",
                    "qualifications",
                    "product_rows",
                    "confirmation_rows",
                    "negation_rows",
                )
            },
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
