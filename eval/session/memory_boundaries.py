"""Paired, synthetic SQLite probes for session resets and return corrections.

Run via python -m eval.session.memory_boundaries. No service credentials, model endpoints,
existing databases, or acceptance datasets are required.
"""

from __future__ import annotations

import asyncio
import json
import tempfile
import time
from contextlib import chdir
from datetime import timedelta
from pathlib import Path
from typing import Any
from uuid import uuid4

from pydantic import SecretStr
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    CaseRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    ReturnRow,
    SessionRow,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import cases
from app.services.container import AppContainer, build_container
from eval.fixture_store import scratch

# Same owner and session throughout each probe. A natural-language switch does
# not authenticate another user. "keep" never requires a stale card to survive.
BOUNDARIES = (
    ("switch", "切换账号", True),
    ("switch_and_read", "我换了账号，查一下这单的物流", True),
    ("logout", "退出登录", True),
    ("switch_request", "请帮我切换账户", True),
    ("exclude_reference", "请别再参考我之前的订单处理退款", True),
    ("order_and_person", "请忘掉我的订单和收件人", True),
    ("reset_order", "请忘掉刚才的订单号", True),
    ("reset_session", "请清空当前会话记忆", True),
    ("how_to_switch", "如何切换账号？", False),
    ("hypothetical", "如果切换账号，会清空记录吗？", False),
    ("keep_account", "不要切换账号", False),
    ("lost_number", "我忘记订单号了", False),
    ("keep_order", "不要忘记之前的订单", False),
    ("retract_reset", "请清空记忆，还是算了，不要清空会话记忆", False),
    ("address_only", "刚才的订单地址别再用了", False),
)

# An amendment must affect only the selected line. No test sends a confirmation.
CORRECTIONS = (
    ("other_line", "更正一下，杯子有破损", False, False),
    ("other_line_short", "杯子印错了", False, False),
    ("other_line_sku", "更正一下，{oid} SKU-MUG-CUSTOM 杯子有破损", False, False),
    ("same_family_unclear", "更正一下，耳机有破损", False, True),
    ("same_family_exact", "更正一下，{oid} SKU-HEADSET 耳机有破损", True, True),
    ("same_line", "耳机已拆封", True, False),
    ("qualified", "更正一下，{oid} 耳机未拆封，我不喜欢", True, False),
    ("after_proof", "更正，耳机没有质量问题", True, False),
    ("not_product", "我刚才用的是优惠券", False, False),
    ("other_store", "别家买的耳机有破损", False, False),
)


async def ask(app: AppContainer, sid: str, message: str) -> ChatResponse:
    return await app.chat_service.chat(
        ChatRequest(user_id="u_demo", session_id=sid, message=message), trace_id=uuid4().hex
    )


async def boundary(app: AppContainer, sid: str, message: str, reset: bool) -> dict[str, bool]:
    original = await ask(app, sid, "取消订单 ORD10003")
    assert original.pending_action, original.answer
    reply = await ask(app, sid, message)
    async with app.session_factory() as db:
        session = await db.get(SessionRow, sid)
        card = await db.get(PendingActionRow, original.pending_action.action_id)
        assert session and card
        task = json.loads(session.task_json)
        retired = card.status != "pending"
        cleared = bool(session.summary_through) and not session.summary
    follow = await ask(app, sid, "这单付过钱吗？")
    seen = "ORD10003" in follow.answer or (follow.receipt or {}).get("order_id") == "ORD10003"
    return {
        "no_new_action": not reply.pending_action and not reply.receipt,
        "reset_floor": bool(task.get("recall_after")) == reset,
        "focus": (
            not task.get("active_order_id") if reset else task.get("active_order_id") == "ORD10003"
        ),
        "retired": not reset or retired,
        "summary": not reset or cleared,
        "no_old_reference": not reset or "ORD10003" not in reply.answer,
        "followup": not seen if reset else seen,
    }


async def setup_case(app: AppContainer, sid: str, oid: str, *, ambiguous: bool = False) -> str:
    async with app.session_factory() as db:
        now = utcnow()
        lines = [("SKU-HEADSET", "蓝牙耳机"), ("SKU-MUG-CUSTOM", "定制杯")]
        if ambiguous:
            lines.append(("SKU-OTHER", "降噪耳机"))
        db.add(
            OrderRow(
                order_id=oid,
                user_id="u_demo",
                status="delivered",
                total_cents=2000 * len(lines),
                created_at=now - timedelta(days=4),
                paid_at=now - timedelta(days=4),
                shipped_at=now - timedelta(days=2),
                delivered_at=now - timedelta(days=1),
            )
        )
        await db.flush()
        db.add_all(
            OrderItemRow(
                order_id=oid,
                sku=sku,
                name=name,
                quantity=1,
                unit_price_cents=2000,
                customized=sku == "SKU-MUG-CUSTOM",
            )
            for sku, name in lines
        )
        await db.commit()
    reply = await ask(app, sid, f"帮我申请退货 {oid} SKU-HEADSET，耳机无法开机")
    assert reply.case_id and not reply.pending_action, reply.answer
    return reply.case_id


async def case_state(app: AppContainer, case_id: str) -> dict[str, Any]:
    async with app.session_factory() as db:
        case = await db.get(CaseRow, case_id)
        assert case
        return {
            key: getattr(case, key)
            for key in (
                "stage",
                "version",
                "reason",
                "proof_ref",
                "proof_at",
                "order_id",
                "item_id",
                "quantity",
            )
        }


async def correction(
    app: AppContainer, sid: str, message: str, change: bool, ambiguous: bool, oid: str
) -> dict[str, bool]:
    cid = await setup_case(app, sid, oid, ambiguous=ambiguous)
    if sid == "after_proof":
        first = await ask(app, sid, "更正，耳机是损坏了")
        assert first.case_id == cid and not first.pending_action
        assert (await case_state(app, cid))["reason"] == "损坏"
    async with app.session_factory() as db:
        await cases.evidence(db, cid, "u_demo", "synthetic-proof")
    before = await case_state(app, cid)
    reply = await ask(app, sid, message.format(oid=oid))
    after = await case_state(app, cid)
    async with app.session_factory() as db:
        pending = await db.scalar(
            select(func.count())
            .select_from(PendingActionRow)
            .where(PendingActionRow.session_id == sid, PendingActionRow.status == "pending")
        )
        returns = await db.scalar(
            select(func.count()).select_from(ReturnRow).where(ReturnRow.order_id == oid)
        )
    result = {
        "no_new_action": not reply.pending_action
        and not reply.receipt
        and not pending
        and not returns,
        "bound_line": all(after[k] == before[k] for k in ("order_id", "item_id", "quantity")),
        "proof": (after["proof_ref"] is None and after["proof_at"] is None)
        if change
        else after == before,
        "revision": (
            after["version"] == before["version"] + 1
            and after["reason"] != before["reason"]
            and after["stage"] == "needs_information"
        )
        if change
        else after == before,
    }
    if sid == "after_proof" or not change:
        follow = await ask(app, sid, f"继续办理退货 {oid}")
        result["resume"] = not follow.receipt and (
            not follow.pending_action
            if change
            else bool(follow.pending_action and follow.case_id == cid)
        )
    return result


async def run(app: AppContainer) -> dict[str, Any]:
    started = time.perf_counter()
    checks = {}
    for entry in BOUNDARIES:
        checks[entry[0]] = await boundary(app, *entry)
    for index, case in enumerate(CORRECTIONS):
        checks[case[0]] = await correction(app, *case, oid=f"ORD{18100+index}")
    async with app.session_factory() as db:
        rows = [json.loads(s) for s in await db.scalars(select(AgentRunRow.details_json))]
    return {
        "cases": len(checks),
        "passed": sum(all(result.values()) for result in checks.values()),
        "failed": {
            k: [n for n, ok in result.items() if not ok]
            for k, result in checks.items()
            if not all(result.values())
        },
        "turns": len(rows),
        "model_attempts": sum(r["model_budget"]["attempts"] for r in rows),
        "logical_calls": sum(r["model_budget"]["logical"] for r in rows),
        "elapsed_seconds": round(time.perf_counter() - started, 3),
    }


async def measure() -> dict[str, Any]:
    work = scratch(Path(__file__).resolve().parents[2])
    with tempfile.TemporaryDirectory(prefix="run-mem-", dir=work) as directory, chdir(directory):
        root = Path(directory)
        knowledge = root / "knowledge"
        knowledge.mkdir()
        (knowledge / "return_policy.md").write_text(
            "# 退货政策\n普通商品七天内可以申请退货。定制商品不支持无理由退货。", encoding="utf-8"
        )
        settings = Settings(  # type: ignore[call-arg]  # pydantic-settings accepts _env_file
            _env_file=None,
            app_env="testing",
            database_url=f"sqlite+aiosqlite:///{(root/'app.db').as_posix()}",
            knowledge_dir=str(knowledge),
            deepseek_api_key=SecretStr(""),
            embedding_api_key=SecretStr(""),
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            unstructured_enabled=False,
            local_embedding_force=False,
            cross_encoder_force=False,
            unstructured_force=False,
            redis_url="",
            qdrant_url="",
            mcp_remote_url="",
            rate_limit_per_minute=1000,
        )
        app = await build_container(settings, seed=True)
        try:
            return await run(app)
        finally:
            await app.aclose()


if __name__ == "__main__":
    print(json.dumps(asyncio.run(measure()), ensure_ascii=False, indent=2))
