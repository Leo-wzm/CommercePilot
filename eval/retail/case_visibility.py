"""Measure observable cross-session case behavior on one disposable local SQLite database."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from typing import Any

from pydantic import SecretStr
from sqlalchemy import event, func, select
from starlette.requests import Request

from app.api.routes.chat import case_status
from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.repositories.models import AuditLogRow, RefundRow, TicketRow
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import cases, turns
from app.services.container import AppContainer, build_container
from eval.fixture_store import scratch

USER = "u_demo"


async def measure(app: AppContainer, samples: int = 20) -> dict[str, Any]:
    """Run the actual chat and read paths without an HTTP server or operator credentials."""
    chat = app.chat_service
    db_factory = app.session_factory
    request = Request({"type": "http", "method": "GET", "headers": []})
    counts: list[str] = []
    costs = {}
    checks: dict[str, bool] = {}
    observations: dict[str, str] = {}

    def record_sql(_conn, _cursor, statement, *_args):
        counts.append(statement.split(maxsplit=1)[0].upper())

    async def send(sid: str, message: str, key: str, card: str | None = None) -> ChatResponse:
        return await chat.chat(
            ChatRequest(
                message=message,
                session_id=sid,
                user_id=USER,
                idempotency_key=key,
                confirm_action_id=card,
            ),
            trace_id=key,
        )

    async def read(case: str, sid: str, user: str = USER) -> str:
        try:
            data = await case_status(case, sid, request, user, app)
        except InvalidRequestError:
            return "denied"
        return str(data["status"])

    async def observe(label: str, case: str, sid: str, expected: str) -> None:
        observations[label] = await read(case, sid)
        checks[label] = observations[label] == expected

    async def benchmark(label: str, case: str, sid: str) -> None:
        timings = []
        counts.clear()
        event.listen(app.engine.sync_engine, "before_cursor_execute", record_sql)
        try:
            for _ in range(samples):
                start = perf_counter()
                await read(case, sid)
                timings.append((perf_counter() - start) * 1000)
        finally:
            event.remove(app.engine.sync_engine, "before_cursor_execute", record_sql)
        costs[label] = {
            "samples": samples,
            "median_ms": round(median(timings), 3),
            "sql_per_read": len(counts) / samples,
            "writes": sum(op in {"INSERT", "UPDATE", "DELETE"} for op in counts),
        }

    first = await send("desk-a", "订单 ORD10001 转人工", "open")
    other = await send("desk-b", "订单 ORD10001 转人工", "join")
    assert first.case_id and first.receipt and other.receipt
    case = first.case_id
    ticket = first.receipt["ticket_id"]
    checks["shared_ticket"] = other.case_id == case and other.receipt["ticket_id"] == ticket
    await observe("secondary_at_join", case, "desk-b", "registered")
    await benchmark("secondary_at_join", case, "desk-b")
    await send("desk-b", "查订单 ORD10003", "switch")
    await send("unlinked", "查订单 ORD10001", "unrelated")
    await observe("secondary_after_switch", case, "desk-b", "registered")
    await observe("same_user_unlinked", case, "unlinked", "denied")
    checks["different_user_denied"] = await read(case, "desk-b", "anonymous") == "denied"
    async with db_factory() as db:
        await cases.handle(db, ticket, "operator", None)
        await cases.handle(db, ticket, "operator", "处理完成")
    await observe("secondary_after_resolution", case, "desk-b", "resolved")
    await observe("owner_after_resolution", case, "desk-a", "resolved")

    proposal = await send("refund-a", "帮我申请退款 ORD10003", "refund-a")
    alternate = await send("refund-b", "帮我申请退款 ORD10003", "refund-b")
    cancel = await send("cancel", "请取消订单 ORD10003", "cancel")
    assert proposal.pending_action and alternate.pending_action and cancel.pending_action
    assert alternate.case_id and cancel.case_id
    await observe("current_quote", alternate.case_id, "refund-b", "pending")
    await benchmark("current_quote", alternate.case_id, "refund-b")
    action = proposal.pending_action.action_id
    submitted = await send("refund-a", "确认", "confirm", action)
    repeated = await send("refund-a", "确认", "confirm", action)
    duplicate = await send("refund-a", "确认", "confirm-again", action)
    checks["same_key_exact_replay"] = submitted == repeated
    observations["new_key_same_card"] = duplicate.outcomes[0]["status"]
    checks["new_key_same_card"] = observations["new_key_same_card"] == "existing"
    checks["single_receipt"] = bool(
        submitted.receipt
        and duplicate.receipt
        and submitted.receipt["refund_id"] == duplicate.receipt["refund_id"]
    )
    for label, quote, expected in (
        ("other_refund", alternate, "existing"),
        ("other_cancel", cancel, "stale"),
    ):
        assert quote.case_id and quote.pending_action
        inspected = await chat.actions.inspect(
            quote.pending_action.action_id, USER, quote.session_id
        )
        checks[label + "_action"] = inspected["status"] == expected
        await observe(label + "_case", quote.case_id, quote.session_id, expected)
    await benchmark("other_refund", alternate.case_id, "refund-b")
    recovered = await turns.recover(
        db_factory,
        ChatRequest(
            user_id=USER,
            session_id="refund-b",
            message="帮我申请退款 ORD10003",
            idempotency_key="refund-b",
        ),
        namespace=app.settings.qdrant_collection,
    )
    checks["recover_inactive_quote"] = (
        recovered["status"] == "done"
        and recovered["response"].pending_action is None
        and recovered["response"].outcomes[0]["status"] == "existing"
    )
    async with db_factory() as db:
        checks["one_ticket"] = await db.scalar(select(func.count()).select_from(TicketRow)) == 1
        checks["one_refund"] = await db.scalar(select(func.count()).select_from(RefundRow)) == 1
        checks["one_refund_audit"] = (
            await db.scalar(
                select(func.count())
                .select_from(AuditLogRow)
                .where(AuditLogRow.action == "create_refund")
            )
            == 1
        )
    checks["case_reads_no_dml"] = all(item["writes"] == 0 for item in costs.values())
    return {
        "passed": sum(checks.values()),
        "total": len(checks),
        "checks": checks,
        "observations": observations,
        "case_read_cost": costs,
    }


async def main() -> None:
    root = scratch(Path(__file__).resolve().parents[2])
    with TemporaryDirectory(prefix="case-visibility-", dir=root) as local:
        folder = Path(local).resolve()
        kb = folder / "knowledge"
        kb.mkdir()
        (kb / "return_policy.md").write_text(
            "# 退货政策\n普通商品七天内可以申请退货。", encoding="utf-8"
        )
        # Pydantic's runtime-only input source options are not model fields.
        source_options: dict[str, Any] = {"_env_file": None}
        settings = Settings(
            **source_options,
            app_env="testing",
            database_url=f"sqlite+aiosqlite:///{(folder / 'study.db').as_posix()}",
            knowledge_dir=str(kb),
            redis_url="",
            qdrant_url="",
            customer_tokens={},
            deepseek_api_key=SecretStr(""),
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            unstructured_enabled=False,
            mcp_enabled=False,
            knowledge_auto_bootstrap=True,
        )
        app = await build_container(settings, seed=True)
        try:
            result = await measure(app)
            print(json.dumps(result, ensure_ascii=False, indent=2))
            if result["passed"] != result["total"]:
                raise SystemExit(1)
        finally:
            await app.aclose()


if __name__ == "__main__":
    asyncio.run(main())
