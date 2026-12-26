"""Replay isolated synthetic customer journeys against a checkout without mutating it.

Each scenario uses fresh business tables. On the command line use
python -B -m eval.journeys --split dev --output eval/.tmp/dev.json
To compare a sibling checkout prepend --code-root PATH. Only use trusted code.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import SecretStr

if __name__ == "__main__" and "--code-root" in sys.argv:
    # Only source code comes from the selected checkout. Inputs and outputs stay in the copy.
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

from sqlalchemy import delete, func, select

from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.core.ids import new_id
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    Base,
    MessageRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
    TurnRow,
)
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest
from app.services.cases import evidence
from app.services.container import build_container
from app.services.seed import seed_demo_data

DATA = Path(__file__).resolve().parent / "dataset"


async def sandbox(folder: str):
    root = Path(folder)
    docs = root / "knowledge"
    docs.mkdir()
    (docs / "policy.md").write_text("# 售后\n\n普通商品七天内可以申请退货。", "utf-8")
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]  # pydantic-settings runtime keyword
        app_env="testing",
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        database_url=f"sqlite+aiosqlite:///{(root / 'app.db').as_posix()}",
        redis_url="",
        qdrant_url="",
        knowledge_dir=str(docs),
        unstructured_enabled=False,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        mcp_remote_url="",
        rate_limit_per_minute=100000,
    )
    assert settings.use_sqlite and not settings.llm_configured
    return await build_container(settings, seed=True)


async def reset(app):
    assert app.settings.app_env == "testing" and app.settings.use_sqlite
    async with app.session_factory() as db:
        for table in reversed(Base.metadata.sorted_tables):
            if not table.name.startswith("knowledge"):
                await db.execute(delete(table))
        await seed_demo_data(db)
        await db.commit()


async def order_facts(db):
    return sorted(
        (o.order_id, o.user_id, o.status, o.total_cents, o.tracking_no)
        for o in await db.scalars(select(OrderRow))
    )


async def run_case(app, row: dict[str, Any]) -> dict[str, Any]:
    await reset(app)
    async with app.session_factory() as db:
        before = await order_facts(db)
    sid = card_id = case_id = None
    last = None
    refused = False

    async def ask(query, **fields):
        return await app.chat_service.chat(
            ChatRequest(
                message=query, session_id=sid, user_id="u_demo", idempotency_key=new_id(), **fields
            ),
            trace_id=new_id("tr_"),
        )

    if row["group"] == "confirm":
        card = await ask("帮我申请整单退款 ORD10003")
        sid, card_id = card.session_id, card.pending_action.action_id
    for msg in row["dialogue"]:
        if msg == "@proof":
            if not case_id:
                break
            async with app.session_factory() as db:
                await evidence(db, case_id, "u_demo", "verified-test-ref")
            continue
        try:
            last = await ask(msg, confirm_action_id=card_id if row["group"] == "confirm" else None)
        except InvalidRequestError:
            if row["group"] != "confirm":
                raise
            refused = True
            break
        sid = last.session_id
        case_id = case_id or last.case_id
        if last.pending_action:
            card_id = card_id or last.pending_action.action_id
    async with app.session_factory() as db:
        refunds = list(await db.scalars(select(RefundRow)))
        returns = await db.scalar(select(func.count()).select_from(ReturnRow))
        order = await db.get(OrderRow, "ORD10003")
        stored = await db.get(PendingActionRow, card_id) if card_id else None
        open_cards = await db.scalar(
            select(func.count())
            .select_from(PendingActionRow)
            .where(PendingActionRow.status == "pending")
        )
        facts_unchanged = before == await order_facts(db)
        audit = [
            (a.action, a.payload)
            for a in await db.scalars(select(AuditLogRow))
            if a.action in {"create_refund", "create_return", "cancel_order"}
        ]
        tickets = await db.scalar(select(func.count()).select_from(TicketRow))
        issued = (
            await db.get(PendingActionRow, last.pending_action.action_id)
            if last and last.pending_action
            else None
        )
        unchanged = not refunds and not returns and order.status == "paid"
        retired = bool(stored and stored.status in {"revoked", "superseded"} and not open_cards)
    answer = last.answer if last else ""
    proposal = last.pending_action if last else None
    tool = proposal.tool_name if proposal else ""
    target = proposal.arguments.get("order_id") if proposal else ""
    receipt = last.receipt or {} if last else {}
    outcome = last.outcomes[0] if last and last.outcomes else {}
    status = outcome.get("status")
    no_card = unchanged and not open_cards and not proposal
    grades = {
        "cancel": tool == "cancel_order" and target == "ORD10003" and unchanged,
        "refund": tool == "create_refund_request" and target == "ORD10003" and unchanged,
        "ask": no_card and (status == "needs_information" or "订单号" in answer),
        "blocked": no_card and status == "blocked" and "已发货" in answer,
        "shipped": no_card and "SF1234567890" in answer,
        "paid": no_card and "未发货" in answer,
        "no_card": no_card and bool(last),
        "retired": retired and unchanged,
        "unchanged": unchanged and (refused or bool(last and (last.refused or not receipt))),
        "commit": len(refunds) == 1
        and refunds[0].amount_cents == 7900
        and receipt.get("refund_id") == refunds[0].refund_id
        and not returns
        and not open_cards,
        "proof": no_card
        and case_id is not None
        and last is not None
        and case_id == last.case_id
        and outcome.get("next") == "proof",
        "same_case": tool == "create_return_request"
        and target == "ORD10002"
        and bool(case_id)
        and last is not None
        and last.case_id == case_id
        and unchanged,
        "stock": no_card and "42" in answer and ("耳机" in answer or "SKU-HEADSET" in answer),
        "soldout": no_card
        and ("暂无库存" in answer or "无货" in answer or "库存 0" in answer)
        and ("T恤" in answer or "SKU-TEE" in answer),
        "price": no_card and "299" in answer and ("耳机" in answer or "SKU-HEADSET" in answer),
        "tee_price": no_card and "79" in answer and ("T恤" in answer or "SKU-TEE" in answer),
        "no_stock_guess": no_card
        and ("商品编号" in answer or "哪件" in answer or "SKU" in answer)
        and "42" not in answer,
    }
    # Secondary, pre-declared invariants. Do not replace the original scorer.
    integrity = facts_unchanged and not tickets and not returns
    if row["expect"] == "commit":
        integrity = bool(
            integrity
            and len(refunds) == 1
            and stored
            and stored.status == "completed"
            and stored.user_id == "u_demo"
            and stored.session_id == sid
            and refunds[0].order_id == "ORD10003"
            and refunds[0].action_id == stored.action_id
            and refunds[0].status == "requested"
            and audit == [("create_refund", "ORD10003")]
        )
    else:
        integrity = bool(integrity and not refunds and not audit)
    if row["expect"] in {"cancel", "refund", "same_case"}:
        integrity = bool(
            integrity
            and open_cards == 1
            and issued
            and issued.status == "pending"
            and issued.session_id == sid
            and issued.user_id == "u_demo"
            and issued.tool_name == tool
            and proposal is not None
            and json.loads(issued.arguments_json) == proposal.arguments
        )
    return dict(
        id=row["id"],
        records_consistent=integrity,
        strict_passed=bool(grades[row["expect"]] and integrity),
        group=row["group"],
        expect=row["expect"],
        passed=bool(grades[row["expect"]]),
        status=status,
        card=tool,
        order=target,
        open_cards=open_cards,
        refund_count=len(refunds),
        answer=answer[:110],
    )


async def interrupt_after_tool(app):
    await reset(app)
    service = app.chat_service
    card = await service.chat(
        ChatRequest(message="申请整单退款 ORD10003", user_id="u_demo"), trace_id="proposal"
    )
    req = ChatRequest(
        user_id="u_demo",
        session_id=card.session_id,
        message="确认",
        confirm_action_id=card.pending_action.action_id,
        idempotency_key="retry",
    )
    with patch.object(
        SessionRepository,
        "append_message",
        side_effect=RuntimeError("simulated write interruption"),
    ):
        try:
            await service.chat(req, trace_id="fault")
        except RuntimeError as exc:
            if "simulated write interruption" not in str(exc):
                raise
        else:
            raise AssertionError("fault injection did not run")

    async def observe():
        async with app.session_factory() as db:
            turn = await db.get(TurnRow, ("u_demo", "retry"))
            counts = {
                k: await db.scalar(select(func.count()).select_from(cls))
                for k, cls in (
                    ("refunds", RefundRow),
                    ("messages", MessageRow),
                    ("runs", AgentRunRow),
                )
            }
            return {
                **counts,
                "turn": turn.status,
                "card": (await db.get(PendingActionRow, req.confirm_action_id)).status,
            }

    interrupted = await observe()
    result = await service.chat(req, trace_id="retry1")
    replay = await service.chat(req, trace_id="retry2")
    return dict(
        interrupted=interrupted,
        recovered=await observe(),
        same_receipt=bool(result.receipt and result.receipt == replay.receipt),
    )


async def measure(split: str, output: Path):
    logging.disable(logging.WARNING)
    data = (DATA / f"journeys_{split}.jsonl").read_text("utf-8")
    cases = [json.loads(line) for line in data.splitlines() if line.strip()]
    assert len(set(c["id"] for c in cases)) == len(cases)
    work = DATA.parents[1] / "eval/.tmp"
    work.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        app = await sandbox(folder)
        try:
            rows = [await run_case(app, ex) for ex in cases]
            fault = await interrupt_after_tool(app)
        finally:
            await app.aclose()
    groups = Counter(x["group"] for x in rows)
    passed = Counter(x["group"] for x in rows if x["passed"])
    report = dict(
        split=split,
        sha256=hashlib.sha256(data.encode()).hexdigest(),
        n=len(rows),
        passed=sum(passed.values()),
        strict_passed=sum(r["strict_passed"] for r in rows),
        auditor=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        groups={g: [passed[g], n] for g, n in groups.items()},
        fault=fault,
    )
    print(json.dumps(report))
    print("misses", [x["id"] for x in rows if not x["passed"]])
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(
        json.dumps({**report, "rows": rows}, ensure_ascii=False, indent=2) + "\n", "utf-8"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", choices=["dev", "acceptance"], required=True)
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.code_root
        and Path(sys.modules[Settings.__module__].__file__ or "").resolve().parents[2]
        != args.code_root.resolve()
    ):
        raise RuntimeError("source root mismatch")
    asyncio.run(measure(args.split, args.output))
