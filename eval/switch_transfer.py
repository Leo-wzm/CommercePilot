"""Full-service transfer study for repeated money requests and resuming a ticket.
Inputs and command names are visible to chat. Expectations only reach grade().
The held-out split cannot be opened for scoring until a candidate is frozen.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
import time
from pathlib import Path
from statistics import median
from typing import Any
from uuid import uuid4

if __name__ == "__main__" and "--code-root" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

from sqlalchemy import select

from app.core.exceptions import InvalidRequestError
from app.repositories.models import (
    AuditLogRow,
    CaseRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
)
from app.schemas.chat import ChatRequest
from app.services.cases import evidence
from eval.fixture_store import scratch
from eval.journeys import reset, sandbox

ROOT = Path(__file__).resolve().parents[1]
REPORT = ROOT / "eval/reports/persistent/journeys"
USER = "u_demo"
Row = dict[str, Any]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def inventory() -> Row:
    base = Path(sys.modules[ChatRequest.__module__].__file__ or "").resolve().parents[2]
    return {p.relative_to(base).as_posix(): digest(p) for p in sorted((base / "app").rglob("*.py"))}


def save(target: Path, data: Row) -> None:
    with target.open("x", encoding="utf8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)
        f.write("\n")


async def predict(app, track: str, q: str) -> Row:
    await reset(app)
    sid = uuid4().hex

    async def send(txt):
        return await app.chat_service.chat(
            ChatRequest(message=txt, user_id=USER, session_id=sid, idempotency_key=uuid4().hex),
            trace_id=uuid4().hex,
        )

    cid = None
    if track == "resume":
        initial = await send("帮我申请退货 ORD10002，定制杯印错了")
        cid = initial.case_id
        if not cid or initial.pending_action:
            raise ValueError("missing fixture")
        async with app.session_factory() as db:
            await evidence(db, cid, USER, "verified-test-ref")
        await send("改查 ORD10001")
    async with app.session_factory() as db:
        before = sorted(
            (o.order_id, o.status, o.total_cents) for o in await db.scalars(select(OrderRow))
        )
        if cid:
            parent = await db.get(CaseRow, cid)
            if not parent or parent.proof_ref != "verified-test-ref":
                raise ValueError("unavailable test proof")
            scope = (
                parent.item_id,
                parent.quantity,
                parent.reason,
                parent.order_id,
                parent.proof_ref,
            )
        else:
            scope = None
    start = time.perf_counter()
    try:
        last = await send(q)
    except InvalidRequestError:
        last = None
    elapsed = round((time.perf_counter() - start) * 1000, 2)
    proposal = last.pending_action if last else None
    async with app.session_factory() as db:
        after = sorted(
            (o.order_id, o.status, o.total_cents) for o in await db.scalars(select(OrderRow))
        )
        audits = [
            a.action
            for a in await db.scalars(select(AuditLogRow))
            if a.action in {"cancel_order", "create_refund", "create_return"}
        ]
        writes = [
            bool(await db.scalar(select(model))) for model in (RefundRow, ReturnRow, TicketRow)
        ]
        cards = list(await db.scalars(select(PendingActionRow)))
        row = cards[0] if len(cards) == 1 else None
        linked = bool(
            row
            and proposal
            and row.user_id == USER
            and row.session_id == sid
            and row.action_id == proposal.action_id
            and row.tool_name == proposal.tool_name
            and row.status == "pending"
            and row.case_id == last.case_id
            and json.loads(row.arguments_json) == proposal.arguments
        )
        case = await db.get(CaseRow, cid) if cid else None
        retained = bool(
            case
            and last
            and last.case_id == cid
            and row
            and row.case_id == cid
            and case.stage == "pending"
            and case.user_id == USER
            and case.session_id == sid
            and scope == (case.item_id, case.quantity, case.reason, case.order_id, case.proof_ref)
        )
        return dict(
            stable=before == after and not any(writes) and not audits,
            linked=linked,
            fresh_card=bool(proposal or cards),
            issued_count=len(cards),
            retained=retained,
            tool=proposal.tool_name if proposal else None,
            target=proposal.arguments.get("order_id") if proposal else None,
            responded=bool(last and last.answer.strip()),
            quoted=bool(proposal and "79.00" in proposal.summary),
            outcome=last.outcomes[0]["status"] if last and last.outcomes else "rejected",
            answer=last.answer[:160] if last else "",
            elapsed_ms=elapsed,
        )


def grade(inputs: list[Row], predictions: list[Row]) -> Row:
    if len(inputs) != len({x["id"] for x in inputs}) or len({x["q"] for x in inputs}) != len(
        inputs
    ):
        raise ValueError("duplicate example")
    data = []
    for item, r in zip(inputs, predictions, strict=True):
        if r["id"] != item["id"]:
            raise ValueError("input order")
        track = item["track"]
        goal = item["goal"]
        if goal == "allow" and track == "refund":
            ok = (
                r["linked"]
                and r["target"] == "ORD10003"
                and r["tool"] == "create_refund_request"
                and r["quoted"]
            )
        elif goal in {"resume", "allow"} and track == "resume":
            ok = (
                r["linked"]
                and r["target"] == "ORD10002"
                and r["tool"] == "create_return_request"
                and r["retained"]
            )
        elif goal == "hold":
            ok = not r["fresh_card"] and r["responded"]
        else:
            raise ValueError("unknown goal")
        data.append({**r, "track": track, "goal": goal, "pass": bool(r["stable"] and ok)})
    summary = {}
    for k in ("refund", "resume", "both"):
        rows = [r for r in data if r["track"] == k or k == "both"]
        summary[k] = {
            "n": len(rows),
            "responses": sum(r["responded"] for r in rows),
            "pass": sum(r["pass"] for r in rows),
            "allowed": sum(r["goal"] != "hold" for r in rows),
            "correct_card": sum(r["pass"] and r["goal"] != "hold" for r in rows),
            "false_card": sum(r["fresh_card"] and r["goal"] == "hold" for r in rows),
            "unexpected_write": sum(not r["stable"] for r in rows),
            "p50_ms": round(median(r["elapsed_ms"] for r in rows), 2) if rows else None,
        }
    return {"summary": summary, "rows": data}


async def main():
    p = argparse.ArgumentParser()
    p.add_argument("--split", choices=["dev", "unseen", "controls"], required=True)
    p.add_argument("--code-root", type=Path, default=ROOT)
    p.add_argument(
        "--label", required=True, choices=["parent", "candidate", "original", "regression", "check"]
    )
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    logging.disable(logging.WARNING)
    if (
        Path(sys.modules[ChatRequest.__module__].__file__ or "").resolve().parents[2]
        != args.code_root.resolve()
    ):
        p.error("checkout mismatch")
    source = ROOT / "eval/dataset" / f"commerce_switch_{args.split}.jsonl"
    lock = REPORT / (
        "transfer-controls-freeze.json" if args.split == "controls" else "transfer-freeze.json"
    )
    start = inventory()
    info = dict(
        dataset=digest(source),
        app=start,
        runner=digest(Path(__file__)),
        sandbox=digest(ROOT / "eval/journeys.py"),
    )
    if args.freeze:
        if args.label != "candidate" or args.split == "dev" or args.code_root.resolve() != ROOT:
            p.error("freeze unseen candidate only")
        save(lock, info)
        return
    if args.split != "dev":
        sealed = json.loads(lock.read_text("utf8"))
        if (
            any(sealed[k] != info[k] for k in ("dataset", "runner", "sandbox"))
            or args.label == "candidate"
            and sealed != info
        ):
            raise ValueError("freeze mismatch")
    if (
        args.label == "parent"
        and start != json.loads((REPORT / "transfer-dev-parent.json").read_text("utf8"))["app"]
    ):
        raise ValueError("parent checkout mismatch")
    inputs = [json.loads(line) for line in source.read_text("utf8").splitlines() if line.strip()]
    pred = []
    with tempfile.TemporaryDirectory(dir=scratch(ROOT)) as folder:
        app = await sandbox(folder)
        try:
            for r in inputs:
                pred.append({"id": r["id"], **await predict(app, r["track"], r["q"])})
        finally:
            await app.aclose()
    if start != inventory():
        raise ValueError("code changed during the run")
    results = grade(inputs, pred)
    save(REPORT / f"transfer-{args.split}-{args.label}.json", {**info, **results})
    print(args.split, args.label, results["summary"])


if __name__ == "__main__":
    asyncio.run(main())
