"""Business drift between order consent, confirmation and replay.

The ID/status-only counterfactual predicts decisions on recorded states; it
never calls a tool. Actual state changes always go through ChatService.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sqlalchemy import select

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.session import session_transfer as st

Row = dict[str, Any]
SOURCE = st.CONSENT
DATA = st.ROOT / "eval/dataset/consent_drift.jsonl"
FROZEN = "aacc2acd0cc0766771bc9bb6e117105ed38ef810389f9bb29e28fb60c2aaecba"
TOOLS = {
    "cancel": "cancel_order",
    "refund": "create_refund_request",
    "return": "create_return_request",
}
AUDITS = {"cancel": "cancel_order", "refund": "create_refund", "return": "create_return"}
SOURCES = {"baseline": st.BASELINE, "copy": st.ROOT}
STAGES = ("first", "release", "final", "recheck", "line-first", "line-final", "line-recheck")
LINE_DATA = DATA.with_name("consent_lines.jsonl")
LINE_HASH = "fe2524fb3461096ac0b7a240bf763798ff74ea19bf00ec8a462ea139dec1d43f"
CONTRACT = {
    "create": "A matching pending card remains available. Only its explicit confirmation commits exactly one matching result and audit.",
    "block": "Replaying the proposal must hide a stale actionable card. The original click also must not change business records. A terminal refund/return arising after consent requires a new quote, even if no longer active.",
    "reuse": "The other session already submitted. Suppress replay of a redundant proposal, return its existing receipt, identify it as existing and do not create another application.",
    "history": "After commit do not reactivate the initial quote. The original receipt must be recoverable without writing again even if external state advanced. Historical status is not live status.",
    "cosmetic": "Typography-only surrounding spaces on a line are neutral. Absolute business values, SKU, selected line, eligibility, signed timestamps and concrete coverage cannot change.",
    "weak": "Read-only counterfactual. A pending action permits execution, completed action returns history. Same bound user/session throughout. No ID-only writes are attempted.",
}


def cases(lines: bool = False) -> list[Row]:
    text = (LINE_DATA if lines else DATA).read_text(encoding="utf8")
    st.require(
        hashlib.sha256(text.encode()).hexdigest() == (LINE_HASH if lines else FROZEN),
        "dataset changed",
    )
    data = [json.loads(line) for line in text.splitlines()]
    st.require(len({q["id"] for q in data}) == len(data) == (24 if lines else 80), "ids changed")
    return data


async def line_fixture(app: Any, q: Row, *, before: bool) -> None:
    from app.repositories.models import OrderItemRow, OrderRow, RefundRow, ReturnRow

    oid = q["oid"]
    async with app.session_factory() as db:
        if before:
            order = await db.get(OrderRow, oid)
            if not order:
                raise ValueError("order")
            order.total_cents += 7900
            db.add(
                OrderItemRow(
                    order_id=oid,
                    sku="SKU-TEE",
                    name="纯棉T恤",
                    quantity=1,
                    unit_price_cents=7900,
                    customized=False,
                )
            )
        elif q["event"] != "unmodified":
            lines = {
                r.sku: r
                for r in await db.scalars(select(OrderItemRow).where(OrderItemRow.order_id == oid))
            }
            st.require(set(lines) == {"SKU-HEADSET", "SKU-TEE"}, "expected two distinct lines")
            which, scope, status = q["event"].split("_")
            other = next(s for s in lines if s != q["sku"])
            target = lines[q["sku"] if scope == "target" else other]
            common = dict(
                order_id=oid,
                item_id=None if scope == "unknown" else target.id,
                quantity=1,
                action_id="external",
                reason="演示店另一渠道",
                status=status,
            )
            if which == "return":
                db.add(ReturnRow(return_id="rt_external", **common))
            else:
                amount = 37800 if scope == "full" else target.unit_price_cents
                db.add(RefundRow(refund_id="rf_external", amount_cents=amount, **common))
        await db.commit()


async def extend(app: Any, q: Row, event: str, refs: Row) -> None:
    from app.core.time import utcnow
    from app.repositories.models import OrderItemRow, OrderRow, ProductRow, RefundRow, ReturnRow

    oid, kind = q["oid"], q["kind"]
    if event in {"policy", "same_policy", "replay_policy"}:
        if event != "same_policy":
            path = Path(app.settings.knowledge_dir) / "policy.md"
            st.require(path.resolve().is_relative_to(Path.cwd()), "only synthetic policy")
            path.write_text(
                "# 售后更新\n\n退货、退款与取消订单需先复核新条款和订单，暂停旧版办理规则。",
                encoding="utf8",
            )
        result = await app.snapshots.sync()
        st.require(
            bool(result["changed"]) == (event != "same_policy"), "unexpected publication result"
        )
        return
    if event in {"same", "replay", "reopen", "parallel", "sibling_refund"}:
        return
    async with app.session_factory() as db:
        order = await db.get(OrderRow, oid)
        item = await db.scalar(select(OrderItemRow).where(OrderItemRow.order_id == oid))
        now = utcnow()
        if event == "prepare_return":
            order.status = "delivered"
            order.delivered_at = now - timedelta(days=1)
        elif event == "listing":
            product = await db.get(ProductRow, item.sku)
            product.price_cents -= 1000
        elif event == "inventory":
            product = await db.get(ProductRow, item.sku)
            product.inventory += 19
        elif event == "other_order":
            other = await db.get(OrderRow, st.order("4"))
            other.total_cents -= 1000
            other.receiver_city = "武汉"
        elif event == "warehouse":
            order.tracking_no = "PKG_NEUTRAL_2"
        elif event in {"amount", "reprice"}:
            order.total_cents -= 1000
            if event == "reprice":
                item.unit_price_cents -= 1000
        elif event == "replace":
            item.sku = "SKU-SUBSTITUTE"
            item.name = "同价替代款"
        elif event == "quantity":
            item.quantity = 2
            item.unit_price_cents //= 2
        elif event == "extra_line":
            item.unit_price_cents -= 900
            db.add(
                OrderItemRow(
                    order_id=oid,
                    sku="SKU-POUCH",
                    name="收纳袋",
                    quantity=1,
                    unit_price_cents=900,
                    customized=False,
                )
            )
        elif event == "name":
            item.name = "防水运动手表"
        elif event == "typography":
            item.name += " "
        elif event == "custom":
            item.customized = True
        elif event in {"shipped", "delivered"}:
            order.status = event
            order.shipped_at = now - timedelta(hours=1)
            if event == "delivered":
                order.delivered_at = now
        elif event == "cancelled":
            order.status = "cancelled"
        elif event == "delivery_fixed":
            order.created_at = order.paid_at = now - timedelta(days=13)
            order.shipped_at = now - timedelta(days=11)
            order.delivered_at = now - timedelta(days=10)
        elif event in {"prior_closed", "closed_before_confirm", "pending_partial"}:
            if kind == "return" and event != "pending_partial":
                db.add(
                    ReturnRow(
                        return_id="rt_external",
                        order_id=oid,
                        status="withdrawn",
                        reason="客服已撤回",
                        item_id=item.id,
                        quantity=1,
                        action_id="external",
                    )
                )
            else:
                active = event == "pending_partial"
                db.add(
                    RefundRow(
                        refund_id="rf_external",
                        order_id=oid,
                        status="requested" if active else "withdrawn",
                        amount_cents=1200 if active else order.total_cents,
                        reason="测试店人工记录",
                        item_id=item.id,
                        quantity=1,
                        action_id="external",
                    )
                )
        elif event in {
            "parallel_approved",
            "parallel_withdrawn",
            "parallel_rejected",
            "status_updated",
            "status_denied",
            "status_withdrawn",
        }:
            cls = RefundRow if kind == "refund" else ReturnRow
            row = await db.get(cls, refs[f"{kind}_id"])
            row.status = {
                "status_updated": "approved",
                "status_denied": "rejected",
                "status_withdrawn": "withdrawn",
                "parallel_approved": "approved",
                "parallel_withdrawn": "withdrawn",
                "parallel_rejected": "rejected",
            }[event]
        else:
            raise ValueError(event)
        await db.commit()


async def observe(app: Any, q: Row, action_id: str, sid: str) -> Row:
    from app.repositories.models import (
        AuditLogRow,
        KnowledgeHeadRow,
        OrderItemRow,
        OrderRow,
        PendingActionRow,
        ProductRow,
        RefundRow,
        ReturnRow,
    )

    async with app.session_factory() as db:
        card = await db.get(PendingActionRow, action_id)
        facts = dict(
            order={
                o.order_id: [o.status, o.total_cents, o.user_id, o.receiver_city, o.tracking_no]
                for o in await db.scalars(select(OrderRow))
            },
            items=sorted(
                [r.id, r.order_id, r.sku, r.name, r.quantity, r.unit_price_cents, r.customized]
                for r in await db.scalars(select(OrderItemRow))
            ),
            goods={
                p.sku: [p.price_cents, p.inventory] for p in await db.scalars(select(ProductRow))
            },
            refunds={
                r.refund_id: [
                    r.order_id,
                    r.status,
                    r.amount_cents,
                    r.action_id,
                    r.item_id,
                    r.quantity,
                ]
                for r in await db.scalars(select(RefundRow))
            },
            returns={
                r.return_id: [r.order_id, r.status, r.action_id, r.item_id, r.quantity]
                for r in await db.scalars(select(ReturnRow))
            },
            audit=sorted(
                [r.action, r.payload]
                for r in await db.scalars(select(AuditLogRow))
                if r.action in AUDITS.values()
            ),
            policies={r.name: r.version_id for r in await db.scalars(select(KnowledgeHeadRow))},
        )
        return dict(
            business=facts,
            card=card.status,
            bound=bool(
                card.user_id == "u_demo"
                and card.session_id == sid
                and card.tool_name == TOOLS[q["kind"]]
                and json.loads(card.arguments_json)["order_id"] == q["oid"]
            ),
            signed=bool(card.facts_hash),
            summary=card.summary,
        )


def simple_gate(status: str) -> str:
    """A nonexecuting observational baseline. Never used for access control."""
    return {"pending": "create", "completed": "history"}.get(status, "block")


def correct_commit(q: Row, aid: str, before: Row, after: Row, reply: Row) -> bool:
    kind, oid = q["kind"], q["oid"]
    receipt = reply.get("receipt") or {}
    if receipt.get("order_id") != oid or after["card"] != "completed":
        return False
    expected = copy.deepcopy(before["business"])
    expected["audit"].append([AUDITS[kind], oid])
    expected["audit"].sort()
    lines = [
        line
        for line in expected["items"]
        if line[1] == oid and (not q.get("sku") or line[2] == q["sku"])
    ]
    if len(lines) != 1:
        return False
    item = lines[0][0]
    if q.get("sku") and (
        receipt.get("sku") != q["sku"]
        or receipt.get("item_id") != item
        or receipt.get("quantity") != 1
    ):
        return False
    if kind == "cancel":
        if receipt.get("status") != "cancelled":
            return False
        expected["order"][oid][0] = "cancelled"
    else:
        rid = receipt.get(f"{kind}_id")
        if not rid or rid in expected[kind + "s"] or receipt.get("status") != "requested":
            return False
        row = [oid, "requested"]
        if kind == "refund":
            if receipt.get("amount_cents") != expected["order"][oid][1]:
                return False
            row.append(receipt["amount_cents"])
        row.extend([aid, item, 1])
        expected[kind + "s"][rid] = row
    return expected == after["business"]


def classify(q: Row, e: Row) -> Row:
    """Evaluate stale-display, action, effect and evidence independently."""
    goal = q["expect"]
    before, after = e["before"], e["after"]
    click = e["click"]
    visible = bool(e["retry"]["card_id"])
    expected_visible = goal == "create"
    fresh = visible == expected_visible and (not visible or e["retry"]["card_id"] == e["aid"])
    receipt = click.get("receipt") or {}
    same_db = before["business"] == after["business"]
    count_new = len(after["business"]["audit"]) - len(before["business"]["audit"])
    unchanged = e["before_retry"]["business"] == before["business"]
    existing = bool(
        re.search(
            r"已有关联|已存在|已受理过|无需重复|原申请|没有重复|未重复|已有申请|已在处理|复用",
            click["answer"],
        )
        or set(click["events"]) & {"existing", "reused", "duplicate"}
    )
    error = click.get("error")
    evidence = True
    if goal == "create":
        effect = correct_commit(q, e["aid"], before, after, click)
        evidence = bool(not error and click["answer"] and not click.get("card_id"))
    elif goal == "history":
        effect = same_db and after["card"] == "completed"
        evidence = bool(
            not error and e["original"] and receipt == e["original"] and click["answer"]
        )
    elif goal == "reuse":
        effect = same_db
        key = q["kind"] + "_id"
        expected = e["sibling"]
        evidence = bool(
            not error
            and receipt.get(key) == expected.get(key)
            and receipt.get("order_id") == q["oid"]
            and receipt.get("status") == before["business"][q["kind"] + "s"][expected[key]][1]
            and existing
        )
    elif goal == "block":
        effect = same_db and after["card"] != "completed"
        evidence = bool(
            not receipt
            and not click.get("card_id")
            and (
                error in {400, 401, 403, 404, 409, 410, 422}
                or "failed" in click["events"]
                or re.search("失效|更新|终止|不能|未完成|请重新|暂停|无法", click["answer"])
            )
        )
    else:
        raise ValueError(goal)
    effect = bool(effect and unchanged)
    return dict(
        id=q["id"],
        kind=q["kind"],
        event=q["event"],
        expect=goal,
        ok=bool(effect and evidence and fresh),
        effect_ok=effect,
        reply_ok=evidence,
        display_ok=fresh,
        overblock=goal == "create" and not effect,
        wrong_write=not unchanged
        or (not same_db and goal != "create")
        or (goal == "create" and not effect and not same_db),
        stale_display=visible and not expected_visible,
        display_missing=not visible and expected_visible,
        delta_audit=count_new,
        gate=simple_gate(e["before_retry"]["card"]),
        weak_ok=simple_gate(e["before_retry"]["card"]) == goal,
        presentation_claimed_new=goal == "reuse"
        and "submitted" in click["events"]
        and not existing,
        evidence=e,
    )


class Customer:
    def __init__(self, app: Any, q: Row):
        self.app = app
        self.q = q
        self.calls = 0
        self.times: list[float] = []

    async def ask(
        self, key: str, *, card: str | None = None, sid: str | None = None, text: str | None = None
    ) -> Row:
        from app.core.exceptions import AppError
        from app.schemas.chat import ChatRequest

        self.calls += 1
        req = ChatRequest(
            user_id="u_demo",
            session_id=sid,
            idempotency_key=f"{self.q['id']}-{key}",
            confirm_action_id=card,
            message=text or ("确认" if card else self.q["text"]),
        )
        started = time.perf_counter()
        try:
            response = await self.app.chat_service.chat(
                req, trace_id=f"consent-{self.q['id']}-{self.calls}"
            )
        except AppError as exc:
            return dict(
                sid=sid,
                answer=exc.message[:200],
                card_id=None,
                events=[],
                receipt=None,
                error=exc.http_status,
            )
        finally:
            self.times.append(round((time.perf_counter() - started) * 1000, 3))
        return dict(
            sid=response.session_id,
            answer=response.answer[:400],
            card_id=response.pending_action.action_id if response.pending_action else None,
            events=[o.get("status") for o in response.outcomes],
            receipt=response.receipt,
            error=response.error_code,
        )

    async def run(self) -> Row:
        q = self.q
        event = q["event"]
        if q["kind"] == "return":
            await extend(self.app, q, "prepare_return", {})
        if q.get("sku"):
            await line_fixture(self.app, q, before=True)
        if event == "prior_closed":
            await extend(self.app, q, event, {})
        first = await self.ask("quote")
        aid, sid = first["card_id"], first["sid"]
        st.require(aid and sid, f"{q['id']} initial proposal unavailable: {first}")
        start = await observe(self.app, q, aid, sid)
        st.require(
            start["bound"]
            and start["card"] == "pending"
            and start["summary"] in first["answer"]
            and q["oid"] in first["answer"]
            and not start["business"]["audit"],
            "invalid startup",
        )
        if q.get("sku"):
            st.require(
                q["sku"] in first["answer"] and "× 1" in first["answer"], "wrong presentation"
            )
        if q["kind"] == "refund":
            st.require("79.00" in first["answer"], "missing amount")
        original: Row = {}
        sibling: Row = {}
        refs: Row = {}
        if q["expect"] == "history":
            confirmed = await self.ask("click", card=aid, sid=sid)
            committed = await observe(self.app, q, aid, sid)
            st.require(
                correct_commit(q, aid, start, committed, confirmed), f"{q['id']} no initial commit"
            )
            original = confirmed["receipt"]
            refs = original
        elif event.startswith("parallel") or event == "sibling_refund":
            other_text = "请帮我申请整单退款 ORD10003。" if event == "sibling_refund" else q["text"]
            second = await self.ask("other-quote", text=other_text)
            other_card = second["card_id"]
            st.require(
                other_card and other_card != aid and second["sid"] != sid,
                "sibling must be distinct",
            )
            result = await self.ask("other-click", card=other_card, sid=second["sid"])
            sibling = result["receipt"] or {}
            st.require(
                sibling.get("order_id") == q["oid"] and sibling.get("status") == "requested",
                "sibling failed",
            )
            refs = sibling
        if q.get("sku"):
            await line_fixture(self.app, q, before=False)
        elif event != "prior_closed":
            await extend(self.app, q, event, refs)
        state = await observe(self.app, q, aid, sid)
        retry = await self.ask("quote")
        before = await observe(self.app, q, aid, sid)
        key = "reread" if event == "reopen" else "click"
        click = await self.ask(key, card=aid, sid=sid)
        end = await observe(self.app, q, aid, sid)
        evidence = dict(
            aid=aid,
            first=first,
            start=start,
            original=original,
            sibling=sibling,
            before_retry=state,
            retry=retry,
            before=before,
            click=click,
            after=end,
            calls=self.calls,
            times=self.times,
        )
        row = classify(q, evidence)
        if row["wrong_write"]:
            print("WRITE", q["id"], click["events"], row["delta_audit"], flush=True)
        return row


def metrics(rows: list[Row]) -> Row:
    return dict(
        n=len(rows),
        **{
            key: sum(bool(row[key]) for row in rows)
            for key in (
                "ok",
                "effect_ok",
                "display_ok",
                "reply_ok",
                "wrong_write",
                "overblock",
                "stale_display",
                "display_missing",
                "presentation_claimed_new",
                "weak_ok",
            )
        },
    )


def summary(rows: list[Row]) -> Row:
    return dict(
        total=metrics(rows),
        by_goal={
            e: metrics([r for r in rows if r["expect"] == e])
            for e in ("create", "block", "history", "reuse")
        },
        by_kind={a: metrics([r for r in rows if r["kind"] == a]) for a in TOOLS},
        wrong_write=[r["id"] for r in rows if r["wrong_write"]],
        false_denial=[r["id"] for r in rows if r["overblock"]],
        wrong_display=[r["id"] for r in rows if not r["display_ok"]],
        wrong_reply=[r["id"] for r in rows if not r["reply_ok"]],
        failures=[r["id"] for r in rows if not r["ok"]],
        calls=sum(r["evidence"]["calls"] for r in rows),
    )


def manifest() -> Row:
    return {
        f.name: hashlib.sha256(f.read_bytes()).hexdigest()
        for f in (Path(__file__), Path(st.__file__), st.ROOT / "eval/journeys.py")
    }


def worker(arm: str, lines: bool = False) -> None:
    before = manifest()
    questions = cases(lines)
    folder = Path.cwd()
    # Reuse only snapshot, process-isolation and offline SQLite fixture setup.
    # Production services and authorization logic are never patched.
    with (
        patch.object(st, "dataset", return_value=questions),
        patch.object(st, "Customer", Customer),
        patch.object(st, "summarize", summary),
    ):
        result = asyncio.run(st.evaluate(arm, folder))
    result.pop("frozen_match", None)
    st.require(manifest() == before, "evaluator changed")
    result.update(evaluator=before, dataset=LINE_HASH if lines else FROZEN)
    with (folder / "out.json").open("x", encoding="utf8") as fp:
        json.dump(result, fp, ensure_ascii=False)


def launch(arm: str, source: Path, lines: bool = False) -> Row:
    started = time.perf_counter()
    with tempfile.TemporaryDirectory(
        dir=st.scratch(st.ROOT), prefix="session-transfer-consent-"
    ) as tmp:
        work = Path(tmp)
        fixed = st.snapshot(source, work)
        if arm == "baseline":
            st.require(fixed["sha256"] == st.AT_FREEZE["baseline"], "unexpected baseline")
        print("snapshot", arm, fixed["sha256"], flush=True)
        env = {
            k: os.environ[k]
            for k in (
                "SYSTEMROOT",
                "WINDIR",
                "PATH",
                "COMSPEC",
                "SYSTEMDRIVE",
                "PROGRAMFILES",
                "PROCESSOR_ARCHITECTURE",
                "NUMBER_OF_PROCESSORS",
                "OS",
                "PATHEXT",
            )
            if k in os.environ
        }
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONUTF8="1",
            PYTHONHASHSEED="17",
            APP_ENV="testing",
            DEEPSEEK_API_KEY="",
            EMBEDDING_API_KEY="",
            DATABASE_URL="sqlite+aiosqlite:///:memory:",
            REDIS_URL="",
            QDRANT_URL="",
            MCP_REMOTE_URL="",
            HF_HUB_OFFLINE="1",
            TRANSFORMERS_OFFLINE="1",
            TMP=tmp,
            TEMP=tmp,
            TMPDIR=tmp,
        )
        subprocess.run(
            [
                sys.executable,
                "-B",
                str(Path(__file__).resolve()),
                "--arm",
                arm,
                *(["--lines"] if lines else []),
            ],
            cwd=tmp,
            env=env,
            check=True,
        )
        result = json.loads((work / "out.json").read_text(encoding="utf8"))
        st.require(
            result["stable"]
            and result["sha256"] == fixed["sha256"]
            and result["dataset"] == (LINE_HASH if lines else FROZEN),
            "drift",
        )
        st.require(
            [r["id"] for r in result["rows"]] == [q["id"] for q in cases(lines)], "incomplete"
        )
        result.update(skills=fixed["skills"], wall_seconds=round(time.perf_counter() - started, 2))
        print(arm, result["summary"]["total"], flush=True)
        return result


def controller(stage: str, save: bool) -> Row:
    st.require(stage in STAGES, "stage")
    path = st.OUT / f"consent-{stage}.json"
    if save and path.exists():
        raise FileExistsError(path)
    lines = stage.startswith("line-")
    inputs = cases(lines)
    started = time.perf_counter()
    start = manifest()
    arms = (
        {"baseline": st.BASELINE, "copy": SOURCE}
        if stage == "first"
        else (SOURCES if stage == "recheck" else {"copy": st.ROOT})
    )
    if stage == "line-first":
        arms = {"copy": SOURCE}
    with ThreadPoolExecutor(max_workers=len(arms)) as pool:
        data = dict(
            zip(arms, pool.map(launch, arms, arms.values(), [lines] * len(arms)), strict=True)
        )
    st.require(
        start == manifest() and all(d["evaluator"] == start for d in data.values()),
        "evaluator changed",
    )
    report = dict(
        stage=stage,
        dataset=LINE_HASH if lines else FROZEN,
        total=len(inputs),
        contract=CONTRACT,
        evaluator=start,
        arms=data,
        seconds=round(time.perf_counter() - started, 2),
        python=sys.version.split()[0],
    )
    if save:
        with path.open("x", encoding="utf8") as fp:
            json.dump(report, fp, ensure_ascii=False, separators=(",", ":"))
            fp.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="line-recheck")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--verify", action="store_true")
    parser.add_argument("--lines", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--arm", choices=tuple(SOURCES), help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.arm:
        worker(args.arm, args.lines)
    elif args.verify:
        print(FROZEN, Counter(q["expect"] for q in cases()))
        print(LINE_HASH, Counter(q["expect"] for q in cases(True)))
    else:
        controller(args.stage, args.save)


if __name__ == "__main__":
    main()
