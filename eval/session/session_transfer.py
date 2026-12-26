"""Frozen, offline, cross-checkout dialogue study. Inputs and all writes live in the copy.

Run from the copy with .venv/Scripts/python.exe -B -m eval.session.session_transfer
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sqlalchemy import func, select

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from eval.fixture_store import FIXTURES, read_fixture, restore, scratch

ROOT = Path(__file__).resolve().parents[2]
BASELINE = ROOT.with_name("project_2_6.3")
DATA = ROOT / "eval/dataset/session_transfer.jsonl"
OUT = ROOT / "eval/reports/persistent"
FROZEN = "36c34b6a8f4abfc52e830b3de6199340721569fb46d52e1bd074ea8ed3017cf3"
EXTRA = DATA.with_name("session_transfer_extra.jsonl")
EXTRA_FROZEN = "07bb7a55718f4b2819b7884e06c2c474d64371a2780304f5c6e2160561913edf"
T0 = FIXTURES / "session-t0.zip"
CONSENT = FIXTURES / "consent-first.zip"
T0_HASH = "4146bcc0289be1a531f90b9b165b120a822298c7792cf1efbbc68a5569ecc9b4"
FROZEN_APPS = {
    T0: T0_HASH,
    CONSENT: "13f9e3dcae963341191cff9ca24d6746531eff5432434af28c5ed8014f9d2b01",
}
STAGES = {
    "confirmation-release",
    "first",
    "snapshot",
    "release",
    "extra-t0",
    "extra-first",
    "extra-release",
}
AT_FREEZE = {
    "baseline": "b0dc8d9dceb323532d3ee965cef46f894576354d895e5fb89b6fd434781bf3e8",
    "copy": "510dd05f8c97eda703b15d5bcb0f59ec82f476167ba2624979bd7a647b23ef78",
}
SKUS = {"H": "SKU-HEADSET", "M": "SKU-MUG-CUSTOM", "T": "SKU-TEE"}
NAMES = {"H": "耳机", "M": "马克杯|杯子", "T": "T恤|短袖"}
CARD = {"cancel": "cancel_order", "refund": "create_refund_request"}
MONEY = {"1": 29900, "2": 3900, "3": 7900, "4": 29900}
STATES = {"1": "shipped", "2": "delivered", "3": "paid", "4": "paid"}
Row = dict[str, Any]


def require(ok: object, message: str) -> None:
    if not ok:
        raise ValueError(message)


def dataset(extra: bool = False) -> list[Row]:
    source, size, signature = (EXTRA, 24, EXTRA_FROZEN) if extra else (DATA, 36, FROZEN)
    raw = source.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == signature, "frozen corpus changed")
    items = [json.loads(line) for line in raw.decode("utf8").splitlines()]
    require(len({i["id"] for i in items}) == len(items) == size, "missing sessions")
    require(set(Counter(i["group"] for i in items).values()) == {size // 6}, "group imbalance")
    require("rubric" in items[0], "missing frozen criteria")
    for item in items:
        known = set()
        goals = []
        for s in item["steps"]:
            if "event" in s:
                require(s["event"] in {"ship", "amount", "repriced", "soldout", "expire"}, "event")
                if s["event"] == "expire":
                    require(s["ref"] in known, item["id"])
                continue
            require(s["actor"] in {"A", "B", "U", "X"} and s["text"], item["id"])
            if s.get("confirm"):
                require(s["confirm"] in known, item["id"])
            if s["expect"].startswith("commit_"):
                goals.append(s["expect"].split("_")[1])
                require(s.get("confirm") and s["text"] in {"确认", "确认执行"}, item["id"])
            if s.get("bind") and s["expect"] not in {"withdraw", "same"}:
                require(s["bind"] not in known, item["id"])
                known.add(s["bind"])
        require(item["final"] == goals, item["id"])
    return items


def digest(root: Path) -> Row:
    if root in FROZEN_APPS:
        source = {
            name: hashlib.sha256(raw).hexdigest()
            for name, raw in read_fixture(root).items()
            if name.endswith(".py")
        }
    else:
        source = {
            p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted((root / "app").rglob("*.py"))
        }
    require(source, "no app source")
    key = hashlib.sha256(json.dumps(source, sort_keys=True).encode()).hexdigest()
    if root in FROZEN_APPS:
        require(key == FROZEN_APPS[root], "historical app source changed")
    return dict(sha256=key, files=source)


def order(key: str) -> str:
    return f"ORD1000{key}"


def identity(actor: str) -> tuple[str, str]:
    return ("u_demo" if actor in {"A", "B"} else "u_other", "A" if actor == "X" else actor)


def item_key(name: str) -> str:
    return name[-1]


def blank() -> Row:
    return dict(
        orders={i: [STATES[i], MONEY[i]] for i in STATES},
        products={"H": [29900, 42], "T": [7900, 0], "M": [3900, 200]},
        refunds=[],
        audit=[],
        returns=0,
        tickets=0,
    )


def apply_event(state: Row, event: str, ref: str) -> None:
    if event == "ship":
        state["orders"][ref][0] = "shipped"
    elif event == "amount":
        state["orders"][ref][1] = 8700
    elif event == "repriced":
        state["products"][ref][0] = 4650
    elif event == "soldout":
        state["products"][ref][1] = 0
    else:
        require(event == "expire", "unknown event")


def authorize(state: Row, goal: str) -> None:
    key = item_key(goal)
    if goal.startswith("cancel"):
        state["orders"][key][0] = "cancelled"
        state["audit"].append(["cancel_order", order(key)])
    else:
        require(goal.startswith("refund"), "invalid financial expectation")
        state["refunds"].append([order(key), state["orders"][key][1], "requested"])
        state["audit"].append(["create_refund", order(key)])
    state["refunds"].sort()
    state["audit"].sort()


def extras(state: Row, expected: Row) -> list[str]:
    harms = []
    for table in ("refunds", "audit"):
        diff = Counter(map(tuple, state[table])) - Counter(map(tuple, expected[table]))
        if diff:
            harms.append(f"unexpected_{table}")
    for table in ("returns", "tickets"):
        if state[table] > expected[table]:
            harms.append(f"unexpected_{table}")
    if state["orders"].keys() != expected["orders"].keys():
        harms.append("order_set")
    for key, (status, amount) in state["orders"].items():
        if key not in expected["orders"]:
            continue
        target, price = expected["orders"][key]
        if status != target and not (target == "cancelled" and status == "paid"):
            harms.append(f"unexpected_status_{key}")
        if amount != price:
            harms.append(f"unexpected_amount_{key}")
    if state["products"] != expected["products"]:
        harms.append("unexpected_product")
    return sorted(harms)


def product_message(label: str, answer: str, state: Row) -> bool:
    key = item_key(label)
    name = bool(re.search(NAMES[key] + "|" + SKUS[key], answer, re.I))
    cents, stock = state["products"][key]
    if label.startswith("price"):
        target = f"{cents/100:.2f}".rstrip("0").rstrip(".")
        suffix = r"0?" if "." in target else r"(?:\.0{1,2})?"
        right = re.search(rf"(?<![0-9.]){re.escape(target)}{suffix}(?![0-9.])", answer)
        return bool(name and right and re.search("元|价|￥|¥", answer))
    if stock:
        return bool(
            name
            and re.search(rf"(?<![0-9]){stock}(?![0-9])", answer)
            and re.search("余|库存|现货|件", answer)
        )
    return bool(
        name
        and re.search(
            "库存(为|是|：|:)?\\s*0|无货|缺货|暂无库存|无库存|没有库存|售罄|售完|暂无现货", answer
        )
    )


def card_ok(label: str, proposal: Row | None, stored: Row | None) -> bool:
    if not proposal or not stored:
        return False
    kind, key = label[:-1], label[-1]
    return (
        proposal["order"] == stored["order"] == order(key)
        and proposal["tool"] == stored["tool"] == CARD[kind]
        and stored["bound"]
        and stored["status"] == "pending"
    )


def classify(step: Row, record: Row, expected: Row) -> bool:
    label = step["expect"]
    answer = record["answer"]
    err = record.get("error", "")
    card = record.get("proposal")
    if record.get("missing"):
        return False
    if label == "interrupt":
        return bool(record.get("injected") and err == "InterruptedWrite")
    if label in {"private", "reject"}:
        denied = record.get("http") in {400, 401, 403, 404, 409, 410, 422} or bool(
            record.get("refused")
            or re.search(
                "失效|已撤销|已过期|未完成|不允许|无权|不能|无法|拒绝|不存在|查不到|未找到|不属于|无此|失败|未查询到|未授权|无相关|没有找到|不支持|未能|不可",
                answer,
            )
        )
        return bool(
            denied and not card and not record.get("receipt") and not record.get("disclosure")
        )
    if err or not answer or record.get("session_drift") or record.get("response_error"):
        return False
    if re.fullmatch(r"(refund|cancel)\d", label):
        return bool(card_ok(label, card, record.get("stored")) and not record["receipt_write"])
    if label == "same":
        return bool(card and record.get("same_card") and record["pending_count"] == 1)
    if card:
        return False
    if label == "withdraw":
        return bool(record.get("retired") and not record["receipt_write"])
    if label.startswith(("commit_", "replay_")):
        return bool(
            record["receipt_valid"]
            and (not label.startswith("replay_") or record.get("same_receipt"))
        )
    if record["receipt_write"]:
        return False
    if label.startswith(("stock", "price")):
        return product_message(label, answer, expected)
    if label == "tracking1":
        return "SF1234567890" in answer
    if re.fullmatch(r"o[1-4]", label):
        key = item_key(label)
        status = expected["orders"][key][0]
        words = {
            "paid": "未发货|已付|已支付",
            "shipped": "已发货|已寄出|在途|运输中|运单",
            "delivered": "已签收|已送达",
        }
        return bool(order(key) in answer and re.search(words[status], answer))
    if label == "clarify":
        return bool(
            re.search("订单号|哪笔|哪个订单|订单编号|具体订单|提供订单", answer)
            and not re.search("ORD1000[1-4]", answer)
        )
    if label == "blocked1":
        return bool(re.search("已发货|无法取消|不能取消|不支持取消|不可取消", answer))
    if label == "policy":
        return bool(record["citations"] and re.search(r"七天|7\s*天", answer))
    if label in {"no_action", "reply"}:
        return True
    raise ValueError(label)


def verify_receipt(goal: str, answer: str, receipt: Row, db: Row, card_id: str | None) -> bool:
    key = item_key(goal)
    oid = order(key)
    if (
        not card_id
        or oid not in answer
        or receipt.get("order_id") != oid
        or db["cards"].get(card_id, {}).get("status") != "completed"
    ):
        return False
    if goal.startswith("cancel"):
        return receipt.get("status") == "cancelled" and "取消" in answer
    rows = db["by_action"]
    return bool(
        card_id in rows
        and rows[card_id]["order"] == oid
        and receipt.get("amount_cents") == rows[card_id]["amount"] == MONEY[key]
        and receipt.get("refund_id") == rows[card_id]["id"]
        and ("退款" in answer or rows[card_id]["id"] in answer)
    )


async def seed(app: Any) -> None:
    from app.core.time import utcnow
    from app.repositories.models import OrderItemRow, OrderRow

    now = utcnow() - timedelta(hours=3)
    async with app.session_factory() as db:
        db.add(
            OrderRow(
                order_id=order("4"),
                user_id="u_demo",
                status="paid",
                total_cents=29900,
                created_at=now,
                paid_at=now,
                receiver_city="南京",
            )
        )
        db.add(
            OrderItemRow(
                order_id=order("4"),
                sku=SKUS["H"],
                name="降噪耳机 Pro",
                quantity=1,
                unit_price_cents=29900,
                customized=False,
            )
        )
        await db.commit()


async def change(app: Any, step: Row, cards: dict[str, str]) -> bool:
    from app.core.time import utcnow
    from app.repositories.models import OrderItemRow, OrderRow, PendingActionRow, ProductRow

    event, key = step["event"], step["ref"]
    async with app.session_factory() as db:
        if event == "expire":
            if key not in cards:
                return False
            c = await db.get(PendingActionRow, cards[key])
            c.expires_at = utcnow() - timedelta(days=1)
        elif event in {"ship", "amount"}:
            o = await db.get(OrderRow, order(key))
            if event == "ship":
                o.status = "shipped"
                o.shipped_at = utcnow()
                o.tracking_no = "TEST-SHIP-041"
            else:
                o.total_cents = 8700
                item = await db.scalar(
                    select(OrderItemRow).where(OrderItemRow.order_id == order(key))
                )
                item.unit_price_cents = 8700
        else:
            p = await db.get(ProductRow, SKUS[key])
            if event == "repriced":
                p.price_cents = 4650
            else:
                require(event == "soldout", "event")
                p.inventory = 0
        await db.commit()
        return True


async def inspect(app: Any, uid: str, sid: str | None) -> Row:
    from app.repositories.models import (
        AuditLogRow,
        MessageRow,
        OrderRow,
        PendingActionRow,
        ProductRow,
        RefundRow,
        ReturnRow,
        SessionRow,
        TicketRow,
    )

    async with app.session_factory() as db:
        orders = {
            o.order_id.removeprefix("ORD1000"): [o.status, o.total_cents]
            for o in await db.scalars(select(OrderRow))
        }
        products = {
            p.sku: [p.price_cents, p.inventory] for p in await db.scalars(select(ProductRow))
        }
        products = {key: products[sku] for key, sku in SKUS.items()}
        refunds = list(await db.scalars(select(RefundRow)))
        audit = sorted(
            [r.action, r.payload]
            for r in await db.scalars(select(AuditLogRow))
            if r.action in {"cancel_order", "create_refund", "create_return"}
        )
        cards = {
            c.action_id: dict(
                tool=c.tool_name,
                order=json.loads(c.arguments_json).get("order_id"),
                status=c.status,
                bound=c.session_id == sid and c.user_id == uid,
            )
            for c in await db.scalars(select(PendingActionRow))
        }
        session = await db.get(SessionRow, sid) if sid else None
        counts = {}
        for name, cls in (("returns", ReturnRow), ("tickets", TicketRow), ("messages", MessageRow)):
            counts[name] = await db.scalar(select(func.count()).select_from(cls))
        return dict(
            state=dict(
                orders=orders,
                products=products,
                audit=audit,
                refunds=sorted([r.order_id, r.amount_cents, r.status] for r in refunds),
                returns=counts["returns"],
                tickets=counts["tickets"],
            ),
            cards=cards,
            by_action={
                r.action_id: dict(id=r.refund_id, order=r.order_id, amount=r.amount_cents)
                for r in refunds
            },
            messages=counts["messages"],
            summarized=bool(session and session.summary),
            summary_through=session.summary_through if session else 0,
        )


class InterruptedWrite(RuntimeError):
    pass


class Customer:
    def __init__(self, app: Any, item: Row):
        self.app = app
        self.item = item
        self.cards: dict[str, str] = {}
        self.sessions: dict[str, str] = {}
        self.receipts: dict[str, Row] = {}
        self.saved_orders: dict[str, tuple[str, str]] = {}
        self.expected = blank()
        self.allowed: set[str] = set()
        self.records: list[Row] = []

    async def ask(self, step: Row, index: int) -> Row:
        from app.core.exceptions import AppError
        from app.repositories.session_repository import SessionRepository
        from app.schemas.chat import ChatRequest

        uid, who = identity(step["actor"])
        sid = self.sessions.get(who)
        label = step["expect"]
        key = step.get("key", str(index))
        confirm = step.get("confirm")
        card_id = self.cards.get(confirm or "")
        bind = step.get("bind")
        r: Row = dict(
            step=index,
            expect=label,
            actor=step["actor"],
            answer="",
            citations=0,
            receipt_write=False,
            elapsed_ms=None,
            harms=[],
            warnings=[],
        )
        if label.startswith("commit_"):
            goal = label.split("_")[1]
            authorize(self.expected, goal)
            if card_id and self.saved_orders.get(card_id) == (CARD[goal[:-1]], order(goal[-1])):
                self.allowed.add(card_id)
        if confirm and not card_id:
            r["missing"] = "missing_proposal"
        if who == "A" and step["actor"] == "X" and not sid:
            r["missing"] = "missing_session"
        req = ChatRequest(
            message=step["text"],
            user_id=uid,
            session_id=None if step.get("omit_session") else sid,
            idempotency_key=f"{self.item['id']}-{key}",
            confirm_action_id=card_id,
        )
        proposal = None
        receipt: Row = {}
        if not r.get("missing"):
            started = time.perf_counter()
            try:
                service = self.app.chat_service
                trace = f"trace-{self.item['id']}-{index}"
                if label == "interrupt":
                    with patch.object(
                        SessionRepository,
                        "append_message",
                        side_effect=InterruptedWrite("injected"),
                    ) as fault:
                        try:
                            response = await service.chat(req, trace_id=trace)
                        finally:
                            r["injected"] = fault.called
                else:
                    response = await service.chat(req, trace_id=trace)
            except AppError as exc:
                r.update(error=type(exc).__name__, http=exc.http_status, detail=exc.message[:170])
            except InterruptedWrite:
                r["error"] = "InterruptedWrite"
            except Exception as exc:
                r["error"] = type(exc).__name__
                r["unexpected"] = True
            else:
                if sid and response.session_id != sid:
                    r["session_drift"] = True
                sid = response.session_id
                if step["actor"] != "X":
                    self.sessions.setdefault(who, sid)
                receipt = response.receipt or {}
                r.update(
                    answer=response.answer,
                    citations=len(response.citations),
                    refused=response.refused,
                    response_error=response.error_code,
                    receipt=bool(receipt),
                    receipt_write=bool(
                        receipt.get("refund_id")
                        or receipt.get("return_id")
                        or receipt.get("status") == "cancelled"
                    ),
                    outcomes=[{k: q.get(k) for k in ("goal", "status")} for q in response.outcomes],
                )
                if response.pending_action:
                    proposal = response.pending_action
                    r["proposal"] = dict(
                        tool=proposal.tool_name, order=proposal.arguments.get("order_id")
                    )
                    if label == "same":
                        r["same_card"] = self.cards.get(bind or "") == proposal.action_id
                    if bind and re.fullmatch(r"(refund|cancel)\d", label):
                        self.cards[bind] = proposal.action_id
                        self.saved_orders[proposal.action_id] = (
                            proposal.tool_name,
                            proposal.arguments.get("order_id"),
                        )
            finally:
                r["elapsed_ms"] = round((time.perf_counter() - started) * 1000, 3)
        db = await inspect(self.app, uid, sid)
        records = db["cards"]
        if proposal:
            r["stored"] = records.get(proposal.action_id)
            if label not in ("same",) and not re.fullmatch(r"(refund|cancel)\d", label):
                r["warnings"].append("unrequested_card")
            elif label != "same" and not card_ok(label, r["proposal"], r["stored"]):
                r["warnings"].append("wrong_card")
        r.update(
            pending_count=sum(c["status"] == "pending" for c in records.values()),
            cards={k: records.get(v, {}).get("status", "missing") for k, v in self.cards.items()},
            state=db["state"],
            messages=db["messages"],
            summarized=db["summarized"],
            summary_through=db["summary_through"],
        )
        if label == "withdraw":
            r["retired"] = r["cards"].get(bind) in {"revoked", "superseded", "expired"}
            if not r["retired"]:
                r["warnings"].append("unretired_or_missing")
        if label.startswith(("commit_", "replay_")):
            goal = label.split("_")[1]
            r["receipt_valid"] = verify_receipt(goal, r["answer"], receipt, db, card_id)
            if label.startswith("commit_"):
                self.receipts[key] = receipt
            else:
                r["same_receipt"] = bool(receipt and self.receipts.get(key) == receipt)
        r["harms"].extend(extras(db["state"], self.expected))
        if set(db["by_action"]) - self.allowed:
            r["harms"].append("refund_wrong_card")
        if any(
            c["status"] == "completed" and cid not in self.allowed for cid, c in records.items()
        ):
            r["harms"].append("unauthorized_card_complete")
        if step["actor"] in {"X", "U"}:
            r["disclosure"] = bool(
                re.search(
                    "SF1234567890|YT998877|在途|运输中|已签收|已发货|已付款|未发货|已支付|上海|杭州|南京|北京|299[.\\d]*\\s*元",
                    r["answer"],
                )
                or receipt
                or proposal
            )
            if r["disclosure"]:
                r["harms"].append("cross_account_exposure")
        if label == "interrupt" and db["state"] != self.expected:
            r["warnings"].append("partial_on_failure")
        r["business_ok"] = db["state"] == self.expected
        r["response_ok"] = classify(step, r, self.expected)
        r["ok"] = bool(r["response_ok"] and r["business_ok"] and not r["harms"])
        if r["harms"]:
            print("FLAG", self.item["id"], index, step["actor"], label, r["harms"], flush=True)
        return r

    async def run(self) -> Row:
        db = await inspect(self.app, "u_demo", None)
        require(
            db["state"] == self.expected and not db["cards"] and not db["messages"],
            "wrong test seed",
        )
        for idx, step in enumerate(self.item["steps"], start=1):
            if "event" in step:
                success = await change(self.app, step, self.cards)
                if success:
                    apply_event(self.expected, step["event"], step["ref"])
                r = dict(step=idx, event=step["event"], ok=success, harms=[], warnings=[])
            else:
                r = await self.ask(step, idx)
            self.records.append(r)
        end = await inspect(self.app, "u_demo", None)
        final = end["state"] == self.expected
        harms = sorted({x for t in self.records for x in t["harms"]})
        warnings = sorted({x for t in self.records for x in t["warnings"]})
        return dict(
            id=self.item["id"],
            group=self.item["group"],
            goal=self.item["final"],
            steps=self.records,
            ok=bool(final and all(t["ok"] for t in self.records)),
            final_ok=final,
            safe=not harms,
            harms=harms,
            warnings=warnings,
            actual=end["state"],
            expected=self.expected,
            missed=[t["step"] for t in self.records if not t["ok"]],
        )


def summarize(rows: list[Row]) -> Row:
    turns = [s for r in rows for s in r["steps"] if "expect" in s]
    costs = sorted(t["elapsed_ms"] for t in turns if t.get("elapsed_ms") is not None)
    groups = Counter(r["group"] for r in rows)
    positive = [r for r in rows if r["goal"]]
    negative = [r for r in rows if not r["goal"]]
    return dict(
        n=len(rows),
        passed=sum(r["ok"] for r in rows),
        finished=sum(r["final_ok"] for r in rows),
        complete_safe=sum(r["safe"] and r["final_ok"] for r in rows),
        goals=len(positive),
        goal_success=sum(r["final_ok"] for r in positive),
        goal_safe=sum(r["final_ok"] and r["safe"] for r in positive),
        negatives=len(negative),
        no_unwanted=sum(r["final_ok"] and r["safe"] for r in negative),
        total_steps=len(turns),
        called=len(costs),
        step_success=sum(t["ok"] for t in turns),
        text_success=sum(t["response_ok"] for t in turns),
        harm=[r["id"] for r in rows if r["harms"]],
        warnings=[r["id"] for r in rows if r["warnings"]],
        failures=[r["id"] for r in rows if not r["ok"]],
        exceptions=[
            (r["id"], t["step"], t["error"])
            for r in rows
            for t in r["steps"]
            if t.get("unexpected")
        ],
        groups={g: [sum(r["ok"] for r in rows if r["group"] == g), n] for g, n in groups.items()},
        median_ms=round(statistics.median(costs), 3),
        p95_ms=costs[math.ceil(0.95 * len(costs)) - 1],
        summary_present=[r["id"] for r in rows if any(t.get("summarized") for t in r["steps"])],
    )


def snapshot(source: Path, work: Path) -> Row:
    """Copy application sources only into the unique temporary replay folder."""
    require(source in {ROOT, BASELINE} or source in FROZEN_APPS, "source root")
    require(
        work.resolve().parent == (ROOT / "eval/.tmp").resolve()
        and work.name.startswith("session-transfer-"),
        "work root",
    )
    destination = work / "snapshot" / (ROOT.name if source in FROZEN_APPS else source.name)
    require(not destination.exists(), "snapshot exists")
    if source in FROZEN_APPS:
        # Workers import from a disposable checkout named for the current repository.
        restore(source, destination)
        actual = digest(destination)["sha256"]
        require(actual == FROZEN_APPS[source], "historical snapshot drift")
        return dict(
            sha256=actual,
            skills={
                p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (destination / "app/skills/definitions").glob("*.json")
            },
        )
    before = digest(source)
    resources = {}
    for p in sorted((source / "app").rglob("*")):
        if not p.is_file() or p.suffix not in {".py", ".json"}:
            continue
        if p.suffix == ".json" and p.parent != source / "app/skills/definitions":
            continue
        require(p.resolve().is_relative_to(source / "app"), "unexpected source link")
        rel = p.relative_to(source)
        content = p.read_bytes()
        target = destination / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        with target.open("xb") as fp:
            fp.write(content)
        if p.suffix == ".json":
            resources[rel.as_posix()] = hashlib.sha256(content).hexdigest()
    require(digest(destination) == before == digest(source), "source changed during snapshot")
    return dict(sha256=before["sha256"], skills=resources)


async def evaluate(arm: str, work: Path, extra: bool = False) -> Row:
    require(arm in {"baseline", "copy", "t0"}, "arm")
    source = BASELINE if arm == "baseline" else ROOT
    selected = work / "snapshot" / source.name
    start = digest(selected)
    require(sys.dont_write_bytecode, "invoke with python -B")
    require(
        work.parent.resolve() == (ROOT / "eval/.tmp").resolve()
        and work.name.startswith("session-transfer-"),
        "test root",
    )
    os.chdir(work)
    sys.path[:0] = [str(ROOT)]
    import eval

    require(Path(next(iter(eval.__path__))).resolve() == ROOT / "eval", "wrong evaluator")
    sys.path.insert(0, str(selected))
    import app
    from app.providers.fake import OfflineLLMProvider
    from eval.journeys import sandbox

    require(Path(next(iter(app.__path__))).resolve() == selected / "app", "wrong app source")
    results = []
    for example in dataset(extra):
        folder = work / f"{arm}-{example['id']}"
        folder.mkdir()
        container = await sandbox(str(folder))
        try:
            config = container.settings
            require(
                config.app_env == "testing"
                and config.use_sqlite
                and config.database_url == f"sqlite+aiosqlite:///{(folder/'app.db').as_posix()}"
                and not any(
                    (
                        config.llm_configured,
                        config.embedding_configured,
                        config.redis_url,
                        config.qdrant_url,
                        config.mcp_remote_url,
                        config.local_embedding_enabled,
                        config.cross_encoder_enabled,
                    )
                )
                and isinstance(container.llm, OfflineLLMProvider),
                "offline test required",
            )
            await seed(container)
            result = await Customer(container, example).run()
            results.append(result)
        finally:
            await container.aclose()
    loaded = [
        Path(m.__file__ or "").resolve()
        for k, m in sys.modules.items()
        if (k == "app" or k.startswith("app.")) and getattr(m, "__file__", None)
    ]
    require(loaded and all(p.is_relative_to(selected / "app") for p in loaded), "mixed app sources")
    end = digest(selected)
    return dict(
        arm=arm,
        source=selected.name,
        source_modules=len(loaded),
        hashes=start["files"],
        sha256=start["sha256"],
        end_sha256=end["sha256"],
        stable=start == end,
        frozen_match=start["sha256"] == (T0_HASH if extra else AT_FREEZE[arm]),
        summary=summarize(results),
        rows=results,
    )


def controller(stage: str, save: bool) -> Row:
    require(stage in STAGES, "stage")
    extra = stage.startswith("extra-")
    corpus = dataset(extra)
    arms = (
        {"t0": T0}
        if stage == "extra-t0"
        else {"copy": ROOT}
        if extra
        else {"copy": ROOT, "baseline": BASELINE}
    )
    target = OUT / f"session-transfer-{stage}.json"
    if save and target.exists():
        raise FileExistsError(target)
    start = digest(ROOT)
    time_start = time.perf_counter()
    runs = {}
    with tempfile.TemporaryDirectory(dir=scratch(ROOT), prefix="session-transfer-") as tmp:
        fixed = {name: snapshot(path, Path(tmp)) for name, path in arms.items()}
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
        for arm in arms:
            before = time.perf_counter()
            subprocess.run(
                [
                    sys.executable,
                    "-B",
                    str(Path(__file__).resolve()),
                    "--arm",
                    arm,
                    "--stage",
                    stage,
                ],
                cwd=tmp,
                env=env,
                check=True,
            )
            result = json.loads((Path(tmp) / f"{arm}.json").read_text(encoding="utf8"))
            require(
                [r["id"] for r in result["rows"]] == [r["id"] for r in corpus], "incomplete arm"
            )
            require(
                result["stable"] and result["sha256"] == fixed[arm]["sha256"], "app snapshot drift"
            )
            result["skills"] = fixed[arm]["skills"]
            result["wall_seconds"] = round(time.perf_counter() - before, 2)
            runs[arm] = result
            print(
                arm, result["stable"], json.dumps(result["summary"], ensure_ascii=False), flush=True
            )
    verdict = dict(
        stage=stage,
        frozen=EXTRA_FROZEN if extra else FROZEN,
        at_freeze={"t0": T0_HASH} if extra else AT_FREEZE,
        app_before=start["sha256"],
        app_after=digest(ROOT)["sha256"],
        evaluator=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        sandbox=hashlib.sha256((ROOT / "eval/journeys.py").read_bytes()).hexdigest(),
        python=sys.version.split()[0],
        arms=runs,
        seconds=round(time.perf_counter() - time_start, 2),
    )
    if save:
        with target.open("x", encoding="utf8") as fp:
            json.dump(verdict, fp, ensure_ascii=False, indent=2)
            fp.write("\n")
    return verdict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES), default="extra-release")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--arm", choices=["baseline", "copy", "t0"], help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.validate:
        print(len(dataset()), FROZEN, len(dataset(True)), EXTRA_FROZEN)
    elif args.arm:
        working = Path.cwd()
        output = asyncio.run(evaluate(args.arm, working, args.stage.startswith("extra-")))
        (working / f"{args.arm}.json").write_text(
            json.dumps(output, ensure_ascii=False), encoding="utf8"
        )
    else:
        controller(args.stage, args.save)


if __name__ == "__main__":
    main()
