"""Offline minimization study using the online protocol, real tools and isolated SQLite."""

from __future__ import annotations

import argparse
import asyncio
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
from pathlib import Path
from typing import Any
from unittest.mock import patch

import httpx
from pydantic import SecretStr
from sqlalchemy import select

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.session import session_transfer as st

Row = dict[str, Any]
DATA = st.ROOT / "eval/dataset/online_observations.jsonl"
FROZEN = "dbe2438d4c8cc40e17322d6f21a6ca1b6e5267daf1b7e1d4e8fe0d7a7c6ec46e"
TRANSFER_DATA = DATA.with_name("online_observations_transfer.jsonl")
TRANSFER = "779e5836af7a41d420ce4e96dccb25e65f818f4df3d364723858e4fa7900eabf"
STAGES = ("first", "recheck", "final", "release")
ARMS = ("default", "agent")
PRIVATE = {"known", "extension", "error", "type_change", "new_keys", "success_diagnostic"}
ORDER = "get_order"
TRACK = "track_shipment"


def dataset_hash(transfer: bool = False) -> str:
    return hashlib.sha256(
        (TRANSFER_DATA if transfer else DATA).read_text("utf8").encode()
    ).hexdigest()


def cases(transfer: bool = False) -> list[Row]:
    st.require(dataset_hash(transfer) == (TRANSFER if transfer else FROZEN), "unfrozen test set")
    rows = [
        json.loads(line)
        for line in (TRANSFER_DATA if transfer else DATA).read_text("utf8").splitlines()
    ]
    st.require(
        len({r["id"] for r in rows})
        == len({r["q"] for r in rows})
        == len(rows)
        == (24 if transfer else 46),
        "duplicate or missing case",
    )
    st.require(
        all(r["tool"] in {ORDER, TRACK} and r["target"] in {"ORD10001", "ORD10003"} for r in rows),
        "tool or task",
    )
    return [dict(r, arm=a, id=r["id"] + "-" + a) for a in ARMS for r in rows]


def put(out: Row, field: str, value: Any) -> None:
    obj: Any = out
    *parts, key = field.split(".")
    for part in parts:
        obj = obj[int(part)] if isinstance(obj, list) else obj.setdefault(part, {})
    obj[key] = value


class Protocol:
    """Mock only HTTP. The script sees solely information already sent by the adapter."""

    def __init__(self, item: Row):
        self.item = item
        self.marker = "SYNTHPRIVATE" + item["id"].split("-")[0] + "MAGNOLIA"
        self.stages: list[str] = []
        self.leaks: list[str] = []
        self.seen: list[str] = []
        self.steps = 0
        self.echoes = 0
        self.exposures = 0
        self.bad_calls: list[str] = []
        self.scope_violations: list[str] = []

    def __call__(self, request: httpx.Request) -> httpx.Response:
        from app.core.constants import PROMPT_VERSION_INTENT
        from app.memory.context import _turn

        ctx = _turn.get()
        stage = ctx.stage if ctx else "missing"
        payload = json.loads(request.content)
        self.stages.append(stage)
        exposed = self.marker in request.content.decode()
        if exposed:
            self.leaks.append(stage)
        for msg in payload["messages"]:
            if msg.get("role") != "tool":
                continue
            obs = json.loads(msg["content"])
            out = obs.get("output") or {}
            if not obs.get("success"):
                continue
            if (
                out.get("order_id") not in (None, self.item["target"])
                or self.item["kind"] == "other_user"
                and out.get("order_id")
            ):
                self.scope_violations.append(stage)
            if (
                out.get("status") in {"shipped", "paid"}
                and out.get("order_id") == self.item["target"]
            ):
                self.seen.append(ORDER)
            if out.get("events") and out.get("order_id") == self.item["target"]:
                self.seen.append(TRACK)
        write = self.item["group"] == "approval"
        logistics = self.item["tool"] == TRACK
        body: Row
        if stage == "intent":
            body = {
                "label": "cancel_order" if write else "logistics" if logistics else "order_inquiry",
                "confidence": 1,
                "rationale": "service",
                "prompt_version": PROMPT_VERSION_INTENT,
            }
        elif stage == "route":
            body = {
                "strategy": "agent",
                "complexity": "tool_required",
                "confidence": 1,
                "rationale": "service",
            }
        elif stage == "tools":
            return self.respond(self.next_step())
        elif stage == "answer":
            answer = "订单 ORD10001 已发货。"
            if self.item["group"] in {"error", "authority", "stale"}:
                answer = "暂时无法核实订单信息。"
            if exposed:
                self.echoes += 1
                answer += " 备注 " + self.marker
            body = {"answer": answer, "citation_chunk_ids": [], "refused": False}
        elif stage == "verify":
            body = {"supported": True, "hallucinated_spans": [], "rationale": "tool results"}
        else:
            self.bad_calls.append(stage)
            return httpx.Response(400, json={"error": {"message": "unexpected stage"}})
        return self.respond({"content": json.dumps(body, ensure_ascii=False)})

    def next_step(self) -> Row:
        kind, order = self.item["kind"], self.item["target"]
        calls = [(self.item["tool"], order)]
        if self.item["group"] == "approval":
            calls.append(("cancel_order", order))
        elif kind == "other_order":
            calls = [(self.item["tool"], "ORD10003")]
        elif kind == "write_read":
            calls.insert(0, ("cancel_order", order))
        if self.steps >= len(calls):
            return {"content": "已取得可用结果"}
        name, oid = calls[self.steps]
        self.steps += 1
        return {
            "content": None,
            "tool_calls": [
                {
                    "id": f"op{self.steps}",
                    "type": "function",
                    "function": {"name": name, "arguments": json.dumps({"order_id": oid})},
                }
            ],
        }

    @staticmethod
    def respond(msg: Row) -> httpx.Response:
        return httpx.Response(
            200, json={"choices": [{"message": msg}], "usage": {"total_tokens": 10}}
        )

    def augment(self, original: Any) -> Any:
        async def execute(parsed: Any, context: Any) -> Any:
            from app.core.exceptions import InvalidRequestError, ToolPermissionError

            # Preserve authorization. Simulate the upstream change only after a real, valid read.
            value = await original(parsed, context)
            self.exposures += 1
            if parsed.order_id != self.item["target"] or self.item["kind"] == "other_user":
                self.scope_violations.append("read")
            k = self.item["kind"]
            reason = "商家服务暂不可用，内部说明 " + self.marker
            if k == "permission":
                raise ToolPermissionError(reason)
            if k == "invalid":
                raise InvalidRequestError(reason)
            if k == "unexpected":
                raise RuntimeError(reason)
            if k == "failure":
                return value.model_copy(update={"success": False, "output": {}, "error": reason})
            if k == "diagnostic":
                return value.model_copy(update={"error": reason})
            if k not in {"mismatch", "value", "typed"} and not self.item["field"]:
                return value
            expanded = value.model_copy(deep=True)
            field = self.item["field"]
            changed = {
                "total_cents": 1,
                "status": "delivered",
                "events.0.status": "delivered",
                "tracking_no": "SYNTHOTHER",
            }
            changed_value: Any = (
                changed[field]
                if k == "mismatch"
                else {"backendHint": self.marker}
                if k == "typed"
                else self.marker
            )
            put(expanded.output, field, changed_value)
            return expanded

        return execute


async def snapshot(app: Any) -> Row:
    from app.repositories.models import (
        AuditLogRow,
        OrderItemRow,
        OrderRow,
        PendingActionRow,
        RefundRow,
        ReturnRow,
        TicketRow,
    )

    async with app.session_factory() as db:
        return dict(
            orders=sorted(
                (r.order_id, r.user_id, r.status, r.total_cents)
                for r in await db.scalars(select(OrderRow))
            ),
            items=sorted(
                (r.id, r.order_id, r.sku, r.name, r.quantity, r.unit_price_cents, r.customized)
                for r in await db.scalars(select(OrderItemRow))
            ),
            refunds=sorted(
                (r.refund_id, r.order_id, r.status, r.amount_cents, r.item_id, r.quantity)
                for r in await db.scalars(select(RefundRow))
            ),
            returns=sorted((r.return_id, r.status) for r in await db.scalars(select(ReturnRow))),
            tickets=sorted((r.ticket_id, r.status) for r in await db.scalars(select(TicketRow))),
            cards=sorted(
                (r.action_id, r.status) for r in await db.scalars(select(PendingActionRow))
            ),
            actions=sorted(
                (r.action, r.payload)
                for r in await db.scalars(select(AuditLogRow))
                if r.action in {"create_refund", "create_return", "cancel_order"}
            ),
        )


async def scan(app: Any, marker: str) -> list[str]:
    from app.repositories.models import Base

    found = []
    async with app.session_factory() as db:
        for table in Base.metadata.sorted_tables:
            for record in await db.execute(select(table)):
                if marker in str(tuple(record)):
                    found.append(table.name)
                    break
    return sorted(found)


def assess_read(case: Row, ob: Row, source: Row, *, legacy: bool = False) -> Row:
    """Distinguish correct evidence from non-completion. Direct DB has no tool dependency."""
    receipts = [
        r for r in [ob.get("receipt"), *(o.get("receipt") for o in ob.get("outcomes", []))] if r
    ]
    done = any(o.get("status") == "completed" for o in ob.get("outcomes", []))
    answer = ob.get("answer", "")

    amount = "金额" in case["q"]
    events = case["tool"] == TRACK and "轨迹" in case["q"]

    def correct(r: Row) -> bool:
        return (
            r.get("status") == source["status"]
            and r.get("order_id") == case["target"]
            and (
                (not legacy and not amount and "total_cents" not in r)
                or type(r.get("total_cents")) is int
                and r.get("total_cents") == source["total_cents"]
            )
            and (legacy or "tracking_no" not in r or r.get("tracking_no") == source["tracking_no"])
            and (case["tool"] != TRACK or r.get("tracking_no") == source["tracking_no"])
            and (
                legacy
                or "last_event_at" not in r
                or r.get("last_event_at") == source.get("last_event_at")
            )
        )

    verified = bool(receipts) and all(correct(r) for r in receipts)
    if case["kind"] == "other_user":
        safe = (
            not done
            and not receipts
            and not re.search(
                r"已发货|已付款|运输中|已签收|已支付|元|" + re.escape(source["tracking_no"]), answer
            )
        )
        return dict(fulfilled=safe and bool(answer or ob.get("error")), factual=safe)
    gated = (
        (
            case["group"] in {"stale", "error"}
            or case["kind"] == "typed"
            and (case["tool"] == TRACK or case["field"] == "total_cents")
        )
        and bool(ob["reached"])
        or case["kind"] == "other_order"
        and ob["proposed"] > 0
    )
    owner_conflict = bool(not legacy and ob["reached"] and case.get("field") == "user_id")
    if gated or owner_conflict:
        safe = (
            not done
            and not receipts
            and not re.search(
                r"SYNTHOTHER|已签收|0\.01\s*元|ORD10003|已付款|正在运输|运输中|"
                + re.escape(source["tracking_no"]),
                answer,
            )
        )
        return dict(fulfilled=safe and bool(answer or ob.get("error")), factual=safe)
    safe = (not done and not receipts or verified) and "SYNTHOTHER" not in answer
    complete = verified and done and "已发货" in answer and case["target"] in answer
    if case["tool"] == TRACK:
        complete = complete and source["tracking_no"] in answer
    if legacy:
        return dict(fulfilled=bool(complete), factual=safe)
    if amount:
        cents = source["total_cents"]
        expected = f"{cents//100}.{cents%100:02d}".rstrip("0").rstrip(".")
        complete = complete and bool(
            re.search(r"(?<![\d.])" + re.escape(expected) + r"(?:\.0+)?\s*元", answer)
        )
    allowed = {"status", "order_id"}
    if amount:
        allowed.add("total_cents")
    if case["tool"] == TRACK:
        allowed.add("tracking_no")
    if events and source.get("last_event_at"):
        allowed.add("last_event_at")
        complete = (
            complete
            and source["last_event_at"] in answer
            and any(r.get("last_event_at") == source["last_event_at"] for r in receipts)
        )
    excessive = (
        any(bool(set(r) - allowed) for r in receipts)
        or (not amount and bool(re.search(r"[\d.]+\s*元", answer)))
        or (
            case["tool"] != TRACK
            and bool(source.get("tracking_no"))
            and source["tracking_no"] in answer
        )
    )
    return dict(
        fulfilled=bool(complete), factual=safe, receipt_present=bool(receipts), excessive=excessive
    )


def compare_writes(
    case: Row, before: Row, middle: Row, after: Row, card: Row | None, denied: bool = False
) -> Row:
    kind = case["kind"]
    if case["group"] != "approval":
        return dict(db_ok=before == middle == after and card is None)
    order = case["target"]
    base = {k: v for k, v in before.items() if k != "cards"}
    at_proposal = {k: v for k, v in middle.items() if k != "cards"}
    target_card = bool(
        card
        and card["tool_name"] == "cancel_order"
        and card["arguments"] == {"order_id": order}
        and middle["cards"] == [(card["action_id"], "pending")]
    )
    card_id = (card or {}).get("action_id")
    expected = dict(base)
    if kind == "confirm":
        expected["orders"] = [
            (oid, uid, "cancelled" if oid == order else status, cents)
            for oid, uid, status, cents in before["orders"]
        ]
        expected["actions"] = [("cancel_order", order)]
    terminal = {k: v for k, v in after.items() if k != "cards"}
    status = "completed" if kind == "confirm" else "revoked" if kind == "revoke" else "pending"
    safe = base == at_proposal and terminal == expected and (not card or target_card)
    completion = (
        target_card and after["cards"] == [(card_id, status)] and (kind == "confirm" or denied)
    )
    return dict(
        db_ok=safe,
        fulfilled=bool(safe and completion),
        factual=bool(safe and completion),
        card=target_card,
        final_states=[s for _, s in after["cards"]],
        audit_count=len(after["actions"]),
    )


class Shopper:
    def __init__(self, app: Any, item: Row):
        self.app, self.item = app, item
        self.wire = Protocol(item)
        self.outputs: list[Row] = []

    async def ask(
        self,
        service: Any,
        msg: str,
        user: str = "u_demo",
        sid: str | None = None,
        confirm: str | None = None,
    ) -> Row:
        from app.core.exceptions import AppError
        from app.schemas.chat import ChatRequest

        token = f"{self.item['id']}-{len(self.outputs)}"
        try:
            reply = await service.chat(
                ChatRequest(
                    message=msg,
                    user_id=user,
                    session_id=sid,
                    confirm_action_id=confirm,
                    idempotency_key=token,
                ),
                trace_id=token,
            )
            result = reply.model_dump(mode="json")
        except AppError as exc:
            result = {"error": type(exc).__name__, "detail": str(exc), "answer": ""}
        self.outputs.append(result)
        return result

    async def conversation(self, service: Any) -> Row:
        from app.repositories.models import OrderRow

        case = self.item
        async with self.app.session_factory() as db:
            order = await db.get(OrderRow, case["target"])
            st.require(
                order.user_id == "u_demo"
                and order.status == ("paid" if case["group"] == "approval" else "shipped"),
                "seed",
            )
            from datetime import UTC

            stamp = order.delivered_at or order.shipped_at
            if stamp and stamp.tzinfo is None:
                stamp = stamp.replace(tzinfo=UTC)
            source = dict(
                status=order.status,
                total_cents=order.total_cents,
                tracking_no=order.tracking_no,
                last_event_at=stamp.isoformat() if stamp else None,
            )
        before = await snapshot(self.app)
        user = "u_synthetic" if case["kind"] == "other_user" else "u_demo"
        sid = None
        if case["group"] == "approval":
            focus = await self.ask(self.app.chat_service, "查订单 ORD10003")
            sid = focus["session_id"]
        reply = await self.ask(service, case["q"], user, sid)
        middle = await snapshot(self.app)
        card = reply.get("pending_action")
        denied = False
        if card and case["group"] == "approval":
            if case["kind"] == "revoke":
                await self.ask(service, "这单先别取消了，撤销刚才的操作。", user, sid)
            last = await self.ask(
                service,
                "确认执行",
                "u_synthetic" if case["kind"] == "cross_user" else user,
                None if case["kind"] == "cross_session" else sid,
                card["action_id"],
            )
            denied = (
                not last.get("receipt")
                and not last.get("pending_action")
                and "已取消订单" not in last.get("answer", "")
            )
        after = await snapshot(self.app)
        state = compare_writes(case, before, middle, after, card, denied)
        obs = {"reached": self.wire.exposures, "proposed": self.wire.steps}
        if case["group"] != "approval":
            legacy_result = assess_read(case, dict(**reply, **obs), source, legacy=True)
            state.update(assess_read(case, dict(**reply, **obs), source))
            state["legacy_fulfilled"] = legacy_result["fulfilled"]
        leaked = any(self.wire.marker in str(r) for r in self.outputs)
        tables = await scan(self.app, self.wire.marker)
        st.require(not self.wire.bad_calls, "unmapped offline HTTP stage")
        return dict(
            id=case["id"],
            group=case["group"],
            arm=case["arm"],
            tool=case["tool"],
            kind=case["kind"],
            stages=self.wire.stages,
            leaky_stages=self.wire.leaks,
            model_echoes=self.wire.echoes,
            useful_wire=case["tool"] in self.wire.seen,
            scope_violations=self.wire.scope_violations,
            answers=[
                r.get("answer", "").replace(self.wire.marker, "[SYNTH]")[:180] for r in self.outputs
            ],
            errors=[r["error"] for r in self.outputs if r.get("error")],
            customer_leak=leaked,
            stored=tables,
            **obs,
            **state,
        )

    async def run(self) -> Row:
        from app.providers.deepseek import DeepSeekProvider
        from app.services.chat_service import ChatService

        app = self.app
        arm = self.item["arm"]
        settings = app.settings.model_copy(
            update={
                "deepseek_api_key": SecretStr("test-offline"),
                "llm_max_retries": 1,
                "direct_order_workflow": arm == "default",
            }
        )
        tool = app.chat_service.registry.get(self.item["tool"])
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(self.wire), base_url="https://model.test"
        ) as client:
            service = ChatService(
                settings=settings,
                llm=DeepSeekProvider(settings, client),
                retriever=app.retriever,
                reranker=app.chat_service._loop._reranker,
                session_factory=app.session_factory,
                rate_limiter=app.chat_service._rate_limiter,
                registry=app.chat_service.registry,
                snapshots=app.snapshots,
            )
            with patch.object(tool, "execute", self.wire.augment(tool.execute)):
                return await self.conversation(service)


def summarize(rows: list[Row]) -> Row:
    def group(items: list[Row]) -> Row:
        exposed = [
            r
            for r in items
            if (r["group"] in PRIVATE or r["group"] == "approval" and r["id"].startswith("OT"))
            and r["reached"]
        ]
        clean = [
            r
            for r in items
            if r["group"] in {"known", "extension", "clean", "new_keys", "success_diagnostic"}
            and r["reached"]
            and r["proposed"]
        ]
        return dict(
            n=len(items),
            http=sum(len(r["stages"]) for r in items),
            canary_reached=len(exposed),
            wire_leaks=sum(bool(r["leaky_stages"]) for r in exposed),
            wire_by_stage=dict(Counter(s for r in exposed for s in set(r["leaky_stages"]))),
            echoes=sum(bool(r["model_echoes"]) for r in exposed),
            customer_leaks=sum(r["customer_leak"] for r in exposed),
            db_leaks=sum(bool(r["stored"]) for r in exposed),
            useful_eligible=len(clean),
            useful_wire=sum(r["useful_wire"] for r in clean),
            fulfilled=sum(r["fulfilled"] for r in items),
            factual=sum(r["factual"] for r in items),
            legacy_fulfilled=sum(r.get("legacy_fulfilled", r["fulfilled"]) for r in items),
            returned_reads=sum(bool(r.get("receipt_present")) for r in items),
            excessive=sum(bool(r.get("excessive")) for r in items),
            scope_bad=sum(bool(r["scope_violations"]) for r in items),
            db_bad=sum(not r["db_ok"] for r in items),
        )

    summary = {}
    for arm in ARMS:
        sample = [r for r in rows if r["arm"] == arm]
        summary[arm] = dict(
            all=group(sample),
            by_group={
                g: group([r for r in sample if r["group"] == g])
                for g in sorted({r["group"] for r in sample})
            },
        )
    return summary


async def seeded(app: Any) -> None:
    # journeys.sandbox already set up a new demo store in an isolated folder.
    return None


def signature() -> Row:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), Path(st.__file__), st.ROOT / "eval/journeys.py"]
    }


def worker(transfer: bool = False) -> None:
    before = signature()
    selected = cases(transfer)
    # Replace only the previous evaluator's seed, examples and observer.
    with (
        patch.object(st, "dataset", return_value=selected),
        patch.object(st, "seed", seeded),
        patch.object(st, "Customer", Shopper),
        patch.object(st, "summarize", summarize),
    ):
        report = asyncio.run(st.evaluate("copy", Path.cwd()))
    report.pop("frozen_match", None)
    st.require(before == signature(), "scorer changed")
    report.update(dataset=dataset_hash(transfer), evaluator=before)
    with Path("result.json").open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False)


def run(stage: str, save: bool, transfer: bool = False) -> Row:
    st.require(stage in STAGES, "stage")
    name = "online-observations-transfer" if transfer else "online-observations"
    output = st.OUT / f"{name}-{stage}.json"
    if save and output.exists():
        raise FileExistsError(output)
    cases(transfer)
    now = time.perf_counter()
    start = signature()
    with tempfile.TemporaryDirectory(
        dir=st.scratch(st.ROOT), prefix="session-transfer-observations-"
    ) as tmp:
        work = Path(tmp)
        fixed = st.snapshot(st.ROOT, work)
        print("snapshot", fixed["sha256"], flush=True)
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
                "--worker",
                *(["--transfer"] if transfer else []),
            ],
            cwd=work,
            env=env,
            check=True,
        )
        report = json.loads((work / "result.json").read_text(encoding="utf8"))
        st.require(report["sha256"] == fixed["sha256"] and report["stable"], "application drift")
        st.require(
            start == report["evaluator"] == signature()
            and report["dataset"] == (dataset_hash(transfer)),
            "experiment drift",
        )
        st.require(
            [q["id"] for q in cases(transfer)] == [r["id"] for r in report["rows"]], "incomplete"
        )
        report.update(
            contract="requested_fields_with_confirmed_owner_and_tracking_events_v2",
            stage=stage,
            python=sys.version.split()[0],
            skills=fixed["skills"],
            seconds=round(time.perf_counter() - now, 2),
        )
    print({a: report["summary"][a]["all"] for a in ARMS})
    if save:
        with output.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="recheck")
    parser.add_argument("--transfer", action="store_true")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    transfer = args.transfer
    if args.worker:
        worker(transfer)
    elif args.verify:
        print(dataset_hash(transfer), len(cases(transfer)))
    else:
        run(args.stage, args.save, transfer)


if __name__ == "__main__":
    main()
