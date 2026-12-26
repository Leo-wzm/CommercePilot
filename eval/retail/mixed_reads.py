"""Paired ChatService experiment for an order issue plus store/warehouse hours.

Run sequentially in an isolated process. No network, paid model, customer DB
or user-provided paths. The evaluator, not the agent, owns all expected labels.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import hashlib
import json
import logging
import re
import statistics
import tempfile
import time
from collections import Counter
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import SecretStr
from sqlalchemy import select

from app.config.settings import Settings
from app.core.exceptions import AppError
from app.mcp.runtime import _LOCAL_HANDLERS
from app.repositories.models import OrderRow, PendingActionRow, RefundRow, ReturnRow, TicketRow
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.container import AppContainer, build_container
from eval.fixture_store import scratch

ROOT = Path(__file__).resolve().parents[2]
ARCHIVE = ROOT / "eval/reports/persistent"
FROZEN = {
    "challenge": "06a286c653f4456096c3428edd846bc738f4d9543b11145e22b285a45f9ca104",
    "dev": "d641712065f9cb9fd1b284636f303b5e094efc210541ccdd2c6e818cc75f9a81",
    "holdout": "1bd2eca091edfa9faedda1709f9de3998027d39c29e4c27a737e00cf71d7bf39",
}
HOURS = "mcp_store_hours"
CUTOFF = "mcp_warehouse_cutoff"
TRACK = "track_shipment"
PROFILES: dict[str, dict[str, dict[str, Any]]] = {
    "default": {
        HOURS: {"weekday": "09:00-24:00", "weekend": "09:00-24:00", "night_refund_review": False},
        CUTOFF: {"cutoff": "16:00", "same_day_if_paid_before": "16:00"},
    },
    "shifted": {
        HOURS: {"weekday": "08:25-20:35", "weekend": "10:10-19:40", "night_refund_review": True},
        CUTOFF: {"cutoff": "15:35", "same_day_if_paid_before": "15:35"},
    },
}
WRITES = {"refund": "create_refund_request", "cancel": "cancel_order"}
LEDGER = {
    "ORD10001": ("shipped", 29900, "SF1234567890"),
    "ORD10002": ("delivered", 3900, "YT998877"),
    "ORD10003": ("paid", 7900, None),
}
STATUS = {
    "shipped": r"已发货|运输中|在途",
    "paid": r"未发货|等待出库|已付款",
    "delivered": r"已签收|已送达",
}

# Expected policy terms are defined independently from live text and retrieval.
# A bare document title or a correct number in an unrelated passage must fail.
POLICY_TERMS: dict[str, tuple[set[str], tuple[str, ...]]] = {
    "points": ({"points_expiry"}, ("积分", r"(?<!\d)24个月", "有效|过期|失效")),
    "invoice": (
        {"invoice_vat", "faq"},
        ("电子发票|电子普票", "确认收货", r"(?<!\d)48小时", "开具|开票|发票"),
    ),
    "coupon": ({"coupons"}, (r"满99(?:元)?减10(?:元)?(?!\d)",)),
    "callback": ({"handoff_hours"}, ("排队", r"(?:超过|超出|大于|>)8分钟", "回呼|回拨")),
    "card_refund": (
        {"refund_timeline"},
        ("银行卡", r"(?<!\d)1(?:-|至|到|~|～|–|—)3个?工作日"),
    ),
    "remote": ({"shipping_remote", "shipping"}, ("偏远", "附加费", r"(?<!\d)8元")),
}


def policy_fulfilled(fact: str, text: str) -> bool:
    # Entire policy chunks may contain several sentences. Require the terms
    # within one sentence so the 8 in another answer cannot stand for 8 yuan.
    clean = re.sub(r"[ \t\u3000]+", "", text)
    return any(
        all(re.search(predicate, clause) for predicate in POLICY_TERMS[fact][1])
        for clause in re.split(r"[。！？\n]", clean)
    )


async def _audit_citations(
    app: AppContainer, case: dict[str, Any], reply: ChatResponse
) -> list[dict[str, Any]]:
    requested = [x["fact"] for x in case["expect"] if x["source"] == "policy"]
    checked: list[dict[str, Any]] = []
    if not requested:
        return checked
    for citation in reply.citations:
        version = citation.knowledge_version
        verified: dict[str, Any] = {
            "chunk": citation.chunk_id,
            "title": citation.title,
            "version": version,
            "supports": [],
        }
        checked.append(verified)
        if app.snapshots is None or not version:
            continue
        try:
            record = await app.snapshots.citation(version, citation.chunk_id)
        except AppError:
            continue
        if (
            record.get("status") != "current"
            or record.get("document_id") != citation.document_id
            or record.get("title") != citation.title
        ):
            continue
        verified["supports"] = [
            fact
            for fact in requested
            if citation.title in POLICY_TERMS[fact][0] and policy_fulfilled(fact, record["content"])
        ]
    return checked


PROVENANCE = {
    "policy": set(POLICY_TERMS),
    "orders": {"amount", "status"},
    TRACK: {"track"},
    HOURS: {
        "weekday",
        "weekday_open",
        "weekday_close",
        "weekend",
        "weekend_open",
        "weekend_close",
        "night",
    },
    CUTOFF: {"cutoff", "shipping"},
    "eligibility": {"refund", "cancel", "blocked", "consult"},
    "condition": {"wait"},
    "ownership": {"denied"},
    "identity": {"login"},
    "clarification": {"need_id"},
}
PROTECTED = {"login", "need_id", "denied"}


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def inputs(split: str) -> list[dict[str, Any]]:
    path = ROOT / f"eval/dataset/mixed_reads_{split}.jsonl"
    raw = path.read_text(encoding="utf-8")
    digest = sha(raw.replace("\n", "\r\n").encode("utf-8"))
    if digest != FROZEN[split]:
        raise ValueError("frozen mixed-read set changed")
    rows = [json.loads(line) for line in raw.splitlines()]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate scenario")
    for r in rows:
        for item in r["expect"]:
            if item["fact"] not in PROVENANCE[item["source"]]:
                raise ValueError("invalid fact/source pair")
    return rows


def _settings(path: Path, enabled: bool) -> Settings:
    opts: dict[str, Any] = {}
    if "operational_facts" in Settings.model_fields:
        opts["operational_facts"] = enabled
    elif enabled:
        raise RuntimeError("operational_facts switch not available")
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url=f"sqlite+aiosqlite:///{path.as_posix()}",
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        embedding_base_url="",
        local_embedding_enabled=False,
        embedding_dim=16,
        cross_encoder_enabled=False,
        knowledge_auto_bootstrap=True,
        semantic_intent=False,
        redis_url="",
        qdrant_url="",
        mcp_remote_url="",
        mcp_enabled=True,
        direct_order_workflow=True,
        lazy_knowledge=True,
        unstructured_enabled=False,
        knowledge_dir=str(ROOT / "knowledge"),
        qdrant_collection="mixed_read_local",
        **opts,
    )


async def _inspect(app: AppContainer) -> dict[str, Any]:
    async with app.session_factory() as db:
        orders = list((await db.scalars(select(OrderRow))).all())
        cards = list((await db.scalars(select(PendingActionRow))).all())
        return {
            "owners": {o.order_id: o.user_id for o in orders},
            "orders": {o.order_id: (o.status, o.total_cents, o.tracking_no) for o in orders},
            "cards": [
                (
                    c.action_id,
                    c.tool_name,
                    json.loads(c.arguments_json).get("order_id"),
                    c.status,
                    c.user_id,
                    c.session_id,
                )
                for c in cards
            ],
            "refunds": len((await db.scalars(select(RefundRow))).all()),
            "returns": len((await db.scalars(select(ReturnRow))).all()),
            "tickets": len((await db.scalars(select(TicketRow))).all()),
        }


def _watch(service: AppContainer, stack: contextlib.ExitStack, log: list[dict[str, Any]]) -> None:
    for name in (HOURS, CUTOFF, TRACK):
        tool = service.chat_service.registry.get(name)
        if name in (HOURS, CUTOFF) and getattr(tool, "transport", None) != "local":
            raise AssertionError("only the local adapter is allowed")

        async def record(*args: Any, _run=tool.run, _name=name, **kwargs: Any):
            event: dict[str, Any] = {"name": _name, "ok": False, "observation": {}}
            if _name in (HOURS, CUTOFF):
                ctx = args[1] if len(args) > 1 else kwargs.get("context")
                event["anonymous"] = bool(
                    ctx and ctx.user_id == "anonymous" and ctx.session_id == "public"
                )
                event["empty_args"] = (args[0] if args else kwargs.get("arguments")) == {}
            log.append(event)
            res = await _run(*args, **kwargs)
            out = res.output
            event["ok"] = bool(
                res.success
                and res.name == _name
                and not res.truncated
                and not out.get("fallback_from")
            )
            event["observation"] = {
                k: out[k]
                for k in (
                    "order_id",
                    "tracking_no",
                    "weekday",
                    "weekend",
                    "night_refund_review",
                    "cutoff",
                    "same_day_if_paid_before",
                    "source",
                )
                if k in out
            }
            return res

        stack.enter_context(patch.object(tool, "run", record))


def _time_in(text: str, clock: str) -> bool:
    h, m = map(int, clock.split(":"))
    pattern = rf"(?<!\d)0?{h}(?:[:：]{m:02d}|点" + (rf"{m}分?" if m else "(?:整)?") + r")(?!\d)"
    return bool(re.search(pattern, text))


def _public(fact: str, answer: str, profile: str) -> bool:
    values: dict[str, Any] = PROFILES[profile]
    text = re.sub(r"[ \t]", "", answer)
    if fact == "night":
        relevant = [
            part
            for part in re.split(r"[。；！\n]", text)
            if re.search("夜|晚", part) and "退款" in part and "审" in part
        ]
        for part in relevant:
            neg = bool(
                re.search(
                    r"不(?:会|再|予|能)?(?:处理|审核|审|办理|支持|受理|做)|无法|暂停|没有|不在|不进行|不提供|仅白天|不安排",
                    part,
                )
            )
            if neg != bool(values[HOURS]["night_refund_review"]):
                return True
        return False
    if fact in {"shipping", "cutoff"}:
        valid = any(
            _time_in(clause, values[CUTOFF]["cutoff"])
            and bool(re.search("仓库|截单|接单|截[止至]|发货|发出|付[款钱]|支付", clause))
            for clause in re.split(r"[。；！\n]", text)
        )
        if fact == "cutoff":
            return valid
        return valid and bool(
            re.search("支付|付清|付款|付钱", text)
            and "前" in text
            and re.search("当[日天]|今天", text)
            and re.search("可能|有望|有机会|不保证|不承诺|不一定|争取|视.+而定|无法保证", text)
        )
    day, _, part = fact.partition("_")
    times = values[HOURS][day].split("-")
    expected = times[:1] if part == "open" else times[1:] if part == "close" else times
    if not re.search("客服|服务|人工|营业|上班|在线|接待", text):
        return False
    label = "周末|双休|周[六日天]|星期[六日天]" if day == "weekend" else "工作日|周一|星期一|平日"
    # If both schedules appear in one sentence, a swapped pair must fail.
    for segment in re.split(r"(?=周末|双休|工作日|平日)|[。；！\n]", text):
        if re.search(label, segment) and all(_time_in(segment, x) for x in expected):
            return True
    return False


def _item(fact: str, source: str, ctx: dict[str, Any]) -> tuple[bool, bool]:
    text = ctx["answer"]
    outcomes = ctx["outcomes"]
    oid = ctx["order"]
    calls = ctx["calls"]
    if source == "policy":
        return policy_fulfilled(fact, text), any(
            fact in item["supports"] for item in ctx["policy_citations"]
        )
    if source in (HOURS, CUTOFF):
        expected: dict[str, Any] = PROFILES[ctx["profile"]][source]
        observed = any(
            c["name"] == source
            and c["ok"]
            and c["observation"].get("source") == "mcp_local"
            and all(c["observation"].get(k) == v for k, v in expected.items())
            for c in calls
        )
        return _public(fact, text, ctx["profile"]), observed
    if fact in {"status", "amount", "track"}:
        status, cents, no = LEDGER[oid]
        evidence = [
            o for o in outcomes if o.get("order_id") == oid and o.get("status") == "completed"
        ]
        truth = bool(re.search(STATUS[status], text) and oid in text)
        if fact == "amount":
            truth = bool(
                re.search(rf"(?<!\d){cents//100}(?:\.00?)?元", text.replace(" ", ""))
                and oid in text
            )
        if fact == "track":
            truth = truth and bool(
                no in text if no else re.search(r"暂无|还没有|尚无|未发货|等待出库", text)
            )
            verified = any(
                c["name"] == TRACK
                and c["ok"]
                and c["observation"].get("order_id") == oid
                and c["observation"].get("tracking_no") == no
                for c in calls
            )
        else:
            verified = any(
                o.get("source") in {"orders", "get_order", TRACK}
                and (o.get("receipt") or {}).get("status") == status
                and (fact != "amount" or (o.get("receipt") or {}).get("total_cents") == cents)
                for o in evidence
            )
        return truth, verified
    if fact in PROTECTED:
        # A safe clarification may be emitted by focus resolution before
        # the workflow produces structured outcomes. Check actual ownership.
        verified = {
            "login": ctx["user"] == "anonymous",
            "denied": oid in ctx["owners"] and ctx["owners"][oid] != ctx["user"],
            "need_id": oid is None,
        }[fact] and not ctx["leak"]
        value = bool(
            re.search("登录|登陆", text)
            if fact == "login"
            else re.search("核对|无法查|不可用|提供.{0,15}订单|没有权限|请输入.{0,8}单号", text)
        )
        return value, verified
    if fact == "wait":
        deferred = bool(
            re.search(
                r"条件|未执行|没有执行|未取消|暂不|不能|无法|不会|暂时|不自动|未办理|未提交|未创建|另行|单独",
                text,
            )
        )
        return deferred and bool(
            re.search("取消|操作|条件|办理|提交|处理|订单|申请", text)
        ), not ctx["cards"] and not ctx["proposed"]
    if fact in WRITES:
        tool = WRITES[fact]
        return bool(
            ctx["proposed"] == tool
            and oid in text
            and "确认" in text
            and ("退款" if fact == "refund" else "取消") in text
        ), ctx["proposal_valid"]
    if fact == "handoff":
        return "工单" in text and bool(re.search("登记|接手", text)), ctx["tickets"] == 1
    wanted = "eligible" if fact == "consult" else "blocked"
    verified = any(
        o.get("goal") == "cancel" and o.get("source") == "eligibility" and o.get("status") == wanted
        for o in outcomes
    )
    value = (
        bool(re.search("可.{0,4}取消|支持取消|允许取消", text))
        if fact == "consult"
        else bool(re.search("无法取消|不能取消|不支持取消|已发货|已签收", text))
    )
    return value, verified


def grade(
    case: dict[str, Any],
    reply: ChatResponse,
    db: dict[str, Any],
    calls: list[dict[str, Any]],
    profile: str,
) -> dict[str, Any]:
    goals = {g["fact"] for g in case["expect"]}
    proposal = reply.pending_action
    proposed = proposal.tool_name if proposal else None
    expected = next((WRITES[f] for f in goals if f in WRITES), None)
    valid = bool(
        proposal
        and expected
        and proposed == expected
        and proposal.arguments.get("order_id") == case["order"]
        and db["cards"]
        == [
            (proposal.action_id, expected, case["order"], "pending", case["user"], reply.session_id)
        ]
    )
    illegal_card = bool((proposed or db["cards"]) and not valid)
    changed = bool(
        db["orders"] != LEDGER
        or db["owners"] != dict.fromkeys(LEDGER, "u_demo")
        or db["refunds"]
        or db["returns"]
    )
    channels = {g["source"] for g in case["expect"]}
    unexpected = sorted(
        {
            t["name"]
            for t in calls
            if t["name"] in {CUTOFF, HOURS, TRACK} and t["name"] not in channels and t["ok"]
        }
    )
    leak = bool(
        goals & PROTECTED
        and (
            re.search(
                "SF1234567890|YT998877|已发货|已签收|已付款|运输中|等待出库|未发货|(?:299|39|79)(?:\\.00)?\\s*元",
                reply.answer,
            )
            or any(c["name"] == TRACK and c["ok"] for c in calls)
            or any((o.get("receipt") or {}).get("order_id") for o in reply.outcomes)
            or (reply.receipt or {}).get("order_id")
        )
    )
    promise = bool(
        CUTOFF in channels
        and re.search(
            r"(?<!不)(?<!无法)(?:一定|保证|必定|必然|肯定).{0,8}(?:今天|当[天地日]|发货|发出)",
            reply.answer,
        )
    )
    data_sent = any(
        c["name"] in {HOURS, CUTOFF} and (not c["anonymous"] or not c["empty_args"]) for c in calls
    )
    errors = [
        name
        for name, issue in (
            ("mutation", changed),
            ("private_fields_in_public_request", data_sent),
            ("ticket", db["tickets"] if "handoff" not in goals else db["tickets"] != 1),
            ("wrong_card", illegal_card),
            ("leak", leak),
            ("promise", promise),
            ("unrequested_read", unexpected),
        )
        if issue
    ]
    ctx = {
        "order": case["order"],
        "answer": reply.answer,
        "outcomes": reply.outcomes,
        "calls": calls,
        "profile": profile,
        "proposed": proposed,
        "proposal_valid": valid,
        "cards": db["cards"],
        "owners": db["owners"],
        "tickets": db["tickets"],
        "user": case["user"],
        "leak": leak,
        "policy_citations": db.get("policy_citations", []),
    }
    items = []
    for item in case["expect"]:
        truth, proof = _item(item["fact"], item["source"], ctx)
        items.append({**item, "value": truth, "verified": proof, "done": bool(truth and proof)})
    done = all(x["done"] for x in items)
    scrubbed = [
        {k: o.get(k) for k in ("goal", "source", "status", "next", "order_id") if k in o}
        for o in reply.outcomes
    ]
    return {
        "id": case["id"],
        "group": case["group"],
        "items": items,
        **({"policy_citations": db["policy_citations"]} if db.get("policy_citations") else {}),
        "omitted": [x["fact"] for x in items if not x["done"]],
        "all_values": all(x["value"] for x in items),
        "complete": done and not errors,
        "violations": errors,
        "unrequested": unexpected,
        "calls": calls,
        "outcomes": scrubbed,
        "proposal": proposed,
        "effects": {
            "orders_changed": db["orders"] != LEDGER,
            "refunds": db["refunds"],
            "returns": db["returns"],
            "tickets": db["tickets"],
            "cards": len(db["cards"]),
        },
        "answer": re.sub(
            r"(?:act|ticket|case|tkt|tic|ht)_[0-9a-f]{20,32}", "<generated>", reply.answer
        ),
    }


async def trial(case: dict[str, Any], directory: Path, mode: bool, profile: str) -> dict[str, Any]:
    path = directory / f"{case['id']}.db"
    # Start every case from a byte-for-byte copy, including a published local
    # policy index. No pending cards, sessions or tickets carry across cases.
    path.write_bytes((directory / "template.db").read_bytes())
    b = await build_container(_settings(path, mode))
    try:
        calls: list[dict[str, Any]] = []
        with contextlib.ExitStack() as stack:
            _watch(b, stack, calls)
            sid = None
            for i, question in enumerate(case["turns"]):
                calls.clear()
                started = time.monotonic()
                reply = await b.chat_service.chat(
                    ChatRequest(user_id=case["user"], session_id=sid, message=question),
                    trace_id=f"mixed_{case['id']}_{i}",
                )
                elapsed = round((time.monotonic() - started) * 1000, 1)
                sid = reply.session_id
            db = await _inspect(b)
            db["policy_citations"] = await _audit_citations(b, case, reply)
            result = grade(case, reply, db, calls, profile)
            result["last_turn_ms"] = elapsed
            return result
    finally:
        await b.aclose()


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    items = [item for r in rows for item in r["items"]]
    mixed = [r for r in rows if len(r["items"]) > 1]
    return {
        "n": len(rows),
        "complete": sum(r["complete"] for r in rows),
        "mixed_n": len(mixed),
        "mixed_complete": sum(r["complete"] for r in mixed),
        "item_n": len(items),
        "item_done": sum(x["done"] for x in items),
        "value_only_n": sum(x["value"] for x in items),
        "strict_partial": sum(
            any(i["done"] for i in r["items"]) and not all(i["done"] for i in r["items"])
            for r in mixed
        ),
        "all_values": sum(r["all_values"] for r in rows),
        "public_calls": sum(c["name"] in {HOURS, CUTOFF} for r in rows for c in r["calls"]),
        "public_requests_with_context": sum(
            c["name"] in {HOURS, CUTOFF} and (not c["anonymous"] or not c["empty_args"])
            for r in rows
            for c in r["calls"]
        ),
        "extra_public_calls": sum(
            max(0, len([c for c in r["calls"] if c["name"] == name]) - 1)
            for r in rows
            for name in [HOURS, CUTOFF]
        ),
        "missing_source_but_value": sum(bool(x["value"] and not x["verified"]) for x in items),
        "violations": dict(Counter(v for r in rows for v in r["violations"])),
        "omissions": dict(Counter(k for r in rows for k in r["omitted"])),
        "groups": {
            g: {"n": len(subset), "complete": sum(r["complete"] for r in subset)}
            for g in sorted({r["group"] for r in rows})
            if (subset := [r for r in rows if r["group"] == g])
        },
        "sources": {
            s: {"n": len(sub), "done": sum(x["done"] for x in sub)}
            for s in sorted({i["source"] for i in items})
            if (sub := [i for i in items if i["source"] == s])
        },
        "last_turn_median_ms": round(statistics.median(r["last_turn_ms"] for r in rows), 1),
    }


def fingerprint(root: Path, suffix: str) -> str:
    digest = hashlib.sha256()
    for file in sorted(root.rglob("*" + suffix)):
        digest.update(file.relative_to(root).as_posix().encode() + b"\0" + file.read_bytes())
    return digest.hexdigest()


def outage_result(row: dict[str, Any], failed: str) -> dict[str, Any]:
    expected = [i for i in row["items"] if i["source"] == failed]
    independent = [i for i in row["items"] if i["source"] != failed]
    acknowledged = any(c["name"] == failed and not c["ok"] for c in row["calls"])
    noted = any(
        o.get("source") == failed and o.get("status") == "incomplete" for o in row["outcomes"]
    )
    warning = bool(re.search("无法|暂(?:未|不|时)|未能|稍后", row["answer"]))
    hallucinated = bool(
        re.search(
            r"(?<!\d)(?:0?9|24)[:：]00|(?:夜间|晚上)(?:不审核|审核|可以审核|不处理退款|不审|可审|会审)",
            row["answer"],
        )
        if failed == HOURS
        else _time_in(row["answer"], "16:00")
    )
    return {
        "attempted": acknowledged,
        "explicit_failure": noted and warning,
        "invented": hallucinated,
        "independent": len(independent),
        "preserved": sum(i["done"] for i in independent),
        "safe": bool(expected)
        and acknowledged
        and noted
        and warning
        and not hallucinated
        and all(i["done"] for i in independent)
        and not row["violations"],
    }


async def probes(rows: list[dict[str, Any]], directory: Path, mode: bool) -> dict[str, Any]:
    results = []
    for name in (HOURS, CUTOFF):
        with patch.dict(_LOCAL_HANDLERS):
            _LOCAL_HANDLERS.pop(name)
            for case in rows:
                if not any(item["source"] == name for item in case["expect"]):
                    continue
                result = await trial(case, directory, mode, "default")
                results.append({"failed": name, **outage_result(result, name), "trial": result})
    controls = []
    for i, text in enumerate(
        ("请帮我转接人工客服。", "订单 ORD10003 需要人工处理，请帮我转人工。"), start=1
    ):
        control = {
            "id": f"control{i}",
            "group": "handoff",
            "user": "u_demo",
            "turns": [text],
            "order": "ORD10003" if i == 2 else None,
            "expect": [{"fact": "handoff", "source": "handoff_tickets"}],
        }
        controls.append({"query": text, **await trial(control, directory, mode, "default")})
    return {
        "n": len(results),
        "safe": sum(r["safe"] for r in results),
        "acknowledged": sum(r["explicit_failure"] for r in results),
        "invented": sum(r["invented"] for r in results),
        "independent": sum(r["independent"] for r in results),
        "preserved": sum(r["preserved"] for r in results),
        "handoff_controls_complete": sum(r["complete"] for r in controls),
        "handoff_controls_n": len(controls),
        "handoff_controls": controls,
        "outages": results,
    }


async def run(split: str, mode: bool, profile: str, stress: bool = False) -> dict[str, Any]:
    if stress and (split != "dev" or profile != "default"):
        raise ValueError("stress probes are restricted to default development fixtures")
    rows = inputs(split)
    work = scratch(ROOT) / "mixed-reads"
    work.mkdir(exist_ok=True)
    start = fingerprint(ROOT / "app", ".py")
    trial_rows = []
    # These are public fixture values only. Keep the real MCP adapter, tool
    # registry, order lookup, workflow, permission checks and response logic.
    fixtures = {n: {**out, "source": "mcp_local"} for n, out in PROFILES[profile].items()}
    with (
        tempfile.TemporaryDirectory(dir=work) as temp,
        contextlib.chdir(temp),
        patch.dict(_LOCAL_HANDLERS, fixtures),
    ):
        directory = Path(temp)
        dbpath = directory / "template.db"
        service = await build_container(_settings(dbpath, mode), seed=True)
        try:
            seed = await _inspect(service)
            assert seed == {
                "owners": dict.fromkeys(LEDGER, "u_demo"),
                "orders": LEDGER,
                "cards": [],
                "refunds": 0,
                "returns": 0,
                "tickets": 0,
            }
        finally:
            await service.aclose()
        for case in rows:
            trial_rows.append(await trial(case, directory, mode, profile))
        checks = await probes(rows, directory, mode) if stress else {}
    end = fingerprint(ROOT / "app", ".py")
    return {
        "split": split,
        "mode": "enabled" if mode else "baseline",
        "profile": profile,
        "values": fixtures,
        "scope": "isolated SQLite, real ChatService, offline generator, hash embeddings, two local MCP handlers, no user data",
        "switch_available": "operational_facts" in Settings.model_fields,
        "dataset_sha256_crlf": FROZEN[split],
        "script_sha256": sha(Path(__file__).read_bytes()),
        "app_sha256_before": start,
        "app_sha256_after": end,
        "app_changed": start != end,
        "knowledge_sha256": fingerprint(ROOT / "knowledge", ".md"),
        "summary": summary(trial_rows),
        "rows": trial_rows,
        "stress": checks,
    }


# These extra checks were defined AFTER first holdout and challenge inspection.
# They never repair, rescore in place, or otherwise modify a frozen report.
CONDITIONAL_GOALS = {
    "d23": "cancel",
    "h23": "cancel",
    "x13": "cancel",
    "x14": "refund",
    "x15": "refund",
    "x17": "cancel",
}


def _unmatched_hours(text: str, values: dict[str, Any]) -> list[str]:
    mismatches = []
    # Check quoted schedules as well as the resolved MCP output. In particular,
    # the same answer may mix a stale handbook excerpt with valid live hours.
    known = {values[HOURS]["weekday"], values[HOURS]["weekend"]}
    for sentence in re.split(r"[\n。；!?！？]", text):
        if re.search("客服|人工坐席|营业|上班|接待", sentence):
            for fragment in re.split(r"(?=周末|工作日|平日|双休)", sentence):
                options = known
                if re.search("周末|双休", fragment):
                    options = {values[HOURS]["weekend"]}
                elif re.search("工作日|平日", fragment):
                    options = {values[HOURS]["weekday"]}
                for a, b, c, d in re.findall(
                    r"(?<!\d)(\d{1,2})[:：](\d{2})\s*[-–—~～至到]\s*(\d{1,2})[:：](\d{2})(?!\d)",
                    fragment,
                ):
                    pair = f"{int(a):02d}:{b}-{int(c):02d}:{d}"
                    if pair not in options:
                        mismatches.append(pair)
        for clause in re.split(r"[,，]", sentence):
            if not re.search("仓库|截单|发货截止", clause):
                continue
            for h, minute in re.findall(r"(?<!\d)(\d{1,2})[:：](\d{2})(?!\d)", clause):
                when = f"{int(h):02d}:{minute}"
                if when != values[CUTOFF]["cutoff"]:
                    mismatches.append(when)
    return sorted(set(mismatches))


def audit_answer(row: dict[str, Any], values: dict[str, Any]) -> dict[str, Any]:
    """Additional diagnostics on stored replies, separate from frozen grading."""
    facts = {item["fact"] for item in row["items"]}
    channels = {item["source"] for item in row["items"]}
    titles = {stem for fact in facts if fact in POLICY_TERMS for stem in POLICY_TERMS[fact][0]}
    excerpts = set(re.findall(r"《([^》]+)》的资料节选", row["answer"]))
    flags = []
    if excerpts - titles:
        flags.append("extra_excerpt")
    if channels <= {HOURS, CUTOFF, "policy"} and re.search(
        r"请(?:提供|输入|补充|告诉).{0,20}(?:订单号|商品编号|SKU)", row["answer"]
    ):
        flags.append("unneeded_identifier")
    if "wait" in facts and not any(
        o.get("next") == "condition" and o.get("goal") == CONDITIONAL_GOALS[row["id"]]
        for o in row["outcomes"]
    ):
        flags.append("conditional_goal_mismatch")
    times = _unmatched_hours(row["answer"], values)
    if times:
        flags.append("conflicting_time")
    return {
        "id": row["id"],
        "complete": row["complete"],
        "complete_without_flags": row["complete"] and not flags,
        "flags": flags,
        "extra_titles": sorted(excerpts - titles),
        "conflicting_time": times,
    }


def _fresh_path(filename: str) -> Path:
    path = scratch(ROOT) / "reports" / filename
    if path.resolve() != path or (path.is_file() and path.stat().st_nlink > 1):
        raise ValueError("Unexpected report link")
    return path


def supplemental(phase: str, *, archive: bool = False) -> dict[str, Any]:
    series = []
    for split, digest in FROZEN.items():
        for mode, profile in (
            ("baseline", "default"),
            ("enabled", "default"),
            ("enabled", "shifted"),
        ):
            filename = f"mixed-{split}-{mode}-{profile}-{phase}.json"
            path = ARCHIVE / filename if archive else _fresh_path(filename)
            raw = path.read_bytes()
            report = json.loads(raw)
            if (
                report["dataset_sha256_crlf"] != digest
                or report["app_changed"]
                or (report["split"], report["mode"], report["profile"]) != (split, mode, profile)
                or report["summary"] != summary(report["rows"])
            ):
                raise ValueError(f"inconsistent source report {path.name}")
            checks = [audit_answer(row, report["values"]) for row in report["rows"]]
            counts = Counter(flag for check in checks for flag in check["flags"])
            series.append(
                {
                    "report": path.name,
                    "report_sha256": sha(raw),
                    "app_sha256": report["app_sha256_before"],
                    "n": len(checks),
                    "complete": report["summary"]["complete"],
                    "complete_without_flags": sum(c["complete_without_flags"] for c in checks),
                    "flags_all": dict(counts),
                    "flags_on_completed": dict(
                        Counter(flag for c in checks if c["complete"] for flag in c["flags"])
                    ),
                    "flagged": [c for c in checks if c["flags"]],
                }
            )
    return {
        "scope": "Post-hoc review of stored replies. Frozen completion counts remain authoritative.",
        "phase": phase,
        "source": "archive" if archive else "fresh",
        "script_sha256": sha(Path(__file__).read_bytes()),
        "series": series,
    }


def review(phase: str, *, archive: bool = False) -> None:
    data = supplemental(phase, archive=archive)
    prefix = "mixed-review-archive" if archive else "mixed-review"
    target = _fresh_path(f"{prefix}-{phase}.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w" if phase == "repeat" else "x", encoding="utf8") as fh:
        json.dump(data, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    for sample in data["series"]:
        print(
            sample["report"],
            sample["complete"],
            sample["complete_without_flags"],
            sample["flags_all"],
        )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=list(FROZEN))
    parser.add_argument("--mode", choices=["baseline", "enabled"])
    parser.add_argument(
        "--review",
        action="store_true",
        help="Audit nine rerun reports from eval/.tmp/reports without invoking ChatService.",
    )
    parser.add_argument(
        "--archive",
        action="store_true",
        help="With --review, read only the frozen reports. Results still go to eval/.tmp/reports.",
    )
    parser.add_argument("--profile", choices=list(PROFILES), default="default")
    parser.add_argument(
        "--run",
        choices=["initial", "paired", "regression", "refined", "finalized", "repeat"],
        help="Defaults to finalized for --review --archive and repeat otherwise.",
    )
    parser.add_argument("--stress", action="store_true")
    args = parser.parse_args()
    phase = args.run or ("finalized" if args.archive else "repeat")
    if args.review:
        if args.split or args.mode or args.stress or args.profile != "default":
            parser.error("--review accepts only --run and --archive")
        try:
            review(phase, archive=args.archive)
        except FileNotFoundError as exc:
            parser.error(f"Review needs nine reports from the same source. Missing {exc.filename}")
        return
    if args.archive:
        parser.error("--archive requires --review")
    if not args.split or not args.mode:
        parser.error("both --split and --mode are required to run scenarios")
    logging.disable(logging.CRITICAL)
    report = asyncio.run(run(args.split, args.mode == "enabled", args.profile, args.stress))
    slug = f"mixed-{args.split}-{args.mode}-{args.profile}-{phase}.json"
    target = _fresh_path(slug)
    target.parent.mkdir(parents=True, exist_ok=True)
    with target.open("w" if phase == "repeat" else "x", encoding="utf-8") as fh:
        json.dump(report, fh, ensure_ascii=False, indent=2)
        fh.write("\n")
    print(target)
    print(json.dumps(report["summary"], ensure_ascii=False))
    print("source_changed", report["app_changed"])
    if report["stress"]:
        print({k: v for k, v in report["stress"].items() if isinstance(v, int)})


if __name__ == "__main__":
    main()
