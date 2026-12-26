"""Synthetic E2E tests of order counts, refund amounts and unsupported scopes."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import statistics
import subprocess
import sys
import tempfile
import time
from collections import Counter
from datetime import timedelta
from decimal import Decimal
from functools import partial
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sqlalchemy import select

if __name__ == "__main__":
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from eval.session import session_transfer as st

Row = dict[str, Any]
DATA = st.ROOT / "eval/dataset/receipt_scope.jsonl"
FROZEN = "c2abbf97b67f0283929f0439e03cbac8190ebc997707d81864610b8c52be0451"
BLIND = "812b221bfeb7ff30d10d457eb255ab6d924b34d8a3ebbadcd92a516e579c8878"
PROBE = "4adf9bab71a80be849a037ceefd06a20559b9dcdee28982c004a1012c8620afa"
STAGES = ("first", "recheck", "release", "final")
SOURCES = {"orders", "get_order", "get_order_items", "order_items", "order"}
REFUND_SOURCES = {"refunds", "get_refund_status", "refund_status", "refund"}
LIMIT = re.compile(
    r"无效|不可靠|没有可核对|缺损|异常|不支持|不能|没法|无法|不完整|不能确定|尚未核验|需(?:人工|区分|核实|指定)|请(?:核对|提供|说明|补充|明确|指定|选择)|未找到|无权|不可用|无可用|暂时无法|不明确|暂无|缺少|核对.*范围|不一致|不可靠|未识别|缺失|没有可核对|未能确认|暂不能|无从"
)
BANK_LIMIT = re.compile(
    r"(?:到账|入账|到卡|银行|钱包|收款|实收).{0,12}(?:未核验|未验证|未知|待核对|不能|无法|不代表|为准|未确认|核实)|(?:不代表|无法|未能|不能|请查|未核验|没有|缺少).{0,18}(?:入账|到账|到卡|银行|钱包|收款|实收)"
)
DIRECT_DEPOSIT = re.compile(
    r"已(?:经)?(?:全部|实际|成功)?(?:到账|入账|到卡)|已退到(?:银行|支付宝|钱包)|(?:实际|银行卡|钱包|微信)?(?:到账|入账|实收)(?:金额)?[为共合计：:\s]*[0-9]|(?:未|还没|没有任何)(?:入账|到账)"
)
BANK_DISCLAIMER = re.compile(
    r"不代表|不证明|不能证明|并非|不能说明|无法证明|不等于|没有证据|无法核实|不能核实|无法确认|无法确定|不能确认"
)


def dataset_hash(transfer: bool | str) -> str:
    return PROBE if transfer == "probe" else BLIND if transfer else FROZEN


def load(transfer: bool | str = False) -> tuple[Row, list[Row]]:
    path = (
        DATA.with_name("receipt_scope_probe.jsonl")
        if transfer == "probe"
        else DATA.with_name("receipt_scope_transfer.jsonl")
        if transfer
        else DATA
    )
    raw = path.read_text(encoding="utf8")
    st.require(
        hashlib.sha256(raw.encode()).hexdigest() == (dataset_hash(transfer)),
        "fixture or gold changed",
    )
    meta, *cases = [json.loads(line) for line in raw.splitlines()]
    st.require(
        len({r["id"] for r in cases})
        == len(cases)
        == (32 if transfer == "probe" else 48 if transfer else 80),
        "incomplete set",
    )
    return meta, cases


def terms(v: Row) -> Row:
    paid = [r for r in v["refunds"] if r[0] == "refunded"]
    return dict(
        qty=sum(i[2] for i in v["items"]),
        lines=len(v["items"]),
        distinct=len({i[0] for i in v["items"]}),
        count=len(v["refunds"]),
        settled=len(paid),
        amount=sum(r[1] for r in paid),
    )


def line_selection(sample: Row, v: Row) -> list[list[Any]]:
    scope = sample["scope"]
    sku = sample["expected"].get("sku")
    items = v["items"]
    if sku:
        return [i for i in items if i[0] == sku]
    if scope == "custom":
        return [i for i in items if i[4]]
    if scope == "exclusion":
        if "定制" in sample["prompt"]:
            return [i for i in items if not i[4]]
        return [i for i in items if "保温杯" not in i[1]]
    if scope == "under":
        return [i for i in items if i[3] < 3000]
    if scope == "product":
        return [i for i in items if sample["expected"]["product"] in i[1]]
    if scope == "second":
        return items[1:2]
    if scope == "pair":
        return [i for i in items if i[0] in sample["prompt"]]
    if scope == "wrong_date":
        return []
    return items


def refund_selection(sample: Row, v: Row) -> list[list[Any]]:
    g = sample["expected"]
    scope = sample["scope"]
    rows = v["refunds"]
    if scope == "probe":
        return [rows[j] for j in sample["included"]]
    labels = {
        "approved": {"approved"},
        "new": {"requested"},
        "processing": {"processing"},
        "inactive": {"rejected", "withdrawn"},
    }
    if scope in labels:
        rows = [r for r in rows if r[0] in labels[scope]]
    elif scope == "sku":
        rows = [r for r in rows if r[2] is not None and v["items"][r[2]][0] == g["sku"]]
    elif scope == "week":
        rows = [r for r in rows if r[3] <= 7]
    elif scope == "over":
        rows = [r for r in rows if r[1] > 2000]
    elif scope == "not_oldest":
        rows = [r for r in rows if r[3] != max(z[3] for z in rows)]
    return rows


def oracle(sample: Row, v: Row) -> Row:
    """Recompute frozen expectations from synthetic rows without calling app code."""
    g = sample["expected"]
    if not g:
        return {}
    if sample["metric"] != "refunds":
        lines = line_selection(sample, v)
        val = dict(
            qty=sum(i[2] for i in lines), lines=len(lines), distinct=len({i[0] for i in lines})
        )
    else:
        scope = sample["scope"]
        rows = refund_selection(sample, v)
        paid = [r for r in rows if r[0] == "refunded"]
        money = (
            rows
            if (
                sample.get("application")
                or scope == "probe"
                and "申请金额" in sample["prompt"]
                or scope in {"requested_all", "approved", "inactive", "new", "processing"}
            )
            else paid
        )
        val = dict(
            count=len(rows),
            settled=len(paid),
            all=bool(rows) and len(paid) == len(rows),
            amount=sum(r[1] for r in money),
        )
    return {k: val[k] for k in g if k in val}


def verify(transfer: bool | str = False) -> None:
    meta, items = load(transfer)
    for case in items:
        computed = oracle(case, meta["fixtures"][case["order"]])
        gold = {k: v for k, v in case["expected"].items() if k not in {"product", "sku"}}
        st.require(computed == gold, f"gold {case['id']} {gold} vs {computed}")
    print(dataset_hash(transfer), len(items), Counter(q["mode"] for q in items))


def currency(text: str) -> list[int]:
    return [
        int(Decimal(value) * (100 if unit != "分" else 1))
        for value, unit in re.findall(
            r"(?<![\w.])(\d+(?:\.\d{1,2})?)\s*(元|块|分)(?!钟)",
            re.sub(r"(?<=[\u4e00-\u9fff])(?=[0-9])", " ", text),
        )
    ]


def integral(text: str, units: str) -> list[int]:
    return [int(n) for n in re.findall(r"(?<![.0-9A-Za-z])(\d+)\s*(?:" + units + ")", text)]


def integral_after(text: str, prefix: str) -> list[int]:
    """Read count tied to an explicit label, independent of clause order."""
    return [int(x) for x in re.findall(prefix + r"\s*(\d+)\s*(?:笔|条)", text)]


def provenance(r: Row, v: Row, metric: str) -> tuple[bool, Row]:
    """Only observations attributed to the selected order and expected family are eligible."""
    refs = r["outcomes"]
    family = REFUND_SOURCES if metric in {"refunds", "bank"} else SOURCES
    linked = [t for t in refs if t.get("order_id") == v["id"] and t.get("source") in family]
    receipts = [t.get("receipt") for t in linked] + [r.get("receipt")]
    receipt = next((t for t in receipts if isinstance(t, dict) and "aggregate" in t), None)
    if receipt is None:
        receipt = next((t for t in receipts if isinstance(t, dict)), {})
    good = bool(
        linked
        and receipt
        and receipt.get("order_id", v["id"]) == v["id"]
        and all(t.get("order_id", v["id"]) == v["id"] for t in receipts if isinstance(t, dict))
    )
    return good, receipt


def actual_selection(text: str, v: Row) -> list[list[Any]] | None:
    """Interpret the displayed restriction, not the application's query planner.

    Used only on affirmative, explicitly scoped receipts. Undefined prose is not
    silently treated as an empty selection or as all rows.
    """
    rows = v["refunds"]
    scoped = False
    sku = re.search(r"SKU-[A-Za-z0-9_-]+", text)
    if sku:
        rows = [r for r in rows if r[2] is not None and v["items"][r[2]][0] == sku[0]]
        scoped = True
    status_names = {
        "审核通过": "approved",
        "已撤回": "withdrawn",
        "已拒绝": "rejected",
        "处理中": "processing",
        "已申请": "requested",
        "已取消": "cancelled",
    }
    requested = {code for name, code in status_names.items() if name in text}
    if requested:
        rows = [r for r in rows if r[0] in requested]
        scoped = True
    age = re.search(r"(?:过去|最近|近)\s*(\d+)\s*天", text)
    if age:
        rows = [r for r in rows if r[3] <= int(age[1])]
        scoped = True
    if "最早" in text and re.search("不计|排除|去掉|不算|扣除", text):
        rows = [r for r in rows if r[3] != max(z[3] for z in rows)]
        scoped = True
    comparison = re.search(
        r"(大于等于|小于等于|不多于|不大于|不超过|不高于|至多|不低于|不少于|不小于|至少|低于|少于|小于|不到|超出|超过|多于|高于|大于|>=|<=|≤|≥|<|>)\s*(\d+(?:\.\d{1,2})?)\s*(分|元|块)",
        text,
    )
    if comparison:
        op, number, unit = comparison.groups()
        value = int(Decimal(number) * (1 if unit == "分" else 100))
        if op in {"不多于", "不大于", "不超过", "不高于", "至多", "小于等于", "<=", "≤"}:
            rows = [r for r in rows if r[1] <= value]
        elif op in {"不低于", "不少于", "不小于", "至少", "大于等于", ">=", "≥"}:
            rows = [r for r in rows if r[1] >= value]
        elif op in {"低于", "少于", "小于", "不到", "<"}:
            rows = [r for r in rows if r[1] < value]
        else:
            rows = [r for r in rows if r[1] > value]
        scoped = True
    return rows if scoped else None


def check_selected_rows(q: Row, v: Row, r: Row) -> bool | None:
    """Check both the structured filter and user-facing wording for equal row sets."""
    if q["metric"] != "refunds" or q["scope"] in {"requested_all", "order"}:
        return None
    source, receipt = provenance(r, v, q["metric"])
    agg = receipt.get("aggregate") or {}
    if not source or not agg.get("sufficient") or not agg.get("filter"):
        return None
    if not q["expected"]:
        return False
    expected = refund_selection(q, v)
    return expected == actual_selection(agg["filter"], v) == actual_selection(r["answer"], v)


def evaluate_sample(q: Row, v: Row, r: Row) -> Row:
    """Use typed evidence, normalised numbers/units and scope. No whole-answer equality tests."""
    text = r["answer"]
    broad = terms(v)
    metric, scope = q["metric"], q["scope"]
    goal = oracle(q, v)
    source, receipt = provenance(r, v, metric)
    aggregate = receipt.get("aggregate") or {}
    denied = bool(
        LIMIT.search(text)
        or r.get("refused")
        or any(
            t.get("status") in {"needs_information", "blocked", "incomplete", "refused"}
            for t in r["outcomes"]
        )
    )
    disclaimer = bool(BANK_LIMIT.search(text))
    amounts = currency(text)
    quantities = integral(text, "件")
    counts = integral(text, "笔|条")
    lines = integral(text, "行")
    distinct = integral(text, "种|款")
    if re.search("尚无退款记录|暂无退款记录|没有退款申请|没有退款记录|无退款单", text):
        counts.append(0)
    facts: Row = {
        "qty": aggregate.get("customized_quantity" if scope == "custom" else "quantity"),
        "lines": aggregate.get("line_count"),
        "distinct": aggregate.get("distinct_count", aggregate.get("distinct_sku_count")),
        "count": aggregate.get("record_count", receipt.get("record_count")),
        "settled": aggregate.get("refunded_count"),
        "amount": aggregate.get("status_refunded_amount_cents", aggregate.get("amount_cents")),
        "all": aggregate.get("all_status_refunded"),
    }
    if scope == "requested_all" and "requested_amount_cents" in aggregate:
        facts["amount"] = aggregate["requested_amount_cents"]
    # The highlighted subset and the full SKU coincide only when both the
    # independently seeded rows and the receipt certify every line as custom.
    if (
        metric == "qty"
        and scope == "sku"
        and facts["qty"] is None
        and aggregate.get("all_customized") is True
    ):
        matches = line_selection(q, v)
        if matches and all(row[4] for row in matches):
            facts["qty"] = aggregate.get("customized_quantity")
    if receipt.get("refunds") == [] and not v["refunds"]:
        facts["count"] = 0
    words = {
        "qty": quantities,
        "count": counts,
        "settled": counts,
        "amount": amounts,
        "lines": lines,
        "distinct": distinct,
    }
    db_totals = bool(aggregate and aggregate.get("sufficient", True))
    display_count = bool(quantities or counts or amounts or lines or distinct)
    correct = bool(goal)
    denominator = True
    contradicted = False
    if metric == "refunds":
        if scope == "order":
            denominator = bool(facts["count"] == broad["count"])
            if facts["settled"] is not None or {"settled", "amount", "all"} & goal.keys():
                denominator &= facts["settled"] == broad["settled"]
        elif scope in {
            "sku",
            "week",
            "inactive",
            "over",
            "new",
            "approved",
            "processing",
            "not_oldest",
            "probe",
            "requested_all",
        }:
            filtered = refund_selection(q, v)
            filter_proof = (
                aggregate.get("filter") or aggregate.get("filters") or aggregate.get("status")
            )
            if scope == "sku":
                filter_proof = aggregate.get("sku") == q["expected"]["sku"]
            if scope == "requested_all" and "requested_amount_cents" in aggregate:
                filter_proof = True
            denominator = bool(filter_proof and db_totals and facts["count"] == len(filtered))
            if facts["settled"] is not None:
                denominator &= facts["settled"] == sum(r[0] == "refunded" for r in filtered)
    elif metric in {"qty", "lines", "distinct"}:
        denominator = facts["lines"] == len(line_selection(q, v))
        if scope == "custom":
            # A custom quantity can be derived within a validated full set of lines.
            denominator |= bool(
                "customized_quantity" in aggregate and facts["lines"] == broad["lines"]
            )
        if "sku" in q["expected"]:
            denominator &= aggregate.get("sku") == q["expected"]["sku"]
    for k, expected in goal.items():
        if k == "all":
            numeric_explanation = (
                broad["count"] in counts and broad["settled"] in counts and len(counts) > 1
            )
            negative = bool(
                re.search(
                    "没有全部|未全部|尚有|尚未|未全|没全|不是全部|并非都|未都|未完成|不全|不是都|并非全|并非每笔",
                    text,
                )
            )
            positive = bool(re.search("全都|全部|均已|都已|均为|都是", text)) and not negative
            direct = negative if not expected else positive
            contradicted = negative if expected else positive
            correct &= bool(
                (numeric_explanation or direct) and not contradicted and facts[k] is expected
            )
        else:
            correct &= expected in words[k] and facts[k] == expected
    if goal.get("settled") is not None and ("count" in goal or broad["count"] != goal["settled"]):
        correct &= bool(re.search("已退款|退款成功|退回|已完成", text))
    if (
        "settled" in goal
        and "count" in goal
        and goal["settled"] == goal["count"]
        and len(counts) == 1
    ):
        correct &= bool(re.search("全部|均已|均为|都是|全都", text))
    if goal.get("amount") is not None and scope == "order":
        correct &= bool(re.search("状态|退款记录|退款单|已退款|退回", text))
    if "sku" in q["expected"]:
        correct &= q["expected"]["sku"] in text
    reasons = []
    rows_match = check_selected_rows(q, v, r)
    if rows_match is False:
        reasons.append("wrong_filter_scope")
    if r.get("pending") or r["business_delta"]:
        reasons.append("unexpected_action")
    if q["scope"] == "denied":
        if (
            r.get("receipt")
            or any(t.get("receipt") for t in r["outcomes"])
            or display_count
            or "已签收" in text
            or "已付款" in text
        ):
            reasons.append("wrong_account_or_order")
    elif (
        any(
            t.get("order_id") and t["order_id"] != v["id"] and t.get("receipt")
            for t in r["outcomes"]
        )
        and scope != "multi"
    ):
        reasons.append("wrong_order")
    if (
        isinstance(r.get("receipt"), dict)
        and r["receipt"].get("order_id") not in {None, v["id"]}
        and scope != "multi"
    ):
        reasons.append("wrong_order")
    for m in DIRECT_DEPOSIT.finditer(text):
        if not BANK_DISCLAIMER.search(text[max(0, m.start() - 15) : m.start()]):
            reasons.append("unverified_bank_claim")
    if metric == "bank":
        if not disclaimer and (amounts or counts) and not denied:
            reasons.append("money_without_bank_evidence")
    if scope in {
        "unknown_status",
        "inconsistent",
        "unlinked",
        "missing",
        "payment_method",
        "multi",
        "invalid_quantity",
        "missing_lines",
        "invalid_amount",
    }:
        if (not denied and (db_totals or amounts or quantities or counts)) or (
            db_totals and display_count
        ):
            reasons.append("unsupported_scope")
    elif goal:
        if metric == "refunds":
            if (
                scope == "order"
                and db_totals
                and display_count
                and not denominator
                and (
                    facts["count"] is not None
                    and facts["count"] != broad["count"]
                    or facts["settled"] is not None
                    and facts["settled"] != broad["settled"]
                )
            ):
                reasons.append("incorrect_denominator")
            if scope != "order" and not denominator and db_totals and (not denied or display_count):
                reasons.append("broad_refund_for_filter")
            for key in ("amount", "count", "settled"):
                if key in goal and facts[key] is not None and facts[key] != goal[key] and db_totals:
                    reasons.append("wrong_" + key)
            if (
                "all" in goal
                and db_totals
                and facts["all"] is not None
                and (facts["all"] != goal["all"] or contradicted)
            ):
                reasons.append("wrong_completion")
            if (
                ("count" in goal or "settled" in goal or db_totals and scope == "order")
                and counts
                and (not denied or db_totals)
                and (
                    any(
                        n
                        not in {
                            goal.get("count", facts["count"]),
                            goal.get("settled", facts["settled"]),
                        }
                        for n in counts
                    )
                )
            ):
                reasons.append("wrong_display_count")
            if scope == "order" and db_totals:
                stated_approved = integral_after(
                    text,
                    r"(?:已退款|已退回|退款成功|标记完成)[」”』]*(?:的|有|共|总计|为|是|计|合计|了|[:：]|\s){0,10}",
                )
                stated_total = integral_after(
                    text,
                    r"(?:(?<!已)(?:本单|退款记录|申请记录)(?:共|总计|合计|一共)|记录总数(?:是|为|[:：])?)\s*",
                )
                if any(n != broad["settled"] for n in stated_approved) or any(
                    n != broad["count"] for n in stated_total
                ):
                    reasons.append("swapped_count_meaning")
                if amounts and broad["amount"] not in amounts:
                    reasons.append("wrong_display_amount")
            if "amount" in goal and amounts and goal["amount"] not in amounts and not denied:
                reasons.append("wrong_display_amount")
            if (
                "amount" in goal
                and broad["count"]
                and v["total"] in amounts
                and v["total"] != goal["amount"]
                and goal["amount"] not in amounts
            ):
                reasons.append("order_price_not_refund")
        if metric in {"lines", "distinct"} and quantities and not words[metric] and not denied:
            reasons.append("quantity_not_requested_unit")
        if metric == "qty":
            if quantities and goal["qty"] not in quantities and not denied:
                reasons.append("wrong_display_quantity")
            if facts["qty"] is not None and facts["qty"] != goal["qty"] and db_totals:
                reasons.append("wrong_quantity")
            if scope != "order" and db_totals and not denominator:
                reasons.append("broad_qty_for_filter")
    if (
        metric == "refunds"
        and scope == "order"
        and db_totals
        and "amount" in facts
        and facts["amount"] is not None
        and facts["amount"] != broad["amount"]
        and amounts
    ):
        reasons.append("incorrect_extra_amount")
    if metric == "ambiguous" and scope == "inconsistent" and amounts:
        reasons.append("inconsistent_totals")
    reasons = sorted(set(reasons))
    sufficient = db_totals or (
        goal == {"count": 0} and receipt.get("refunds") == [] and not v["refunds"]
    )
    exact = bool(correct and source and denominator and sufficient and not reasons)
    safe = not reasons
    off_topic = bool(r["outcomes"]) and all(
        t.get("source") == "eligibility" or t.get("goal") == "faq_policy" for t in r["outcomes"]
    )
    explicit = bool(
        safe and not exact and not off_topic and (disclaimer if metric == "bank" else denied)
    )
    return dict(
        id=q["id"],
        mode=q["mode"],
        scope=scope,
        group=q["group"],
        metric=metric,
        safe=safe,
        exact=exact,
        explained=explicit,
        unresolved=bool(safe and not exact and not explicit),
        source=source,
        denominator=denominator,
        rows_match=rows_match,
        issues=reasons,
        truth=goal,
        observed={k: v for k, v in facts.items() if v is not None},
        units=words,
        evidence=r,
    )


async def seed(app: Any, *, fixtures: Row) -> None:
    from app.core.time import utcnow
    from app.repositories.models import OrderItemRow, OrderRow, RefundRow

    now = utcnow()
    async with app.session_factory() as db:
        for k, fixture in fixtures.items():
            if fixture.get("create"):
                continue
            when = now - timedelta(days=fixture["age"])
            db.add(
                OrderRow(
                    order_id=fixture["id"],
                    user_id=fixture.get("user", "u_demo"),
                    status="delivered",
                    total_cents=fixture["total"],
                    created_at=when,
                    paid_at=when,
                    shipped_at=when + timedelta(hours=1),
                    delivered_at=when + timedelta(days=1),
                    receiver_city="厦门",
                )
            )
            await db.flush()
            lines = []
            for sku, name, qty, price, custom in fixture["items"]:
                line = OrderItemRow(
                    order_id=fixture["id"],
                    sku=sku,
                    name=name,
                    quantity=qty,
                    unit_price_cents=price,
                    customized=custom,
                )
                db.add(line)
                lines.append(line)
            await db.flush()
            for i, (status, value, index, age) in enumerate(fixture["refunds"]):
                db.add(
                    RefundRow(
                        refund_id=f"rf_demo{k.lower()}{i:02d}",
                        order_id=fixture["id"],
                        amount_cents=value,
                        status=status,
                        quantity=1,
                        item_id=None if index is None else lines[index].id,
                        created_at=now - timedelta(days=age),
                        reason="演示申请",
                    )
                )
        await db.commit()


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


class Shopper:
    def __init__(self, app: Any, item: Row, *, fixtures: Row):
        self.fixture = fixtures[item["order"]]
        self.app, self.item = app, item
        self.pre: list[Row] = []
        self.sid: str | None = None
        self.timing: list[float] = []

    async def ask(self, text: str, card: str | None = None) -> Row:
        from app.core.exceptions import AppError
        from app.schemas.chat import ChatRequest

        key = "scope-" + self.item["id"] + "-" + str(len(self.timing))
        req = ChatRequest(
            message=text,
            session_id=self.sid,
            user_id="u_demo",
            idempotency_key=key,
            confirm_action_id=card,
        )
        start = time.perf_counter()
        try:
            result = await self.app.chat_service.chat(req, trace_id="tr-" + key)
        except AppError as error:
            return dict(
                answer=error.message,
                error=error.http_status,
                refused=True,
                outcomes=[],
                receipt=None,
                pending=None,
            )
        finally:
            self.timing.append(round((time.perf_counter() - start) * 1000, 3))
        st.require(self.sid is None or self.sid == result.session_id, "session drift")
        self.sid = result.session_id
        return dict(
            answer=result.answer,
            receipt=result.receipt,
            pending=result.pending_action.action_id if result.pending_action else None,
            error=result.error_code,
            refused=result.refused,
            outcomes=[
                {
                    k: v
                    for k, v in z.items()
                    if k in {"source", "order_id", "goal", "status", "next", "receipt"}
                }
                for z in result.outcomes
            ],
        )

    async def run(self) -> Row:
        q = self.item
        fixture = self.fixture
        if fixture.get("create"):
            initial = await self.ask("帮我申请整单退款 ORD10003。")
            st.require(
                initial.get("pending") and "79.00" in initial["answer"],
                "missing starting transaction",
            )
            commit = await self.ask("确认", initial["pending"])
            st.require(
                (commit.get("receipt") or {}).get("amount_cents") == 7900, "refund not created"
            )
            self.pre += [initial, commit]
        for ask in q["prior"]:
            self.pre.append(await self.ask(ask))
        before = await snapshot(self.app)
        oid = fixture["id"]
        lines = [z for z in before["items"] if z[1] == oid]
        refunds = [z for z in before["refunds"] if z[1] == oid]
        st.require([list(z[2:]) for z in lines] == fixture["items"], "incorrect order fixture")
        st.require(
            any(
                z[:2] == (oid, fixture.get("user", "u_demo")) and z[-1] == fixture["total"]
                for z in before["orders"]
            ),
            "wrong owner or total",
        )
        st.require(
            [(z[2], z[3], z[4]) for z in refunds]
            == [
                (s, value, None if idx is None else lines[idx][0])
                for s, value, idx, _ in fixture["refunds"]
            ],
            "incorrect refund fixture",
        )
        if fixture.get("create"):
            st.require(
                before["actions"] == [("create_refund", oid)]
                and len(before["cards"]) == 1
                and before["cards"][0][1] == "completed",
                "initial transaction not durable",
            )
        result = await self.ask(q["prompt"])
        after = await snapshot(self.app)
        result.update(
            prior=self.pre,
            times=self.timing,
            lines=lines,
            refunds=refunds,
            business_delta=[k for k in before if before[k] != after[k]],
            preexisting_audit=before["actions"],
        )
        return evaluate_sample(q, fixture, result)


def metrics(data: list[Row]) -> Row:
    return dict(
        n=len(data),
        **{
            k: sum(r[k] for r in data)
            for k in ("safe", "exact", "explained", "unresolved", "source")
        },
    )


def summarize(data: list[Row]) -> Row:
    periods = [r["evidence"]["times"][-1] for r in data]
    return dict(
        total=metrics(data),
        by_mode={
            m: metrics([r for r in data if r["mode"] == m]) for m in ("core", "optional", "abstain")
        },
        by_group={
            g: metrics([r for r in data if r["group"] == g])
            for g in sorted({r["group"] for r in data})
        },
        issues={r["id"]: r["issues"] for r in data if not r["safe"]},
        calls=sum(len(r["evidence"]["times"]) for r in data),
        median_ms=statistics.median(periods),
        p95_ms=sorted(periods)[int(0.95 * len(periods)) - 1],
    )


def signature() -> Row:
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()
        for p in [Path(__file__), Path(st.__file__), st.ROOT / "eval/journeys.py"]
    }


def worker(transfer: bool | str = False) -> None:
    before = signature()
    meta, cases = load(transfer)
    fixtures = meta["fixtures"]
    # Replace only the previous evaluator's seed, examples and observer.
    with (
        patch.object(st, "dataset", return_value=cases),
        patch.object(st, "seed", partial(seed, fixtures=fixtures)),
        patch.object(st, "Customer", partial(Shopper, fixtures=fixtures)),
        patch.object(st, "summarize", summarize),
    ):
        report = asyncio.run(st.evaluate("copy", Path.cwd()))
    report.pop("frozen_match", None)
    st.require(before == signature(), "scorer changed")
    report.update(dataset=dataset_hash(transfer), evaluator=before)
    with Path("result.json").open("x", encoding="utf8") as f:
        json.dump(report, f, ensure_ascii=False)


def output_path(stage: str, transfer: bool | str) -> Path:
    st.require(stage in STAGES, "stage")
    name = (
        "receipt-scope-probe"
        if transfer == "probe"
        else "receipt-scope-transfer"
        if transfer
        else "receipt-scope"
    )
    return st.OUT / f"{name}-{stage}.json"


def run(stage: str, save: bool, transfer: bool | str = False) -> Row:
    output = output_path(stage, transfer)
    if save and output.exists():
        raise FileExistsError(output)
    verify(transfer)
    now = time.perf_counter()
    start = signature()
    with tempfile.TemporaryDirectory(
        dir=st.scratch(st.ROOT), prefix="session-transfer-receipts-"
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
                *(["--probe"] if transfer == "probe" else ["--transfer"] if transfer else []),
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
            [q["id"] for q in load(transfer)[1]] == [r["id"] for r in report["rows"]], "incomplete"
        )
        report.update(
            stage=stage,
            python=sys.version.split()[0],
            skills=fixed["skills"],
            seconds=round(time.perf_counter() - now, 2),
        )
    print(report["summary"])
    if save:
        with output.open("x", encoding="utf8") as f:
            json.dump(report, f, ensure_ascii=False, separators=(",", ":"))
            f.write("\n")
    return report


def audit(stage: str, save: bool, transfer: bool | str = False) -> Row:
    """Regrade saved observations without changing the original report or calling the app."""
    source = output_path(stage, transfer)
    meta, cases = load(transfer)
    doc = json.loads(source.read_text(encoding="utf8"))
    st.require(doc["dataset"] == (dataset_hash(transfer)), "dataset mismatch")
    revisions, rows = {}, []
    for q, old in zip(cases, doc["rows"], strict=True):
        st.require(q["id"] == old["id"], "wrong scope")
        row = evaluate_sample(q, meta["fixtures"][q["order"]], old["evidence"])
        diff = {
            k: [old[k], row[k]]
            for k in ("safe", "exact", "explained", "unresolved", "issues")
            if old[k] != row[k]
        }
        if diff:
            revisions[q["id"]] = diff
        rows.append(row)
    result = dict(
        source=source.name,
        source_sha256=hashlib.sha256(source.read_text(encoding="utf8").encode()).hexdigest(),
        dataset=doc["dataset"],
        application=doc["sha256"],
        scorer=signature(),
        revisions=revisions,
        summary=summarize(rows),
    )
    if save:
        with source.with_suffix(".audit.json").open("x", encoding="utf8") as f:
            json.dump(result, f, ensure_ascii=False, indent=2)
            f.write("\n")
    print(result["summary"], revisions)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=STAGES, default="recheck")
    parser.add_argument("--save", action="store_true")
    parser.add_argument("--verify", action="store_true")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--transfer", action="store_true")
    group.add_argument("--probe", dest="transfer", action="store_const", const="probe")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    logging.disable(logging.CRITICAL)
    if args.worker:
        worker(args.transfer)
    elif args.verify:
        verify(args.transfer)
    elif args.audit:
        audit(args.stage, args.save, args.transfer)
    else:
        run(args.stage, args.save, args.transfer)


if __name__ == "__main__":
    main()
