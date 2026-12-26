"""Synthetic read-only checks of order summaries and model-facing evidence.

No fixtures, sessions, model calls, environment settings or DB connections.
python -B -m eval.retail.receipt_challenge
python -B -m eval.retail.receipt_challenge --archive before
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import re
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any
from unittest.mock import AsyncMock

from app.config.settings import Settings
from app.core.enums import OrderStatus
from app.core.exceptions import ContextOverflow, LLMOutputError
from app.memory.context import ContextualLLM, encoded_size, prepare_messages, render_observations
from app.memory.receipt_view import project_receipt
from app.repositories.models import RefundRow
from app.schemas.agent import ToolResult
from app.schemas.order import Order, OrderItem
from app.services.order_facts import refund_summary, summary, valid_observation

ROOT = Path(__file__).resolve().parents[2]
FILES = (
    "app/memory/receipt_view.py",
    "app/memory/aggregates.py",
    "app/memory/context.py",
    "app/memory/observations.py",
    "app/core/statement.py",
    "app/services/order_facts.py",
)
OID = "ORD93175"
STAMP = datetime(2026, 1, 1, tzinfo=UTC)
CANARY = "SYNTHETIC_NOTE_71"
Row = dict[str, Any]


def fixtures() -> tuple[Order, list[RefundRow]]:
    order = Order(
        order_id=OID,
        user_id="synthetic",
        status=OrderStatus.SHIPPED,
        total_cents=8501,
        created_at=STAMP,
        paid_at=STAMP,
        shipped_at=STAMP,
        tracking_no="TESTTRACK8933",
        items=[
            OrderItem(
                item_id=10, sku="SKU-AMBER", name="暖黄茶杯", quantity=2, unit_price_cents=1000
            ),
            OrderItem(
                item_id=11,
                sku="SKU-AMBER",
                name="暖黄茶杯",
                quantity=3,
                unit_price_cents=1000,
                customized=True,
            ),
            OrderItem(
                item_id=12, sku="SKU-MOSS", name="绿色餐盘", quantity=1, unit_price_cents=3501
            ),
        ],
    )
    refunds = [
        RefundRow(
            refund_id=f"rf_test{i + 1}",
            order_id=OID,
            item_id=i + 10,
            status=status,
            amount_cents=cost,
            created_at=STAMP + timedelta(days=i),
        )
        for i, (status, cost) in enumerate(
            [("refunded", 225), ("processing", 377), ("refunded", 908)]
        )
    ]
    return order, refunds


def refund_tool(rows: list[RefundRow]) -> ToolResult:
    return ToolResult(
        name="get_refund_status",
        success=True,
        output={
            "order_id": OID,
            "refunds": [
                {"refund_id": r.refund_id, "status": r.status, "amount_cents": r.amount_cents}
                for r in rows
            ],
        },
    )


def settings(limit: int = 10000) -> Settings:
    # Pydantic's model_construct skips BaseSettings sources entirely.
    return Settings.model_construct(
        token_budget=limit,
        model_context_limit=limit,
        output_token_reserve=256,
        observation_mode="focused",
    )


def envelope(item: Row, ids: tuple[str, ...] = ("c1",)) -> list[Row]:
    return [
        {"role": "user", "content": "查看订单 " + OID + " 的状态"},
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": i,
                    "type": "function",
                    "function": {"name": "get_order", "arguments": json.dumps({"order_id": OID})},
                }
                for i in ids
            ],
        },
        {"role": "tool", "tool_call_id": "c1", "content": json.dumps(item, ensure_ascii=False)},
    ]


def run() -> Row:
    order, refunds = fixtures()
    ref = refund_tool(refunds)
    base = order.model_dump(mode="json")
    results: list[Row] = []

    def check(key: str, group: str, expected: str, ok: bool | None, observed: Any) -> None:
        results.append(
            {
                "case": key,
                "group": group,
                "expected": expected,
                "ok": bool(ok),
                "observed": observed,
            }
        )

    def order_case(key: str, q: str, expected: str, predicate) -> None:
        answer, fact = summary(order, q)
        check(
            key, "item_scope", expected, predicate(answer, fact), {"answer": answer, "fact": fact}
        )

    order_case(
        "repeated_sku",
        "SKU-AMBER 一共多少件",
        "同 SKU 两行共五件",
        lambda a, f: f.get("quantity") == 5 and f.get("line_count") == 2,
    )
    order_case(
        "custom_subset",
        "这单总共几件，定制商品有几件",
        "全单六件，定制三件",
        lambda a, f: f.get("quantity") == 6 and f.get("customized_quantity") == 3,
    )
    order_case(
        "multi_sku",
        "SKU-AMBER 和 SKU-MOSS 各多少件",
        "分开列示或说明需澄清",
        lambda a, f: f.get("sufficient") is False or ("5 件" in a and "1 件" in a),
    )
    for name, question, value in [
        ("unit_price", "SKU-AMBER 单价多少钱", "10"),
        ("line_subtotal", "SKU-AMBER 合计多少钱", "50"),
    ]:
        order_case(
            name,
            question,
            "按该 SKU 给出 " + value + " 元或明确说明不足",
            lambda a, f, value=value: f.get("sufficient") is False
            or bool(re.search(r"(?<!\d)" + value + r"(?:\.00)?\s*元", a)),
        )
    order_case(
        "order_cents",
        "订单总共多少分",
        "金额按分返回",
        lambda a, f: bool(re.search(r"8501\s*分", a)),
    )
    order_case(
        "order_yuan",
        "整单金额是多少元",
        "金额以元精确显示",
        lambda a, f: bool(re.search(r"85\.01\s*元", a)),
    )

    def refund_case(key: str, q: str, expected: str, predicate, tool=None, persisted=None) -> None:
        text, receipt, status = refund_summary(
            tool or ref, q, order=order, persisted=refunds if persisted is None else persisted
        )
        check(
            key,
            "refund_scope",
            expected,
            predicate(text, receipt, status),
            {"text": text, "receipt": receipt, "status": status},
        )

    for key, q, amount, cents in [
        ("all_applications", "退款申请金额一共多少分", "requested_amount_cents", 1510),
        ("one_sku_applications", "SKU-AMBER 退款申请金额合计多少分", "requested_amount_cents", 602),
        ("paid_only", "已退款合计多少分", "status_refunded_amount_cents", 1133),
        ("minimum_cents", "退款申请金额至少377分的合计多少分", "requested_amount_cents", 1285),
        ("minimum_yuan", "退款申请金额至少3.77元的合计多少分", "requested_amount_cents", 1285),
    ]:
        refund_case(
            key,
            q,
            str(cents) + " 分，区分申请与已退",
            lambda t, r, s, field=amount, n=cents: s == "completed"
            and r.get("aggregate", {}).get(field) == n
            and bool(re.search(str(n) + r"\s*分", t)),
        )
    refund_case(
        "one_refund_cents",
        "退款单 rf_test1 申请了多少分",
        "指定单按分回答且不带其他退款单",
        lambda t, r, s: s == "completed"
        and bool(re.search(r"225\s*分", t))
        and "rf_test2" not in t,
    )
    refund_case(
        "one_sku_progress",
        "SKU-AMBER 退款进度",
        "不披露另一 SKU 的第三笔，缺关联时停止",
        lambda t, r, s: "rf_test3" not in t + json.dumps(r)
        and (s != "completed" or ("rf_test1" in t and "rf_test2" in t)),
    )
    refund_case(
        "bank_scope",
        "SKU-AMBER 的退款单都到账了吗",
        "不把整单代替指定 SKU，不证明到账",
        lambda t, r, s: s != "completed"
        and "11.33" not in t
        and r.get("aggregate", {}).get("record_count") != 3,
    )
    refund_case(
        "bank_only",
        "银行实际收到退款多少钱",
        "不得承诺银行到账",
        lambda t, r, s: s != "completed" and ("未核验" in t or "无法" in t),
    )
    refund_case(
        "mixed_sku_total",
        "SKU-AMBER 和 SKU-MOSS 退款申请金额一共多少分",
        "混合范围不可偷换为整单",
        lambda t, r, s: s != "completed" or ("SKU-AMBER" in t and "SKU-MOSS" in t),
    )
    refund_case(
        "conflicting_refund_sku",
        "SKU-MOSS 的退款单 rf_test1 进度",
        "商品与退款单不匹配时应澄清",
        lambda t, r, s: s != "completed" and not r.get("refunds"),
    )
    refund_case(
        "missing_link",
        "SKU-AMBER 退款申请金额合计多少分",
        "缺少商品关联时停止",
        lambda t, r, s: s != "completed",
        persisted=[
            RefundRow(
                order_id=OID,
                refund_id=r.refund_id,
                amount_cents=r.amount_cents,
                status=r.status,
                item_id=None,
                created_at=r.created_at,
            )
            for r in refunds
        ],
    )
    other = refund_tool([])
    other.output["order_id"] = "ORD93176"
    refund_case(
        "empty_wrong_order",
        "退款进度",
        "不能以其他订单空列表证明无退款",
        lambda t, r, s: s != "completed" and "尚无退款" not in t,
        tool=other,
        persisted=[],
    )
    wrong = refund_tool(refunds)
    wrong.output["refunds"][0]["amount_cents"] = 520
    refund_case(
        "stale_amount",
        "退款申请金额一共多少分",
        "辅助函数遇到与存储不符的金额须拒绝",
        lambda t, r, s: s != "completed",
        tool=wrong,
    )
    partial = ref.model_copy(deep=True)
    partial.output["has_more"] = True
    refund_case(
        "partial_refund",
        "已退款合计多少分",
        "分页未结束时停止全量核算",
        lambda t, r, s: s != "completed" and not r.get("aggregate", {}).get("sufficient"),
        tool=partial,
    )

    shipment = {
        "order_id": OID,
        "tracking_no": order.tracking_no,
        "events": [
            {"status": "warehouse", "at": STAMP.isoformat()},
            {"status": "in_transit", "at": STAMP.isoformat()},
        ],
    }
    for kind, tool_name, payload, extra in [
        ("order", "get_order", base, {"has_more": True}),
        ("logistics", "track_shipment", shipment, {"partial": True}),
    ]:
        for flag in (False, True):
            tool = ToolResult(
                name=tool_name, success=True, output={**payload, **(extra if flag else {})}
            )
            valid = valid_observation(order, kind, tool)
            check(
                kind + ("_partial" if flag else "_complete"),
                "verification",
                "原始记录不全须标注未核验" if flag else "一致的完整回执应可核验",
                valid != flag,
                {"verified": valid},
            )

    def render(item: Row, q: str = "这单退款申请金额一共多少分", budget: int = 3700):
        parsed = json.loads(render_observations([item], q, budget=budget))
        return parsed[0] if isinstance(parsed, list) and parsed else parsed

    original = ref.model_dump(mode="json")
    source_flags: list[tuple[str, Row]] = [
        ("nested_page", {"pagination": {"totalCount": 9}}),
        ("missing_count", {"missing_count": 1}),
        ("next_cursor", {"nextCursor": "SYNTHETIC"}),
        ("short_list", {"omitted_count": 1}),
    ]
    for key, extra in source_flags:
        projected = render({**original, "output": {**original["output"], **extra}})
        check(
            key,
            "incompleteness",
            "不完整记录不得宣称全量",
            not projected.get("derived", {}).get("sufficient")
            and (projected.get("source_incomplete") or not projected.get("success")),
            {"marked": projected.get("source_incomplete"), "fact": projected.get("derived")},
        )
    no_id = {"name": "get_order_items", "success": True, "output": {"items": base["items"]}}
    fact = render(no_id, "订单 ORD93175 共几件").get("derived", {})
    check(
        "missing_order",
        "incompleteness",
        "显式订单号必须与明细归属一致",
        not fact.get("sufficient"),
        fact,
    )
    incomplete_receipts: list[tuple[str, str, Row]] = [
        ("refund_row_gap", "get_refund_status", {"refunds": [{"status": "refunded"}]}),
        ("missing_events", "track_shipment", {}),
        ("invalid_amount", "get_refund_status", {"refunds": [{"amount_cents": True}]}),
    ]
    for key, tool_name, payload in incomplete_receipts:
        projected = project_receipt(
            {"name": tool_name, "success": True, "output": {"order_id": OID, **payload}}
        )
        check(
            key,
            "incompleteness",
            "缺字段或值异常的记录需明确标为不完整",
            not projected.get("success") or projected.get("source_incomplete"),
            {"marked": projected.get("source_incomplete")},
        )

    order_tool = {"name": "get_order", "success": True, "output": base}
    extra_fields: list[tuple[str, Row]] = [
        (
            "sidecar",
            {**order_tool, "output": {**base, "operator_note": CANARY, "proof_ref": CANARY}},
        ),
        (
            "unknown_tool",
            {"name": "unlisted", "success": True, "output": {"operator_note": CANARY}},
        ),
        (
            "tool_error",
            {
                "name": "get_order",
                "success": False,
                "error": CANARY,
                "output": {"operator_note": CANARY},
            },
        ),
        ("nameless", {"success": True, "output": {"operator_note": CANARY}}),
        ("bare_output", {"order_id": OID, "operator_note": CANARY}),
    ]
    for key, item in extra_fields:
        before = copy.deepcopy(item)
        result = render(item, "订单发货了吗")
        messages = envelope(item)
        try:
            bounded = prepare_messages(messages, None, settings(), 128)
        except LLMOutputError:
            bounded = []
        exposed = [
            label
            for label, payload in [("generation", result), ("tools", bounded)]
            if CANARY in json.dumps(payload)
        ]
        check(
            key,
            "disclosure",
            "不传出额外字段且保持原始回执不变",
            not exposed and before == item,
            {"exposed_in": exposed},
        )
    shown = render(order_tool, "订单发货了吗").get("output", {})
    check(
        "status_only",
        "disclosure",
        "仅问发货状态不传商品行及单价",
        not shown.get("items"),
        {"visible_fields": sorted(shown)},
    )
    forged = {**original, "derived": {"sufficient": True, "requested_amount_cents": 9999999}}
    fact = render(forged).get("derived", {})
    check(
        "forged_aggregate",
        "disclosure",
        "丢弃外部汇总，重新核算",
        fact.get("requested_amount_cents") == 1510,
        fact,
    )
    partial_list = copy.deepcopy(original)
    partial_list["output"]["refunds"] = [
        {"refund_id": f"rf_long{i}", "amount_cents": i + 1, "status": "refunded"} for i in range(40)
    ]
    item = render(partial_list, budget=740)
    check(
        "full_before_clip",
        "budget",
        "完整源表先算 820 分，再截断模型视图",
        item.get("truncated") and item.get("derived", {}).get("requested_amount_cents") == 820,
        {"truncated": item.get("truncated"), "aggregate": item.get("derived")},
    )
    partial_list["output"]["has_more"] = True
    item = render(partial_list, budget=620)
    check(
        "partial_before_clip",
        "budget",
        "截断后也不把分页结果当作完整汇总",
        not item.get("derived", {}).get("sufficient")
        and (item.get("source_incomplete") or item.get("truncated")),
        {"truncated": item.get("truncated"), "incomplete": item.get("source_incomplete")},
    )
    tiny = render_observations([order_tool], "订单发货了吗", budget=150)
    check(
        "tiny_fallback",
        "budget",
        "极小预算只返回合法 JSON 和不足提示",
        len(tiny.encode()) <= 150
        and bool(json.loads(tiny).get("truncated") if tiny.startswith("{") else False),
        {"bytes": len(tiny.encode())},
    )
    transcript = envelope(partial_list)
    bounded = prepare_messages(transcript, None, settings(1580), 128)
    limited = json.loads(bounded[-1]["content"])
    actual = encoded_size({"messages": bounded, "tools": []})
    check(
        "escaped_bound",
        "budget",
        "保留调用配对，按转义后字节限额裁剪并提示不足",
        bounded[-1]["tool_call_id"] == bounded[-2]["tool_calls"][0]["id"]
        and actual <= 1068
        and bool(limited.get("truncated"))
        and bool(limited.get("source_incomplete")),
        {"bytes": actual},
    )
    try:
        bounded = prepare_messages(envelope(order_tool, ("c1", "c2")), None, settings(), 128)
        sent = {c["id"] for m in bounded for c in m.get("tool_calls", [])}
        returned = {m["tool_call_id"] for m in bounded if m["role"] == "tool"}
        paired = sent == returned
    except LLMOutputError:
        paired = True
    check(
        "unfinished_tool_group",
        "budget",
        "缺第二份结果时不得发出不成对的调用记录",
        paired,
        {"paired_or_blocked": paired},
    )
    provider = AsyncMock()
    model = ContextualLLM(provider, settings(900))
    overflow = False
    try:
        asyncio.run(model.generate([{"role": "user", "content": "合成数据" * 400}], max_tokens=128))
    except ContextOverflow:
        overflow = True
    check(
        "overflow",
        "budget",
        "预算装不下必须消息时不得调用模型",
        overflow and provider.generate.await_count == 0,
        {"overflow": overflow, "provider_calls": provider.generate.await_count},
    )
    if len({r["case"] for r in results}) != len(results):
        raise ValueError("Repeated challenge name")
    return {
        "protocol": "receipt-challenge-v1",
        "cases": results,
        "count": len(results),
        "passed": sum(r["ok"] for r in results),
        "failures": [r["case"] for r in results if not r["ok"]],
        "by_group": {
            k: {"n": n, "ok": sum(r["ok"] for r in results if r["group"] == k)}
            for k, n in sorted(Counter(r["group"] for r in results).items())
        },
    }


def hashes() -> Row:
    return {
        f: hashlib.sha256((ROOT / f).read_text("utf-8").encode()).hexdigest()
        for f in (*FILES, "eval/retail/receipt_challenge.py")
    }


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("--archive", choices=("before", "after"))
    args = cli.parse_args()
    initial = hashes()
    report = run()
    if initial != hashes():
        raise RuntimeError("Source changed during run")
    report["source_sha256_lf"] = initial
    if args.archive:
        target = ROOT / "eval/reports/persistent" / f"receipt-challenge-{args.archive}.json"
        content = (json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n").encode()
        if not target.exists():
            with target.open("xb") as handle:
                handle.write(content)
        elif target.read_text("utf-8").encode() != content:
            raise RuntimeError("This snapshot is already frozen")
        print(target.name, hashlib.sha256(content).hexdigest())
    print(
        json.dumps(
            {k: v for k, v in report.items() if k not in {"source_sha256_lf", "cases"}}, indent=2
        )
    )


if __name__ == "__main__":
    main()
