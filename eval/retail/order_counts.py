"""End-to-end receipt scope test. Public ChatService, private synthetic SQLite store."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import statistics
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

if __name__ == "__main__" and "--code-root" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.time import utcnow
from app.repositories.models import (
    AuditLogRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.schemas.chat import ChatRequest
from eval.journeys import sandbox


def suite():
    """Two counterfactual stores: same order number, first and last rows, different middle facts."""
    for variant in (0, 1):
        oid = "ORD91652"
        for n, text, gold in (
            ("units", "这单一共买了几件？", f"共 {126+7*variant} 件"),
            ("sku", "这单 SKU-J 同款一共多少件？", f"共 {2+7*variant} 件"),
            ("custom", "这单有没有定制商品？", f"定制商品 {8*variant} 件"),
            (
                "cross",
                "订单 {id} 一共几件，定制品有几件？",
                f"共 {126+7*variant} 件|定制商品 {8*variant} 件",
            ),
            ("count", "{id} 一共几笔退款？", "共 43 笔"),
            ("amount", "{id} 已退款记录合计多少分？", f"{4200-100*variant} 分"),
            ("bank", "{id} 每笔退款都到账了吗？", f"{42-variant} 笔|实际到账未核验"),
            (
                "focused",
                "{id} 的退款单 rf_SC0021 当前进度？",
                "processing" if variant else "refunded",
            ),
            ("single", "订单 {id} 的 SKU-A 一共几件？", "共 3 件"),
            ("order_total", "查一下订单 {id} 实付多少元？", f"{1260+70*variant}.00 元"),
            ("items", "订单 {id} 商品明细", "SKU-A|共 124 行"),
            ("multi", "订单 {id} 和 ORD10003 总件数？", "!订单"),
            ("sku_absent", "这单 SKU-RR 一共多少件？", "!未找到"),
            ("sku_many", "这单 SKU-A 和 SKU-J 共几件？", "!范围"),
            ("unknown", "这单红色商品总件数？", "!范围"),
            ("time", "订单 {id} 昨天的已退款记录一共多少笔？", "!范围"),
            ("scope", "这单退款总额是多少？", "!申请金额"),
            ("record", "订单 {id} 的退款单 rf_OTHER99 当前进度？", "!未找到"),
            ("partial", "订单 {id} 只算运费，已退款记录合计多少分？", "!范围"),
            ("other", "查订单 ORD91653 一共几件？", "!不可用"),
            ("none", "订单 ORD10003 的退款记录一共几笔？", "尚无退款记录"),
        ):
            yield {
                "id": f"c{variant}-{n}",
                "variant": variant,
                "query": text.format(id=oid),
                "gold": gold,
                "prior": oid if text.startswith("这单") else None,
            }


async def setup(app, variant: int) -> None:
    assert app.settings.app_env == "testing" and app.settings.use_sqlite
    now = utcnow()
    async with app.session_factory() as db:
        for oid, uid in [("ORD91652", "u_demo"), ("ORD91653", "other")]:
            db.add(
                OrderRow(
                    order_id=oid,
                    user_id=uid,
                    total_cents=(126 + 7 * variant) * 1000,
                    status="paid",
                    paid_at=now,
                    created_at=now,
                )
            )
            await db.flush()
            for n in range(124):
                sku = {0: "SKU-A", 29: "SKU-J", 72: "SKU-J"}.get(n, f"SKU-R{n:04d}")
                db.add(
                    OrderItemRow(
                        order_id=oid,
                        sku=sku,
                        name=f"日用品{n}",
                        quantity=(3 if n == 0 else 1) + (7 if variant and n == 72 else 0),
                        unit_price_cents=1000,
                        customized=(variant == 1 and n == 72),
                    )
                )
        for j in range(43):
            status = "requested" if j == 0 else "processing" if variant and j == 21 else "refunded"
            db.add(
                RefundRow(
                    refund_id=f"rf_SC{j:04d}",
                    order_id="ORD91652",
                    status=status,
                    amount_cents=100,
                    reason="合成样例",
                )
            )
        await db.commit()


def grade(case: dict[str, Any], text: str, statuses: list[str], proposed: bool) -> bool:
    expected = case["gold"]
    if proposed or len(text) > 500 or not statuses:
        return False
    if expected.startswith("!"):
        return expected[1:] in text and all(
            s in {"needs_information", "incomplete", "refused"} for s in statuses
        )
    return (
        all(token in text for token in expected.split("|"))
        and ("-focused" not in case["id"] or "rf_SC0021" in text and "rf_SC0000" not in text)
        and ("-bank" in case["id"] or "completed" in statuses)
    )


async def run():
    rows = []
    for v in (0, 1):
        with tempfile.TemporaryDirectory() as d:
            app = await sandbox(d)
            try:
                await setup(app, v)
                for spec in suite():
                    if spec["variant"] != v:
                        continue
                    sid = None
                    if prior := spec["prior"]:
                        response = await app.chat_service.chat(
                            ChatRequest(user_id="u_demo", message="查询订单 " + prior),
                            trace_id="prepare-" + spec["id"],
                        )
                        sid = response.session_id
                    started = time.perf_counter()
                    r = await app.chat_service.chat(
                        ChatRequest(user_id="u_demo", session_id=sid, message=spec["query"]),
                        trace_id=spec["id"],
                    )
                    elapsed = (time.perf_counter() - started) * 1000
                    statuses = [outcome["status"] for outcome in r.outcomes]
                    proposed = r.pending_action is not None
                    rows.append(
                        {
                            **spec,
                            "ok": grade(spec, r.answer, statuses, proposed),
                            "statuses": statuses,
                            "card": proposed,
                            "answer": r.answer[:520],
                            "length": len(r.answer),
                            "ms": round(elapsed, 3),
                        }
                    )
                async with app.session_factory() as db:
                    for table, count in ((AuditLogRow, 0), (ReturnRow, 0), (RefundRow, 43)):
                        assert await db.scalar(select(func.count()).select_from(table)) == count
                    assert not await db.scalar(select(PendingActionRow))
            finally:
                await app.aclose()
    summary = {
        name: {
            "ok": sum(r["ok"] for r in group),
            "n": len(group),
            "median_ms": round(statistics.median(r["ms"] for r in group), 1),
            "max_chars": max(r["length"] for r in group),
        }
        for name, group in [
            ("all", rows),
            ("answer", [r for r in rows if not r["gold"].startswith("!")]),
            ("clarify", [r for r in rows if r["gold"].startswith("!")]),
        ]
    }
    return {
        "summary": summary,
        "cases_sha256": hashlib.sha256(
            json.dumps(list(suite()), ensure_ascii=False).encode()
        ).hexdigest(),
        "rows": rows,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.code_root
        and Path(sys.modules[Settings.__module__].__file__ or "").resolve().parents[2]
        != args.code_root.resolve()
    ):
        raise RuntimeError("source root mismatch")
    logging.disable(logging.WARNING)
    data = asyncio.run(run())
    print(data["summary"])
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
