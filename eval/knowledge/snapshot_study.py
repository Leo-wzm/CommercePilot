"""A/B routing a local operation with or without a needless knowledge lookup.

The injected delay simulates one read of a knowledge version. This benchmark
does not measure production network latency, throughput or inference.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import tempfile
from pathlib import Path
from statistics import mean, median
from time import perf_counter
from unittest.mock import patch

from app.core.exceptions import RetrievalError
from app.schemas.chat import ChatRequest
from eval.journeys import reset, sandbox

QUERIES = {
    "hello": ("你好", False),
    "order": ("ORD10001 的订单状态和金额", False),
    "tracking": ("帮我查 ORD10002 的物流", False),
    "refund_progress": ("查 ORD10003 的退款进度", False),
    "return_progress": ("查一下 ORD10002 的退货申请状态", False),
    "clarify": ("这笔订单状态有变化吗", False),
    "product": ("SKU-TEE 多少元", False),
    "handoff": ("订单 ORD10003 转人工", False),
    "refuse_action": ("ORD10003 不要退款", False),
    "revoke": ("撤回确认", False),
    "erase": ("请清空之前的上下文", False),
    "fault_id": ("帮我查 ORD 10001 的订单", False),
    "policy": ("七天无理由退货政策是什么", True),
    "cancel": ("请取消订单 ORD10003", True),
    "refund": ("请给我退款 ORD10003", True),
    "return": ("ORD10002 印错了，帮我申请退货", True),
    "combo": ("订单 ORD10003 如果没发货就帮我取消，否则查物流", True),
}


async def bench(app, rounds, delay):
    snapshots = app.snapshots
    current = snapshots.current
    svc = app.chat_service
    rows = []
    settings = svc._settings
    for i in range(rounds):
        for env in ("normal", "delay", "outage"):
            for case, (text, requires) in QUERIES.items():
                for lazy in (False, True) if i % 2 == 0 else (True, False):
                    await reset(app)
                    settings.lazy_knowledge = lazy
                    calls = []

                    async def proxy(env=env, calls=calls):
                        calls.append(1)
                        if env == "delay":
                            await asyncio.sleep(delay / 1000)
                        if env == "outage":
                            raise RetrievalError("controlled outage")
                        return await current()

                    req = ChatRequest(user_id="u_demo", message=text)
                    with patch.object(snapshots, "current", proxy):
                        start = perf_counter()
                        response = await svc.chat(req, trace_id="lazy-test")
                        elapsed = (perf_counter() - start) * 1000
                    outcomes = [(o.get("goal"), o.get("status")) for o in response.outcomes]
                    card = response.pending_action.tool_name if response.pending_action else None
                    if env == "outage" and requires and card:
                        raise AssertionError("card issued when policy unavailable")
                    rows.append(
                        {
                            "repeat": i,
                            "case": case,
                            "required": requires,
                            "kind": env,
                            "arm": "lazy" if lazy else "eager",
                            "lookups": len(calls),
                            "ms": round(elapsed, 3),
                            "card": card,
                            "outcomes": outcomes,
                            "citations": len(response.citations),
                            "orders": (response.receipt or {}).get("order_id"),
                        }
                    )
    return rows


def summary(rows):
    output = {}
    for env in ("normal", "delay", "outage"):
        output[env] = {}
        for group in (False, True):
            output[env]["policy" if group else "local"] = results = {}
            previous = []
            for arm in ("eager", "lazy"):
                samples = [
                    r
                    for r in rows
                    if r["required"] == group and r["kind"] == env and r["arm"] == arm
                ]
                times = sorted(r["ms"] for r in samples)
                results[arm] = {
                    "n": len(samples),
                    "calls": sum(r["lookups"] for r in samples),
                    "p50_ms": round(median(times), 2),
                    "mean_ms": round(mean(times), 2),
                    "p95_ms": round(times[(len(times) * 95 - 1) // 100], 2),
                }
                objectives = [
                    (r["case"], r["outcomes"], r["orders"], r["card"], r["citations"])
                    for r in samples
                ]
                if previous:
                    results["mismatches"] = [
                        a[0] for a, b in zip(previous, objectives, strict=True) if a != b
                    ]
                previous = objectives
    return output


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument("--delay", type=int, default=50)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        app = await sandbox(folder)
        try:
            rows = await bench(app, args.rounds, args.delay)
        finally:
            await app.aclose()
    report = {"queries": QUERIES, "summary": summary(rows), "delay_ms": args.delay, "rows": rows}
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")
    print(report["summary"])


if __name__ == "__main__":
    asyncio.run(main())
