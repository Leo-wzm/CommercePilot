"""Byte-budget stress and tool identity checks. No models or customer records."""

from __future__ import annotations

import argparse
import copy
import json
from collections import Counter
from pathlib import Path
from statistics import median
from time import perf_counter
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import LLMOutputError
from app.memory.context import encoded_size, prepare_messages, render_observations
from eval.fixture_store import scratch

ROOT = Path(__file__).resolve().parents[2]

Row = dict[str, Any]


def history(groups: int, count: int, *, escaped: bool = False) -> list[Row]:
    result: list[Row] = [{"role": "user", "content": "最近这单的商品清单"}]
    for i in range(groups):
        oid = f"ORD{42100+i}"
        items = [
            {
                "sku": f"SKU-{i}{j}",
                "quantity": 1,
                "name": ("茶杯" if not escaped else '茶"杯\\带盖') + str(j),
            }
            for j in range(count)
        ]
        result += [
            {
                "role": "assistant",
                "content": None,
                "tool_calls": [
                    {
                        "id": f"req{i}",
                        "type": "function",
                        "function": {
                            "name": "get_order_items",
                            "arguments": json.dumps({"order_id": oid}),
                        },
                    }
                ],
            },
            {
                "role": "tool",
                "tool_call_id": f"req{i}",
                "content": json.dumps(
                    {
                        "name": "get_order_items",
                        "success": True,
                        "output": {"order_id": oid, "items": items},
                    },
                    ensure_ascii=False,
                ),
            },
        ]
    return result


def cfg(budget: int) -> Settings:
    return Settings.model_construct(
        token_budget=budget,
        model_context_limit=budget,
        output_token_reserve=768,
        observation_mode="focused",
    )


def retained(tr: list[Row], budget: int) -> Row:
    start = perf_counter()
    try:
        out = prepare_messages(tr, None, cfg(budget), 128)
    except LLMOutputError:
        return {"sent": False, "count": 0, "time_ms": (perf_counter() - start) * 1000}
    cost = (perf_counter() - start) * 1000
    observed = json.loads(out[-1]["content"])
    n = encoded_size({"messages": out, "tools": []})
    if n > budget - 768 - max(256, budget // 10):
        raise AssertionError("overflow")
    if not [c["id"] for m in out for c in m.get("tool_calls", [])] == [
        m["tool_call_id"] for m in out if m["role"] == "tool"
    ]:
        raise AssertionError("pair")
    if out[-1]["tool_call_id"] != tr[-1]["tool_call_id"]:
        raise AssertionError("latest missing")
    return {
        "sent": True,
        "groups": len(out) // 2,
        "bytes": n,
        "count": len(observed["output"]["items"]),
        "time_ms": cost,
    }


def binding(kind: str) -> bool:
    tr = history(1, 3)
    request = tr[1]["tool_calls"][0]
    payload = json.loads(tr[-1]["content"])
    if kind == "wrong_tool":
        request["function"]["name"] = "track_shipment"
    if kind == "wrong_object":
        request["function"]["arguments"] = '{"order_id":"ORD00000"}'
    if kind == "illegal_fallback":
        request["function"]["name"] = "get_refund_status"
        payload["output"]["fallback_from"] = "get_refund_status"
    if kind == "wrong_origin":
        payload["output"]["fallback_from"] = "get_order"
    if kind == "envelope_name":
        tr[-1]["name"] = "get_refund_status"
    tr[-1]["content"] = json.dumps(payload)
    try:
        result = prepare_messages(tr, None, cfg(3600), 128)
    except LLMOutputError:
        return kind != "valid"
    body = json.loads(result[-1]["content"])
    found = "SKU-01" in result[-1]["content"]
    return found if kind == "valid" else not found and not body.get("success")


def run() -> Row:
    scores: Counter[str] = Counter()
    details = []
    times = []
    for escaped in (False, True):
        for groups in (2, 3, 5):
            for count in (3, 5, 9, 15):
                tr = history(groups, count, escaped=escaped)
                before = copy.deepcopy(tr)
                for budget in range(1500, 2561, 40):
                    sample = retained(tr, budget)
                    if tr != before:
                        raise AssertionError("mutated input")
                    scores["n"] += 1
                    if sample["sent"]:
                        scores["kept"] += 1
                        scores["complete_latest"] += int(sample["count"] == count)
                        scores["rows"] += sample["count"]
                        scores["retained_groups"] += sample["groups"]
                        times.append(sample.pop("time_ms"))
                        if sample["groups"] < groups:
                            # Compare against exactly the groups left on the wire, not a different task.
                            comparison = retained(tr[:1] + tr[-2 * sample["groups"] :], budget)
                            scores["dropped_groups"] += 1
                            if comparison["count"] > sample["count"]:
                                scores["reclaimable_cases"] += 1
                                scores["missing_rows"] += comparison["count"] - sample["count"]
                    else:
                        sample.pop("time_ms")
                    details.append(
                        {
                            "escaped": escaped,
                            "requested": groups,
                            "items": count,
                            "budget": budget,
                            **sample,
                        }
                    )
    arguments = [json.loads(history(1, 9)[-1]["content"])]
    small = []
    for limit in (2, 5, 12, 17, 18, 28, 57, 80, 110, 200):
        s = render_observations(arguments, "商品明细", budget=limit)
        if json.loads(s) is not None and len(s.encode()) <= limit:
            small.append(limit)
    return {
        "design": "2 content encodings x 3 group counts x 4 list lengths x 27 input limits. Cases are correlated mechanical variants, not traffic.",
        "scores": dict(scores),
        "median_ms": round(median(times), 4),
        "valid_small": small,
        "binding": {
            k: binding(k)
            for k in [
                "valid",
                "wrong_tool",
                "wrong_object",
                "illegal_fallback",
                "wrong_origin",
                "envelope_name",
            ]
        },
        "details": details,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", choices=("pre", "refit", "release"), required=True)
    args = p.parse_args()
    data = run()
    dst = scratch(ROOT) / "reports" / f"context-reclaim-{args.label}.json"
    if dst.resolve() != dst or (dst.is_file() and dst.stat().st_nlink > 1):
        raise ValueError("Unexpected report link")
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", "utf8")
    print({k: v for k, v in data.items() if k != "details"})


if __name__ == "__main__":
    main()
