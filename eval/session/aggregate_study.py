"""Offline evidence audit for generation and verification. No model calls or external state."""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import re
import statistics
import time
from pathlib import Path
from typing import Any

from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.generate import generate_node
from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.guardrails.hallucination import FaithfulnessChecker
from app.memory.context import ContextualLLM, TurnContext, render_observations, turn_context
from app.providers.fake import FakeLLMProvider, OfflineLLMProvider
from app.schemas.agent import ToolResult
from app.schemas.retrieval import RetrievedChunk
from eval.session.observation_transfer import DIGEST, REPORTS, ROOT, cases, digest, size, unpack

REFERENCE = REPORTS / "observation-negative.json"
FILES = (
    "memory/observations.py",
    "memory/context.py",
    "memory/aggregates.py",
    "agents/nodes/generate.py",
    "agents/nodes/faithfulness.py",
    "guardrails/hallucination.py",
    "providers/fake.py",
    "prompts/answer.py",
    "prompts/faithfulness.py",
    "config/settings.py",
)
FIELDS = {
    "sum-all": "quantity",
    "any-custom": "has_customized",
    "repeated-sku": "quantity",
    "refund-sum": "status_refunded_amount_cents",
    "refund-all": "all_status_refunded",
    "cheapest": "sku",
}


def hashes():
    return {p: digest(ROOT.parent / "app" / p) for p in FILES}


def wire_hash(value):
    return hashlib.sha256(
        json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode()
    ).hexdigest()


def variants():
    """Rebuild immutable raw pairs. Each is checked against its pre-change source hash."""
    rows = cases()

    def output(index):
        return unpack(rows[index - 1]["messages"])["call_1x"]["output"]

    order = output(7)
    items = order["items"]
    change = 34
    unit = items[change]["unit_price_cents"]
    a = {"items": copy.deepcopy(items)}
    b = copy.deepcopy(a)
    b["items"][change]["quantity"] += 7
    n = sum(line["quantity"] for line in items)
    yield (
        "sum-all",
        "get_order_items",
        "订单 ORD74163 全部商品一共买了多少件？",
        a,
        b,
        [n, n + 7],
        False,
    )
    for d in (a, b):
        for line in d["items"]:
            line["customized"] = False
    b = copy.deepcopy(a)
    b["items"][change]["customized"] = True
    yield (
        "any-custom",
        "get_order_items",
        "订单 ORD74163 里有没有定制商品？",
        a,
        b,
        [False, True],
        False,
    )

    a = {"items": copy.deepcopy(items)}
    b = copy.deepcopy(a)
    b["items"][change]["quantity"] += 7
    target = items[change]["sku"]
    old = items[change]["quantity"]
    yield (
        "one-sku",
        "get_order_items",
        f"订单 ORD74163 的 {target} 有几件？",
        a,
        b,
        [old, old + 7],
        False,
    )
    for line in a["items"]:
        line["sku"] = target
        line["name"] = items[change]["name"]
        line["customized"] = False
        line["unit_price_cents"] = unit
    b = copy.deepcopy(a)
    b["items"][change]["quantity"] += 7
    yield (
        "repeated-sku",
        "get_order_items",
        f"ORD74163 的 {target} 所有行加起来共几件？",
        a,
        b,
        [n, n + 7],
        False,
    )

    a = copy.deepcopy(order)
    b = copy.deepcopy(a)
    b["items"][change]["quantity"] += 7
    b["total_cents"] += 7 * unit
    yield (
        "header-total",
        "get_order",
        "订单 ORD74163 实付总金额是多少分？",
        a,
        b,
        [a["total_cents"], b["total_cents"]],
        False,
    )

    rr: list[dict[str, Any]] = [
        {"refund_id": f"rf_D{i:04}ST", "status": "refunded", "amount_cents": 153 + i}
        for i in range(72)
    ]
    a = {"order_id": "ORD74163", "refunds": rr}
    b = copy.deepcopy(a)
    b["refunds"][31]["amount_cents"] += 1500
    total = sum(r["amount_cents"] for r in rr)
    yield (
        "refund-sum",
        "get_refund_status",
        "订单 ORD74163 到账的退款共计多少分？",
        a,
        b,
        [total, total + 1500],
        False,
    )
    b = copy.deepcopy(a)
    b["refunds"][31]["status"] = "processing"
    yield (
        "refund-all",
        "get_refund_status",
        "订单 ORD74163 每笔退款都到账了吗？",
        a,
        b,
        [True, False],
        False,
    )
    yield (
        "refund-id",
        "get_refund_status",
        "ORD74163 的退款单 rf_D0031ST 当前进度？",
        a,
        b,
        ["refunded", "processing"],
        False,
    )

    a = output(15)
    b = copy.deepcopy(a)
    b["products"][2]["price_cents"] = 2400
    yield (
        "cheapest",
        "search_products",
        "在这次搜索结果中哪款头盔最便宜？",
        a,
        b,
        [a["products"][0]["sku"], b["products"][2]["sku"]],
        False,
    )

    a = output(30)
    for i, c in enumerate(a["chunks"]):
        c.update(
            title="服务规则",
            section=f"第{i+1}节",
            content=("查询时请准备购物凭证和订单信息，以办理页面提示为准。" * 13)
            + "普通商品支持门店取货。",
        )
    a["chunks"][2]["content"] += "木制配件可以办理。"
    b = copy.deepcopy(a)
    b["chunks"][2]["content"] = b["chunks"][2]["content"].replace("可以办理", "不可办理")
    for pin in (False, True):
        yield (
            ("policy-with-source" if pin else "policy-tool-only"),
            "search_knowledge",
            "活动适用所有品类吗？有例外请列出。",
            a,
            b,
            ["木制配件可以办理。", "木制配件不可办理。"],
            pin,
        )

    a = output(9)
    b = copy.deepcopy(a)
    b["events"][-1]["at"] = "2026-07-01T23:15:00+08:00"
    yield (
        "delivery-time",
        "track_shipment",
        "ORD74163 最终是什么时候签收的？",
        a,
        b,
        [a["events"][-1]["at"], b["events"][-1]["at"]],
        False,
    )


def key_fact(label, item, gold, answer, check, refused):
    if label == "policy-tool-only":
        return refused and not check
    if label == "policy-with-source":
        return all(gold in calls[0][-1]["content"] for calls in (answer, check))
    if label in FIELDS:
        summary = item.get("derived", {})
        value = summary.get(FIELDS[label])
        if label.startswith("refund-"):
            if summary.get("sufficient") is not False or "实际到账未核验" not in summary.get(
                "limitation", ""
            ):
                return False
        elif summary.get("sufficient") is not True:
            return False
        if label == "cheapest" and "仅本次" not in summary["scope"]:
            return False
        if label == "repeated-sku" and summary.get("sku") != "SKU-K0834":
            return False
    elif label == "one-sku":
        value = next(r["quantity"] for r in item["output"]["items"] if r["sku"] == "SKU-K0834")
    elif label == "refund-id":
        value = next(
            r["status"] for r in item["output"]["refunds"] if r["refund_id"] == "rf_D0031ST"
        )
    elif label == "header-total":
        value = item["output"]["total_cents"]
    elif label == "delivery-time":
        value = next(r["at"] for r in item["output"]["events"] if r["status"] == "delivered")
    else:
        raise ValueError(label)
    return type(value) is type(gold) and value == gold


async def capture(label, name, q, out, pinned, gold, previous) -> dict[str, Any]:
    tool = ToolResult(name=name, success=True, output=out)
    original = tool.model_dump(mode="json")
    assert wire_hash(original) == previous["raw_hash"]
    chunks = [RetrievedChunk(**c, score=0.9) for c in out["chunks"]] if pinned else []
    state: Any = dict(
        user_query=q, tool_results=[tool], strategy=RetrievalStrategy.AGENT, retrieved_chunks=chunks
    )
    answer = json.dumps(
        dict(
            answer="固定回复，用于捕获模型输入。", citation_chunk_ids=[c.chunk_id for c in chunks]
        ),
        ensure_ascii=False,
    )
    answerer = FakeLLMProvider({"用户问题：": answer})
    checker = FakeLLMProvider({"问题：": '{"supported":true,"rationale":"fixed-control"}'})
    cfg = Settings.model_construct(app_env="testing")
    with turn_context(TurnContext(stage="generate")):
        response = await generate_node(state, ContextualLLM(answerer, cfg))
    with turn_context(TurnContext(stage="verify")):
        review = await faithfulness_node(
            {**state, **response},
            FaithfulnessChecker(ContextualLLM(checker, cfg)),
            ContextualLLM(answerer, cfg),
        )
    text = render_observations([original], q)
    assert len(text.encode()) <= 3700
    timings = []
    for _ in range(11):
        start = time.perf_counter_ns()
        projected = render_observations([original], q)
        timings.append(time.perf_counter_ns() - start)
        assert text == projected
    assert original == tool.model_dump(mode="json") and wire_hash(original) == previous["raw_hash"]
    assert len(answerer.calls) == 1 and text in answerer.calls[0][-1]["content"]
    if name != "search_knowledge":
        assert len(checker.calls) == 1 and text in checker.calls[0][-1]["content"]
    item = json.loads(text)[0]
    derived = item.get("derived")
    if derived:
        assert size(derived) <= 400 and all(type(x) in {int, bool, str} for x in derived.values())
    did_refuse = review.get("refused", False)
    correct = key_fact(label, item, gold, answerer.calls, checker.calls, did_refuse)
    return dict(
        raw_hash=wire_hash(original),
        projected_hash=wire_hash(item),
        tool_bytes=len(text.encode()),
        previous_tool_bytes=previous["tool_bytes"],
        median_render_us=round(statistics.median(timings) / 1000, 2),
        answer_hash=wire_hash(answerer.calls),
        verify_hash=wire_hash(checker.calls) if checker.calls else None,
        refused=did_refuse,
        derived=derived,
        supported_or_declined=correct,
    )


def guards() -> list[dict[str, Any]]:
    """Separate scope, malformed source, ties, empty states and pagination probes."""
    rows: list[dict[str, Any]] = [
        dict(item_id=i + 1, sku=f"SKU-{i%3}", quantity=i % 4 + 1, customized=i % 3 == 1)
        for i in range(41)
    ]
    order: dict[str, Any] = {"name": "get_order_items", "success": True, "output": {"items": rows}}
    prices = {
        "name": "search_products",
        "success": True,
        "output": {
            "products": [
                {"sku": f"SKU-{i}", "price_cents": v} for i, v in enumerate([13, 51, 13, 88, 122])
            ]
        },
    }
    refunds = {
        "name": "get_refund_status",
        "success": True,
        "output": {
            "order_id": "ORD8206",
            "refunds": [{"refund_id": "rf_A", "status": "review", "amount_cents": 500}],
        },
    }
    missing = copy.deepcopy(order)
    missing["output"]["items"][17].pop("item_id")
    tests: list[tuple[str, list[dict[str, Any]], str, Any]] = [
        (
            "single-sku",
            [order],
            "这件 SKU-0 有没有定制款？",
            {"sufficient": True, "has_customized": False, "sku": "SKU-0"},
        ),
        (
            "one-of-three",
            [order],
            "SKU-1 所有行一共多少件？",
            {
                "sufficient": True,
                "quantity": sum(r["quantity"] for r in rows if r["sku"] == "SKU-1"),
                "sku": "SKU-1",
            },
        ),
        ("multiple-results", [order, order], "订单总件数", {"sufficient": False}),
        ("missing-line-id", [missing], "订单总件数", {"sufficient": False}),
        (
            "tie",
            [prices],
            "搜索结果哪款最低价？",
            {"sufficient": False, "tie_count": 2, "min_price_cents": 13},
        ),
        ("store-wide", [prices], "全店最低价？", {"sufficient": False}),
        ("unknown-refund", [refunds], "退款到账共计多少分？", {"sufficient": False}),
        ("wrong-order", [refunds], "ORD9998 退款全部到账了吗？", {"sufficient": False}),
        ("ambiguous-sku", [order], "SKU-0 与 SKU-2 一共几件？", {"sufficient": False}),
        ("no-claim", [order], "物流是否签收？", None),
        ("source-gap", [{**order, "truncated": True}], "总件数", "incomplete"),
        (
            "pagination",
            [{**order, "output": {"items": rows, "metadata": {"hasMore": True}}}],
            "总件数",
            "incomplete",
        ),
        (
            "row-count",
            [{**order, "output": {"items": rows, "meta": {"total": 45}}}],
            "总件数",
            "incomplete",
        ),
    ]
    reports = []
    for label, items, query, want in tests:
        text = render_observations(items, query)
        got = json.loads(text)
        valid = isinstance(got, list) and len(got) == len(items) and len(text.encode()) <= 3700
        for item in got if valid else []:
            actual = item.get("derived")
            if want is None:
                valid &= actual is None and not item.get("source_incomplete")
            elif want == "incomplete":
                valid &= (
                    actual is None
                    and item.get("source_incomplete") is True
                    and bool(item.get("limitation"))
                )
            else:
                valid &= isinstance(actual, dict) and all(
                    actual.get(k) == v and type(actual.get(k)) is type(v) for k, v in want.items()
                )
                if want.get("sufficient") is False:
                    valid &= bool(actual and actual.get("limitation")) and not any(
                        k in actual for k in ("quantity", "sku", "status_refunded_amount_cents")
                    )
        reports.append(dict(label=label, passed=valid, tool_bytes=len(text.encode())))
    return reports


async def run():
    sources = hashes()
    archived = json.loads(REFERENCE.read_text("utf-8"))
    assert archived["dataset_sha256"] == DIGEST
    previous = {case["label"]: case for case in archived["pairs"]}
    results = []
    for label, name, q, a, b, gold, pinned in variants():
        before = previous[label]
        assert (name, q, gold, pinned) == (
            before["name"],
            before["query"],
            before["gold"],
            before["pinned"],
        )
        x, y = [
            await capture(label, name, q, src, pinned, truth, before[key])
            for key, src, truth in zip(("left", "right"), (a, b), gold, strict=True)
        ]
        different = x["answer_hash"] != y["answer_hash"] and x["verify_hash"] != y["verify_hash"]
        guarded = x["refused"] and y["refused"] and not x["verify_hash"] and not y["verify_hash"]
        results.append(
            dict(
                label=label,
                distinct_inputs=different,
                both_refused=guarded,
                left=x,
                right=y,
                passed=bool(
                    (different or guarded)
                    and x["supported_or_declined"]
                    and y["supported_or_declined"]
                ),
            )
        )
    assert len(previous) == len(results) == 12
    offline = []
    for partial in (False, True):
        tool = ToolResult(
            name="get_refund_status",
            success=True,
            output={"order_id": "ORD74163", "refunds": []},
            truncated=partial,
        )
        update = await generate_node(
            {
                "user_query": "订单 ORD74163 是否申请过退款？",
                "tool_results": [tool],
                "strategy": RetrievalStrategy.AGENT,
            },
            OfflineLLMProvider(),
        )
        offline.append(update["final_answer"])
    assert offline[0] == archived["offline_empty"][0]["offline_answer"]
    boundary = guards()
    sides = [r[k] for r in results for k in ("left", "right")]
    summary = dict(
        pairs=len(results),
        passed=sum(x["passed"] for x in results),
        distinct=sum(x["distinct_inputs"] for x in results),
        refused=sum(x["both_refused"] for x in results),
        previous_collisions=len(archived["collisions"]),
        unresolved=sum(not r["distinct_inputs"] and not r["both_refused"] for r in results),
        boundary_cases=len(boundary),
        boundary_passed=sum(g["passed"] for g in boundary),
        empty_partial_guarded=offline[0] != offline[1] and "部分" in offline[1],
        max_derived_bytes=max(size(v["derived"]) for v in sides),
        previous_tool_bytes=sum(v["previous_tool_bytes"] for v in sides),
        tool_bytes=sum(v["tool_bytes"] for v in sides),
        median_render_us=round(statistics.median(v["median_render_us"] for v in sides), 2),
    )
    assert hashes() == sources
    return dict(
        summary=summary,
        scope="Post-disclosure paired regression. Offline fixed providers inspect available evidence only. Refund totals refer to status=refunded, not bank settlement.",
        dataset_sha256=DIGEST,
        reference_sha256=digest(REFERENCE),
        runner_sha256=digest(Path(__file__)),
        app_sha256=sources,
        offline_empty=offline,
        rows=results,
        boundary=boundary,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label")
    args = parser.parse_args()
    if args.label and not re.fullmatch("[a-z0-9-]+", args.label):
        parser.error("Choose a short alphanumeric label")
    report = asyncio.run(run())
    if args.label:
        with (REPORTS / f"observation-aggregate-{args.label}.json").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(json.dumps(report["summary"], ensure_ascii=False))
    if (
        not all(r["passed"] for r in report["rows"] + report["boundary"])
        or not report["summary"]["empty_partial_guarded"]
    ):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
