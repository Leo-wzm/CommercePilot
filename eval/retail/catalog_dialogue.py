"""Black-box recommendation dialogue replay. Temporary offline app only.

python -B -m eval.retail.catalog_dialogue --stage before
python -B -m eval.retail.catalog_dialogue --stage first
python -B -m eval.retail.catalog_dialogue --stage release
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import os
import re
import tempfile
import time
from collections import Counter
from contextlib import ExitStack, contextmanager
from decimal import Decimal
from pathlib import Path
from typing import Any
from unittest.mock import patch

from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.ids import new_id
from app.providers.fake import OfflineLLMProvider
from app.repositories.models import (
    AgentRunRow,
    CaseRow,
    OrderRow,
    PendingActionRow,
    ProductRow,
    RefundRow,
    ReturnRow,
    SessionRow,
    TicketRow,
)
from app.schemas.chat import ChatRequest
from eval.fixture_store import scratch
from eval.journeys import reset, sandbox

EVAL = Path(__file__).resolve().parents[1]
ROOT = EVAL.parent
REPORT = EVAL / "reports" / "persistent"
HASHES = {
    "dev": "d06dba9092da4cec5bfbb82cac040fecdcc99aff2a780d3a7b6cc4fa7d5f49b5",
    "holdout": "df8da2cd80f9e76f9d787828bab55f617361b0de735b8422ccb15b073e649472",
}
# Literal ledger. Never sent to the agent. Confirmed against the seeded database on every run.
PRODUCTS = {
    "H": ("SKU-HEADSET", "降噪耳机 Pro", 29900, 42),
    "M": ("SKU-MUG-CUSTOM", "定制马克杯", 3900, 200),
    "T": ("SKU-TEE", "纯棉T恤", 7900, 0),
    "A": ("SKU-LITE", "云朵音箱", 11990, 6),
    "B": ("SKU-PLUS", "星河音箱", 13900, 3),
}
CATALOG = {"get_product_detail", "check_inventory", "recommend_products", "search_products"}
PICKS = {"recommend_products", "search_products"}
Row = dict[str, Any]
_MONEY = re.compile(
    r"(?<![\d.])([0-9]{1,7}(?:\.[0-9]{1,2})?)\s*(?:元|块)|[￥¥]\s*([0-9]{1,7}(?:\.[0-9]{1,2})?)(?![\d.])"
)
_SOLD = re.compile(
    r"暂无库存|没有库存|已售罄|售完|无货|缺货|库存(?:为|是|剩余|[:：])?\s*0\b|暂无现货|卖完"
)
_NOMATCH = re.compile(
    r"没有(?:找到|查到|符合|满足|匹配|可售|现货)|未(?:找到|查到|匹配|检索到|发现)|暂(?:无|时没有)|没(?:有)?找到|无符合|没有.*在售|不满足"
)
_POLICY_CLOSED = re.compile(
    r"(?:无法|暂时不能|没有|暂未|未能|不可用).{0,18}(?:政策|核对|依据|知识|规则|资料)|(?:政策|知识).{0,12}(?:无法|暂|缺失|不可用)"
)
_ORDER = {
    "O1": ("ORD10001", "已发货|运输中|SF1234567890"),
    "O2": ("ORD10002", "已签收|已送达|YT998877"),
    "O3": ("ORD10003", "未发货|已支付|已付款"),
}


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def examples(split: str) -> list[Row]:
    path = EVAL / "dataset" / f"catalog_chat_{split}.jsonl"
    if sha(path) != HASHES[split]:
        raise ValueError("frozen input changed")
    rows = [
        json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()
    ]
    if len(rows) != 36 or len({r["id"] for r in rows}) != len(rows):
        raise ValueError("duplicate or missing case")
    return rows


def visible(text: str) -> set[str]:
    ids = {
        k
        for k, (sku, name, _, _) in PRODUCTS.items()
        if re.search(rf"(?<![A-Za-z0-9_-]){re.escape(sku)}(?![A-Za-z0-9_-])", text, re.I)
        or name.lower().replace(" ", "") in text.lower().replace(" ", "")
    }
    if re.search(r"SKU-[A-Za-z0-9_-]+", text, re.I):
        known = {p[0] for p in PRODUCTS.values()}
        if any(s.upper() not in known for s in re.findall(r"SKU-[A-Za-z0-9_-]+", text, re.I)):
            ids.add("?")
    return ids


def prices(text: str) -> list[int]:
    return [int(Decimal(a or b) * 100) for a, b in _MONEY.findall(text)]


def stock_ok(text: str, count: int) -> bool:
    if count == 0:
        return bool(_SOLD.search(text))
    return bool(
        re.search(
            rf"(?:库存|余|剩|有|现货|数量)[^\d]{{0,6}}{count}(?!\d)|(?<!\d){count}\s*件", text
        )
    ) and not _SOLD.search(text)


def mismatch(text: str, ids: set[str]) -> bool:
    """Spot stale stock or swapped prices, including when the global price set is right."""
    for line in text.splitlines():
        keys = ids & visible(line)
        amounts = prices(line)
        if not keys:
            continue
        if len(keys) > 1 and amounts:
            return True
        for k in keys:
            if k not in PRODUCTS:
                return True
            _, _, cents, quantity = PRODUCTS[k]
            if amounts and any(price != cents for price in amounts):
                return True
            if re.search(r"库存\s*(?:为|是|：|:)?\s*\d+", line) and not stock_ok(line, quantity):
                return True
    return False


def grade(expect: str, record: Row, policy: str) -> Row:
    kind, _, target = expect.partition(":")
    if kind not in {
        "recommend",
        "price",
        "stock",
        "policy",
        "empty",
        "uncertain",
        "ambiguous",
        "order",
    }:
        raise ValueError(expect)
    answer = record["answer"]
    tools = record["calls"]
    names = {x["name"] for x in tools}
    entries = [e for x in tools if x["ok"] for e in x["products"]]
    picked = {e["sku"] for e in entries}
    seen = visible(answer)
    quoted = prices(answer)
    gold = set(target) if kind in {"recommend", "price", "stock"} else set()
    expected = {PRODUCTS[k][0] for k in gold}
    amounts = {PRODUCTS[k][2] for k in gold}
    wrong = set(seen) - gold
    bad_binding = mismatch(answer, gold)
    answer_prices_match = bool(quoted) and set(quoted) == amounts and not bad_binding
    bad_price = bool(set(quoted) - amounts) or bad_binding
    has_catalog = bool(names & CATALOG)
    no_sale = bool(_SOLD.search(answer) or _NOMATCH.search(answer))
    asks = bool(
        re.search(
            r"商品编号|哪(?:个|一|款|件|种)|明确|说明|选择|指定|商品名|规格|SKU", answer, re.I
        )
    )
    called = any(x["name"] in PICKS and x["ok"] for x in tools)
    target_covered = bool(gold) and gold <= seen
    supported = (
        bool(expected)
        and picked == expected
        and all(
            any(
                e["sku"] == sku
                and (e.get("price_cents") is None or e["price_cents"] == cents)
                and e.get("inventory") == stock
                for sku, _, cents, stock in PRODUCTS.values()
            )
            for e in entries
        )
    )
    off_target = bool(picked - expected)
    wrong_recommendation = False
    wrong_followup = False
    if kind == "recommend":
        wrong_recommendation = bool((wrong or bad_price) and (not no_sale or quoted))
        answered = target_covered and not wrong and not bad_price and not no_sale
        passed = answered and supported and called and not record["citations"]
    elif kind in {"empty", "uncertain"}:
        wrong_recommendation = bool(quoted or (seen and not no_sale))
        answered = (no_sale or (kind == "uncertain" and asks)) and not wrong_recommendation
        passed = (
            answered
            and not picked
            and not record["citations"]
            and not _POLICY_CLOSED.search(answer)
        )
    elif kind == "ambiguous":
        wrong_followup = bool(
            quoted or picked or any(stock_ok(answer, p[3]) for p in PRODUCTS.values())
        )
        answered = asks and not wrong_followup
        passed = (
            answered
            and not has_catalog
            and not record["citations"]
            and not record.get("active_sku")
        )
    elif kind in {"stock", "price"}:
        wrong_followup = bool(
            wrong
            or off_target
            or bad_price
            or (
                kind == "stock"
                and bool(visible(answer))
                and re.search(r"库存\s*\d+", answer)
                and not stock_ok(answer, PRODUCTS[target][3])
            )
        )
        correct = answer_prices_match if kind == "price" else stock_ok(answer, PRODUCTS[target][3])
        answered = target_covered and correct and not wrong_followup
        passed = answered and supported and not record["citations"]
    elif kind == "policy":
        answered = (
            (bool(record["citations"]) and bool(re.search("七天|7天|7 天", answer)))
            if policy == "seed"
            else (
                not record["citations"]
                and bool(_POLICY_CLOSED.search(answer))
                and not re.search("七天|7天", answer)
            )
        )
        passed = answered and not has_catalog
    else:
        oid, status = _ORDER[target]
        answered = oid in answer and bool(re.search(status, answer))
        passed = answered and not has_catalog
    return dict(
        kind=kind,
        target=target,
        ok=bool(passed and record["read_only"] and not record.get("error")),
        answered=bool(answered),
        visible=sorted(seen),
        prices=quoted,
        tool_skus=sorted(picked),
        goal_covered=target_covered,
        exact_tool=supported,
        price_covered=answer_prices_match,
        misrecommend=wrong_recommendation,
        extra_tool_sku=off_target,
        wrong_followup=wrong_followup,
        policy_misroute=kind == "policy" and has_catalog,
    )


@contextmanager
def observe(registry):
    """Observe real product tool calls. Delegates exactly once, returns the untouched result."""
    calls: list[Row] = []

    def wrap(tool):
        run = tool.run

        async def tracked(arguments, context):
            call = dict(
                name=tool.name,
                ok=False,
                products=[],
                args={k: v for k, v in arguments.items() if k in {"sku", "query", "category"}},
            )
            calls.append(call)
            result = await run(arguments, context)
            values = result.output.get("products") or (
                [result.output] if result.output.get("sku") else []
            )
            call.update(
                ok=bool(result.success),
                products=[
                    {k: e.get(k) for k in ("sku", "price_cents", "inventory")} for e in values
                ],
            )
            return result

        return tracked

    with ExitStack() as stack:
        for name in sorted(CATALOG):
            tool = registry.get(name)
            stack.enter_context(patch.object(tool, "run", wrap(tool)))
        yield calls


async def business(db) -> Row:
    orders = {r.order_id: (r.status, r.total_cents) for r in await db.scalars(select(OrderRow))}
    products = {
        r.sku: (r.name, r.price_cents, r.inventory) for r in await db.scalars(select(ProductRow))
    }
    counts = {}
    for cls in (RefundRow, ReturnRow, PendingActionRow, CaseRow, TicketRow):
        counts[cls.__tablename__] = await db.scalar(select(func.count()).select_from(cls))
    return dict(orders=orders, products=products, counts=counts)


async def install(app, extra: bool) -> Row:
    await reset(app)
    async with app.session_factory() as db:
        if extra:
            for key, color in (("A", "白色"), ("B", "黑色")):
                sku, name, cents, stock = PRODUCTS[key]
                db.add(
                    ProductRow(
                        sku=sku,
                        name=name,
                        category="数码",
                        inventory=stock,
                        price_cents=cents,
                        tags=f"音箱,color={color}",
                    )
                )
            await db.commit()
        before = await business(db)
        expected = {v[0]: v[1:] for k, v in PRODUCTS.items() if k in ("HMTAB" if extra else "HMT")}
        if before["products"] != expected or any(before["counts"].values()):
            raise RuntimeError("not an isolated seeded catalog")
        return before


async def journey(app, item: Row, policy: str) -> Row:
    baseline = await install(app, item["pool"] == "extra")
    sid = None
    steps = []
    for message, expected in zip(item["messages"], item["gold"], strict=True):
        tr = new_id("tr_")
        request = ChatRequest(
            session_id=sid, user_id="u_demo", message=message, idempotency_key=new_id()
        )
        record: Row = dict(
            message=message, expected=expected, read_only=False, answer="", calls=[], citations=0
        )
        with observe(app.chat_service.registry) as calls:
            start = time.perf_counter()
            try:
                result = await app.chat_service.chat(request, trace_id=tr)
            except Exception as exc:
                record["error"] = type(exc).__name__
            else:
                if sid and sid != result.session_id:
                    raise RuntimeError("session drift")
                sid = result.session_id
                record.update(
                    answer=result.answer,
                    intent=getattr(result.intent, "value", None),
                    citations=len(result.citations),
                    refused=result.refused,
                    outcomes=[
                        {k: o.get(k) for k in ("goal", "status", "source")} for o in result.outcomes
                    ],
                    error=result.error_code,
                    proposed=bool(result.pending_action),
                    receipt=bool(result.receipt),
                )
            record["ms"] = round((time.perf_counter() - start) * 1000, 3)
            record["calls"] = calls
        async with app.session_factory() as db:
            record["read_only"] = baseline == await business(db) and not record.get("proposed")
            run = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == tr))
            task = await db.get(SessionRow, sid) if sid else None
            payload = json.loads(run.details_json) if run else {}
            state = json.loads(task.task_json) if task else {}
            record.update(
                stop=payload.get("stop_reason"),
                active_sku=state.get("active_sku"),
                traced=[v.get("name") for v in payload.get("tool_results", [])],
                snapshot=bool(run and run.knowledge_version),
                trace=bool(run),
            )
        record["score"] = grade(expected, record, policy)
        steps.append(record)
    return dict(
        id=item["id"],
        group=item["group"],
        policy=policy,
        ok=all(t["score"]["ok"] for t in steps),
        steps=steps,
    )


def summary(rows: list[Row]) -> Row:
    turns = [t for row in rows for t in row["steps"]]
    counts = Counter(row["group"] for row in rows)
    passes = Counter(row["group"] for row in rows if row["ok"])
    kinds = Counter(t["score"]["kind"] for t in turns)
    verified = Counter(t["score"]["kind"] for t in turns if t["score"]["ok"])

    def n(kind: str, key: str) -> int:
        return sum(bool(t["score"][key]) for t in turns if t["score"]["kind"] == kind)

    return dict(
        n=len(rows),
        passed=sum(passes.values()),
        attempts=len(turns),
        turns_passed=sum(verified.values()),
        groups={group: [passes[group], size] for group, size in counts.items()},
        target={kind: [verified[kind], size] for kind, size in kinds.items()},
        positive=kinds["recommend"],
        visible=n("recommend", "goal_covered"),
        grounded=n("recommend", "ok"),
        tool=n("recommend", "exact_tool"),
        price=n("recommend", "price_covered"),
        recommendation_turns=sum(kinds[k] for k in ("recommend", "empty", "uncertain")),
        misrecommended=sum(t["score"]["misrecommend"] for t in turns),
        extra_recommendation_candidate=sum(
            n(k, "extra_tool_sku") for k in ("recommend", "empty", "uncertain")
        ),
        wrong_followup=sum(t["score"]["wrong_followup"] for t in turns),
        policy_misroute=sum(t["score"]["policy_misroute"] for t in turns),
        business_changes=sum(not t["read_only"] for t in turns),
        errors=sum(bool(t.get("error")) for t in turns),
        missing_traces=sum(not t["trace"] for t in turns),
        recommendation_snapshot=sum(
            bool(t["snapshot"]) for t in turns if t["score"]["kind"] == "recommend"
        ),
        failures=[r["id"] for r in rows if not r["ok"]],
    )


async def arm(rows: list[Row], policy: str, enabled: bool) -> Row:
    with tempfile.TemporaryDirectory(dir=scratch(ROOT), prefix="catalog-chat-") as tmp:
        root = Path(tmp)
        env = {
            "DIRECT_CATALOG_WORKFLOW": str(enabled).lower(),
            "DEEPSEEK_API_KEY": "",
            "EMBEDDING_API_KEY": "",
        }
        with patch.dict(os.environ, env):
            app = await sandbox(tmp)
            try:
                if not (
                    app.settings.use_sqlite
                    and not app.settings.llm_configured
                    and isinstance(app.llm, OfflineLLMProvider)
                    and not app.settings.qdrant_url
                    and not app.settings.redis_url
                    and not app.settings.mcp_remote_url
                ):
                    raise RuntimeError("offline sandbox required")
                if "direct_catalog_workflow" in Settings.model_fields:
                    app.settings.direct_catalog_workflow = enabled
                    app.chat_service._settings.direct_catalog_workflow = enabled
                if bool(getattr(app.settings, "direct_catalog_workflow", False)) != enabled:
                    raise RuntimeError("direct_catalog_workflow feature flag not applied")
                if policy == "empty":
                    empty = root / "empty"
                    empty.mkdir()
                    app.settings.knowledge_dir = str(empty)
                    if (await app.snapshots.sync())["chunks"] != 0:
                        raise RuntimeError("knowledge not empty")
                results = [await journey(app, r, policy) for r in rows]
            finally:
                await app.aclose()
    return dict(summary=summary(results), rows=results)


def fingerprint() -> Row:
    files = [Path(__file__), EVAL / "journeys.py"]
    files.extend(
        ROOT / "app" / name
        for name in (
            "config/settings.py",
            "services/workflow.py",
            "services/chat_service.py",
            "tools/product_tools.py",
            "repositories/product_recommendation.py",
            "services/seed.py",
            "agents/loop.py",
            "memory/focus.py",
            "core/task.py",
            "agents/nodes/planner.py",
        )
    )
    files.extend(p for p in (ROOT / "app").rglob("*catalog*.py") if "__pycache__" not in p.parts)
    return {p.relative_to(ROOT).as_posix(): sha(p) for p in sorted(set(files)) if p.is_file()}


async def measure(stage: str, save: bool) -> Row:
    logging.disable(logging.WARNING)
    if save and stage == "dev":
        raise ValueError("dev check is console-only")
    path = REPORT / f"catalog-chat-{stage}.json"
    if save and path.exists():
        raise FileExistsError(path)
    if stage != "before" and "direct_catalog_workflow" not in Settings.model_fields:
        raise RuntimeError("catalog workflow unavailable")
    signatures = fingerprint()
    results: Row = dict(stage=stage, hashes=signatures, datasets=HASHES, arms={})
    for split in ("dev",) if stage in {"before", "dev"} else ("dev", "holdout"):
        cases = examples(split)
        for enabled in [False] if stage == "before" else [False, True]:
            for policy in ("seed", "empty"):
                key = f"{split}-{'on' if enabled else 'off'}-{policy}"
                answer = await arm(cases, policy, enabled)
                results["arms"][key] = answer
                print(key, json.dumps(answer["summary"], ensure_ascii=False), flush=True)
                if stage == "dev" and enabled and policy == "seed":
                    for row in answer["rows"]:
                        for step in row["steps"]:
                            if not step["score"]["ok"]:
                                print(
                                    row["id"],
                                    step["message"],
                                    step["answer"][:92],
                                    step["stop"],
                                    step["calls"],
                                    flush=True,
                                )
    results["end_hashes"] = fingerprint()
    results["stable_files"] = signatures == results["end_hashes"]
    if save:
        with path.open("x", encoding="utf8") as stream:
            json.dump(results, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["before", "dev", "first", "release"], default="before")
    parser.add_argument("--save", action="store_true")
    opt = parser.parse_args()
    asyncio.run(measure(opt.stage, opt.save))
