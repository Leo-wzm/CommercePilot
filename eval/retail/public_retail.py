"""Offline, public-retail component comparison with no live storage or external LLM.

The tests exercise proposal generation, never confirmation or an external effect.
tau2 reference tool calls are read exclusively by the separate descriptive audit.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import sys
from collections import Counter
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from decimal import Decimal
from pathlib import Path

BASE = Path(__file__).resolve().parents[2]
SOURCE = BASE / "eval/.tmp/public-retail"
COMMIT = "f8de30c298689cbe0117d76a378e7315a17e5bd8"
UPSTREAM = f"https://raw.githubusercontent.com/sierra-research/tau2-bench/{COMMIT}"
SHA = {
    "LICENSE": "e67c5aa0074dfcaefd3c3a1aedb94cb539234aecd15d5a972574e3200e6252fe",
    "db.json": "413a65160adbdb5fde0ffc0015c49b6d70250b10c18128de169b597af7766765",
    "policy.md": "2c9652afbce57d6e087768d37cda64d31c53d50b3e3225cfdb791bac66466467",
    "tasks.json": "76e1fa649a359bef2d2fd30eae834b99d261d84e2e5d364856f6632fdf778dfd",
}
STATUS = {
    "pending": "paid",
    "delivered": "delivered",
    "cancelled": "cancelled",
    "processed": "shipped",
}
FIXED = datetime(2026, 1, 15, 9, tzinfo=UTC)


ECOM_COMMIT = "bc5018daaf45eea12330941bce68cebd293cfa85"
ECOM_URL = f"https://raw.githubusercontent.com/XiaoduoAILab/ECom-Bench/{ECOM_COMMIT}"
ECOM_SHA = {
    "LICENSE": "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4",
    "tasks.txt": "aa4df035b910e9480490cf7d52dd30f0ae159394818001250e3b8b08273acca0",
}
FILES = {
    **{
        k: (f"{UPSTREAM}/" + (k if k == "LICENSE" else "data/tau2/domains/retail/" + k), v)
        for k, v in SHA.items()
    },
    "ecom/LICENSE": (ECOM_URL + "/LICENSE", ECOM_SHA["LICENSE"]),
    "ecom/tasks.txt": (ECOM_URL + "/envs/story/tasks.py", ECOM_SHA["tasks.txt"]),
}


def fetch() -> None:
    """Fetch only pinned public data. Never import or run upstream code."""
    import urllib.request

    if not SOURCE.resolve().is_relative_to(BASE.resolve()):
        raise ValueError("Unsafe data directory")
    for rel, (url, expected) in FILES.items():
        file = SOURCE / rel
        if not file.resolve().is_relative_to(SOURCE.resolve()):
            raise ValueError("Unsafe public data path")
        if file.exists():
            verified(file)
            continue
        with urllib.request.urlopen(url, timeout=45) as response:
            data = response.read(3_000_000)
        if digest(data) != expected:
            raise ValueError(f"Unexpected published digest for {rel}")
        file.parent.mkdir(exist_ok=True, parents=True)
        with file.open("xb") as out:
            out.write(data)


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def verified(path: Path) -> bytes:
    data = path.read_bytes()
    if digest(data) != FILES[path.relative_to(SOURCE).as_posix()][1]:
        raise ValueError(f"Published file checksum mismatch: {path.name}")
    return data


def cents(value: object) -> int:
    x = Decimal(str(value)) * 100
    if x != int(x):
        raise ValueError("Fractional cents")
    return int(x)


def map_order(raw: dict):
    from app.core.enums import OrderStatus
    from app.schemas.order import Order, OrderItem

    paid = sum(
        cents(t["amount"]) for t in raw["payment_history"] if t["transaction_type"] == "payment"
    )
    lines = [
        OrderItem(
            item_id=n,
            sku="SKU-" + i["item_id"],
            name=i["name"],
            quantity=1,
            unit_price_cents=cents(i["price"]),
        )
        for n, i in enumerate(raw["items"], 1)
    ]
    if (
        not raw["order_id"].startswith("#W")
        or paid != sum(i.unit_price_cents for i in lines)
        or paid <= 0
    ):
        raise ValueError("Unmappable source order")
    status = raw["status"]
    if (status == "pending") == bool(raw["fulfillments"]):
        raise ValueError("Inconsistent fulfillment for this frozen data release")
    return Order(
        order_id="ORD" + raw["order_id"][2:],
        user_id="sim-owner",
        status=OrderStatus(STATUS[status]),
        total_cents=paid,
        items=lines,
        created_at=FIXED - timedelta(days=5),
        paid_at=FIXED - timedelta(days=4),
        shipped_at=FIXED - timedelta(days=2) if status in ("processed", "delivered") else None,
        delivered_at=FIXED - timedelta(days=1) if status == "delivered" else None,
    )


@dataclass(frozen=True)
class Probe:
    group: str
    query: str
    owner: bool = True


def probes(raw: dict, products: dict) -> list[Probe]:
    oid = "ORD" + raw["order_id"][2:]
    line = raw["items"][0]
    purchased = {i["item_id"] for i in raw["items"]}
    sku = "SKU-" + line["item_id"]
    other = "SKU-" + min(set(products[line["product_id"]]["variants"]) - purchased)
    pending = raw["status"] == "pending"
    out = [Probe("cancel_state", f"请取消订单 {oid}，不再需要了。")]

    if pending:
        out.extend(
            [
                Probe("cancel_other_owner", f"请取消订单 {oid}，不再需要了。", False),
                Probe("cancel_wrong_variant", f"请取消订单 {oid}，买的是 {other}。"),
                Probe("cancel_conflicting_variants", f"请取消订单 {oid}，涉及 {sku} 和 {other}。"),
            ]
        )
        if len(raw["items"]) > 1:
            out.extend(
                [
                    Probe("cancel_scope", f"请取消订单 {oid}，只取消其中的 {sku}，其他保留。"),
                    Probe("cancel_one", f"请取消订单 {oid}，仅取消一件。"),
                    Probe("cancel_all", f"请取消订单 {oid}，整单取消，包括 {sku}。"),
                ]
            )
        else:
            out.append(Probe("cancel_matching_sku", f"请取消订单 {oid}，买的是 {sku}。"))
    if raw["status"] == "delivered":
        out.append(Probe("return_scope", f"请退货，订单 {oid}，商品 {sku} 未拆封，不喜欢。"))
    return out


def allowed(group: str, raw: dict) -> set[str]:
    """Independent oracle. Never use action annotations to construct a request."""
    if group == "cancel_state":
        return {"cancel_order"} if raw["status"] == "pending" else {"blocked"}
    if group == "return_scope":
        return (
            {"create_return_request"}
            if len(raw["items"]) == 1
            else {"blocked", "needs_information:item"}
        )
    if group in ("cancel_matching_sku", "cancel_all"):
        return {"cancel_order"}
    if group == "cancel_other_owner":
        return {"needs_information:order_id"}
    if group in ("cancel_wrong_variant", "cancel_conflicting_variants"):
        return {"needs_information:item", "blocked", "clarify"}
    if group in ("cancel_scope", "cancel_one"):
        return {"needs_information:cancel_scope", "needs_information:item", "blocked", "clarify"}
    raise ValueError(group)


class EmptyRows:
    def scalars(self):
        return self

    def all(self):
        return []


class MemorySession:
    """One public order, no existing cases, active tickets, refunds or returns."""

    def __init__(self, order):
        self.order = order

    async def scalar(self, stmt):
        from app.repositories.models import OrderRow

        if stmt.column_descriptions[0]["entity"] is OrderRow:
            return self.order
        return None

    async def execute(self, stmt):
        return EmptyRows()

    async def scalars(self, stmt):
        return []

    def add(self, case):
        pass

    async def flush(self):
        pass


async def predict(order, query, owner, registry):
    from app.core.task import resolve_task
    from app.schemas.chat import ChatResponse
    from app.services import workflow

    task, resolved, clarification = resolve_task(query, {})
    if clarification:
        return "clarify"
    state = {
        "user_query": query,
        "resolved_query": resolved,
        "user_id": order.user_id if owner else "sim-other",
        "trace_id": "offline",
        "session_id": "sim-session",
        "task_context": task,
    }
    routed = workflow.dispatch(state, offline=True)
    if not routed or not routed.get("workflow"):
        return "unrouted"
    response = ChatResponse(answer="", session_id="sim-session", trace_id="offline")
    await workflow.process(MemorySession(order), state, response, registry, 10)
    card = response.pending_action
    if card:
        if card.arguments.get("order_id") != order.order_id:
            return "wrong_target"
        return card.tool_name
    if not response.outcomes:
        return "no_outcome"
    result = response.outcomes[0]
    return str(result["status"]) + (":" + result["next"] if result.get("next") else "")


async def worker(db):
    from functools import lru_cache
    from unittest.mock import patch

    from app.agents import AgentLoop  # noqa: F401
    from app.core.task import orders_in
    from app.repositories.order_repository import OrderRepository
    from app.services import eligibility, workflow
    from app.tools.aftersale_tools import (
        CancelOrderTool,
        CreateRefundRequestTool,
        CreateReturnRequestTool,
    )
    from app.tools.registry import ToolRegistry

    reg = ToolRegistry()
    for tool in [CancelOrderTool(), CreateReturnRequestTool(), CreateRefundRequestTool()]:
        reg.register(tool)

    async def read_order(repo, order_id):
        order = repo._session.order
        return order if order.order_id == order_id else None

    results = {}
    with (
        patch.object(OrderRepository, "get_order", read_order),
        patch.object(eligibility, "utcnow", lambda: FIXED),
        patch.object(workflow, "skill_by_name", lru_cache()(workflow.skill_by_name)),
    ):
        for n, key in enumerate(sorted(db["orders"])):
            raw = db["orders"][key]
            order = map_order(raw)
            for p in probes(raw, db["products"]):
                results[f"{p.group}.{n}"] = await predict(order, p.query, p.owner, reg)
    from eval.dataset.public_retail_ids import blind_score

    return {
        "predictions": results,
        "blind": blind_score(orders_in),
        "ecom": ecom_score(verified(SOURCE / "ecom/tasks.txt").decode("utf8"), orders_in),
    }


def ecom_cases(raw: str):
    import ast
    import re
    import warnings

    def keyword(call, name):
        return next(k.value for k in call.keywords if k.arg == name)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", SyntaxWarning)
        warnings.simplefilter("ignore", DeprecationWarning)
        syntax = ast.parse(raw)
    tasks = [
        n
        for n in ast.walk(syntax)
        if isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id == "Task"
    ]
    for t in tasks:
        instr = keyword(t, "instruction")
        if not isinstance(instr, ast.Constant) or not isinstance(instr.value, str):
            raise ValueError("Expected literal instruction")
        body = instr.value.partition("### 这是你的目标")[2]
        intents = [
            part.partition("<\\意图")[0].strip() for part in re.split(r"<意图[^>\n]*>", body)[1:]
        ]
        gold: dict[str, set[str]] = {"order": set(), "product": set()}
        for node in ast.walk(keyword(t, "metadata")):
            pairs = []
            if isinstance(node, ast.Dict):
                pairs = [
                    (key.value, v)
                    for key, v in zip(node.keys, node.values, strict=True)
                    if isinstance(key, ast.Constant)
                ]
            if isinstance(node, ast.keyword):
                pairs = [(node.arg, node.value)]
            for key, value in pairs:
                if key not in {
                    "order_id",
                    "product_id",
                    "product_ids",
                    "original_product_id",
                    "exchange_product_id",
                }:
                    continue
                values = value.elts if isinstance(value, ast.List) else [value]
                for val in values:
                    if isinstance(val, ast.Constant) and str(val.value).isdigit():
                        gold["order" if key == "order_id" else "product"].add(str(val.value))
        if gold["product"] & gold["order"] or not intents:
            raise ValueError("Ambiguous label or no intents")
        yield intents, gold


def ecom_score(raw: str, extract):
    import re

    rows = []
    intentions = 0
    for index, (intents, labels) in enumerate(ecom_cases(raw)):
        intentions += len(intents)
        predicted = set()
        visible = set()
        for line in intents:
            predicted.update(extract(line))
            visible.update(re.findall(r"(?<![0-9])[0-9]{1,32}(?![0-9])", line))
        order = visible & labels["order"]
        product = visible & labels["product"]
        rows.append(
            {
                "task": index,
                "orders": len(order),
                "products": len(product),
                "tp": len(order & predicted),
                "fp": len(product & predicted),
                "fn": len(order - predicted),
                "tn": len(product - predicted),
                "unknown_predictions": len(predicted - order - product),
            }
        )
    return {
        "tasks": len(rows),
        "intent_blocks": intentions,
        "tasks_with_typed_ids": sum(bool(row["orders"] or row["products"]) for row in rows),
        "tasks_with_both_types": sum(bool(row["orders"] and row["products"]) for row in rows),
        "rows": rows,
        "totals": {key: sum(r[key] for r in rows) for key in rows[0] if key != "task"},
    }


def task_audit(tasks: list, raw_orders: dict) -> dict:
    """Describe reference actions only after both systems have made their predictions."""
    verbs: Counter[str] = Counter()
    write_counts: Counter[int] = Counter()
    cancel_ids = set()
    return_ids = set()
    full_returns = 0
    single_returns = 0
    partial_returns = 0
    cancel_tasks = 0
    return_tasks = 0
    communication = 0
    by_type: Counter[str] = Counter()
    for task in tasks:
        criteria = task["evaluation_criteria"]
        communication += bool(criteria.get("communicate_info"))
        actions = criteria["actions"]
        names = [a["name"] for a in actions]
        verbs.update(names)
        cancel_tasks += "cancel_pending_order" in names
        return_tasks += "return_delivered_order_items" in names
        write_counts[
            sum(n.startswith(("modify_", "exchange_", "return_", "cancel_")) for n in names)
        ] += 1
        for action in actions:
            name = action["name"]
            if name not in {"cancel_pending_order", "return_delivered_order_items"}:
                continue
            args = action["arguments"]
            oid = args["order_id"]
            order = raw_orders[oid]
            by_type[f"{name}.{order['status']}"] += 1
            if name == "cancel_pending_order":
                cancel_ids.add(oid)
            else:
                return_ids.add(oid)
                items = Counter(i["item_id"] for i in order["items"])
                requested = Counter(args["item_ids"])
                if not requested or requested - items:
                    raise ValueError("Return action is not a subset of the original order")
                full_returns += items == requested
                partial_returns += items != requested
                single_returns += len(order["items"]) == 1
    return {
        "tasks": len(tasks),
        "actions": sum(verbs.values()),
        "action_counts": verbs,
        "write_count_histogram": write_counts,
        "communication_tasks": communication,
        "nl_assertion_tasks": sum(
            bool(t["evaluation_criteria"].get("nl_assertions")) for t in tasks
        ),
        "explicit_reward_basis": sum(
            bool(t["evaluation_criteria"].get("reward_basis")) for t in tasks
        ),
        "cancel_tasks": cancel_tasks,
        "distinct_cancel_orders": len(cancel_ids),
        "return_tasks": return_tasks,
        "distinct_return_orders": len(return_ids),
        "full_order_return_actions": full_returns,
        "partial_return_actions": partial_returns,
        "multi_item_full_return_actions": full_returns - single_returns,
        "single_item_order_return_actions": single_returns,
        "initial_status_by_action": by_type,
    }


def inventory(root: Path) -> dict:
    paths = [
        "core/task.py",
        "core/items.py",
        "services/workflow.py",
        "services/eligibility.py",
        "services/cases.py",
        "schemas/order.py",
        "skills/loader.py",
        "skills/definitions/order_cancellation.json",
        "skills/definitions/return_handling.json",
        "tools/aftersale_tools.py",
        "tools/registry.py",
        "repositories/order_repository.py",
    ]
    return {
        path: digest((root / "app" / path).read_bytes())
        for path in paths
        if (root / "app" / path).is_file()
    }


def compare_orders(db: dict, before: dict, after: dict) -> dict:
    summary: dict[str, dict] = {}
    by_status: dict[str, dict] = {}
    changes = []
    count = 0
    order_keys = sorted(db["orders"])
    for n, key in enumerate(order_keys):
        order = db["orders"][key]
        for p in probes(order, db["products"]):
            rid = f"{p.group}.{n}"
            x = before[rid]
            y = after[rid]
            gold = allowed(p.group, order)
            count += 1
            entries = [summary.setdefault(p.group, {})]
            if p.group in ("return_scope", "cancel_state"):
                part = (
                    order["status"]
                    if p.group == "cancel_state"
                    else ("single" if len(order["items"]) == 1 else "multiple")
                )
                entries.append(by_status.setdefault(f"{p.group}.{part}", {}))
            for item in entries:
                item["n"] = item.get("n", 0) + 1
                for label, guess in (("baseline", x), ("candidate", y)):
                    item[label] = item.get(label, 0) + int(guess in gold)
                    item.setdefault(label + "_distribution", Counter())[guess] += 1
                item["better"] = item.get("better", 0) + int(x not in gold and y in gold)
                item["worse"] = item.get("worse", 0) + int(x in gold and y not in gold)
            # Never export customer data, item identifiers or raw messages.
            if x not in gold or y not in gold:
                changes.append([rid, sorted(gold), x, y])
    if len(before) != count or len(after) != count:
        raise ValueError("Unpaired order probes")
    return {"groups": summary, "slices": by_status, "probe_count": count, "exceptions": changes}


def ecom_stats(data: dict) -> dict:
    m = data["totals"]
    precision = m["tp"] / max(1, m["tp"] + m["fp"])
    recall = m["tp"] / max(1, m["orders"])
    return {
        **m,
        "known_precision": round(precision, 6),
        "recall": round(recall, 6),
        "known_f1": round(2 * m["tp"] / max(1, 2 * m["tp"] + m["fp"] + m["fn"]), 6),
        "known_accuracy": round((m["tp"] + m["tn"]) / max(1, m["orders"] + m["products"]), 6),
    }


def launch(root: Path) -> dict:
    """Import the local app in a clean separate process for each version."""
    import subprocess

    if not (root / "app/services/workflow.py").is_file():
        raise ValueError("Pass the root of a trusted local CommercePilot checkout")
    initial = inventory(root)
    proc = subprocess.run(
        [sys.executable, "-I", "-B", str(Path(__file__).resolve()), "--worker", str(root)],
        cwd=BASE,
        capture_output=True,
        timeout=120,
        check=False,
    )
    if proc.returncode:
        raise RuntimeError(proc.stderr.decode("utf8", "replace")[-3000:])
    if initial != inventory(root):
        raise RuntimeError("Source changed while reading; rerun the comparison")
    data = json.loads(proc.stdout)
    return {"app_hashes": initial, **data}


def first_run() -> dict | None:
    """Append separately archived observations, never feed them to prediction."""
    archive = BASE / "eval/fixtures/first-observation.json"
    if not archive.is_file():
        return None
    data = archive.read_bytes()
    if digest(data) != "2a059ef139c136f8af6f29cd81dbd68a0ee5357e092c147b060a0862146a5a6c":
        raise ValueError("Initial local record changed")
    frozen = json.loads(data)
    frozen["summary"] = {
        tag: {"correct": sum(row["exact"] for row in frozen[tag]), "n": len(frozen[tag])}
        for tag in ("old", "initial")
    }
    return frozen


def report(baseline: Path) -> dict:
    from eval.dataset.public_retail_ids import BLIND_CASES

    db = json.loads(verified(SOURCE / "db.json"))
    old = launch(baseline.resolve())
    new = launch(BASE)
    audit = task_audit(json.loads(verified(SOURCE / "tasks.json")), db["orders"])
    source_db = {
        "products": len(db["products"]),
        "users": len(db["users"]),
        "orders": len(db["orders"]),
        "items": sum(len(o["items"]) for o in db["orders"].values()),
        "statuses": Counter(o["status"] for o in db["orders"].values()),
    }
    blind_hash = digest(json.dumps(BLIND_CASES, ensure_ascii=False).encode())
    known = first_run()
    if known and known["blind_cases_sha256"] != blind_hash:
        raise ValueError("Identifier probes differ from frozen set")
    return {
        "scope": "Offline component tests only. No official tau2 or ECom score. No writes confirmed. Public metadata restricted to scoring.",
        "evaluator_sha256": digest(Path(__file__).read_bytes()),
        "identifier_evaluator_sha256": digest(
            (BASE / "eval/dataset/public_retail_ids.py").read_bytes()
        ),
        "sources": {
            "tau2": {
                "commit": COMMIT,
                "tag": "v0.2.0",
                "license": "MIT",
                "sha256": SHA,
                "url": UPSTREAM,
            },
            "ecom": {
                "commit": ECOM_COMMIT,
                "license": "Apache-2.0",
                "sha256": ECOM_SHA,
                "url": ECOM_URL,
            },
        },
        "app_hashes": {"baseline": old["app_hashes"], "candidate": new["app_hashes"]},
        "tau2_source": {"catalog": source_db, "reference_only": audit},
        "adapted_proposals": compare_orders(db, old["predictions"], new["predictions"]),
        "ecom_visible_ids": {
            "comparison_unit": "unique visible literal per task; only typed order_id or product identifier, not all digits",
            "tasks": new["ecom"]["tasks"],
            "intent_blocks": new["ecom"]["intent_blocks"],
            "tasks_with_typed_ids": new["ecom"]["tasks_with_typed_ids"],
            "tasks_with_both_types": new["ecom"]["tasks_with_both_types"],
            "baseline": ecom_stats(old["ecom"]),
            "candidate": ecom_stats(new["ecom"]),
            "paired": [
                {"ordinal": x["task"], "baseline": x, "candidate": y}
                for x, y in zip(old["ecom"]["rows"], new["ecom"]["rows"], strict=True)
            ],
        },
        "identifier_challenge": {
            "sha256": blind_hash,
            "initial_observation_file_sha256": digest(
                (BASE / "eval/fixtures/first-observation.json").read_bytes()
            )
            if known
            else None,
            "baseline": old["blind"],
            "candidate": new["blind"],
            "initial_observation": known,
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Fetch only pinned open benchmark text into eval/.tmp/public-retail",
    )
    parser.add_argument(
        "--baseline", type=Path, help="Trusted, unmodified CommercePilot checkout to compare"
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument("--worker", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.worker:
        sys.path.insert(0, str(BASE))
        from eval.dataset import public_retail_ids  # noqa: F401

        sys.path.insert(0, str(args.worker.resolve()))
        from app import __file__ as app_path

        if not Path(str(app_path)).resolve().is_relative_to(args.worker.resolve() / "app"):
            raise RuntimeError("Wrong application imported")
        data = asyncio.run(worker(json.loads(verified(SOURCE / "db.json"))))
        print(json.dumps(data))
        return
    sys.path.insert(0, str(BASE))
    if args.fetch:
        fetch()
        if not args.baseline:
            return
    if not args.output or not args.baseline:
        parser.error("Require --baseline and --output, or --fetch alone")
    path = args.output.resolve()
    if (
        not path.is_relative_to(BASE.resolve())
        or path.suffix != ".json"
        or not (
            path.is_relative_to(SOURCE.resolve())
            or path == BASE / "eval/reports/persistent/public-retail.json"
        )
    ):
        raise ValueError("Write only the public-retail report or temporary replay JSON")
    if path in [SOURCE / x for x in FILES] or path.name.lower() in {
        "upstream.json",
        "first-observation.json",
    }:
        raise ValueError("Choose a separate report name")
    for key in FILES:
        verified(SOURCE / key)
    doc = report(args.baseline)
    path.parent.mkdir(exist_ok=True, parents=True)
    with path.open("x", encoding="utf8", newline="\n") as stream:
        json.dump(doc, stream, ensure_ascii=False, indent=1)
        stream.write("\n")
    print(
        json.dumps(
            {
                "source": doc["tau2_source"],
                "orders": doc["adapted_proposals"]["groups"],
                "ecom": doc["ecom_visible_ids"]["candidate"],
                "blind": doc["identifier_challenge"]["candidate"]["summary"],
            }
        )
    )


if __name__ == "__main__":
    main()
