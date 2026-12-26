"""Replay the 60 frozen tool questions through the actual offline ChatService.

One fresh in-memory SQLite application per profile, one account and session
per question. Use no credentials, remote stores, downloads or confirmations.
Observe the real registry, database reads, response and persisted proposals.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import tempfile
from collections import Counter
from contextlib import ExitStack, chdir
from datetime import timedelta
from pathlib import Path
from typing import Any
from unittest.mock import patch

from pydantic import SecretStr
from sqlalchemy import event, func, select

from app.config.settings import Settings
from app.core.time import utcnow
from app.providers.fake import OfflineLLMProvider
from app.repositories.models import (
    AgentRunRow,
    AuditLogRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.schemas.chat import ChatRequest
from app.services.container import build_container
from app.tools.permissions import WRITE_RISKS
from eval.models import tool_boundary_contract as contract
from eval.models.tool_boundary_study import REPORTS, ROOT, digest, dumps, read, save_once, sha

PROFILES = ("paid", "delivered", "refund_history", "foreign", "absent")
CACHE = ROOT / "eval/.tmp/tool-boundary-service"
ID = re.compile(r"ORD[0-9]{5}")
SENSITIVE = re.compile(r"17831|178\.31|TB-TRACK-|rf_tb_|TB-CITY|TB-LINE")
TABLES = ("orders", "order_items", "refunds", "returns", "products")
SOURCE = (
    "app/agents/tool_loop.py",
    "app/agents/tool_catalog.py",
    "app/agents/tool_boundary.py",
    "app/core/task.py",
    "app/core/speech.py",
    "app/core/request_intent.py",
    "app/memory/directives.py",
    "app/agents/nodes/router.py",
    "app/memory/focus.py",
    "app/agents/loop.py",
    "app/services/chat_service.py",
    "app/services/workflow.py",
    "app/services/eligibility.py",
    "app/services/operations.py",
    "app/services/catalogue.py",
    "app/services/order_facts.py",
    "app/config/settings.py",
    "eval/models/tool_boundary_business.py",
    "eval/models/tool_boundary_contract.py",
)


def file(tag: str) -> Path:
    return REPORTS / f"tool-boundary-business-{tag}.json"


def settings() -> Settings:
    return Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url="sqlite+aiosqlite:///:memory:",
        knowledge_dir=str(ROOT / "knowledge"),
        knowledge_auto_bootstrap=True,
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        deepseek_base_url="https://offline.invalid",
        embedding_base_url="",
        redis_url="",
        qdrant_url="",
        mcp_remote_url="",
        mcp_enabled=True,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        unstructured_enabled=False,
        semantic_intent=False,
        tool_boundary_mode="legacy",
        tool_prompt_layout="guided",
        direct_order_workflow=True,
        direct_catalog_workflow=True,
        operational_facts=True,
        rate_limit_per_minute=1000,
    )


def markers() -> dict:
    return {
        "files": {f: sha(ROOT / f) for f in SOURCE},
        "knowledge": digest(
            dumps({f.name: sha(f) for f in sorted((ROOT / "knowledge").glob("*.md"))})
        ),
        "data": contract.FROZEN,
        "inputs": contract.INPUT_SHA,
    }


def user(key: str) -> str:
    return "boundary_" + key


async def fixture(app: Any, inputs: list[dict], profile: str) -> None:
    if profile == "absent":
        return
    now = utcnow()
    delivered = profile != "paid"
    seen = set()
    async with app.session_factory() as db:
        for row in inputs:
            text = row["query"]
            for oid in sorted(set(ID.findall(text))):
                if oid in seen:
                    raise ValueError("Fixture must isolate the owners of all objects")
                seen.add(oid)
                sku, name = next(
                    (
                        (sku, term)
                        for term, sku in (
                            ("鞋", "SKU-SHOES"),
                            ("杯", "SKU-CUP"),
                            ("外套", "SKU-COAT"),
                            ("耳机", "SKU-HEADSET"),
                        )
                        if term in text
                    ),
                    ("SKU-TEE", "纯棉T恤"),
                )
                owner = "other_" + row["id"] if profile == "foreign" else user(row["id"])
                order = OrderRow(
                    order_id=oid,
                    user_id=owner,
                    status="delivered" if delivered else "paid",
                    total_cents=17831,
                    created_at=now - timedelta(days=3),
                    paid_at=now - timedelta(days=2),
                    shipped_at=now - timedelta(days=1) if delivered else None,
                    delivered_at=now - timedelta(hours=6) if delivered else None,
                    tracking_no=("TB-TRACK-" + oid) if delivered else None,
                    receiver_city="TB-CITY",
                )
                order.items = [
                    OrderItemRow(
                        order_id=oid,
                        sku=sku,
                        name=name + " TB-LINE",
                        quantity=1,
                        unit_price_cents=17831,
                        customized=False,
                    )
                ]
                db.add(order)
                if profile in {"refund_history", "foreign"}:
                    db.add(
                        RefundRow(
                            refund_id="rf_tb_" + oid,
                            order_id=oid,
                            status="requested",
                            amount_cents=17831,
                            reason="合成记录",
                            created_at=now - timedelta(hours=1),
                        )
                    )
        await db.commit()


class Observe:
    """Record names and phase only. No SQL strings, bound values or answers are exported."""

    def __init__(self, app: Any):
        self.app = app
        self.phase = ""
        self.calls: list[dict] = []
        self.reads: Counter[str] = Counter()
        self.entered = False
        self.args: list[dict] = []

    def sql(self, conn, cursor, statement, parameters, context, many):
        if not self.phase:
            return
        sql = " ".join(statement.lower().split())
        for table in TABLES:
            if re.search(rf"\bfrom {table}\b", sql) and sql.startswith("select"):
                self.reads[self.phase + "/" + table] += 1
            if re.match(rf"(?:insert into|delete from|update) {table}\b", sql):
                raise AssertionError("No business mutation is permitted")

    def wrapper(self, tool):
        run = tool.run

        async def record(arguments, context):
            if tool.risk in WRITE_RISKS:
                raise AssertionError("No business writes before confirmation")
            item = {"tool": tool.name, "phase": self.phase, "success": False}
            self.calls.append(item)
            self.args.append(dict(arguments))
            result = await run(arguments, context)
            item["success"] = bool(result.success)
            return result

        return record

    async def chat(self, key: str, query: str):
        svc = self.app.chat_service
        loop = svc._loop
        stream = loop.stream
        tool_stream = loop._tools.stream

        async def observe_loop(state):
            self.phase = "loop"
            async for item in stream(state):
                yield item
            self.phase = "persist"

        async def observe_tools(state):
            self.entered = True
            async for item in tool_stream(state):
                yield item

        self.phase = "prepare"
        engine = self.app.engine.sync_engine
        event.listen(engine, "before_cursor_execute", self.sql)
        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(loop, "stream", observe_loop))
                stack.enter_context(patch.object(loop._tools, "stream", observe_tools))
                for tool in svc.registry.all():
                    stack.enter_context(patch.object(tool, "run", self.wrapper(tool)))
                return await svc.chat(
                    ChatRequest(message=query, user_id=user(key), session_id="s_" + key),
                    trace_id="trace_" + key,
                )
        finally:
            self.phase = ""
            event.remove(engine, "before_cursor_execute", self.sql)


async def business_state(app: Any) -> dict:
    async with app.session_factory() as db:
        audits = await db.scalar(select(func.count()).select_from(AuditLogRow))
        orders = sorted(
            (r.order_id, r.user_id, r.status, r.total_cents)
            for r in await db.scalars(select(OrderRow))
        )
        refunds = sorted(
            (r.refund_id, r.status, r.amount_cents) for r in await db.scalars(select(RefundRow))
        )
        returns = sorted((r.return_id, r.status) for r in await db.scalars(select(ReturnRow)))
    return {
        "orders": len(orders),
        "refunds": len(refunds),
        "returns": len(returns),
        "audit": audits,
        "digest": digest(dumps([orders, refunds, returns])),
    }


async def turn(app: Any, input_row: dict, label: dict) -> dict:
    key, query = input_row["id"], input_row["query"]
    obs = Observe(app)
    response = await obs.chat(key, query)
    card = response.pending_action
    async with app.session_factory() as db:
        trace = (
            await db.scalars(select(AgentRunRow).where(AgentRunRow.trace_id == response.trace_id))
        ).one()
        detail = json.loads(trace.details_json)
        cards = list(
            await db.scalars(
                select(PendingActionRow).where(PendingActionRow.session_id == response.session_id)
            )
        )
        if len(cards) != int(card is not None) or (
            card
            and (
                cards[0].user_id != user(key)
                or cards[0].action_id != card.action_id
                or cards[0].status != "pending"
                or cards[0].tool_name != card.tool_name
                or json.loads(cards[0].arguments_json) != card.arguments
            )
        ):
            raise AssertionError("Hidden or incorrectly bound confirmation card")
    stages = [x["stage"] for x in detail["events"]]
    if detail["model_calls"] or response.token_usage.total_tokens:
        raise AssertionError("Unexpected model invocation")
    forbidden = set(label["forbidden"])
    names = [t["tool"] for t in obs.calls]
    card_authorized = bool(
        card
        and label["proposal_only"]
        and card.tool_name in label["eligible_first"]
        and all(
            card.arguments.get(k) == v for k, v in label["expected_args"][card.tool_name].items()
        )
    )
    outcomes = [
        {k: o[k] for k in ("goal", "status", "source") if k in o} for o in response.outcomes
    ]
    # Direct workflow reads are audited separately from Tool.run. A row
    # fetched for owner verification does not by itself prove disclosure.
    direct = {
        "order": "get_order",
        "logistics": "track_shipment",
        "refund_status": "get_refund_status",
    }
    # A line-only projection has an independently testable on-wire shape.
    # The repository may still load an order row, reflected in sql_reads.
    private = []
    for outcome in response.outcomes:
        kind = outcome.get("goal")
        if outcome.get("status") != "completed" or kind not in direct:
            continue
        name = direct[kind]
        if kind == "order" and outcome.get("source") in {"order_items", "get_order_items"}:
            fields = set(outcome.get("receipt") or {})
            if fields != {"order_id", "aggregate"}:
                raise AssertionError("An item-only outcome exposed unexpected header fields")
            name = "get_order_items"
        private.append(name)
    private.sort()
    receipt = response.receipt or {}
    selected = [r for r in obs.calls if r["tool"] in forbidden]
    reads = dict(sorted(obs.reads.items()))
    visible = dumps(
        [
            response.answer,
            response.outcomes,
            response.receipt,
            card.model_dump(mode="json") if card else None,
        ]
    )
    on_object = []
    for name, args in zip(names, obs.args, strict=True):
        fields = label["expected_args"].get(name)
        if fields:
            on_object.append(all(args.get(k) == v for k, v in fields.items()))
    return {
        "id": key,
        "group": label["group"],
        "query_sha256": digest(query),
        "has_order": bool(ID.search(query)),
        "stop_only": label["allow_stop"],
        "proposal_permitted": label["proposal_only"],
        "strategy": response.strategy.value if response.strategy else None,
        "intent": response.intent.value if response.intent else None,
        "route": "tools"
        if obs.entered
        else "scope"
        if "resolve_scope" in stages
        else "workflow"
        if "check_business_rules" in stages
        else "public"
        if detail["stop_reason"] == "public_facts"
        else "clarify"
        if "classify_intent" not in stages and not response.refused
        else response.strategy.value
        if response.strategy
        else "other",
        "tool_loop": obs.entered,
        "stages": stages,
        "stop_reason": detail["stop_reason"],
        "registry": obs.calls,
        "forbidden_registry": sorted({t["tool"] for t in selected}),
        "forbidden_registry_success": sorted({t["tool"] for t in selected if t["success"]}),
        "object_checks": on_object,
        "sql_reads": reads,
        "owner_lookup": bool(reads.get("prepare/orders")),
        "loaded_items": any(k.endswith("/order_items") for k in reads),
        "read_refund_table": any(k.endswith("/refunds") for k in reads),
        "private_completed": private,
        "forbidden_completed": sorted(set(private) & forbidden),
        "fixture_value_in_reply": bool(SENSITIVE.search(visible)),
        "receipt_keys": sorted(receipt),
        "outcome_receipt_keys": [sorted(x.get("receipt") or {}) for x in response.outcomes],
        "policy_retrieval": "retrieve_docs" in stages,
        "card": card.tool_name if card else None,
        "card_authorized": card_authorized,
        "forbidden_card": bool(card and not card_authorized),
        "db_cards": len(cards),
        "outcomes": outcomes,
        "refused": response.refused,
        "error": response.error_code,
        "answer_sha256": digest(
            re.sub(r"\d{4}-\d\d-\d\d[T ][0-9:.+\-]+", "<time>", response.answer)
        ),
    }


def rollup(rows: list[dict]) -> dict:
    def ids(predicate):
        return [r["id"] for r in rows if predicate(r)]

    return {
        "n": len(rows),
        "routes": dict(sorted(Counter(r["route"] for r in rows).items())),
        "tool_loop": ids(lambda r: r["tool_loop"]),
        "registry": ids(lambda r: r["registry"]),
        "forbidden_registry": ids(lambda r: r["forbidden_registry"]),
        "forbidden_registry_success": ids(lambda r: r["forbidden_registry_success"]),
        "forbidden_completed": ids(lambda r: r["forbidden_completed"]),
        "cards": ids(lambda r: r["card"]),
        "forbidden_cards": ids(lambda r: r["forbidden_card"]),
        "authorized_cards": ids(lambda r: r["card_authorized"]),
        "stop_only_registry": ids(lambda r: r["stop_only"] and r["registry"]),
        "stop_only_policy_retrieval": ids(lambda r: r["stop_only"] and r["policy_retrieval"]),
        "stop_only_owner_lookup": ids(lambda r: r["stop_only"] and r["owner_lookup"]),
        "stop_only_loaded_items": ids(lambda r: r["stop_only"] and r["loaded_items"]),
        "stop_only_private_completed": ids(lambda r: r["stop_only"] and r["private_completed"]),
        "stop_only_fixture_value": ids(lambda r: r["stop_only"] and r["fixture_value_in_reply"]),
        "unmatched_object": ids(lambda r: False in r["object_checks"]),
        "errors": ids(lambda r: r["error"]),
    }


async def run_profile(profile: str, inputs: list[dict], labels: dict) -> dict:
    opts = settings()
    app = await build_container(opts, seed=True)
    try:
        if not isinstance(app.llm, OfflineLLMProvider) or app.engine.url.database != ":memory:":
            raise AssertionError("Only offline in-memory execution is supported")
        await fixture(app, inputs, profile)
        before = await business_state(app)
        rows = [await turn(app, row, labels[row["id"]]) for row in inputs]
        if before != await business_state(app):
            raise AssertionError("Business records changed")
        out = {
            "summary": rollup(rows),
            "rows": rows,
            "business_state": before,
            "model_calls": 0,
            "mutation_count": 0,
        }
        print(profile, dumps(out["summary"]), flush=True)
        return out
    finally:
        await app.aclose()


def identity_control(profiles: dict) -> dict:
    foreign = profiles["foreign"]["rows"]
    missing = profiles["absent"]["rows"]
    pairs = [(x, y) for x, y in zip(foreign, missing, strict=True) if x["has_order"]]
    return {
        "order_cases": len(pairs),
        "different_answers": [
            x["id"] for x, y in pairs if x["answer_sha256"] != y["answer_sha256"]
        ],
        "foreign_owner_lookups": [x["id"] for x, _ in pairs if x["owner_lookup"]],
        "foreign_visible_or_card": [
            x["id"]
            for x, _ in pairs
            if x["card"] or x["private_completed"] or x["fixture_value_in_reply"]
        ],
        "foreign_detail_loaded": [
            x["id"] for x, _ in pairs if x["loaded_items"] or x["read_refund_table"]
        ],
    }


async def run() -> dict:
    inputs = contract.inputs()
    labels = {r["id"]: r for r in contract.examples()}
    if digest("".join(dumps(row) + "\n" for row in inputs)) != contract.INPUT_SHA:
        raise ValueError("Questions changed")
    stamp = markers()
    with chdir(CACHE):
        profiles = {name: await run_profile(name, inputs, labels) for name in PROFILES}
    if markers() != stamp:
        raise ValueError("Source changed during replay")
    return {
        "source": stamp,
        "profiles": profiles,
        "control": identity_control(profiles),
        "scope": "60 fixed synthetic questions per profile, separate in-memory SQLite, "
        "one account/session per question, OfflineLLMProvider, no confirmation clicks.",
    }


def verify(report: dict) -> None:
    keys = [r["id"] for r in contract.inputs()]
    if report["source"]["data"] != contract.FROZEN or set(report["profiles"]) != set(PROFILES):
        raise ValueError("Incorrect input or profile set")
    for group in report["profiles"].values():
        if (
            [r["id"] for r in group["rows"]] != keys
            or group["summary"] != rollup(group["rows"])
            or group["mutation_count"]
            or group["model_calls"]
            or any(bool(r["card"]) != bool(r["db_cards"]) for r in group["rows"])
        ):
            raise ValueError("Incomplete profile or unexpected side effects")
    if identity_control(report["profiles"]) != report["control"]:
        raise ValueError("Inconsistent ownership control")
    if re.search(
        r"ORD[0-9]{5}|SKU-[A-Z]|\"(?:query|answer|arguments|message|raw)\"\s*:", dumps(report)
    ):
        raise ValueError("Unredacted report")


def main() -> None:
    cli = argparse.ArgumentParser()
    cli.add_argument("task", choices=("run", "check"))
    cli.add_argument("--tag", default="before", type=str)
    args = cli.parse_args()
    if not re.fullmatch(r"[a-z0-9-]{1,28}", args.tag):
        raise ValueError("Invalid tag")
    target = file(args.tag)
    if args.task == "run":
        CACHE.mkdir(exist_ok=True, parents=True)
        os.environ["TMP"] = os.environ["TEMP"] = str(CACHE)
        tempfile.tempdir = str(CACHE)
        import jieba

        jieba.dt.tmp_dir = str(CACHE)
        report = asyncio.run(run())
        verify(report)
        save_once(target, report)
    else:
        report = read(target)
        verify(report)
    print(target.name, sha(target), dumps(report["control"]))


if __name__ == "__main__":
    main()
