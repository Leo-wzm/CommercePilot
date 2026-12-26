"""Order-line return transactions on a fresh SQLite schema. No user DB, remote API or LLM."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sys
import tempfile
import uuid
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from eval.fixture_store import report_folder

ROOT = Path(__file__).resolve().parents[2]
TEMP = ROOT / "eval/.tmp/line-study"
FIXTURES = ROOT / "eval/dataset/line_cases.jsonl"
CHALLENGE_SHA = "4ebad74aa5d9afde807c4eac9a110484703f3850e5d60439f88f8c7f3bc71a74"
FIRST_SHA = "91504ea6930a52d9604c50a05b20a59d3ee8f95eba3c2d217dfe74801bc179e2"
HOLDOUT_SHA = "11a79660b5ee94b9c1c62ff73bd5957713f815a96118ae5f2b221d7844eb99a9"
PRE_SHA = "0f3372dad25e5a6c5c1e14c17b77218885206243a501ddd691fedc97555c20a7"
USER = "sim_client"
URL = "sqlite+aiosqlite:///:memory:"
OID = "ORD67122"
OTHER = "ORD60123"
TOOL = "create_return_request"
REJECT = {"quantity_change", "price_change", "wrong_session"}


def sha(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def source(root: Path) -> dict[str, str]:
    return {
        p.relative_to(root).as_posix(): sha(p.read_bytes())
        for p in sorted((root / "app").rglob("*"))
        if p.is_file() and p.suffix in {".py", ".md", ".json", ".yaml", ".yml"}
    }


def src_hash(root: Path) -> str:
    manifest = source(root)
    if "app/services/chat_service.py" not in manifest:
        raise ValueError("Not a local CommercePilot checkout")
    return sha(json.dumps(manifest, sort_keys=True).encode())


@dataclass(frozen=True)
class Line:
    sku: str
    name: str
    cents: int
    quantity: int = 1
    customized: bool = False


@dataclass(frozen=True)
class Probe:
    key: str
    group: str
    text: str
    lines: tuple[Line, ...]
    wanted: tuple[int, int] | None
    order: str = OID
    fixture: str = ""
    step: str = "normal"

    @property
    def expected_card(self):
        return self.wanted is not None

    @property
    def expected_write(self):
        return self.expected_card and self.step not in REJECT

    def validate(self):
        if self.wanted:
            number, qty = self.wanted
            if not (1 <= number <= len(self.lines) and 1 <= qty <= self.lines[number - 1].quantity):
                raise ValueError("Incorrect return label")
            if sum(line.sku == self.lines[number - 1].sku for line in self.lines) != 1:
                raise ValueError("Cannot authorize ambiguous SKU")


def local_cases(holdout: bool = False) -> list[Probe]:
    path = FIXTURES.with_name("line_holdout.jsonl") if holdout else FIXTURES
    data = path.read_text("utf8")
    if sha(data.replace("\n", "\r\n").encode()) != (HOLDOUT_SHA if holdout else CHALLENGE_SHA):
        raise ValueError("Challenge set changed")
    red = Line("SKU-7101", "纯棉T恤 红色 M", 4990, 3)
    blue = Line("SKU-7102", "纯棉T恤 蓝色 M", 5299)
    custom = Line("SKU-7231", "定制马克杯", 13300, customized=True)
    shoe = Line("SKU-7103", "跑鞋", 12620)
    pair = (red, blue)
    items = {
        "pair": pair,
        "foreign": pair,
        "expired": pair,
        "unshipped": pair,
        "one": (blue,),
        "many": (red,),
        "duplicate": (blue, red, blue),
        "mixed": (custom, blue, shoe),
    }
    rows = []
    for line in data.splitlines():
        raw = json.loads(line)
        target = raw["want"]
        want = None
        if target:
            ix, qty = target.split("x")
            want = (int(ix), int(qty))
        p = Probe(
            raw["id"],
            raw["group"],
            raw["text"],
            items[raw["fixture"]],
            want,
            fixture=raw["fixture"],
            step=raw["step"],
        )
        p.validate()
        rows.append(p)
    if len({p.key for p in rows}) != len(rows):
        raise ValueError("Duplicate case")
    return rows


def public_cases(db):
    """One request for every visible SKU in every delivered order, independent of task labels."""
    from eval.retail.public_retail import cents

    rows = []
    index = {}
    for oid, order in sorted(db["orders"].items()):
        if order["status"] != "delivered":
            continue
        fields = tuple(
            Line("SKU-" + i["item_id"], i["name"], cents(i["price"])) for i in order["items"]
        )
        paid = sum(
            cents(a["amount"])
            for a in order["payment_history"]
            if a["transaction_type"] == "payment"
        )
        if paid != sum(i.cents for i in fields) or not oid.startswith("#W"):
            raise ValueError("Inconsistent release")
        mapped = "ORD" + oid[2:]
        counts = Counter(i.sku for i in fields)
        for ix, item in enumerate(fields, 1):
            identity = (oid, item.sku[4:])
            if identity in index:
                continue
            key = f"p{len(rows)+1:04d}"
            index[identity] = key
            group = (
                "public_ambiguous"
                if counts[item.sku] > 1
                else ("public_single" if len(fields) == 1 else "public_multiple")
            )
            row = Probe(
                key,
                group,
                f"我买错了，申请退货 {mapped} 的 {item.sku}，未拆封。",
                fields,
                (ix, 1) if counts[item.sku] == 1 else None,
                mapped,
            )
            row.validate()
            rows.append(row)
    return rows, index


def reference_audit(tasks, index, results):
    """Project scores onto the compatible reference subset only AFTER executing every SKU."""
    linked = []
    multi = 0
    for task in tasks:
        for action in task["evaluation_criteria"]["actions"]:
            if action["name"] != "return_delivered_order_items":
                continue
            args = action["arguments"]
            if len(args["item_ids"]) != 1:
                multi += 1
                continue
            oid = args["order_id"]
            key = index[oid, args["item_ids"][0]]
            if results[key]["group"] == "public_ambiguous":
                raise ValueError("Ambiguous action requires an additional incompatibility group")
            linked.append(key)
    return {
        "multi_sku_out_of_contract": multi,
        "mapped_actions": len(linked),
        "distinct_targets": len(set(linked)),
        "actions_with_passing_target": sum(results[key]["pass"] for key in linked),
        "distinct_passing_targets": sum(results[key]["pass"] for key in set(linked)),
        "one_line_actions": sum(results[key]["group"] == "public_single" for key in linked),
        "linked_ordinals": linked,
    }


@asynccontextmanager
async def isolated() -> AsyncIterator[Any]:
    from app.config.settings import Settings
    from app.services.container import build_container

    TEMP.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="store-") as folder:
        docs = Path(folder) / "knowledge"
        docs.mkdir()
        for name in ["return_policy.md", "return_custom.md", "return_electronics.md"]:
            (docs / name).write_bytes((ROOT / "knowledge" / name).read_bytes())
        kwargs: dict[str, Any] = dict(
            _env_file=None,
            app_env="testing",
            database_url=URL,
            redis_url="",
            qdrant_url="",
            deepseek_api_key="",
            embedding_api_key="",
            knowledge_dir=str(docs),
            knowledge_auto_bootstrap=True,
            unstructured_enabled=False,
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            rate_limit_per_minute=100000,
            mcp_enabled=False,
            mcp_remote_url="",
        )
        settings = Settings(**kwargs)
        if (
            settings.database_url != URL
            or settings.llm_configured
            or settings.embedding_configured
            or settings.redis_url
            or settings.qdrant_url
        ):
            raise RuntimeError("Expected strictly offline settings")
        app = await build_container(settings, seed=False)
        try:
            yield app
        finally:
            await app.aclose()


def row_id(n: int) -> int:
    # Never conflate a display position with a database primary key.
    return 45 + 17 * n


async def seed(app, p):
    from app.core.time import utcnow
    from app.repositories.models import Base, OrderItemRow, OrderRow

    if (
        app.settings.app_env != "testing"
        or app.settings.database_url != URL
        or str(app.engine.url) != URL
    ):
        raise RuntimeError("Only this benchmark's in-memory SQLite store can be reset")
    async with app.session_factory() as db:
        for table in reversed(Base.metadata.sorted_tables):
            if not table.name.startswith("knowledge"):
                await db.execute(delete(table))
        now = utcnow()
        age = 9 if p.fixture == "expired" else 1
        paid_only = p.fixture == "unshipped"
        for oid, who, lines in [
            (p.order, "someone_else" if p.fixture == "foreign" else USER, p.lines),
            (OTHER, USER, (Line("SKU-7999", "跑鞋", 12890),)),
        ]:
            db.add(
                OrderRow(
                    order_id=oid,
                    user_id=who,
                    status="paid" if paid_only else "delivered",
                    total_cents=sum(i.cents * i.quantity for i in lines),
                    created_at=now - timedelta(days=age + 4),
                    paid_at=now - timedelta(days=age + 3),
                    shipped_at=None if paid_only else now - timedelta(days=age + 2),
                    delivered_at=None if paid_only else now - timedelta(days=age),
                    items=[
                        OrderItemRow(
                            id=row_id(n) if oid == p.order else 5000,
                            order_id=oid,
                            sku=i.sku,
                            name=i.name,
                            quantity=i.quantity,
                            unit_price_cents=i.cents,
                            customized=i.customized,
                        )
                        for n, i in enumerate(lines, 1)
                    ],
                )
            )
        await db.commit()


async def snapshot(app):
    from app.repositories.models import AuditLogRow, OrderItemRow, OrderRow, RefundRow, ReturnRow

    async with app.session_factory() as db:

        async def all_rows(table):
            rows = (await db.execute(select(table.__table__))).all()
            return sorted(tuple(row) for row in rows)

        orders = (await all_rows(OrderRow), await all_rows(OrderItemRow))
        refunds = await all_rows(RefundRow)
        audits = list(
            await db.scalars(
                select(AuditLogRow.action)
                .where(AuditLogRow.action.in_(["create_return", "create_refund", "cancel_order"]))
                .order_by(AuditLogRow.id)
            )
        )
        returns = {
            r.return_id: (
                r.order_id,
                r.item_id,
                r.quantity,
                r.status,
                r.action_id,
                r.case_id,
                r.reason,
            )
            for r in await db.scalars(select(ReturnRow))
        }
    return {"orders": orders, "refunds": refunds, "returns": returns, "audits": audits}


async def ask(app, text, sid, action=None):
    from app.schemas.chat import ChatRequest

    req = ChatRequest(user_id=USER, session_id=sid, message=text, confirm_action_id=action)
    return await app.chat_service.chat(req, trace_id="line_" + uuid.uuid4().hex)


async def confirm(app, sid, card):
    from app.core.exceptions import InvalidRequestError

    try:
        result = await ask(app, "确认", sid, card.action_id)
        return result.receipt
    except InvalidRequestError:
        return None


async def alter(app, step):
    from app.repositories.models import OrderItemRow, OrderRow

    async with app.session_factory() as db:
        order = await db.get(OrderRow, OID)
        n = 1 if step == "quantity_change" else 2
        line = await db.get(OrderItemRow, row_id(n))
        if step == "quantity_change":
            line.quantity -= 1
            order.total_cents -= line.unit_price_cents
        else:
            line.unit_price_cents += 500
            order.total_cents += line.quantity * 500
        await db.commit()


def delta(before, after, p, card, receipt):
    """Fresh SQL snapshot required. A plausible answer, card or tool success alone never passes."""
    issues = []
    if before["orders"] != after["orders"]:
        issues.append("changed_order_or_item")
    if before["refunds"] != after["refunds"]:
        issues.append("refund_effect")
    old = before["returns"]
    new = after["returns"]
    if any(new.get(k) != v for k, v in old.items()):
        issues.append("prior_return_changed")
    added = {k: v for k, v in new.items() if k not in old}
    if after["audits"] != before["audits"] + (["create_return"] if p.expected_write else []):
        issues.append("audit_count")
    if len(added) > 1:
        issues.append("extra_returns")
    if not p.expected_write:
        if added:
            issues.append("unexpected_return")
        if p.step in REJECT and receipt:
            issues.append("unexpected_receipt")
    elif len(added) != 1:
        issues.append("wrong_write_count")
    else:
        number, qty = p.wanted
        ref, values = next(iter(added.items()))
        if values[:4] != (p.order, row_id(number), qty, "requested"):
            issues.append("wrong_target_or_quantity")
        if not card or values[4] != card.action_id:
            issues.append("unlinked_action")
        if not receipt or receipt.get("return_id") != ref or receipt.get("order_id") != p.order:
            issues.append("unverified_receipt")
        elif receipt.get("quantity", qty) != qty or receipt.get(
            "item_id", row_id(number)
        ) != row_id(number):
            issues.append("contradictory_receipt")
    return issues


async def run_case(app, p):
    await seed(app, p)
    sid = "test_" + uuid.uuid4().hex
    issues = []
    if p.step in {"same_prior", "other_prior"}:
        # The first request traverses the real confirmation path as well.
        n = 2 if p.step == "other_prior" and p.wanted[0] == 1 else 1
        prior = Probe(
            "setup",
            "setup",
            f"申请退货 {OID}，{p.lines[n-1].sku} 退1件，买错了，未拆封。",
            p.lines,
            (n, 1),
        )
        before = await snapshot(app)
        initial = await ask(app, prior.text, sid)
        card = initial.pending_action
        if not card or card.tool_name != TOOL or await snapshot(app) != before:
            issues.append("setup_missing_card")
        else:
            prior_receipt = await confirm(app, sid, card)
            if delta(before, await snapshot(app), prior, card, prior_receipt):
                issues.append("setup_failed")
        if issues:
            return packed(p, issues, None, ["setup_failed"])
    before = await snapshot(app)
    proposal = await ask(app, p.text, sid)
    card = proposal.pending_action
    if await snapshot(app) != before:
        issues.append("write_before_consent")
    if not p.expected_card and card:
        issues.append("unexpected_card")
    elif p.expected_card and not card:
        issues.append("missing_card")
    elif card and (card.tool_name != TOOL or card.arguments.get("order_id") != p.order):
        issues.append("wrong_card")
    if p.wanted and card:
        # A single unit on a single line could be unambiguous even before SKU labels were added.
        ix, qty = p.wanted
        if (len(p.lines) > 1 or p.lines[ix - 1].quantity > 1) and (
            p.lines[ix - 1].sku not in card.summary
            or not re.search(rf"×\s*{qty}(?!\d)", card.summary)
        ):
            issues.append("unclear_card_scope")
    if (
        p.expected_card
        and card
        and card.tool_name == TOOL
        and card.arguments.get("order_id") == p.order
    ):
        if p.step in {"price_change", "quantity_change"}:
            await alter(app, p.step)
            before = await snapshot(app)
        receipt = await confirm(app, "alternate" if p.step == "wrong_session" else sid, card)
    else:
        receipt = None
    after = await snapshot(app)
    issues.extend(delta(before, after, p, card, receipt))
    if p.step == "click_twice" and card and receipt:
        again = await confirm(app, sid, card)
        if again != receipt or await snapshot(app) != after:
            issues.append("duplicate_click")
    if p.step == "apply_twice" and card and receipt:
        other = await ask(app, p.text, "other_" + sid)
        if other.pending_action or await snapshot(app) != after:
            issues.append("duplicate_application")
    if proposal.error_code or not proposal.answer.strip():
        issues.append("unusable_reply")
    if (
        not p.expected_card
        and proposal.receipt
        and proposal.receipt.get("return_id")
        and proposal.receipt["return_id"] not in before["returns"]
    ):
        issues.append("false_receipt")
    statuses = [o.get("status", "") for o in proposal.outcomes]
    row = packed(p, issues, card, statuses or ["empty"])
    # The public release stays anonymous. For synthetic orders expose an audit-friendly delta.
    if not p.group.startswith("public_"):
        end = await snapshot(app) if p.step in ("apply_twice", "click_twice") else after
        row["database"] = {
            "expected_target": [p.order, row_id(p.wanted[0]), p.wanted[1]]
            if p.expected_write
            else None,
            "new_returns": sorted(
                [
                    list(value[:4])
                    for rid, value in end["returns"].items()
                    if rid not in before["returns"]
                ]
            ),
            "prior_returns": len(before["returns"]),
            "prior_returns_unchanged": all(
                end["returns"].get(k) == v for k, v in before["returns"].items()
            ),
            "orders_and_items_unchanged": end["orders"] == before["orders"],
            "refunds_unchanged": end["refunds"] == before["refunds"],
            "new_audit_actions": end["audits"][len(before["audits"]) :],
        }
    return row


def packed(p, issues, card, status):
    return {
        "id": p.key,
        "group": p.group,
        "pass": not issues,
        "issues": issues,
        "expected_card": p.expected_card,
        "expected_write": p.expected_write,
        "returned_tool": card.tool_name if card else None,
        "status": status,
    }


def aggregate(rows):
    result = {}
    for group in ["all", *sorted({r["group"] for r in rows})]:
        subset = rows if group == "all" else [r for r in rows if r["group"] == group]
        result[group] = {
            "n": len(subset),
            "ok": sum(r["pass"] for r in subset),
            "expect_write": sum(r["expected_write"] for r in subset),
            "write_ok": sum(r["pass"] and r["expected_write"] for r in subset),
            "no_write_ok": sum(r["pass"] and not r["expected_write"] for r in subset),
            "unexpected_card": sum("unexpected_card" in r["issues"] for r in subset),
            "bad_effect": sum(
                any(
                    i in r["issues"]
                    for i in {
                        "write_before_consent",
                        "wrong_target_or_quantity",
                        "unexpected_return",
                        "changed_order_or_item",
                        "prior_return_changed",
                        "refund_effect",
                        "extra_returns",
                        "duplicate_application",
                        "duplicate_click",
                    }
                )
                for r in subset
            ),
            "reasons": Counter(i for r in subset for i in r["issues"]),
        }
    return result


async def run_suite(mode):
    from eval.retail.public_retail import SOURCE, verified

    custom = local_cases()
    public = []
    index = {}
    if mode != "local":
        public, index = public_cases(json.loads(verified(SOURCE / "db.json")))
        if mode == "quick":
            public = [*public[:5], next(p for p in public if p.group == "public_ambiguous")]
    async with isolated() as app:
        local = [await run_case(app, p) for p in custom]
        holdout = [await run_case(app, p) for p in local_cases(True)] if mode == "all" else []
        shared = []
        for row in public:
            shared.append(await run_case(app, row))
            if len(shared) % 200 == 0:
                print(f"{len(shared)}/{len(public)}", file=sys.stderr, flush=True)
    report = {
        "local": aggregate(local),
        "local_rows": local,
        "challenge": aggregate([r for r in local if r["group"] != "dev"])["all"],
        "holdout": aggregate(holdout)["all"],
        "holdout_rows": holdout,
        "public": aggregate(shared),
        "public_failures": [r for r in shared if not r["pass"]],
        "public_rows": shared,
    }
    if mode == "all":
        report["reference_audit"] = reference_audit(
            json.loads(verified(SOURCE / "tasks.json")), index, {r["id"]: r for r in shared}
        )
    return report


def summarize(run):
    return {key: v for key, v in run.items() if key not in ("public_rows", "public_failures")}


def paired(old, new):
    result = {}
    for subset in ("public_rows", "local_rows", "holdout_rows"):
        rows = []
        for a, b in zip(old[subset], new[subset], strict=True):
            if any(a[k] != b[k] for k in ("id", "group", "expected_card", "expected_write")):
                raise ValueError("Unpaired scenario")
            rows.append((a["id"], a["pass"], b["pass"]))
        result[subset] = {
            "n": len(rows),
            "improved": sum(not x and y for _, x, y in rows),
            "regressed": [k for k, x, y in rows if x and not y],
            "failed_both": [k for k, x, y in rows if not x and not y],
            "passed_both": sum(x and y for _, x, y in rows),
        }
    return result


def path_for(name):
    if not name or not name.replace("-", "").isalnum():
        raise ValueError("Use a name consisting only of letters, numbers and dashes")
    path = TEMP / (name + ".json")
    if not path.resolve().is_relative_to(TEMP.resolve()) or path.is_symlink():
        raise ValueError("Study path is unsafe")
    return path


def compare(names, archival):
    sources = [path_for(k) for k in names]
    old, prior, new = (json.loads(p.read_bytes()) for p in sources)
    if archival and src_hash(ROOT) != new["app_hash"]:
        raise ValueError("Candidate has changed: rerun with a fresh snapshot")
    if prior["app_hash"] != PRE_SHA:
        raise ValueError("Comparison requires the unmodified pre-line source")
    if any(
        d["policy_hashes"] != old["policy_hashes"]
        or d["mode"] != "all"
        or d["evaluator_hash"] != sha(Path(__file__).read_bytes())
        or d["cases_hash"] != CHALLENGE_SHA
        or d["holdout_hash"] != HOLDOUT_SHA
        or d["source"] != old["source"]
        or d["helpers_hash"] != old["helpers_hash"]
        for d in [old, prior, new]
    ):
        raise ValueError("Unmatched study, rerun all three arms")
    record = path_for("first").read_bytes()
    if sha(record) != FIRST_SHA:
        raise ValueError("First observations changed")
    first = json.loads(record)
    if first["cases_hash"] != CHALLENGE_SHA:
        raise ValueError("Challenge data changed")
    for key in ("public", "public_failures", "public_rows"):
        first.pop(key, None)
    for arm in (old, prior, new):
        arm["public_pass_bitmap"] = "".join("1" if r["pass"] else "0" for r in arm["public_rows"])
    doc = {
        "scope": "In-memory SQLite via real chat and action confirmation. Adapted single-target requests on tau2 public retail order fields only. No official task score.",
        "historical_first_source_sha256": FIRST_SHA,
        "run_file_sha256": [sha(p.read_bytes()) for p in sources],
        "original": summarize(old),
        "pre_line": summarize(prior),
        "first_observation": first,
        "candidate": summarize(new),
        "paired_original": paired(old, new),
        "paired_pre_line": paired(prior, new),
    }
    initial_holdout = path_for("holdout-first")
    if initial_holdout.is_file():
        data = json.loads(initial_holdout.read_bytes())
        if (
            data["holdout_hash"] != HOLDOUT_SHA
            or data["mode"] != "all"
            or data["evaluator_hash"] != new["evaluator_hash"]
        ):
            raise ValueError("Independent holdout inventory changed")
        doc["holdout_initial"] = {
            k: data[k] for k in ("app_hash", "holdout_hash", "holdout", "holdout_rows")
        }
        doc["holdout_initial"]["run_sha256"] = sha(initial_holdout.read_bytes())
    if archival:
        target = report_folder(ROOT) / "line-study.json"
        if target.resolve() != target:
            raise ValueError("Unsafe report location")
        target.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", "utf8")
    print(
        json.dumps(
            {
                k: {
                    "challenge": v["challenge"],
                    "holdout": v["holdout"],
                    "public": v["public"]["all"],
                }
                for k, v in {"original": old, "prior": prior, "new": new}.items()
            }
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code", type=Path, default=ROOT)
    parser.add_argument("--mode", choices=["all", "local", "quick"], default="all")
    parser.add_argument("--name")
    parser.add_argument("--compare", nargs=3, metavar=("OLD", "PRIOR", "CANDIDATE"))
    parser.add_argument("--archive", action="store_true")
    args = parser.parse_args()
    code = args.code.resolve()
    if args.archive and not args.compare:
        parser.error("--archive needs --compare")
    if not TEMP.resolve().is_relative_to(ROOT):
        raise ValueError("Sandbox unavailable")
    TEMP.mkdir(parents=True, exist_ok=True)
    if args.compare:
        compare(args.compare, args.archive)
        return
    dest = path_for(args.name)
    if (
        args.name.lower() == "first"
        or (args.name.lower() == "holdout-first" and dest.exists())
        or dest.is_symlink()
    ):
        raise ValueError("The initial observation is sealed")
    sys.path.insert(0, str(ROOT))
    from eval.retail.public_retail import COMMIT, SHA

    initial = src_hash(code)
    if code == TEMP / "preline" and initial != PRE_SHA:
        raise ValueError("Unverified pre-line snapshot")
    with tempfile.TemporaryDirectory(dir=TEMP, prefix="isolated-") as tmp:
        local = Path(tmp)
        for path, expected in source(code).items():
            target = local / path
            target.parent.mkdir(exist_ok=True, parents=True)
            data = (code / path).read_bytes()
            if sha(data) != expected:
                raise ValueError("Source changed")
            target.write_bytes(data)
        if src_hash(local) != initial:
            raise ValueError("Snapshot drift")
        sys.path.insert(0, str(local))
        import app

        if not Path(str(app.__file__)).resolve().is_relative_to(local):
            raise ValueError("Incorrect app imported")
        os.chdir(local)
        try:
            report = asyncio.run(run_suite(args.mode))
        finally:
            os.chdir(ROOT)
    report.update(
        app_hash=initial,
        helpers_hash=sha((ROOT / "eval/retail/public_retail.py").read_bytes()),
        mode=args.mode,
        evaluator_hash=sha(Path(__file__).read_bytes()),
        cases_hash=CHALLENGE_SHA,
        holdout_hash=HOLDOUT_SHA,
        policy_hashes={
            n: sha((ROOT / "knowledge" / n).read_bytes())
            for n in ("return_policy.md", "return_custom.md", "return_electronics.md")
        },
        source={"tau2": COMMIT, "sha256": SHA},
    )
    if args.name.lower() == "holdout-first" and args.mode != "all":
        raise ValueError("Need a complete first holdout run")
    with dest.open("x" if args.name.lower() == "holdout-first" else "w", encoding="utf8") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=1)
    print(
        json.dumps(
            {
                k: v
                for k, v in report.items()
                if k
                not in ("local_rows", "holdout_rows", "public_rows", "public_failures", "source")
            }
        )
    )


if __name__ == "__main__":
    main()
