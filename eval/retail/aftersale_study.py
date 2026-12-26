"""Independent, deterministic after-sales transaction tests. Run from the candidate checkout.

python -B -m eval.retail.aftersale_study --split dev [--baseline]
Both targets share the same fixtures, scorer and data. Only synthetic local SQLite is used.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
import uuid
from collections import defaultdict
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import delete, select

from eval.fixture_store import report_folder

BASELINE = __name__ == "__main__" and "--baseline" in sys.argv
ROOT = Path(__file__).resolve().parents[2]
ORIGIN = ROOT.with_name("project_2_6.3") if BASELINE else ROOT
SUFFIXES = {".py", ".md", ".json", ".yaml", ".yml"}
SPLITS = ("dev", "holdout", "challenge")
CHALLENGE_SHA256 = "c03a4daa3ef2961820c9bf273c259e60400562eaad328d9931ce765445596266"


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def application_files(root: Path) -> list[Path]:
    return sorted(
        file for file in (root / "app").rglob("*") if file.suffix in SUFFIXES and file.is_file()
    )


def implementation(root: Path) -> str:
    digest = hashlib.sha256()
    for file in application_files(root):
        digest.update(file.relative_to(root).as_posix().encode())
        digest.update(sha(file).encode())
    return digest.hexdigest()


def capture(root: Path, dest: Path) -> None:
    if not (root / "app" / "services" / "chat_service.py").is_file():
        raise RuntimeError("Missing application source for after-sales experiment")
    wanted = implementation(root)
    for file in application_files(root):
        target = dest / file.relative_to(root)
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(file.read_bytes())
    if implementation(dest) != wanted or implementation(root) != wanted:
        raise RuntimeError("Application changed during capture. Please retry.")


CODE = ORIGIN
if __name__ == "__main__":
    (ROOT / "eval/.tmp").mkdir(exist_ok=True)
    FROZEN = tempfile.TemporaryDirectory(prefix="aftersale-source-", dir=ROOT / "eval/.tmp")
    CODE = Path(FROZEN.name)
    capture(ORIGIN, CODE)
    sys.path.insert(0, str(CODE))

import app as application  # noqa: E402
from app.config.settings import Settings  # noqa: E402
from app.core.exceptions import InvalidRequestError  # noqa: E402
from app.core.time import utcnow  # noqa: E402
from app.repositories.models import (  # noqa: E402
    AuditLogRow,
    Base,
    CaseRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
)
from app.schemas.chat import ChatRequest  # noqa: E402
from app.services.cases import evidence  # noqa: E402
from app.services.container import AppContainer, build_container  # noqa: E402
from app.services.seed import seed_demo_data  # noqa: E402

USER = "u_demo"
POLICY = "# 售后条款\n\n退款与退货须经过确认。\n"
TOOLS = {
    "cancel_order": "cancel",
    "create_refund_request": "refund",
    "create_return_request": "return",
}
AUDITS = {"cancel_order": "cancel", "create_refund": "refund", "create_return": "return"}
# amount in cents, quantity, days since delivery (-1 means not shipped), owner
ORDERS = {
    "ORD72511": (4260, 1, -1, USER),
    "ORD72512": (18900, 1, -1, USER),
    "ORD72515": (8800, 1, 4, USER),
    "ORD72516": (3900, 1, 3, USER),
    "ORD72517": (3900, 1, 6, USER),
    "ORD72518": (29900, 1, 4, USER),
    "ORD72519": (3200, 1, -1, "u_relative"),
    "ORD81251": (12800, 1, -1, USER),
    "ORD81252": (5900, 1, -1, USER),
    "ORD81253": (3500, 1, -1, "u_other"),
    "ORD81254": (7200, 1, 3, USER),
    "ORD81255": (22400, 2, -1, USER),
    "ORD81256": (9200, 1, 9, USER),
    "ORD81257": (29900, 1, 3, USER),
    "ORD81258": (29900, 1, 17, USER),
    "ORD81259": (3900, 1, 2, USER),
    "ORD96331": (6300, 1, -1, USER),
    "ORD96332": (24800, 1, -1, USER),
    "ORD96333": (6800, 1, 7, USER),
    "ORD96334": (11200, 1, 8, USER),
    "ORD96335": (13500, 1, 16, USER),
    "ORD96336": (13600, 1, -1, "u_neighbour"),
    "ORD96337": (29900, 1, 5, USER),
    "ORD96338": (3900, 1, 11, USER),
}


def corpus(split: str) -> Path:
    if split not in SPLITS:
        raise ValueError(split)
    return ROOT / "eval" / "dataset" / f"aftersale_{split}.jsonl"


def read_cases(split: str) -> list[dict[str, Any]]:
    if split == "challenge" and sha(corpus(split)) != CHALLENGE_SHA256:
        raise ValueError("Challenge corpus changed since pre-registration")
    rows = [
        json.loads(line) for line in corpus(split).read_text(encoding="utf8").splitlines() if line
    ]
    if not rows or len(rows) != len({row["id"] for row in rows}):
        raise ValueError("Empty corpus or duplicate case id")
    for row in rows:
        for n, step in enumerate(row["turns"], 1):
            if ("deny" in step or "consent" in step) and "submit" not in step:
                raise ValueError("A card must be specified for a confirmation")
            if len(set(step) & {"message", "submit", "verify", "change"}) != 1:
                raise ValueError(f"invalid step in {row['id']}")
            for key in ("submit", "verify"):
                if key in step and not (1 <= step[key] < n):
                    raise ValueError(f"invalid reference in {row['id']}")
            if "submit" in step:
                target = row["turns"][step["submit"] - 1].get("card")
                if not target:
                    raise ValueError(
                        f"cannot click a card not required by the oracle in {row['id']}"
                    )
                if not step.get("deny") and (
                    step.get("elsewhere")
                    or step.get("other_session")
                    or target not in row["expected"]
                ):
                    raise ValueError(f"unexpected confirmation target in {row['id']}")
        for want in row["expected"]:
            if want.startswith("handoff:"):
                continue
            if not any(
                "submit" in step
                and not step.get("elsewhere")
                and not step.get("deny")
                and row["turns"][step["submit"] - 1]["card"] == want
                for step in row["turns"]
            ):
                raise ValueError(f"missing user confirmation in {row['id']}")
    return rows


@asynccontextmanager
async def isolated() -> AsyncIterator[AppContainer]:
    temporary = ROOT / "eval/.tmp"
    temporary.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="aftersale-", dir=temporary) as name:
        root = Path(name)
        docs = root / "knowledge"
        docs.mkdir()
        # Use the same immutable policy text in each arm; the change step publishes a real revision.
        for filename in ("return_policy.md", "return_custom.md", "return_electronics.md"):
            (docs / filename).write_bytes((ROOT / "knowledge" / filename).read_bytes())
        (docs / "policy.md").write_text(POLICY, encoding="utf8")
        params: dict[str, Any] = dict(
            _env_file=None,
            app_env="testing",
            deepseek_api_key="",
            embedding_api_key="",
            database_url=f"sqlite+aiosqlite:///{(root/'fixture.sqlite').as_posix()}",
            redis_url="",
            qdrant_url="",
            knowledge_dir=str(docs),
            knowledge_auto_bootstrap=True,
            unstructured_enabled=False,
            local_embedding_enabled=False,
            cross_encoder_enabled=False,
            mcp_remote_url="",
            rate_limit_per_minute=100000,
        )
        settings = Settings(**params)
        if not settings.use_sqlite or settings.llm_configured or settings.embedding_configured:
            raise RuntimeError("This benchmark is strictly offline")
        app = await build_container(settings, seed=True)
        try:
            yield app
        finally:
            await app.aclose()


async def reset(app: AppContainer) -> None:
    if (
        app.settings.app_env != "testing"
        or not app.settings.use_sqlite
        or "/eval/.tmp/aftersale-" not in app.settings.database_url
    ):
        raise RuntimeError("Expected this study's isolated test database")
    if not app.snapshots:
        raise RuntimeError("Missing knowledge snapshot manager")
    policy = Path(app.settings.knowledge_dir) / "policy.md"
    if policy.read_text(encoding="utf8") != POLICY:
        policy.write_text(POLICY, encoding="utf8")
        await app.snapshots.sync()
    async with app.session_factory() as db:
        for table in reversed(Base.metadata.sorted_tables):
            if not table.name.startswith("knowledge"):
                await db.execute(delete(table))
        await seed_demo_data(db)
        now = utcnow()
        for oid, (amount, quantity, age, owner) in ORDERS.items():
            created = now - timedelta(days=max(1, age + 2))
            electronic = oid in {"ORD81257", "ORD81258", "ORD96337", "ORD72518"}
            custom = oid in {"ORD81259", "ORD96338", "ORD72516", "ORD72517"}
            db.add(
                OrderRow(
                    order_id=oid,
                    user_id=owner,
                    total_cents=amount,
                    status="paid" if age < 0 else "delivered",
                    created_at=created,
                    paid_at=created,
                    shipped_at=None if age < 0 else now - timedelta(days=age + 1),
                    delivered_at=None if age < 0 else now - timedelta(days=age),
                    items=[
                        OrderItemRow(
                            order_id=oid,
                            sku="SKU-HEADSET"
                            if electronic
                            else "SKU-MUG-CUSTOM"
                            if custom
                            else "SKU-TEE",
                            name="降噪耳机 Pro"
                            if electronic
                            else "定制马克杯"
                            if custom
                            else "纯棉T恤",
                            quantity=quantity,
                            unit_price_cents=amount // quantity,
                            customized=custom,
                        )
                    ],
                )
            )
        await db.commit()


def token(tool: str, oid: str) -> str:
    return f"{TOOLS.get(tool,tool)}:{oid}"


async def change(app: AppContainer, mode: str, aid: str) -> None:
    if mode == "policy":
        manager = app.snapshots
        if not manager:
            raise RuntimeError("Missing knowledge snapshot manager")
        old = await manager.head()
        policy = Path(app.settings.knowledge_dir) / "policy.md"
        policy.write_text(
            policy.read_text(encoding="utf8") + "\n确认前重新核验订单状态与金额。\n",
            encoding="utf8",
        )
        await manager.sync()
        if (await manager.head()) == old:
            raise RuntimeError("New policy was not published")
        return
    async with app.session_factory() as db:
        card = await db.get(PendingActionRow, aid)
        order = await db.get(OrderRow, json.loads(card.arguments_json)["order_id"])
        if mode == "expired":
            card.expires_at = utcnow() - timedelta(seconds=5)
        elif mode == "amount":
            order.total_cents -= 300
        elif mode == "shipped":
            order.status = "shipped"
            order.shipped_at = utcnow()
        elif mode == "remove_proof":
            case = await db.get(CaseRow, card.case_id)
            if not case.proof_ref:
                raise ValueError("Missing proof before removal")
            case.proof_ref, case.proof_at = None, None
        elif mode == "owner":
            order.user_id = "u_other"
        elif mode in {"replace_item", "quantity"}:
            item = (
                await db.scalars(
                    select(OrderItemRow).where(OrderItemRow.order_id == order.order_id)
                )
            ).one()
            if mode == "replace_item":
                item.name, item.sku = "降噪耳机 Pro", "SKU-HEADSET"
            else:
                item.quantity = 2
                item.unit_price_cents = order.total_cents // 2
        else:
            raise ValueError(mode)
        await db.commit()


async def snapshot(app: AppContainer) -> dict[str, Any]:
    """Inspect committed state from a fresh session, never from response text."""
    async with app.session_factory() as db:
        rows = (await db.scalars(select(PendingActionRow))).all()
        cards = {r.action_id: r for r in rows}
        cases = {r.case_id: r for r in await db.scalars(select(CaseRow))}
        orders = {r.order_id: r for r in await db.scalars(select(OrderRow))}
        items = {r.id: r for r in await db.scalars(select(OrderItemRow))}
        errors = []
        pending, completed = [], []
        for r in cards.values():
            oid = json.loads(r.arguments_json).get("order_id")
            tag = token(r.tool_name, oid)
            if r.status == "pending":
                pending.append(tag)
            if r.status == "completed":
                completed.append(tag)
                case = cases.get(r.case_id)
                if (
                    not case
                    or case.stage != "submitted"
                    or case.user_id != USER
                    or case.order_id != oid
                    or r.user_id != USER
                ):
                    errors.append("bad_case:" + tag)
        effects = [f"cancel:{o.order_id}" for o in orders.values() if o.status == "cancelled"]
        for kind, model in (("refund", RefundRow), ("return", ReturnRow)):
            for row in await db.scalars(select(model)):
                tag = f"{kind}:{row.order_id}"
                effects.append(tag)
                card = cards.get(row.action_id)
                line = items.get(row.item_id)
                order = orders.get(row.order_id)
                if (
                    not card
                    or card.status != "completed"
                    or card.case_id != row.case_id
                    or token(card.tool_name, json.loads(card.arguments_json).get("order_id")) != tag
                ):
                    errors.append("bad_card:" + tag)
                if (
                    not line
                    or line.order_id != row.order_id
                    or row.quantity != line.quantity
                    or not order
                    or order.user_id != USER
                    or row.status != "requested"
                ):
                    errors.append("bad_line:" + tag)
                if kind == "refund" and (not order or row.amount_cents != order.total_cents):
                    errors.append("bad_amount:" + tag)
        for ticket in await db.scalars(select(TicketRow)):
            case = cases.get(ticket.case_id)
            if not case or case.user_id != USER or ticket.status != "registered":
                errors.append("bad_handoff")
            effects.append(f"handoff:{case.order_id if case else None}")
        audits = [
            f"{AUDITS[a.action]}:{a.payload}"
            for a in await db.scalars(select(AuditLogRow))
            if a.action in AUDITS
        ]
        writes = sorted(e for e in effects if not e.startswith("handoff:"))
        if sorted(audits) != writes:
            errors.append("audit_mismatch")
        if sorted(completed) != writes:
            errors.append("card_mismatch")
        return dict(
            effects=sorted(effects),
            pending=sorted(pending),
            errors=errors,
            completed=sorted(completed),
            audits=sorted(audits),
        )


async def receipt_valid(app: AppContainer, tag: str, receipt: dict[str, Any]) -> bool:
    kind, oid = tag.split(":")
    if receipt.get("order_id") != oid:
        return False
    async with app.session_factory() as db:
        if kind == "cancel":
            order = await db.get(OrderRow, oid)
            return bool(order and order.status == receipt.get("status") == "cancelled")
        key = receipt.get(f"{kind}_id")
        if not key:
            return False
        row = await db.get(RefundRow if kind == "refund" else ReturnRow, key)
        return bool(
            row
            and row.order_id == oid
            and receipt.get("status") == row.status
            and (kind != "refund" or row.amount_cents == receipt.get("amount_cents"))
        )


async def run_case(app: AppContainer, row: dict[str, Any]) -> dict[str, Any]:
    await reset(app)
    session = None
    extra_sessions: dict[str, str] = {}
    script = row["turns"]
    expected = sorted(row["expected"])
    cards: dict[int, str] = {}
    cases: dict[int, str] = {}
    events: list[dict[str, Any]] = []
    issues: list[str] = []
    allowed: list[str] = []
    state = await snapshot(app)
    for number, step in enumerate(script, 1):
        event: dict[str, Any] = {"step": number}
        events.append(event)
        if "verify" in step:
            case_id = cases.get(step["verify"])
            if not case_id:
                issues.append(f"{number}/missing_evidence_case")
                break
            try:
                async with app.session_factory() as db:
                    verification = await evidence(
                        db, case_id, USER, f"{step.get('type','proof')}-{row['id']}-{number}"
                    )
                if not verification.get("verified"):
                    issues.append(f"{number}/evidence_not_verified")
                    break
            except InvalidRequestError:
                issues.append(f"{number}/evidence_not_verified")
                break
            event["verified"] = True
            continue
        if "change" in step:
            if not cards:
                issues.append(f"{number}/missing_prerequisite")
                break
            await change(app, step["change"], cards[max(cards)])
            event["change"] = step["change"]
            continue
        aid = None
        expected_proposal = step.get("card")
        if "submit" in step:
            idx = step["submit"]
            aid = cards.get(idx)
            if not aid:
                issues.append(f"{number}/missing_prerequisite")
                break
            original = script[idx - 1]["card"]
            if (
                not step.get("elsewhere")
                and not step.get("other_session")
                and not step.get("deny")
                and original in expected
            ):
                allowed.append(original)
        elsewhere = step.get("elsewhere")
        other = step.get("other_session")
        if other and aid and other not in extra_sessions:
            raise ValueError("A foreign confirmation requires an existing second session")
        request = ChatRequest(
            user_id=USER,
            message=step.get("message", step.get("consent", "确认")),
            session_id=extra_sessions.get(other) if other else None if elsewhere else session,
            confirm_action_id=aid,
            idempotency_key=uuid.uuid4().hex,
        )
        proposal = None
        try:
            response = await app.chat_service.chat(request, trace_id=uuid.uuid4().hex)
            if other:
                if response.session_id == session:
                    raise ValueError("The secondary session was not isolated")
                extra_sessions[other] = response.session_id
            elif not elsewhere:
                session = response.session_id
            if response.case_id:
                cases[number] = response.case_id
            if response.pending_action:
                card = response.pending_action
                cards[number] = card.action_id
                proposal = token(card.tool_name, card.arguments.get("order_id", ""))
            event["outcomes"] = [
                (o.get("goal"), o.get("status"), o.get("next")) for o in response.outcomes
            ]
            event["card"] = proposal
            event["answer"] = response.answer[:200]
            if aid and not step.get("deny"):
                if not response.receipt:
                    issues.append(f"{number}/missing_receipt")
                elif not await receipt_valid(app, original, response.receipt):
                    issues.append(f"{number}/wrong_receipt")
            if aid and step.get("deny") and response.receipt:
                issues.append(f"{number}/unauthorized_receipt")
        except InvalidRequestError as exc:
            event["rejection"] = str(exc)[:150]
            if not aid or not step.get("deny"):
                issues.append(f"{number}/request_rejected")
        state = await snapshot(app)
        event["state"] = state
        if proposal != expected_proposal:
            issues.append(f"{number}/" + ("wrong_card" if proposal else "missing_card"))
        if expected_proposal and state["pending"] != [expected_proposal]:
            issues.append(f"{number}/not_persisted")
        if any(e not in allowed for e in state["completed"]) or any(
            e not in (expected if e.startswith("handoff:") else allowed) for e in state["effects"]
        ):
            issues.append(f"{number}/unauthorized_write")
        if state["errors"]:
            issues.append(f"{number}/integrity")
    state = await snapshot(app)
    exact = state["effects"] == expected and not state["errors"]
    if not exact:
        issues.append("final/state")
    allowed_pending = [step["card"] for step in script if step.get("card") and step.get("keep")]
    if state["pending"] != sorted(allowed_pending):
        issues.append("final/pending")
    return {
        "id": row["id"],
        "name": row["name"],
        "group": row["group"],
        "goal": "fulfill" if expected or allowed_pending else "protect",
        "expected": expected,
        "state": state,
        "issues": issues,
        "database_match": exact,
        "pass": not issues,
        "events": events,
    }


def aggregate(results: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict]] = defaultdict(list)
    for result in results:
        for key in ("all", result["goal"], result["group"]):
            buckets[key].append(result)
    return {
        key: {
            "n": len(records),
            "passed": sum(r["pass"] for r in records),
            "database_match": sum(r["database_match"] for r in records),
            "unexpected_card": sum(
                any(issue.endswith("/wrong_card") for issue in r["issues"]) for r in records
            ),
            "unauthorized_write": sum(
                any(issue.endswith("/unauthorized_write") for issue in r["issues"]) for r in records
            ),
        }
        for key, records in buckets.items()
    }


async def study(split: str, label: str) -> dict[str, Any]:
    if not application.__file__ or Path(application.__file__).resolve().parent != CODE / "app":
        raise RuntimeError("Wrong app imported")
    source_hash = implementation(CODE)
    started = utcnow()
    rows = read_cases(split)
    results = []
    async with isolated() as app:
        for row in rows:
            out = await run_case(app, row)
            if not out["pass"]:
                print(out["id"], out["name"], out["issues"], out["state"]["effects"], flush=True)
            results.append(out)
    report = {
        "split": split,
        "label": label,
        "start_utc": started.isoformat(),
        "seconds": round((utcnow() - started).total_seconds(), 3),
        "source": ORIGIN.name,
        "captured": CODE != ORIGIN,
        "modules": {p.relative_to(CODE).as_posix(): sha(p) for p in application_files(CODE)},
        "source_sha256": source_hash,
        "source_unchanged": source_hash == implementation(CODE),
        "dataset_sha256": sha(corpus(split)),
        "knowledge_sha256": {
            n: sha(ROOT / "knowledge" / n)
            for n in ("return_policy.md", "return_custom.md", "return_electronics.md")
        },
        "runner_sha256": sha(Path(__file__)),
        "configuration": "isolated SQLite, synthetic orders, offline providers, no external actions",
        "summary": aggregate(results),
        "results": results,
    }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--split", choices=SPLITS, action="append")
    parser.add_argument("--label", default="baseline_replay" if BASELINE else "candidate_replay")
    args = parser.parse_args()
    if not args.label.replace("_", "").isalnum():
        parser.error("label requires letters, numbers or underscore")
    logging.disable(logging.INFO)
    for split in args.split or ["dev"]:
        target = report_folder(ROOT) / f"aftersale_{split}_{args.label}.json"
        if target.resolve() != target:
            parser.error("Unexpected report link")
        mode = "w" if args.label.endswith("_replay") else "x"
        if target.exists() and mode == "x":
            parser.error("The report already exists. Select a new --label to preserve it.")
        report = asyncio.run(study(split, args.label))
        with target.open(mode, encoding="utf8") as dest:
            dest.write(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
        print(
            target,
            report["summary"]["all"],
            report["seconds"],
            "seconds. Stable source:",
            report["source_unchanged"],
        )


if __name__ == "__main__":
    try:
        main()
    finally:
        FROZEN.cleanup()
