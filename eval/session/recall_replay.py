"""In-memory integration replay using the same frozen test splits as recall_study.

Only generated rows are loaded. No API credentials, prompts, service calls or
external database are used. A report contains IDs, routing outcomes and counts.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
from collections import Counter
from datetime import timedelta
from pathlib import Path
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config.settings import Settings
from app.core.time import utcnow
from app.memory import focus, recall, subjects
from app.memory.recall import ISSUES, PRODUCTS, suggest_cases
from app.repositories.models import Base, CaseRow, OrderItemRow, OrderRow, SessionRow
from eval.session.recall_study import DATA, SPLITS, Record, corpus, digest


def seed(
    db: AsyncSession, n: int, row: dict[str, str], records: dict[str, Record]
) -> tuple[str, str, str]:
    uid, sid = f"test-{n % 2}", f"session-{n}"
    db.add(SessionRow(session_id=sid, user_id=uid))
    when = utcnow()
    orders: dict[str, OrderRow] = {}
    decoy = ""
    for i, key in enumerate(row["pool"], 1):
        card = records[key].card
        if card.group not in orders:
            order_id = f"ORD{n:05d}{i:02d}{card.tail}"
            orders[card.group] = OrderRow(
                order_id=order_id,
                user_id=uid,
                status="delivered",
                total_cents=0,
                delivered_at=when - timedelta(days=14),
                items=[],
            )
            db.add(orders[card.group])
            if key not in row["gold"] and not decoy:
                decoy = order_id
        order = orders[card.group]
        item_id = n * 100 + i
        order.items.append(
            OrderItemRow(
                id=item_id,
                sku="synthetic",
                name=PRODUCTS[card.product][0],
                quantity=1,
                unit_price_cents=100,
                customized=card.custom,
            )
        )
        order.total_cents += 100
        db.add(
            CaseRow(
                case_id=f"{n}-{key}",
                user_id=uid,
                session_id=sid,
                order_id=order.order_id,
                item_id=item_id,
                stage="needs_information",
                goal="return",
                rule_version="offline",
                reason=ISSUES[card.issue][0] if card.issue else "",
                proof_ref="fixture-reference" if card.verified else None,
                proof_at=when if card.verified else None,
                created_at=when - timedelta(days=records[key].age),
            )
        )
    assert decoy
    return uid, sid, decoy


def parse_hint(reply: str | None, row: dict[str, str], records: dict[str, Record]) -> str:
    if not reply:
        return ""
    if "ORD" in reply.upper() or "fixture-reference" in reply:
        raise AssertionError("Unmasked results")
    tails = re.findall(r"尾号 (\d{4})", reply)
    if not tails:
        return ""
    keys = []
    for tail in tails:
        ids = [k for k in row["pool"] if records[k].card.tail == tail]
        if len(ids) != 1:
            return "?"
        keys.extend(ids)
    if len(set(keys)) != len(keys) or len(keys) > 2 or "完整订单号" not in reply:
        return "?"
    return "".join(keys)


def summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    def stats(alias: str) -> dict[str, Any]:
        def wrong(r: dict[str, Any]) -> bool:
            return set(r[alias]["offer"]) != set(r["gold"])

        return {
            "exact": sum(not wrong(r) for r in rows),
            "offered": sum(bool(r[alias]["offer"]) for r in rows),
            "failed_ids": [r["id"] for r in rows if wrong(r)],
            "extra_ids": [r["id"] for r in rows if set(r[alias]["offer"]) - set(r["gold"])],
            "active_with_hint": [
                r["id"] for r in rows if r[alias]["offer"] and r[alias].get("active")
            ],
            "applied_to_decoy": [r["id"] for r in rows if r[alias].get("decoy_with_apply")],
        }

    return {
        "n": len(rows),
        "answerable": sum(bool(r["gold"]) for r in rows),
        **{alias: stats(alias) for alias in ("sql", "focus", "focus_with_decoy")},
        "rows": rows,
    }


async def replay(splits: list[str]) -> dict[str, Any]:
    params: dict[str, Any] = {
        "_env_file": None,
        "app_env": "testing",
        "local_embedding_enabled": False,
    }
    settings = Settings(**params)
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    counts: Counter[str] = Counter()
    data: dict[str, Any] = {}
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            datasets = {split: corpus(split) for split in splits}
            keys: dict[str, tuple[str, str, str]] = {}
            for records, rows in datasets.values():
                for row in rows:
                    keys[row["id"]] = seed(db, len(keys) + 1, row, records)
            await db.commit()

            @event.listens_for(engine.sync_engine, "before_cursor_execute")
            def capture(conn, cursor, sql, parameters, context, executemany):
                counts[sql.strip().split()[0].upper()] += 1

            for split, (records, rows) in datasets.items():
                detailed = []
                for row in rows:
                    uid, sid, decoy = keys[row["id"]]
                    result = await suggest_cases(db, uid, sid, row["query"])
                    item: dict[str, Any] = {
                        "id": row["id"],
                        "gold": row["gold"],
                        "sql": {
                            "offer": parse_hint(result, row, records),
                        },
                    }
                    for tag in ("focus", "focus_with_decoy"):
                        prior: dict[str, Any] = {}
                        if tag == "focus_with_decoy":
                            prior = {
                                "active_order_id": decoy,
                                "verified": True,
                                "focus_time": utcnow().timestamp(),
                            }
                        task, _, answer = await focus.focus_for_turn(
                            db,
                            uid=uid,
                            sid=sid,
                            query=row["query"],
                            previous=prior,
                            revision=2,
                            settings=settings,
                        )
                        item[tag] = {
                            "offer": parse_hint(answer, row, records),
                            "source": task.get("source"),
                            "active": bool(task.get("active_order_id") or task.get("case_id")),
                            "decoy_with_apply": task.get("active_order_id") == decoy
                            and not answer
                            and any(g.get("mode") == "apply" for g in task.get("goals", [])),
                        }
                    detailed.append(item)
                data[split] = summary(detailed)
                if db.new or db.deleted or db.dirty or set(counts) != {"SELECT"}:
                    raise AssertionError("Recall must stay read-only")
    finally:
        await engine.dispose()
    return {
        "source": "in-memory SQLite | deterministic concepts | no HTTP or write tools",
        "sha256": {
            f.name: digest(f)
            for f in [
                Path(__file__),
                Path(recall.__file__),
                Path(focus.__file__),
                Path(subjects.__file__),
                Path(focus.__file__).parents[1] / "core" / "task.py",
                DATA / "recall_catalog.jsonl",
                *[DATA / f"recall_{s}.jsonl" for s in splits],
            ]
        },
        "sql_after_seed": dict(counts),
        **data,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--splits", choices=SPLITS, nargs="+", default=["dev", "holdout"])
    args = parser.parse_args()
    print(json.dumps(asyncio.run(replay(args.splits)), indent=2))
