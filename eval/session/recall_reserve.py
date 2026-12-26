"""Frozen CPU-only study of scoped, read-only return case suggestions."""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import statistics
from collections import Counter
from datetime import timedelta
from pathlib import Path
from time import perf_counter_ns
from typing import Any

from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

import app.agents  # noqa: F401  # Initialize the application import graph before focus.
from app.config.settings import Settings
from app.core.time import utcnow
from app.memory import focus, recall
from app.memory.constraints import assign
from app.memory.recall import Candidate, RecallMode
from app.repositories.models import Base, CaseRow
from eval.session.recall_replay import parse_hint, seed
from eval.session.recall_study import DATA, MARGIN, SPLITS, Record, bm25, corpus, digest, offered

ROOT = Path(__file__).resolve().parents[1]
TRIAL = DATA / "recall_reserve.jsonl"
REPORTS = ROOT / "reports" / "persistent"
Row = dict[str, Any]
HARD = REPORTS / "recall-reserve-hard-input.json"


def scoped(row: Row, records: dict[str, Record]) -> str:
    """Mirror the row-level test fixtures for offline ranking. SQL replay checks parity."""
    removed = row.get("excluded", {})
    after = row.get("days")
    return "".join(
        k for k in row["pool"] if k not in removed and (after is None or records[k].age <= after)
    )


def dataset(dev: bool, hard: bool = False) -> tuple[dict[str, Record], list[Row]]:
    if dev and hard:
        raise ValueError("Choose one split")
    records, _ = corpus("dev")
    previous = [r for split in SPLITS for r in corpus(split)[1]]
    if dev:
        return records, previous
    reserve = [json.loads(line) for line in TRIAL.read_text("utf-8").splitlines() if line]
    if not 40 <= len(reserve) <= 60 or len({r["id"] for r in reserve}) != len(reserve):
        raise ValueError("Invalid holdout size or duplicate ID")
    if hard:
        previous.extend(reserve)
        reserve = json.loads(HARD.read_text("utf-8"))["rows"]
        if len(reserve) != 36 or len({r["id"] for r in reserve}) != len(reserve):
            raise ValueError("Invalid probe size or duplicate ID")
    queries = {r["query"] for r in previous}
    for row in reserve:
        keys = row["pool"]
        valid = scoped(row, records)
        hidden = row.get("excluded", {})
        if (
            not row.get("synthetic")
            or row["query"] in queries
            or not 2 <= len(valid) <= len(keys) <= 32
            or not set(row["gold"]) <= set(valid)
            or len(row["gold"]) > 2
            or len(set(keys)) != len(keys)
            or len(set(row["gold"])) != len(row["gold"])
            or not set(hidden) <= set(keys)
            or not set(hidden.values())
            <= {"owner", "order_owner", "session", "withdrawn", "shipment"}
        ):
            raise ValueError(row["id"])
        queries.add(row["query"])
    return records, reserve


def hints(found: list[Candidate], keys: str, records: dict[str, Record]) -> str:
    return "".join(sorted(k for k in keys if any(records[k].card is c for c in found)))


def grade(rows: list[Row], arm: str) -> Row:
    positives = [r for r in rows if r["gold"]]
    shown = [r for r in rows if r["offers"][arm]]
    wrong = [r for r in shown if set(r["offers"][arm]) - set(r["gold"])]
    partial = [r for r in shown if set(r["offers"][arm]) < set(r["gold"])]
    missed = [r for r in positives if not r["offers"][arm]]
    success = len(shown) - len(wrong) - len(partial)
    return {
        "n": len(rows),
        "positive": len(positives),
        "negative": len(rows) - len(positives),
        "shown": len(shown),
        "positive_exact": success,
        "exact": len(rows) - len(wrong) - len(missed) - len(partial),
        "extra": len(wrong),
        "on_negative": sum(not r["gold"] for r in wrong),
        "partial": len(partial),
        "missed_all": len(missed),
        "coverage": round(len(shown) / len(rows), 5),
        "risk_when_shown": round(1 - success / len(shown), 5) if shown else None,
        "extra_ids": [r["id"] for r in wrong],
        "missed_ids": [r["id"] for r in missed],
        "partial_ids": [r["id"] for r in partial],
    }


def timed(
    function: Any, query: str, cards: list[Candidate], repeat: int
) -> tuple[tuple[Any, ...], float]:
    warm = function(query, cards)
    samples = []
    for _ in range(repeat):
        start = perf_counter_ns()
        result = function(query, cards)
        samples.append(perf_counter_ns() - start)
        if result != warm:
            raise RuntimeError("Non-deterministic suggestions")
    return warm, round(statistics.median(samples) / 1000, 2)


def evaluate(row: Row, records: dict[str, Record], repeat: int) -> Row:
    query = row["query"]
    keys = scoped(row, records)
    cards = [records[k].card for k in keys]
    docs = {k: records[k].card.description() + " 尾号" + records[k].card.tail for k in keys}
    latest = min(keys, key=lambda k: records[k].age)
    lexical = "".join(offered(bm25(query, keys, docs), 1.0, MARGIN))
    offers = {"ask": "", "latest": latest, "bm25_margin": lexical}
    times = {}
    cause = ""
    for label, fn in (
        ("fields", recall.choose),
        ("current", recall.public_lookup),
        ("assignment", assign),
    ):
        out, elapsed = timed(fn, query, cards, repeat)
        offers[label] = hints(out[0], keys, records)
        times[label] = elapsed
        if label == "assignment":
            cause = out[2]
            if hints(assign(query, list(reversed(cards)))[0], keys, records) != offers[label]:
                raise RuntimeError("Candidate order changed the decision")
    return dict(
        id=row["id"],
        group=row["group"],
        gold="".join(sorted(row["gold"])),
        offers=offers,
        cause=cause,
        median_us=times,
        eligible=len(cards),
    )


def summary(rows: list[Row]) -> Row:
    arms = {arm: grade(rows, arm) for arm in rows[0]["offers"]}
    times = {}
    for arm in rows[0]["median_us"]:
        values = sorted(r["median_us"][arm] for r in rows)
        times[arm] = {
            "median_us": round(statistics.median(values), 2),
            "p95_case_median_us": values[(len(values) * 95 - 1) // 100],
        }
    return dict(
        arms=arms,
        times=times,
        gained=[
            r["id"]
            for r in rows
            if r["offers"]["current"] != r["gold"] == r["offers"]["assignment"]
        ],
        lost=[
            r["id"]
            for r in rows
            if r["offers"]["current"] == r["gold"] != r["offers"]["assignment"]
        ],
    )


async def replay(rows: list[Row], records: dict[str, Record], detail: list[Row]) -> Row:
    from app.repositories.models import OrderRow

    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    config = Settings.model_construct(
        app_env="testing",
        database_url="sqlite+aiosqlite:///:memory:",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        mcp_enabled=False,
    )
    counts: Counter[str] = Counter()
    tests = []
    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            for n, row in enumerate(rows, 1):
                uid, sid, _ = seed(db, n, row, records)
                after = utcnow() - timedelta(days=row["days"] + 0.5) if "days" in row else None
                await db.flush()
                for k, rule in row.get("excluded", {}).items():
                    case = await db.get(CaseRow, f"{n}-{k}")
                    assert case and case.order_id
                    order = await db.get(OrderRow, case.order_id)
                    assert order
                    if rule == "owner":
                        case.user_id = "unrelated-account"
                    elif rule == "session":
                        case.session_id = "unrelated-session"
                    elif rule == "order_owner":
                        order.user_id = "unrelated-account"
                    elif rule == "shipment":
                        order.status = "shipped"
                    elif rule == "withdrawn":
                        case.stage = "cancelled"
                key = next(k for k in scoped(row, records) if k not in row["gold"])
                decoy_row = await db.get(CaseRow, f"{n}-{key}")
                assert decoy_row and decoy_row.order_id
                tests.append((uid, sid, after, decoy_row.order_id))
            await db.commit()

            @event.listens_for(engine.sync_engine, "before_cursor_execute")
            def capture(conn, cursor, statement, parameters, context, executemany):
                counts[statement.strip().split()[0].upper()] += 1

            for arm in ("current", "assignment"):
                mode: RecallMode = "legacy" if arm == "current" else "assignment"
                configured = config.model_copy(update={"recall_mode": mode})
                for row, record, (uid, sid, after, decoy) in zip(rows, detail, tests, strict=True):
                    text = row["query"]
                    entry: Row = {}
                    expected = record["offers"][arm]
                    reply = await recall.suggest_cases(db, uid, sid, text, after=after, mode=mode)
                    lookup = "".join(sorted(parse_hint(reply, row, records)))
                    entry["sql"] = lookup
                    entry["same_as_selector"] = lookup == expected
                    for key in ("fresh", "decoy"):
                        prior: Row = {"recall_after": after.timestamp()} if after else {}
                        if key == "decoy":
                            prior.update(
                                active_order_id=decoy,
                                verified=True,
                                focus_time=utcnow().timestamp(),
                            )
                        # A previous turn may still hold an order in SQLAlchemy's
                        # weak identity map. Compare each variant with a cold map.
                        if db.new or db.dirty or db.deleted:
                            raise RuntimeError("Lookup mutated session state")
                        db.expunge_all()
                        task, _, reply = await focus.focus_for_turn(
                            db,
                            uid=uid,
                            sid=sid,
                            query=text,
                            previous=prior,
                            revision=2,
                            settings=configured,
                        )
                        visible = "".join(sorted(parse_hint(reply, row, records)))
                        entry[key] = visible
                        entry[key + "_bound"] = bool(
                            visible
                            and (
                                task.get("active_order_id")
                                or task.get("case_id")
                                or task.get("goals")
                            )
                        )
                        entry[key + "_apply"] = bool(
                            not reply
                            and task.get("active_order_id") == decoy
                            and any(g.get("mode") == "apply" for g in task.get("goals", []))
                        )
                    record[arm + "_entry"] = entry
            if db.new or db.dirty or db.deleted or set(counts) != {"SELECT"}:
                raise RuntimeError("Post-seed lookup was not read-only")
    finally:
        await engine.dispose()
    out: Row = {"sql_after_seed": dict(counts)}
    for arm in ("current", "assignment"):
        entry_key = arm + "_entry"
        out[arm] = {}
        for variant in ("sql", "fresh", "decoy"):
            offered_rows = [
                {"id": r["id"], "gold": r["gold"], "offers": {arm: r[entry_key][variant]}}
                for r in detail
            ]
            scores = grade(offered_rows, arm)
            scores["different_from_selector"] = [
                r["id"] for r in detail if r[entry_key][variant] != r["offers"][arm]
            ]
            scores["bound_to_hint"] = [
                r["id"] for r in detail if r[entry_key].get(variant + "_bound")
            ]
            scores["decoy_with_apply"] = [
                r["id"] for r in detail if r[entry_key].get(variant + "_apply")
            ]
            out[arm][variant] = scores
    return out


def sources(dev: bool, hard: bool = False) -> dict[str, str]:
    base = ROOT.parent
    files = [
        Path(__file__),
        ROOT / "session" / "recall_study.py",
        ROOT / "session" / "recall_replay.py",
        DATA / "recall_catalog.jsonl",
        base / "app/memory/recall.py",
        base / "app/memory/constraints.py",
        base / "app/config/settings.py",
        base / "app/memory/focus.py",
        base / "app/core/task.py",
        base / "app/memory/subjects.py",
    ]
    files.extend(DATA / f"recall_{s}.jsonl" for s in SPLITS)
    if not dev:
        files.append(TRIAL)
    if hard:
        files.append(HARD)
    return {f.relative_to(base).as_posix(): digest(f) for f in files}


def compare_first(rows: list[Row], *, dev: bool, hard: bool) -> Row:
    """Compare every candidate set with the frozen run, excluding timings."""
    label = "legacy" if dev else "hard-first" if hard else "first"
    path = REPORTS / f"recall-reserve-{label}.json"
    original = json.loads(path.read_text("utf-8"))["rows"]
    changes: dict[str, list[str]] = {arm: [] for arm in rows[0]["offers"]}
    reasons = []
    for old, new in zip(original, rows, strict=True):
        if any(old[k] != new[k] for k in ("id", "group", "gold", "eligible")):
            raise ValueError(f"Frozen metadata changed at {old['id']}")
        for arm in changes:
            if old["offers"][arm] != new["offers"][arm]:
                changes[arm].append(old["id"])
        if new["cause"] != old["cause"]:
            reasons.append(old["id"])
    return {
        "reference": path.name,
        "sha256": digest(path),
        "count": len(rows),
        "changed_offers": changes,
        "changed_reasons": reasons,
    }


def run(
    *, dev: bool = False, hard: bool = False, repeat: int = 11, integration: bool = True
) -> Row:
    fingerprints = sources(dev, hard)
    records, rows = dataset(dev, hard)
    detail = [evaluate(r, records, repeat) for r in rows]
    entry = asyncio.run(replay(rows, records, detail)) if integration and not dev else None
    report = {
        "split": "legacy-regression" if dev else "fresh-36" if hard else "reserve",
        "comparison": compare_first(detail, dev=dev, hard=hard),
        "scope": "Synthetic dialogue, CPU only. Read-only after in-memory SQLite fixture setup. No model, network, Docker or production sessions.",
        "sha256": fingerprints,
        "repeats": repeat,
        "summary": summary(detail),
        "integration": entry,
        "groups": {
            g: summary([r for r in detail if r["group"] == g])
            for g in sorted({r["group"] for r in detail})
        },
        "rows": detail,
    }
    if sources(dev, hard) != fingerprints:
        raise RuntimeError("Source files changed while running")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    split = parser.add_mutually_exclusive_group()
    split.add_argument("--hard", action="store_true", help="Replay 36 additional frozen probes")
    split.add_argument(
        "--legacy", action="store_true", help="Replay 521 existing development examples"
    )
    parser.add_argument("--selector-only", action="store_true")
    parser.add_argument("--label")
    parser.add_argument("--repeat", type=int, default=11)
    args = parser.parse_args()
    if args.repeat < 1 or args.label and not re.fullmatch("[a-z0-9-]+", args.label):
        parser.error("Choose a positive repeat count and an alphanumeric label")
    report = run(
        dev=args.legacy, hard=args.hard, repeat=args.repeat, integration=not args.selector_only
    )
    if args.label:
        with (REPORTS / f"recall-reserve-{args.label}.json").open(
            "x", encoding="utf-8", newline="\n"
        ) as stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
            stream.write("\n")
    print(
        json.dumps(
            {
                k: {
                    name: v[name]
                    for name in ("exact", "positive_exact", "extra", "missed_all", "on_negative")
                }
                for k, v in report["summary"]["arms"].items()
            }
        )
    )


if __name__ == "__main__":
    main()
