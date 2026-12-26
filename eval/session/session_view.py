"""Compatibility and stale-window probes against two isolated PostgreSQL clients."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
from unittest.mock import patch
from uuid import uuid4

from sqlalchemy import func, select

from app.core.exceptions import InvalidRequestError
from app.repositories.models import PendingActionRow, TurnRow
from app.schemas.chat import ChatRequest
from app.services import turns
from eval.fixture_store import scratch
from eval.session.runtime_study import InjectedFault, Workers, req, send, try_send, workers

ROOT = Path(__file__).resolve().parents[2]


def web(sid: str, text: str, version: int) -> ChatRequest:
    return ChatRequest.model_validate(
        {**req(sid, text).model_dump(), "expected_session_version": version}
    )


async def probe(w: Workers) -> dict:
    sid = uuid4().hex
    a = await send(w.a, req(sid, "查订单 ORD10001"))
    old = req(sid, "取消这单")

    async def fail(*_args):
        raise InjectedFault("disconnect")

    with patch.object(w.a, "_run", fail):
        try:
            await send(w.a, old)
        except InjectedFault:
            pass
        else:
            raise ValueError("missed injection")
    recover = await turns.recover(w.db, old)
    b = await send(w.b, req(sid, "查订单 ORD10003"))
    before = await turns.recover(w.db, old)
    retries = [await try_send(c, old) for c in (w.a, w.b)]
    status = (await turns.recover(w.db, old))["status"]
    async with w.db() as db:
        row = await db.get(TurnRow, ("u_demo", old.idempotency_key))
        assert row is not None
        durable = row.status
    # New ID, stale visible conversation. No operation is confirmed in this study.
    stale = web(sid, "取消这单", 1)
    wrong = await try_send(w.a, stale)
    async with w.db() as db:
        cards = await db.scalar(
            select(func.count())
            .select_from(PendingActionRow)
            .where(PendingActionRow.session_id == sid)
        )
    other = uuid4().hex
    fresh = req(other, "查订单 ORD10003")
    await send(w.a, fresh)
    no_key = web(other, "取消这单", 1).model_copy(update={"idempotency_key": None})
    success = await send(w.b, no_key)
    denied = await try_send(w.a, no_key)
    replay = await send(w.b, fresh)
    withver = web(other, "查订单 ORD10003", 2)
    await send(w.b, withver)
    mismatched = False
    try:
        await turns.recover(
            w.db,
            ChatRequest.model_validate({**withver.model_dump(), "expected_session_version": 3}),
        )
    except InvalidRequestError:
        mismatched = True
    third = uuid4().hex
    await send(w.a, req(third, "查订单 ORD10003"))
    # Two different request IDs issued from one visible revision.
    reps = await asyncio.gather(*(try_send(s, web(third, "查这单的物流", 1)) for s in (w.a, w.b)))
    decisions = {
        "same_revision_can_retry": recover["status"] == "retry",
        "both_retries_rejected": retries == [None, None],
        "read_detects_superseded": before["status"] == "superseded",
        "superseded_is_terminal": status == durable == "superseded",
        "fresh_key_stale_view_rejected": wrong is None,
        "zero_stale_cards": cards == 0,
        "current_no_key_allowed": success.pending_action is not None,
        "stale_no_key_rejected": denied is None,
        "returns_published_revision": getattr(a, "session_version", None) == 1
        and getattr(b, "session_version", None) == 2,
        "replay_reports_original_revision": getattr(replay, "session_version", None) == 1,
        "recovery_fingerprint_includes_version": mismatched,
        "one_concurrent_accept": sum(r is not None for r in reps) == 1,
    }
    return {
        "checks": decisions,
        "stale_cards": cards,
        "read_status": before["status"],
        "persisted": durable,
    }


async def measure(n: int) -> dict:
    async with workers() as w:
        results = [await probe(w) for _ in range(n)]
    checks = {k: sum(x["checks"][k] for x in results) for k in results[0]["checks"]}
    return {
        "protocol": "two independent connection pools, same Python process. No real accounts or write confirmations. Repeats check stability.",
        "repeats": n,
        "checks": checks,
        "passed": sum(checks.values()),
        "total": n * len(checks),
        "stale_cards": sum(x["stale_cards"] for x in results),
        "details": results,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--label", choices=("pre", "candidate", "release"), required=True)
    p.add_argument("--repeats", type=int, default=4)
    args = p.parse_args()
    data = asyncio.run(measure(args.repeats))
    dst = scratch(ROOT) / "reports" / f"view-{args.label}.json"
    if dst.resolve() != dst or (dst.is_file() and dst.stat().st_nlink > 1):
        raise ValueError("Unexpected report link")
    dst.parent.mkdir(exist_ok=True)
    dst.write_text(json.dumps(data, indent=2) + "\n", "utf8")
    print({k: v for k, v in data.items() if k != "details"})


if __name__ == "__main__":
    main()
