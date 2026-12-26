"""One-writer, capped acceptance transport. Only final synthetic outputs are cached locally."""

from __future__ import annotations

import asyncio
import hashlib
import json
import sqlite3
import time
from collections import Counter
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from eval.models.provider_study import HOST, MODEL, PRIVATE

# Conservative USD estimates in billionths per token. No peak/off-peak discount.
MAX_ATTEMPTS = 6200
LIMIT = 4_000_000_000
ENDPOINT = HOST + "/chat/completions"


@dataclass
class Sample:
    stage: str
    ident: str
    events: list[dict] = field(default_factory=list)
    occurrences: Counter[str] = field(default_factory=Counter)


_active: ContextVar[Sample] = ContextVar("measurement")


@contextmanager
def case(stage: str, ident: str) -> Iterator[None]:
    token = _active.set(Sample(stage, str(ident)))
    try:
        yield
    finally:
        _active.reset(token)


def receipts() -> list[dict]:
    return _active.get().events


def accounting(rows: list[dict]) -> dict:
    return {
        "attempts": len(rows),
        "ok": sum(r["status"] == 200 for r in rows),
        "pending": sum(r["status"] == -1 for r in rows),
        "statuses": dict(Counter(str(r["status"]) for r in rows)),
        "finished": dict(Counter(r["finish"] for r in rows if "finish" in r)),
        **{
            k: sum(int(r.get(k) or 0) for r in rows)
            for k in (
                "prompt_tokens",
                "completion_tokens",
                "cache_hit_tokens",
                "cache_miss_tokens",
                "upper_nano_usd",
            )
        },
    }


class GuardedTransport(httpx.AsyncBaseTransport):
    """The actual app provider still parses responses, applies budgets and handles retries."""

    def __init__(
        self, path: Path, *, parallel: int = 6, wire: httpx.AsyncBaseTransport | None = None
    ):
        if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
            raise ValueError("Invalid local ledger")
        self.db = sqlite3.connect(path, isolation_level=None, timeout=15)
        self.db.execute(
            "CREATE TABLE IF NOT EXISTS calls (id INTEGER PRIMARY KEY, stage TEXT, key TEXT, bill INTEGER, info TEXT, answer TEXT)"
        )
        self.db.execute("CREATE INDEX IF NOT EXISTS by_key ON calls(key)")
        self.db.execute("CREATE TABLE IF NOT EXISTS pins (stage TEXT PRIMARY KEY, version TEXT)")
        self.wire = wire or httpx.AsyncHTTPTransport(retries=0, trust_env=False)
        self.sem = asyncio.Semaphore(parallel)
        self.stopped = ""
        self.failures = 0
        self.reused = Counter[str]()

    def recover_interrupted(self) -> int:
        """Only after exclusive_run. Keep each reservation in the budget and out of the score."""
        recovered = 0
        self.db.execute("BEGIN IMMEDIATE")
        try:
            for number, raw in self.db.execute(
                "SELECT id,info FROM calls WHERE answer IS NULL"
            ).fetchall():
                item = json.loads(raw)
                if item.get("status") == -1:
                    item.update(status=0, interrupted=True, number=number)
                    self.db.execute(
                        "UPDATE calls SET info=? WHERE id=?", (json.dumps(item), number)
                    )
                    recovered += 1
            self.db.commit()
        except BaseException:
            self.db.rollback()
            raise
        return recovered

    def pin(self, stage: str, version: str) -> None:
        self.db.execute("INSERT OR IGNORE INTO pins VALUES (?,?)", (stage, version))
        if (
            self.db.execute("SELECT version FROM pins WHERE stage=?", (stage,)).fetchone()[0]
            != version
        ):
            raise ValueError(f"{stage} source or data changed. Use a new run identifier.")

    def events(self, stage: str) -> list[dict]:
        return [
            json.loads(x)
            for (x,) in self.db.execute(
                "SELECT info FROM calls WHERE stage=? ORDER BY id", (stage,)
            )
        ]

    def abort(self, reason: str) -> None:
        self.stopped = reason
        raise RuntimeError(reason)

    async def aclose(self) -> None:
        try:
            await self.wire.aclose()
        finally:
            self.db.close()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        scope = _active.get()
        if self.stopped:
            raise RuntimeError(self.stopped)
        raw = await request.aread()
        if str(request.url) != ENDPOINT or request.method != "POST" or len(raw) > 125_000:
            self.abort("Unapproved destination or payload size")
        data = json.loads(raw)
        limit = int(data["max_tokens"])
        if (
            data.get("model") != MODEL
            or data.get("stream")
            or not 0 < limit <= 1200
            or data.get("thinking") != {"type": "disabled"}
        ):
            self.abort("Unapproved generation settings")
        if PRIVATE.search(raw.decode("utf8")):
            self.abort(f"Private pattern blocked in {scope.stage}/{scope.ident}")
        digest = hashlib.sha256(raw).hexdigest()
        scope.occurrences[digest] += 1
        key = json.dumps([scope.stage, scope.ident, digest, scope.occurrences[digest]])
        cached = self.db.execute(
            "SELECT info,answer FROM calls WHERE key=? AND answer IS NOT NULL ORDER BY id DESC LIMIT 1",
            (key,),
        ).fetchone()
        if cached:
            scope.events.append({**json.loads(cached[0]), "replayed": True})
            self.reused[scope.stage] += 1
            return httpx.Response(200, json=json.loads(cached[1]), request=request)
        async with self.sem:
            if self.stopped:
                raise RuntimeError(self.stopped)
            reserve = 300 * (len(raw) + 1024) + 1200 * limit
            self.db.execute("BEGIN IMMEDIATE")
            try:
                count, total = self.db.execute(
                    "SELECT count(*),coalesce(sum(bill),0) FROM calls"
                ).fetchone()
                if count >= MAX_ATTEMPTS or total + reserve > LIMIT:
                    self.abort("Acceptance request or cost ceiling reached")
                record: dict[str, Any] = {
                    "case": scope.ident,
                    "request": digest,
                    "status": -1,
                    "upper_nano_usd": reserve,
                    "replayed": False,
                    "started": int(time.time()),
                }
                number = self.db.execute(
                    "INSERT INTO calls (stage,key,bill,info) VALUES (?,?,?,?)",
                    (scope.stage, key, reserve, json.dumps(record)),
                ).lastrowid
                self.db.commit()
            except BaseException:
                self.db.rollback()
                raise
            start = time.monotonic()
            answer = None
            try:
                reply = await self.wire.handle_async_request(request)
                try:
                    await reply.aread()
                finally:
                    await reply.aclose()
                record["status"] = reply.status_code
                if reply.status_code != 200:
                    if (
                        reply.status_code in {400, 401, 402, 403, 404, 422}
                        or 300 <= reply.status_code < 400
                    ):
                        self.abort(f"Provider HTTP {reply.status_code}")
                    return httpx.Response(reply.status_code, request=request)
                payload = reply.json()
                if payload.get("model") != MODEL:
                    self.abort("Provider returned a different model")
                usage = payload["usage"]
                choice = payload["choices"][0]
                message = choice["message"]
                finish = choice.get("finish_reason", "")
                counts = {k: int(usage[k]) for k in ("prompt_tokens", "completion_tokens")}
                if not counts["prompt_tokens"] or min(counts.values()) < 0:
                    self.abort("Incomplete usage information")
                prompt = counts["prompt_tokens"]
                record.update(
                    counts,
                    finish=finish,
                    model=payload.get("model"),
                    cache_hit_tokens=usage.get("prompt_cache_hit_tokens"),
                    cache_miss_tokens=usage.get("prompt_cache_miss_tokens"),
                    upper_nano_usd=300 * prompt + 1200 * counts["completion_tokens"],
                )
                # Never retain response headers, reasoning or unneeded service metadata.
                clean = {
                    "choices": [
                        {
                            "finish_reason": finish,
                            "message": {
                                k: message[k] for k in ("content", "tool_calls") if k in message
                            },
                        }
                    ],
                    "usage": {**counts, "total_tokens": sum(counts.values())},
                }
                encoded = json.dumps(clean, ensure_ascii=False)
                if PRIVATE.search(encoded):
                    self.abort(f"Unsafe model response in {scope.stage}/{scope.ident}")
                answer = encoded
                return httpx.Response(200, json=clean, request=request)
            finally:
                if answer is None:
                    # A transport retry must reuse the same observation key. Only
                    # verified responses advance the per-sample occurrence index.
                    scope.occurrences[digest] -= 1
                    if record["status"] in {-1, 200}:
                        record.update(http_status=record["status"], status=0)
                self.failures = 0 if answer else self.failures + 1
                if self.failures >= 6 and not self.stopped:
                    self.stopped = "Paused after six provider failures"
                record.update(
                    duration_ms=round(1000 * (time.monotonic() - start), 1), number=number
                )
                self.db.execute(
                    "UPDATE calls SET bill=?,info=?,answer=? WHERE id=?",
                    (record["upper_nano_usd"], json.dumps(record), answer, number),
                )
                scope.events.append(record)
                if number and number % 100 == 0:
                    print("attempt", number, scope.stage, record["status"], flush=True)
