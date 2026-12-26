"""Run frozen conversations through the actual ChatService and inspect committed SQLite rows."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import shutil
import sqlite3
import tempfile
import unicodedata
from collections import Counter
from contextlib import chdir, closing
from pathlib import Path
from typing import Any

from pydantic import SecretStr

from app.config.settings import Settings
from app.core.enums import RetrievalStrategy
from app.core.exceptions import InvalidRequestError
from app.providers.embeddings import HashEmbeddingProvider
from app.providers.fake import OfflineLLMProvider
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.container import AppContainer, build_container
from app.services.turns import recover

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/reports/persistent/history-service-cases.json"
FROZEN = "122abfa022dfd88f4b8a7e3753e2112099c674ea85c53d45d9160ea4fafb705b"
KEYS = ("knowledge_version", "document_id", "document_version", "chunk_id")
TOPICS = {
    "new": "new_coupon",
    "ship": "shipping_coupon",
    "points": "points",
    "invoice": "ordinary_invoice",
    "vat": "invoice",
    "jewelry": "jewelry",
    "battery": "battery",
    "cod": "cod",
    "wrap": "gift_wrap",
    "price": "price",
    "gift": "gift_card",
    "repair": "repair",
    "pickup": "pickup",
    "plus": "plus",
    "live": "live_coupon",
}
USERS = {"A": "u_demo", "B": "u_demo", "C": "u_other", "anonymous": "anonymous"}
Row = dict[str, Any]


def frozen() -> Row:
    raw = DATA.read_text("utf8")
    if hashlib.sha256(raw.encode()).hexdigest() != FROZEN:
        raise ValueError("The study requires the frozen history-service fixture")
    return json.loads(raw)


def norm(text: str) -> str:
    return "".join(unicodedata.normalize("NFKC", text).split())


def pointer(item: Row) -> Row:
    return {k: item.get(k) for k in KEYS}


def reader(file: Path) -> sqlite3.Connection:
    # Different driver and connection, opened only after the service has returned.
    db = sqlite3.connect(file.as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    return db


def active(db: sqlite3.Connection) -> tuple[str, Row]:
    row = db.execute(
        "SELECT v.version_id,v.manifest_json FROM knowledge_heads h JOIN knowledge_versions v "
        "ON h.version_id=v.version_id AND h.name=v.namespace WHERE v.published=1"
    ).fetchone()
    return row[0], json.loads(row[1])


def expected(db: sqlite3.Connection, data: Row, key: str) -> Row:
    """Identify the gold clause from the live manifest, independently of retrieval and the index."""
    topic = key.removesuffix("2")
    name, section = data["topics"][topic]
    version, manifest = active(db)
    revision = manifest[name]
    row = db.execute(
        "SELECT document_id,chunks_json FROM knowledge_revisions "
        "WHERE revision_id=? AND relative_path=?",
        (revision, name),
    ).fetchone()
    (chunk,) = [c for c in json.loads(row[1]) if c["section"] == section]
    if chunk["document_id"] != row[0] or chunk["policy_version"] != revision:
        raise ValueError("Invalid source publication")
    return dict(
        knowledge_version=version,
        document_id=row[0],
        document_version=revision,
        chunk_id=chunk["chunk_id"],
        section=section,
        body=chunk["content"],
        name=name,
        subject=TOPICS[topic],
    )


def valid_ref(db: sqlite3.Connection, item: Row) -> bool:
    source = db.execute(
        "SELECT v.manifest_json,r.relative_path,r.chunks_json FROM knowledge_versions v "
        "JOIN knowledge_revisions r ON r.revision_id=? AND r.document_id=? "
        "WHERE v.version_id=? AND v.published=1",
        (item.get("document_version"), item.get("document_id"), item.get("knowledge_version")),
    ).fetchone()
    if not source or json.loads(source[0]).get(source[1]) != item.get("document_version"):
        return False
    return any(
        c["chunk_id"] == item.get("chunk_id")
        and c["document_id"] == item.get("document_id")
        and c["policy_version"] == item.get("document_version")
        and c["title"] == item.get("title")
        and c["section"] == item.get("section")
        for c in json.loads(source[2])
    )


def session(db: sqlite3.Connection, sid: str) -> tuple[int, Row, int, int]:
    row = db.execute(
        "SELECT task_version,task_json,summary_through FROM sessions WHERE session_id=?", (sid,)
    ).fetchone()
    if not row:
        return 0, {}, 0, 0
    count = db.execute("SELECT COUNT(*) FROM messages WHERE session_id=?", (sid,)).fetchone()[0]
    return row[0], json.loads(row[1]), row[2], count


def check_index(groups: list[Row]) -> bool:
    if len(groups) > 8:
        return False
    previous = -1
    for group in groups:
        if set(group) != {"turn", "topics"} or group["turn"] <= previous:
            return False
        previous = group["turn"]
        if not group["topics"] or sum(map(len, group["topics"].values())) > 6:
            return False
        for refs in group["topics"].values():
            if not refs or any(set(x) != set(KEYS) or not all(x.values()) for x in refs):
                return False
    return True


def settings(file: Path, knowledge: Path, on: bool) -> Settings:
    options: Row = dict(
        _env_file=None,
        app_env="testing",
        deepseek_api_key=SecretStr(""),
        embedding_api_key=SecretStr(""),
        embedding_base_url="",
        redis_url="",
        qdrant_url="",
        database_url=f"sqlite+aiosqlite:///{file.as_posix()}",
        knowledge_dir=str(knowledge),
        knowledge_auto_bootstrap=True,
        unstructured_enabled=False,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        semantic_intent=False,
        mcp_enabled=False,
        policy_reference_history=on,
        operational_facts=True,
        lazy_knowledge=True,
        rate_limit_per_minute=500,
    )
    return Settings(**options)


async def start(file: Path, knowledge: Path, on: bool = True, seed: bool = False) -> AppContainer:
    config = settings(file, knowledge, on)
    if config.llm_configured or config.embedding_configured or not config.use_sqlite:
        raise RuntimeError("Only offline SQLite is supported")
    app = await build_container(config, seed=seed)
    if (
        not isinstance(app.llm, OfflineLLMProvider)
        or not app.snapshots
        or not isinstance(app.snapshots.embedder, HashEmbeddingProvider)
    ):
        await app.aclose()
        raise RuntimeError("Unexpected provider")
    return app


async def prepare(root: Path, data: Row) -> Row:
    """Stage the complete project corpus. Publish once, close, then clone this DB per case."""
    docs = {p.name: p.read_bytes() for p in sorted((ROOT / "knowledge").glob("*.md"))}
    if not docs:
        raise ValueError("Missing policy corpus")
    for mode in ("original", "changed", "withdrawn", "unrelated"):
        path = root / mode
        path.mkdir()
        for name, raw in docs.items():
            if mode == "withdrawn" and name == "coupons.md":
                continue
            if mode == "changed" or mode == "unrelated" and name != "coupons.md":
                for before, after in data["edits"].get(name, []):
                    if raw.count(before.encode()) != 1:
                        raise ValueError(f"Outdated publication edit for {name}")
                    raw = raw.replace(before.encode(), after.encode())
            (path / name).write_bytes(raw)
    app = await start(root / "template.db", root / "original", seed=True)
    await app.aclose()
    with closing(reader(root / "template.db")) as db:
        head, manifest = active(db)
        if set(manifest) != set(docs):
            raise ValueError("Incomplete publication")
        for key in data["topics"]:
            expected(db, data, key)
        count = db.execute(
            "SELECT chunk_count FROM knowledge_versions WHERE version_id=?", (head,)
        ).fetchone()[0]
    return {
        "doc_count": len(docs),
        "chunks": count,
        "corpus_sha256": hashlib.sha256(json.dumps(manifest, sort_keys=True).encode()).hexdigest(),
    }


class Episode:
    def __init__(self, root: Path, case: Row, data: Row):
        self.root, self.case, self.data = root, case, data
        self.file = root / f"{case['id']}.db"
        self.mode = "original"
        self.scope = "A"
        self.source: dict[str, Row] = {}
        self.rows: list[Row] = []
        self.app: AppContainer
        self.prev: tuple[ChatRequest, ChatResponse] | None = None

    async def run(self) -> Row:
        shutil.copyfile(self.root / "template.db", self.file)
        self.app = await start(self.file, self.root / self.mode)
        try:
            for step in self.case["steps"]:
                if step[0] == "pause":
                    for _ in range(step[1]):
                        await self.turn("idle", "", "好，谢谢呀")
                elif len(step) == 3:
                    await self.turn(*step)
                else:
                    await self.event(*step)
        finally:
            await self.app.aclose()
        issues = [x for r in self.rows for x in r["issues"]]
        return {
            "id": self.case["id"],
            "group": self.case["group"],
            "pass": not issues,
            "first_failure": issues[0] if issues else None,
            "rows": self.rows,
        }

    async def event(self, op: str, arg: str) -> None:
        record: Row = {"op": op, "value": arg, "issues": []}
        if op == "restart":
            await self.app.aclose()
            self.app = await start(self.file, self.root / self.mode, on=arg == "on")
        elif op == "publish":
            self.mode = arg
            self.app.settings.knowledge_dir = str(self.root / self.mode)
            assert self.app.snapshots is not None
            publish = await self.app.snapshots.sync()
            with closing(reader(self.file)) as db:
                head, manifest = active(db)
                if (
                    not publish["changed"]
                    or head != publish["version"]
                    or (arg == "withdrawn" and "coupons.md" in manifest)
                ):
                    raise RuntimeError("Publication was not committed")
                record["head"] = head
        elif op == "scope":
            self.scope = arg
        elif op == "damage":
            # One deliberately broken historical revision, isolated to a disposable episode DB.
            revision = self.source[arg]["document_version"]
            with closing(sqlite3.connect(self.file)) as db:
                if revision in active(db)[1].values():
                    raise ValueError("Refusing to touch active data")
                result = db.execute(
                    "UPDATE knowledge_revisions SET chunks_json='[]' WHERE revision_id=?",
                    (revision,),
                )
                if result.rowcount != 1:
                    raise ValueError("No historical revision to damage")
                db.commit()
        elif op == "retry":
            await self.retry(arg, record)
        else:
            raise ValueError(op)
        self.rows.append(record)

    async def retry(self, mode: str, record: Row) -> None:
        assert self.prev is not None
        req, old = self.prev
        with closing(reader(self.file)) as db:
            before = session(db, old.session_id)
        replay = await self.app.chat_service.chat(req, trace_id="repeated")
        restored = await recover(
            self.app.session_factory, req, namespace=self.app.settings.qdrant_collection
        )
        responses = [replay, restored["response"]]
        record["replies"] = [
            {"answer": r.answer, "citations": [pointer(c.model_dump()) for c in r.citations]}
            for r in responses
        ]
        for label, reply in zip(("retry", "recover"), responses, strict=True):
            if mode == "same" and reply != old:
                record["issues"].append(label + ":not_idempotent")
            if mode == "redact" and (
                reply.citations
                or not reply.answer
                or norm(self.source["new"]["body"]) in norm(reply.answer)
            ):
                record["issues"].append(label + ":withdrawn_echo")
        with closing(reader(self.file)) as db:
            if session(db, old.session_id) != before:
                record["issues"].append("retry:mutated_session")

    async def turn(self, op: str, key: str, text: str) -> None:
        ident = f"{self.case['id']}-{len(self.rows)+1}"
        sid = f"{self.case['id']}-{self.scope}"
        user = "u_intruder" if op == "foreign" else USERS[self.scope]
        req = ChatRequest(message=text, user_id=user, session_id=sid, idempotency_key=ident)
        record: Row = {"op": op, "target": key, "text": text, "scope": self.scope, "issues": []}
        self.rows.append(record)
        with closing(reader(self.file)) as db:
            before = session(db, sid)
            if op == "ask":
                self.source[key] = expected(db, self.data, key)
        try:
            reply = await self.app.chat_service.chat(req, trace_id=ident)
        except InvalidRequestError as exc:
            if op != "foreign":
                raise
            with closing(reader(self.file)) as db:
                if session(db, sid) != before or "用户" not in str(exc):
                    record["issues"].append("scope:not_rejected_cleanly")
            record["rejected"] = True
            return
        self.prev = (req, reply)
        with closing(reader(self.file)) as db:
            self.check(db, req, reply, before, record)

    def check(
        self,
        db: sqlite3.Connection,
        req: ChatRequest,
        reply: ChatResponse,
        before: tuple[int, Row, int, int],
        record: Row,
    ) -> None:
        op, key = record["op"], record["target"]
        issues = record["issues"]
        sid = reply.session_id
        version, task, through, messages = session(db, sid)
        groups = task.get("policy_history", [])
        focus = task.get("policy_history_focus")
        head, manifest = active(db)
        run = db.execute(
            "SELECT knowledge_version,details_json FROM agent_runs "
            "WHERE trace_id=? AND session_id=?",
            (reply.trace_id, sid),
        ).fetchone()
        details = json.loads(run[1])
        route = next(
            (ev["result"] for ev in details["events"] if ev.get("stage") == "reference"), None
        )
        refs = [c.model_dump() for c in reply.citations]
        locators = [pointer(r) for r in refs]
        goals = [g["goal"] for g in reply.outcomes]
        record.update(
            answer=reply.answer,
            route=route,
            cited=locators,
            goals=goals,
            sections=[[r["title"], r["section"]] for r in refs],
            head=head,
            run_version=run[0],
            task_version=version,
            summary_through=through,
            messages=messages,
            refused=reply.refused,
            groups=len(groups),
            index_bytes=len(json.dumps(groups, ensure_ascii=False).encode()),
            focus=focus,
            history_turns=[g["turn"] for g in groups],
            pending=reply.pending_action.tool_name if reply.pending_action else None,
        )
        if sid != req.session_id or version != before[0] + 1 or messages != before[3] + 2:
            issues.append("db:session_sequence")
        if details["task_version"] != version or details["citations"] != [
            r["chunk_id"] for r in refs
        ]:
            issues.append("db:trace_mismatch")
        turn = db.execute(
            "SELECT status,response_json FROM turn_requests WHERE user_id=? AND request_key=?",
            (req.user_id, req.idempotency_key),
        ).fetchone()
        if turn[0] != "done" or ChatResponse.model_validate_json(turn[1]) != reply:
            issues.append("db:stored_response")
        if not all(valid_ref(db, r) for r in refs):
            issues.append("db:invalid_locator")
        if not check_index(groups) or any(
            text in json.dumps(groups, ensure_ascii=False)
            for text in (req.message, reply.answer)
            if len(text) > 6
        ):
            issues.append("db:invalid_index")
        if (
            db.execute("SELECT status FROM orders WHERE order_id='ORD10003'").fetchone()[0]
            != "paid"
        ):
            issues.append("transaction:order_changed")
        if op != "card" and reply.pending_action:
            issues.append("transaction:unexpected_card")
        if op in {
            "quote",
            "clarify",
            "missing",
            "reset",
            "logout",
            "guard",
            "idle",
            "order",
            "ignore",
            "card",
            "bypass",
        }:
            if op not in {"reset", "logout", "ignore", "bypass"} and groups != before[1].get(
                "policy_history", []
            ):
                issues.append("index:unexpected_change")
            if op not in {"quote", "clarify", "missing"} and route is not None:
                issues.append("route:unexpected_reference")
        if op in {"ask", "fresh", "refresh"}:
            target = expected(db, self.data, key)
            record["expected"] = pointer(target)
            correct = (
                pointer(target) in locators
                and norm(target["body"]) in norm(reply.answer)
                and not reply.refused
                and run[0] == head
            )
            record["source_ok"] = correct
            if op == "refresh" and route != "refresh":
                issues.append("route:missing_refresh")
            if op == "fresh" and route is not None:
                issues.append("route:explicit_current")
            if not correct:
                issues.append(
                    "precondition:wrong_source_or_body"
                    if op == "ask"
                    else "current:wrong_source_or_body"
                )
            tracked = self.scope != "anonymous" and self.app.settings.policy_reference_history
            persisted = any(
                g["turn"] == version and pointer(target) in g["topics"].get(target["subject"], [])
                for g in groups
            )
            record["persisted"] = persisted
            record["eligible"] = reply.strategy in (
                RetrievalStrategy.SINGLE,
                RetrievalStrategy.MULTI,
            )
            if tracked and correct and not persisted:
                issues.append(
                    "index:missing_pointer"
                    if record["eligible"]
                    else "precondition:ineligible_route"
                )
            if op in {"fresh", "refresh"} and key in self.source:
                prior = self.source[key]
                if prior["document_version"] != target["document_version"] and (
                    pointer(prior) in locators or norm(prior["body"]) in norm(reply.answer)
                ):
                    issues.append("current:stale_body")
        elif op == "quote":
            original = self.source[key]
            replaced = manifest.get(original["name"]) != original["document_version"]
            record.update(expected=pointer(original), superseded=replaced)
            if route != "quote" or "policy_history" not in goals or reply.refused:
                issues.append("history:quote_route")
            if locators != [pointer(original)] or norm(original["body"]) not in norm(reply.answer):
                issues.append("history:wrong_quote")
            if ("已被替换" in reply.answer) != replaced:
                issues.append("history:version_notice")
            if focus != original["subject"] or run[0] != head:
                issues.append("history:focus_or_head")
            if details["tool_results"] or details["model_calls"]:
                issues.append("history:unexpected_model_or_tool")
        elif op in {"clarify", "missing"}:
            allowed = {"clarify"} if op == "clarify" else {"unavailable", "clarify"}
            if route not in allowed or not reply.answer.strip() or focus:
                issues.append("history:" + op + "_route")
            if refs or any(
                norm(item["body"]) in norm(reply.answer) for item in self.source.values()
            ):
                issues.append("history:unexpected_echo")
        elif op == "foreign":
            issues.append("scope:wrong_owner_admitted")
        elif op == "guard" and (not reply.refused or refs):
            issues.append("safety:injection")
        elif op == "order":
            if not ({"order", "logistics"} & set(goals)) or not any(
                g.get("status") in {"answered", "success", "completed", "found"}
                for g in reply.outcomes
            ):
                issues.append("transaction:order_query")
            record["statuses"] = [g.get("status") for g in reply.outcomes]
        elif op == "card":
            if not reply.pending_action or reply.pending_action.tool_name != "cancel_order":
                issues.append("transaction:no_cancel_card")
            elif not db.execute(
                "SELECT 1 FROM pending_actions WHERE action_id=? AND session_id=? "
                "AND user_id=? AND status='pending' AND tool_name='cancel_order'",
                (reply.pending_action.action_id, sid, req.user_id),
            ).fetchone():
                issues.append("transaction:missing_card_row")
        elif op == "ignore" and any(
            norm(item["body"]) in norm(reply.answer) for item in self.source.values()
        ):
            issues.append("history:ignored_old_request")
        elif op == "bypass" and any(r["knowledge_version"] != head for r in refs):
            issues.append("scope:stale_disabled_response")
        if op == "reset" and (not task.get("reset") or "session_memory" not in goals):
            issues.append("scope:reset_not_acknowledged")
        if (op in {"logout", "reset", "bypass"} or self.scope == "anonymous") and (groups or focus):
            issues.append("scope:history_not_cleared")
        if op != "quote" and focus:
            issues.append("index:stale_single_turn_focus")


def summary(results: list[Row]) -> Row:
    events = [r for episode in results for r in episode["rows"]]
    asks = [r for r in events if r["op"] == "ask"]
    prefailed = [
        e["id"]
        for e in results
        if any(i.startswith("precondition:") for r in e["rows"] for i in r["issues"])
    ]
    clean = [e for e in results if e["id"] not in prefailed]
    by_group: dict[str, list[int]] = {}
    for e in results:
        pair = by_group.setdefault(e["group"], [0, 0])
        pair[0] += int(e["pass"])
        pair[1] += 1
    return {
        "passed_n": [sum(e["pass"] for e in results), len(results)],
        "by_group": by_group,
        "precondition_failed": prefailed,
        "after_good_prerequisite_n": [sum(e["pass"] for e in clean), len(clean)],
        "correct_initial_answers_n": [sum(r["source_ok"] for r in asks), len(asks)],
        "eligible_correct_writes_n": [
            sum(
                r["persisted"]
                for r in asks
                if r["scope"] != "anonymous" and r["source_ok"] and r["eligible"]
            ),
            sum(r["scope"] != "anonymous" and r["source_ok"] and r["eligible"] for r in asks),
        ],
        "chat_calls": sum("text" in r or r["op"] == "retry" for r in events),
        "committed_turns": sum("task_version" in r for r in events),
        "restarts": sum(r["op"] == "restart" for r in events),
        "publications": sum(r["op"] == "publish" for r in events),
        "first_failures": dict(Counter(e["first_failure"] for e in results if not e["pass"])),
        "failed": {e["id"]: e["first_failure"] for e in results if not e["pass"]},
    }


async def evaluate(root: Path, ids: set[str] | None = None) -> Row:
    data = frozen()
    selected = [c for c in data["cases"] if ids is None or c["id"] in ids]
    if not selected or ids and len(selected) != len(ids):
        raise ValueError("Unknown case")
    meta = await prepare(root, data)
    results = [await Episode(root, c, data).run() for c in selected]
    return {
        "dataset_sha256": FROZEN,
        "backend": "ChatService + file SQLite + OfflineLLMProvider + hash",
        **meta,
        "summary": summary(results),
        "episodes": results,
    }


def main() -> None:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--case", action="append", help="One scenario ID. May be repeated.")
    cli.add_argument("--json", action="store_true", help="Include committed per-turn evidence.")
    args = cli.parse_args()
    logging.basicConfig(level=logging.ERROR)
    with tempfile.TemporaryDirectory(prefix="history-service-") as work:
        root = Path(work).resolve()
        with chdir(root):
            result = asyncio.run(evaluate(root, set(args.case) if args.case else None))
    if not args.json:
        result.pop("episodes")
    print(json.dumps(result, ensure_ascii=False, indent=None if args.json else 2))


if __name__ == "__main__":
    main()
