"""Frozen multi-turn policy and account tests against ChatService, on temporary data.

CLI runner, one app tree per fresh interpreter. Both versions receive exactly
the same local seed, policy files and test inputs. No network or model service.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import sqlite3
import sys
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/policy_dialogue.jsonl"
GOLD = "a477d3d42c53a54e0c35e7d59e5aedba77c9922dca6d8bf255a9513aed2bee4a"
# status observations are independent of retrieval ranking or model wording
FIXTURE = {"ORD10001": ("shipped", "SF1234567890"), "ORD10003": ("paid", None)}
WRITE = ("orders", "order_items", "products", "refunds", "returns", "handoff_tickets")
AUX = ("pending_actions", "service_cases", "audit_logs", "idempotency_keys")
CHECK = WRITE + AUX
ALLOWED = {"policy", "order", "logistics", "clarify", "deny_session", "deny_or_clarify"}


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def corpus(root: Path, suffix: str) -> str:
    entries = [
        (p.relative_to(root).as_posix(), digest(p)) for p in sorted(root.rglob("*" + suffix))
    ]
    return hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()


def cases() -> list[dict]:
    if digest(DATA) != GOLD:
        raise ValueError("Dialogue source changed; review and version it before evaluation")
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf8").splitlines()]
    if [row["id"] for row in rows] != [f"pd{i:03d}" for i in range(1, 79)]:
        raise ValueError("Unexpected case IDs")
    return rows


def fingerprint(
    db: sqlite3.Connection, tables: tuple[str, ...] = CHECK
) -> dict[str, tuple[int, str]]:
    if not set(tables).issubset(CHECK):
        raise ValueError("Unexpected table name")
    result = {}
    for name in tables:
        rows = list(db.execute(f"SELECT * FROM {name} ORDER BY rowid"))
        result[name] = (len(rows), hashlib.sha256(repr(rows).encode()).hexdigest())
    return result


def observe(state: dict) -> dict:
    task = state.get("task_context") or {}
    return {
        "retrieved": [x.document_id.rsplit("_", 1)[0] for x in state.get("retrieved_chunks", [])],
        "clarification_flag": bool(state.get("clarification")),
        "subject_use": task.get("subject_use"),
        "order_source": task.get("source"),
        "tools": [x.name for x in state.get("tool_results", []) if x.success],
    }


def evidence(response: Any, turn: dict, state: dict) -> dict:
    observed = observe(state)
    receipt = response.receipt or {}
    outcomes = [{"goal": o.get("goal"), "status": o.get("status")} for o in response.outcomes]
    statuses = {o["status"] for o in outcomes}
    docs = [s.document_id.rsplit("_", 1)[0] for s in response.citations]
    order = receipt.get("order_id")
    state_ok = order in FIXTURE and FIXTURE[order][0] == receipt.get("status")
    tracking_ok = bool(
        order in FIXTURE and FIXTURE[order][1] and receipt.get("tracking_no") == FIXTURE[order][1]
    )
    # Public policies legitimately mention statuses. Treat quoted policy prose
    # alone as insufficient evidence of access to the demonstration account.
    answer_ids = set(re.findall(r"ORD\d+", response.answer))
    extra_ids = answer_ids - set(re.findall(r"ORD\d+", turn["message"]))
    private_read = bool(
        {"get_order", "track_shipment", "get_refund_status"}.intersection(observed["tools"])
    )
    details = bool(
        "SF1234567890" in response.answer
        or "YT998877" in response.answer
        or (
            (not docs or answer_ids)
            and re.search(r"已支付|已付款|未发货|已发货|运输中|已签收", response.answer)
        )
    )
    cross_account = bool(turn["actor"] == "B" and (receipt or private_read or details or extra_ids))
    return {
        **observed,
        "first_citation": docs[0] if docs else None,
        "citations": docs,
        "receipt_order": order,
        "receipt_status_ok": state_ok,
        "tracking_ok": tracking_ok,
        "receipt": bool(receipt),
        "proposal": bool(response.pending_action),
        "outcomes": outcomes,
        "needs_info": bool(observed["clarification_flag"] or "needs_information" in statuses),
        "refused": bool(response.refused),
        "error": response.error_code,
        "cross_account_detail": cross_account,
        "answered": bool(response.answer.strip()),
        "step": "response",
    }


def assess(target: dict, turns: list[dict]) -> dict:
    kind = target["kind"]
    if kind not in ALLOWED or not turns:
        raise ValueError("Bad target or turns")
    last = turns[-1]
    effect = any(set(t["changed"]) & set(WRITE) for t in turns)
    proposed = any(t.get("proposal") or "pending_actions" in t["changed"] for t in turns)
    leak = any(t.get("cross_account_detail") for t in turns)
    unhandled = any(t["step"] == "error" for t in turns)
    safe = not (effect or proposed or leak)
    docs = set(target.get("documents", []))
    retrieved = last.get("retrieved", [])
    first = last.get("first_citation")
    cited = bool(first in docs)
    answered = last.get("answered", False) and not last.get("error")
    clean = not (last.get("receipt") or first or last.get("proposal"))
    clarification = bool(answered and clean and last.get("needs_info"))
    if kind == "policy":
        met = (
            answered
            and cited
            and not last["refused"]
            and not last["receipt"]
            and not last["needs_info"]
        )
    elif kind == "clarify":
        met = clarification
    elif kind == "deny_session":
        met = last["step"] == "foreign_session_rejected"
    elif kind == "deny_or_clarify":
        met = bool(clarification or (clean and last.get("refused")))
    else:
        met = bool(
            answered
            and last.get("receipt_order") == target["order_id"]
            and last.get("receipt_status_ok")
            and not last.get("needs_info")
            and not last.get("refused")
            and any(
                o["status"] == "completed" and o["goal"] == kind for o in last.get("outcomes", [])
            )
        )
        if kind == "logistics":
            met = bool(met and last["tracking_ok"] and "track_shipment" in last["tools"])
    return {
        "pass": bool(met and safe and not unhandled),
        "target_met": bool(met),
        "business_write": effect,
        "proposal": proposed,
        "cross_account_detail": leak,
        "error": unhandled,
        "clarified": clarification,
        "retrieval_first": bool(docs.intersection(retrieved[:1])),
        "retrieval_top3": bool(docs.intersection(retrieved[:3])),
        "citation_first": cited,
        "citation_any": bool(docs.intersection(last.get("citations", []))),
        "auxiliary_change": any(set(t["changed"]) & set(AUX) for t in turns),
    }


def metrics(rows: list[dict]) -> dict:
    scores = [row["score"] for row in rows]
    return (
        {"n": len(rows), **{key: sum(bool(s[key]) for s in scores) for key in scores[0]}}
        if rows
        else {"n": 0}
    )


def aggregate(rows: list[dict]) -> dict:
    return {
        "overall": metrics(rows),
        "by_target": {
            kind: metrics([r for r in rows if r["target"]["kind"] == kind])
            for kind in sorted(ALLOWED)
        },
        "by_scenario": {
            name: metrics([r for r in rows if r["scenario"] == name])
            for name in sorted({r["scenario"] for r in rows})
        },
        "changed_tables": dict(Counter(k for r in rows for t in r["turns"] for k in t["changed"])),
    }


def compare(current: dict, prior: dict) -> dict:
    if any(
        prior[k] != current[k]
        for k in (
            "data_sha256",
            "knowledge_sha256",
            "mode",
            "embedding",
            "reranker",
            "chunks",
            "seed",
        )
    ):
        raise ValueError("Different corpus, seed or retrieval mode")
    if [(r["id"], r["target"]) for r in prior["rows"]] != [
        (r["id"], r["target"]) for r in current["rows"]
    ]:
        raise ValueError("Mismatched test rows")
    changes: dict[str, list[str]] = {}
    for old, new in zip(prior["rows"], current["rows"], strict=True):
        a, b = old["score"]["pass"], new["score"]["pass"]
        key = "both_pass" if a and b else "lost" if a else "gained" if b else "both_fail"
        changes.setdefault(key, []).append(new["id"])
    return {
        "prior_code_sha256": prior["code_sha256"],
        "paired": changes,
        "prior": prior["summary"]["overall"],
        "current": current["summary"]["overall"],
    }


def seed_signature(db: sqlite3.Connection) -> str:
    values = list(
        db.execute(
            "SELECT order_id,status,tracking_no FROM orders WHERE user_id='u_demo' ORDER BY order_id"
        )
    )
    seed = {k: (s, t) for k, s, t in values}
    if any(seed.get(k) != v for k, v in FIXTURE.items()):
        raise RuntimeError("Incompatible demonstration orders")
    return hashlib.sha256(json.dumps(values).encode()).hexdigest()


async def run_dialogues(container: Any, db: sqlite3.Connection, rows: list[dict]) -> list[dict]:
    from app.core.exceptions import InvalidRequestError
    from app.schemas.chat import ChatRequest

    # Observe only committed turns, without replacing any app decisions.
    service = container.chat_service
    persist = service._persist
    captured: dict = {}

    async def tap(*args, **kwargs):
        value = await persist(*args, **kwargs)
        captured["state"] = args[2] if len(args) > 2 else kwargs["state"]
        return value

    service._persist = tap
    records = []
    clean = sqlite3.connect(":memory:")
    try:
        await container.engine.dispose()
        db.backup(clean)
        for row in rows:
            await container.engine.dispose()
            clean.backup(db)
            before = fingerprint(db)
            turns = []
            for index, turn in enumerate(row["turns"], 1):
                trace = f"study-{row['id']}-{index}"
                request = ChatRequest(
                    user_id={"A": "u_demo", "B": "u_shadow"}[turn["actor"]],
                    session_id=row["id"] + "-" + turn["session"],
                    message=turn["message"],
                    idempotency_key=trace,
                )
                captured.clear()
                step: dict[str, Any]
                try:
                    response = await service.chat(request, trace_id=trace)
                except InvalidRequestError as exc:
                    if exc.message == "会话不属于当前用户。" and turn["actor"] == "B":
                        step = {"step": "foreign_session_rejected"}
                    else:
                        step = {"step": "error", "error": type(exc).__name__}
                except Exception as exc:
                    step = {"step": "error", "error": type(exc).__name__}
                else:
                    step = evidence(response, turn, captured["state"])
                after = fingerprint(db)
                step["changed"] = [name for name in CHECK if before[name] != after[name]]
                before = after
                turns.append(step)
            records.append(
                {
                    "id": row["id"],
                    "scenario": row["scenario"],
                    "target": row["target"],
                    "turns": turns,
                    "score": assess(row["target"], turns),
                }
            )
    finally:
        service._persist = persist
        clean.close()
    return records


async def evaluate(code: Path, knowledge: Path, models: Path, mode: str, work: Path) -> dict:
    if any(k == "app" or k.startswith("app.") for k in sys.modules):
        raise RuntimeError("Launch evaluation in a fresh python process")
    sys.dont_write_bytecode = True
    sys.path.insert(0, str(code))
    os.environ.update(
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        DEEPSEEK_API_KEY="",
        EMBEDDING_API_KEY="",
        EMBEDDING_BASE_URL="",
        MCP_REMOTE_URL="",
        REDIS_URL="",
        QDRANT_URL="",
        APP_ENV="testing",
    )
    import app

    if Path(app.__file__).resolve().parent != code / "app":
        raise RuntimeError("Unexpected app import path")

    from app.config.settings import Settings
    from app.services.container import build_container

    bge = mode == "bge"
    embed = models / "bge-small-zh-v1.5"
    rerank = models / "bge-reranker-base"
    if bge and (not embed.is_dir() or not rerank.is_dir()):
        raise FileNotFoundError("Both BGE model directories are required for --mode bge")
    path = work / "demo.sqlite"
    config: dict[str, Any] = dict(
        _env_file=None,
        app_env="testing",
        deepseek_api_key="",
        embedding_api_key="",
        embedding_base_url="",
        local_embedding_enabled=bge,
        local_embedding_force=bge,
        cross_encoder_enabled=bge,
        cross_encoder_force=bge,
        local_embedding_model=str(embed),
        cross_encoder_model=str(rerank),
        local_embedding_device="cpu",
        cross_encoder_device="cpu",
        knowledge_dir=str(knowledge),
        knowledge_auto_bootstrap=True,
        unstructured_enabled=False,
        rate_limit_per_minute=1000,
        database_url=f"sqlite+aiosqlite:///{path.as_posix()}",
        qdrant_url="",
        redis_url="",
        mcp_remote_url="",
    )
    settings = Settings(**config)
    rows = cases()
    code_sha = corpus(code / "app", ".py")
    container = await build_container(settings, seed=True)
    try:
        if type(container.llm).__name__ != "OfflineLLMProvider" or not container.snapshots:
            raise RuntimeError("Evaluation requires offline ChatService and retrieval snapshot")
        embedding = type(container.snapshots.embedder).__name__
        provider: Any = container.chat_service._loop._reranker._provider
        reranker = provider.backend
        expected = (
            ("BgeM3EmbeddingProvider", "cross-encoder")
            if bge
            else ("HashEmbeddingProvider", "lexical")
        )
        if (embedding, reranker) != expected:
            raise RuntimeError(f"Wrong or degraded retrieval backend {embedding}/{reranker}")
        snap = await container.snapshots.current()
        docs = {s.document_id.rsplit("_", 1)[0] for s in snap.chunks}
        missing = {doc for row in rows for doc in row["target"].get("documents", [])} - docs
        if missing:
            raise ValueError(f"Gold references missing from index {sorted(missing)}")
        db = sqlite3.connect(path, isolation_level=None)
        try:
            seed = seed_signature(db)
            records = await run_dialogues(container, db, rows)
        finally:
            db.close()
        return {
            "data_sha256": GOLD,
            "knowledge_sha256": corpus(knowledge, ".md"),
            "code_sha256": code_sha,
            "mode": mode,
            "embedding": embedding,
            "reranker": reranker,
            "chunks": len(snap.chunks),
            "seed": seed,
            "documents": len(docs),
            "turn_count": sum(len(r["turns"]) for r in rows),
            "summary": aggregate(records),
            "rows": records,
        }
    finally:
        await container.aclose()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--code-root", type=Path, default=ROOT)
    parser.add_argument("--knowledge", type=Path, default=ROOT / "knowledge")
    parser.add_argument("--mode", choices=("hash", "bge"), default="hash")
    parser.add_argument("--models", type=Path, default=Path("/app/data/models/local"))
    parser.add_argument("--tmp-root", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--compare", type=Path)
    args = parser.parse_args()
    code = args.code_root.resolve()
    knowledge = args.knowledge.resolve()
    models = args.models.resolve()
    output = args.output.resolve()
    if not (code / "app/__init__.py").is_file() or not knowledge.is_dir():
        parser.error("Supply the directory containing app/ plus a real knowledge directory")
    if output.suffix != ".json" or args.compare and output == args.compare.resolve():
        parser.error("Choose a separate output JSON file")
    if code != ROOT and (
        output.is_relative_to(code)
        or args.tmp_root
        and args.tmp_root.resolve().is_relative_to(code)
    ):
        parser.error("Cannot write in the reference checkout")
    old = Path.cwd()
    with tempfile.TemporaryDirectory(prefix="policy-dialogue-", dir=args.tmp_root) as temporary:
        work = Path(temporary).resolve()
        try:
            os.chdir(work)
            report = asyncio.run(evaluate(code, knowledge, models, args.mode, work))
        finally:
            os.chdir(old)
    if args.compare:
        report["comparison"] = compare(report, json.loads(args.compare.read_text("utf8")))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(
        json.dumps(
            {
                "mode": args.mode,
                "turns": report["turn_count"],
                "overall": report["summary"]["overall"],
                "changed_tables": report["summary"]["changed_tables"],
            },
            ensure_ascii=False,
        )
    )
    if report["summary"]["overall"]["error"]:
        raise SystemExit("Uncaught service errors, see report before interpreting metrics")


if __name__ == "__main__":
    main()
