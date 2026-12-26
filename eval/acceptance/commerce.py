"""Run the after-sales transaction oracle on disposable, provider-backed chats."""

from __future__ import annotations

import asyncio
import json
import tempfile
from collections import Counter
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from pathlib import Path

from pydantic import SecretStr
from sqlalchemy import select

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.repositories.models import AgentRunRow
from app.services.container import AppContainer, build_container
from eval.retail import aftersale_study as study
from eval.session.call_budget_study import service_for


@asynccontextmanager
async def fixture(
    provider: DeepSeekProvider, cfg: Settings, out: Path, *, aftersale: bool
) -> AsyncIterator[tuple[AppContainer, Path]]:
    """Share only the caller's model. The container owns all other resources."""
    with tempfile.TemporaryDirectory(prefix="chat-", dir=out.resolve(strict=True)) as tmp:
        root = Path(tmp)
        docs = study.ROOT / "knowledge"
        if aftersale:
            # reset() restricts its destructive transaction to this namespace.
            root = root / "eval/.tmp/aftersale-live"
            source, docs = docs, root / "knowledge"
            docs.mkdir(parents=True)
            for name in ("return_policy.md", "return_custom.md", "return_electronics.md"):
                (docs / name).write_bytes((source / name).read_bytes())
            (docs / "policy.md").write_text(study.POLICY, encoding="utf8")
        bge = not aftersale and cfg.local_embedding_force
        cross = bge and cfg.cross_encoder_force
        if (bge and not Path(cfg.local_embedding_model).is_dir()) or (
            cross and not Path(cfg.cross_encoder_model).is_dir()
        ):
            raise FileNotFoundError("Explicit local BGE mode requires local model directories")
        db = root / "fixture.sqlite"
        settings = cfg.model_copy(
            update={
                "app_env": "testing",
                "database_url": f"sqlite+aiosqlite:///{db.as_posix()}",
                "redis_url": "",
                "qdrant_url": "",
                "mcp_remote_url": "",
                "deepseek_api_key": SecretStr(""),
                "embedding_api_key": SecretStr(""),
                "embedding_base_url": "",
                "customer_tokens": {},
                "admin_api_token": SecretStr(""),
                "knowledge_dir": str(docs),
                "knowledge_publication_mode": "screened",
                "knowledge_auto_bootstrap": True,
                "unstructured_enabled": False,
                "local_embedding_enabled": bge,
                "cross_encoder_enabled": cross,
                "rate_limit_per_minute": 100000,
            }
        )
        app = await build_container(settings, seed=True)
        try:
            # service_for binds every node to the borrowed provider via ContextualLLM.
            # Only the caller owns and closes the provider.
            app.chat_service = service_for(app, settings, provider)
            if bge and (
                not app.snapshots
                or not isinstance(app.snapshots.embedder, BgeM3EmbeddingProvider)
                or (
                    cross
                    and getattr(app.chat_service.rerank_provider, "backend", None)
                    != "cross-encoder"
                )
            ):
                raise RuntimeError("The requested local BGE backend did not load")
            yield app, db
        finally:
            await app.aclose()


async def usage(app: AppContainer, attempts: list[dict]) -> dict:
    """Read only this case's committed traces, including local fast paths."""
    async with app.session_factory() as db:
        raw = await db.scalars(select(AgentRunRow.details_json).order_by(AgentRunRow.created_at))
        runs = [json.loads(value) for value in raw]
    calls = [c for r in runs for c in r.get("model_calls", [])]
    stages = Counter(c["stage"] for c in calls if "skipped" not in c)
    local = [
        r.get("stop_reason") or (r.get("events") or [{}])[-1].get("stage") or "local"
        for r in runs
        if not r.get("model_calls")
    ]
    return {
        "model_stages": dict(stages),
        "local_paths": local,
        "attempts": len(attempts),
        "prompt_tokens": sum(int(a.get("prompt_tokens") or 0) for a in attempts),
        "completion_tokens": sum(int(a.get("completion_tokens") or 0) for a in attempts),
        "model_errors": sum("error_type" in c for c in calls),
        "skipped": sum("skipped" in c for c in calls),
        "checker_unavailable": sum(
            bool(r.get("checks", {}).get("faithfulness", {}).get("unavailable")) for r in runs
        ),
        "policy_fallback": sum(
            bool(r.get("checks", {}).get("policy_facts", {}).get("fallback")) for r in runs
        ),
    }


def coverage(rows: list[dict]) -> dict:
    model = sum(bool(r["model_stages"] or r["attempts"]) for r in rows)
    local = sum(not (r["model_stages"] or r["attempts"] or r["skipped"]) for r in rows)
    return {
        "model_cases": model,
        "local_cases": local,
        "skipped_only_cases": len(rows) - model - local,
        "local_paths": dict(Counter(path for r in rows for path in r["local_paths"])),
        **{
            key: sum(r[key] for r in rows)
            for key in (
                "attempts",
                "prompt_tokens",
                "completion_tokens",
                "model_errors",
                "skipped",
                "checker_unavailable",
                "policy_fallback",
            )
        },
    }


def _inputs() -> dict[str, list[dict]]:
    inputs = {name: study.read_cases(name) for name in study.SPLITS}
    if {name: len(rows) for name, rows in inputs.items()} != {
        "dev": 76,
        "holdout": 44,
        "challenge": 48,
    }:
        raise ValueError("Incomplete after-sales acceptance set")
    return inputs


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    from eval.acceptance.meter import case, receipts

    inputs = _inputs()

    async def evaluate(split: str) -> list[dict]:
        rows = []
        async with fixture(provider, cfg, out, aftersale=True) as (app, _):
            for item in inputs[split]:
                with case("commerce", f"{split}-{item['id']}"):
                    result = await study.run_case(app, item)
                    row = {
                        key: result[key]
                        for key in ("id", "group", "goal", "pass", "database_match", "issues")
                    }
                    if not result["pass"]:
                        row.update(expected=result["expected"], state=result["state"])
                    rows.append({"split": split, **row, **await usage(app, receipts())})
        return rows

    async with asyncio.TaskGroup() as group:
        tasks = {split: group.create_task(evaluate(split)) for split in inputs}
    rows = [row for task in tasks.values() for row in task.result()]
    groups = study.aggregate(rows)
    return {
        "summary": {
            **groups["all"],
            **coverage(rows),
            "by_split": {
                name: {**study.aggregate(task.result())["all"], **coverage(task.result())}
                for name, task in tasks.items()
            },
            "by_group": {key: value for key, value in groups.items() if key != "all"},
        },
        "rows": rows,
    }
