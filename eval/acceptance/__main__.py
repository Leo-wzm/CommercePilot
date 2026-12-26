"""Opt-in DeepSeek regression on frozen synthetic fixtures. No application database or .env."""

from __future__ import annotations

import argparse
import asyncio
import importlib
import json
import logging
import os
import re
import sqlite3
import sys
import tempfile
from collections.abc import Iterator
from contextlib import chdir, closing, contextmanager
from pathlib import Path

import httpx
from pydantic import SecretStr

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider
from eval.acceptance.meter import GuardedTransport, accounting
from eval.acceptance.pin import fingerprint
from eval.fixture_store import scratch
from eval.models.provider_study import HOST, MODEL, PRIVATE, read_key

ROOT = Path(__file__).resolve().parents[2]
SUITES = (
    "intent",
    "grounding",
    "tools",
    "prefix",
    "speech",
    "policy",
    "generation",
    "e2e",
    "commerce",
    "dialogue",
    "context",
)


@contextmanager
def exclusive_run(folder: Path) -> Iterator[None]:
    """A process crash releases the OS lock; a surviving lock file is harmless."""
    path = folder / "active.lock"
    if path.is_symlink() or (path.exists() and path.stat().st_nlink != 1):
        raise ValueError("Invalid run lock")
    with closing(sqlite3.connect(path, isolation_level=None, timeout=0)) as lock:
        try:
            lock.execute("BEGIN EXCLUSIVE")
        except sqlite3.OperationalError as exc:
            raise RuntimeError("Run already active or lock unavailable") from exc
        yield


def safe_name(name: str) -> str:
    if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,49}", name):
        raise ValueError("Use a new lowercase run name")
    return name


def save(path: Path, data: dict) -> None:
    raw = json.dumps(data, ensure_ascii=False, indent=1, allow_nan=False)
    # A long hexadecimal prompt digest can look like a telephone number.
    cleaned = re.sub(r"\b[a-fA-F0-9]{64}\b", "", raw)
    if PRIVATE.search(cleaned):
        raise ValueError("Output withheld: private content pattern")
    with path.open("x", encoding="utf8", newline="\n") as f:
        f.write(raw + "\n")


def configuration(key: SecretStr, models: Path | None) -> Settings:
    cfg = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url="sqlite+aiosqlite:///:memory:",
        deepseek_api_key=key,
        deepseek_base_url=HOST,
        deepseek_model=MODEL,
        llm_max_retries=3,
        customer_tokens={},
        admin_api_token=SecretStr(""),
        demo_customer=True,
        rate_limit_per_minute=10000,
        redis_url="",
        qdrant_url="",
        mcp_remote_url="",
        embedding_api_key=SecretStr(""),
        embedding_base_url="",
        knowledge_dir=str(ROOT / "knowledge"),
        knowledge_publication_mode="screened",
        knowledge_auto_bootstrap=True,
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        local_embedding_force=False,
        cross_encoder_force=False,
        unstructured_enabled=False,
        unstructured_force=False,
    )
    if models is not None:
        emb = models / "bge-small-zh-v1.5"
        rerank = models / "bge-reranker-base"
        if not (emb.is_dir() and rerank.is_dir()):
            raise ValueError("Offline BGE weights required")
        cfg = cfg.model_copy(
            update={
                "local_embedding_enabled": True,
                "cross_encoder_enabled": True,
                "local_embedding_force": True,
                "cross_encoder_force": True,
                "local_embedding_model": str(emb),
                "cross_encoder_model": str(rerank),
            }
        )
    return cfg


async def execute(key: SecretStr, folder: Path, stages: list[str], models: Path | None) -> None:
    with tempfile.TemporaryDirectory(dir=folder) as tmp, chdir(tmp):
        meter = GuardedTransport(folder / "attempts.sqlite")
        async with httpx.AsyncClient(
            transport=meter, base_url=HOST, trust_env=False, follow_redirects=False, timeout=55
        ) as client:
            interrupted = meter.recover_interrupted()
            if interrupted:
                print("Recovered unknown requests", interrupted, flush=True)
            for stage in stages:
                output = folder / (stage + ".json")
                implementation = importlib.import_module("eval.acceptance." + stage)
                local = models if stage in {"dialogue", "generation", "e2e"} else None
                pin = fingerprint(stage) + ("-bge" if local else "-hash")
                meter.pin(stage, pin)
                if output.exists():
                    completed = json.loads(output.read_bytes())
                    if (
                        output.is_symlink()
                        or completed.get("stage") != stage
                        or completed.get("source") != pin
                        or completed.get("usage") != accounting(meter.events(stage))
                    ):
                        raise ValueError("Existing report does not match its run")
                    print("already complete", stage, flush=True)
                    continue
                print("start", stage, flush=True)
                cfg = configuration(key, local)
                result = await implementation.run(DeepSeekProvider(cfg, client), cfg, folder)
                if meter.stopped:
                    raise RuntimeError(meter.stopped)
                if not pin.startswith(fingerprint(stage)):
                    raise RuntimeError("Input changed while running")
                events = meter.events(stage)
                report = accounting(events)
                if report["pending"] or not report["ok"]:
                    raise RuntimeError("No verified live completion or unresolved attempt")
                result.update(
                    stage=stage, model=MODEL, source=pin, usage=report, replayed=meter.reused[stage]
                )
                save(output, result)
                print("completed", stage, report, flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--execute", action="store_true")
    p.add_argument("--key-file", type=Path)
    p.add_argument("--run", required=True, type=safe_name)
    p.add_argument(
        "--models", type=Path, help="Optional directory of local BGE and reranker weights"
    )
    p.add_argument("stages", nargs="+", choices=SUITES)
    args = p.parse_args()
    if not (args.execute and args.key_file):
        p.error("Requires --execute and an explicit key file")
    logging.disable(logging.CRITICAL)
    folder = scratch(ROOT) / "acceptance" / args.run
    if folder.resolve() != folder:
        raise ValueError("Unexpected run directory link")
    folder.mkdir(exist_ok=True, parents=True)
    models = args.models.resolve() if args.models else None
    os.environ.update(HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1")
    with exclusive_run(folder):
        asyncio.run(execute(read_key(args.key_file), folder, args.stages, models))


if __name__ == "__main__":
    try:
        main()
    except Exception as caught:
        error: BaseException = caught
        while isinstance(error, BaseExceptionGroup):
            error = error.exceptions[0]
        # Never print network responses, secrets, raw validation input or request headers.
        frames = []
        tb = error.__traceback__
        while tb:
            frames.append((Path(tb.tb_frame.f_code.co_filename).name, tb.tb_lineno))
            tb = tb.tb_next
        print("Stopped", type(error).__name__, frames[-6:], file=sys.stderr)
        if (
            isinstance(error, ValueError | RuntimeError)
            and re.fullmatch(r"[A-Za-z0-9 ,:./_-]{1,100}", str(error))
            and not PRIVATE.search(str(error))
        ):
            print(str(error), file=sys.stderr)
        sys.exit(1)
