"""Isolated real API + built frontend for browser tests; never uses the demo DB."""

import os
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
os.chdir(ROOT)
sys.path.insert(0, str(ROOT))
work = tempfile.TemporaryDirectory(prefix="commercepilot-browser-")
os.environ.update(
    MCP_REMOTE_URL="",
    DEMO_CUSTOMER="true",
    APP_ENV="testing",
    CUSTOMER_TOKENS="{}",
    ADMIN_API_TOKEN=os.environ.get("CP_FIXTURE_KEY", ""),
    DEEPSEEK_API_KEY="",
    EMBEDDING_API_KEY="",
    REDIS_URL="",
    QDRANT_URL="",
    LOCAL_EMBEDDING_ENABLED="false",
    CROSS_ENCODER_ENABLED="false",
    UNSTRUCTURED_ENABLED="false",
    DATABASE_URL=f"sqlite+aiosqlite:///{(Path(work.name) / 'e2e.db').as_posix()}",
    LOG_LEVEL="WARNING",
)
subprocess.run([sys.executable, "-m", "app.cli", "init", "--seed"], check=True)
import uvicorn  # noqa: E402

uvicorn.run("app.asgi:app", host="127.0.0.1", port=18080)
