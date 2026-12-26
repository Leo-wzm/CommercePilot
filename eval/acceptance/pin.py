"""Shared, portable input fingerprint for live and offline acceptance verification."""

from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def fingerprint(stage: str) -> str:
    base = ROOT / "eval"
    reports = base / "reports/persistent"
    paths = [
        *ROOT.glob("app/**/*.py"),
        *ROOT.glob("app/**/*.json"),
        *ROOT.glob("knowledge/**/*.md"),
        *base.glob("dataset/*.jsonl"),
        *base.glob("dataset/*.py"),
        *base.glob("dataset/*.sha256"),
        *(p for p in base.glob("*.py") if p.name != "check_release.py"),
        *(
            path
            for name in (
                "acceptance",
                "models",
                "answers",
                "retail",
                "speech",
                "session",
                "knowledge",
                "baselines",
            )
            for path in (base / name).rglob("*.py")
        ),
        *reports.glob("topic-*05.json"),
        *reports.glob("tool-boundary-inputs/*.json"),
        *reports.glob("real-kv/inputs/*.json"),
        *reports.glob("llm-study/*.jsonl"),
        reports / "grounding-first.json",
        base / "acceptance" / (stage + ".py"),
        ROOT / "uv.lock",
    ]
    h = hashlib.sha256(stage.encode())
    # Sort normalized POSIX names, not the OS-specific ordering of pathlib paths.
    for p in sorted(set(paths), key=lambda x: x.relative_to(ROOT).as_posix()):
        h.update(p.relative_to(ROOT).as_posix().encode())
        h.update(hashlib.sha256(p.read_bytes().replace(b"\r\n", b"\n")).digest())
    return h.hexdigest()
