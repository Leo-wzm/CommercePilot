"""Optional exact-version editorial approval before policy parsing or embedding.

This is a local file-based operator boundary. Only the deployment owner must
have write access to the approval file. Nothing in the chat API approves files.
"""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import InvalidRequestError
from app.guardrails.public_material import policy_text_issue
from app.retrieval.unstructured_parser import list_knowledge_files

_HEX = re.compile(r"[a-f0-9]{64}")
_TICKET = re.compile(r"[A-Za-z][A-Za-z0-9_-]{2,39}")
_REJECT = "政策版本未获审核。请核对发布单与待发布文件清单。"


def source_bytes(root: Path, path: Path) -> bytes:
    try:
        resolved = path.resolve(strict=True)
        if not resolved.is_relative_to(root):
            raise InvalidRequestError("knowledge symlink escapes configured directory")
        return resolved.read_bytes()
    except (OSError, RuntimeError) as exc:
        raise InvalidRequestError("knowledge source unavailable during sync; retry") from exc


def file_digests(root: Path) -> dict[str, str]:
    if not root.is_dir():
        raise InvalidRequestError("knowledge directory unavailable during sync")
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(source_bytes(root, path)).hexdigest()
        for path in list_knowledge_files(root)
    }


def candidate(settings: Settings) -> dict[str, Any]:
    """No auto-approval. The draft intentionally lacks a release ticket."""
    root = Path(settings.knowledge_dir).resolve()
    files = file_digests(root)
    if any(policy_text_issue(name) for name in files):
        raise InvalidRequestError("请复核政策文件名。")
    return {"schema": 1, "collection": settings.qdrant_collection, "ticket": "", "files": files}


def _unique(items: list[tuple[str, Any]]) -> dict[str, Any]:
    data: dict[str, Any] = {}
    for k, v in items:
        if k in data:
            raise ValueError("duplicate field")
        data[k] = v
    return data


@dataclass(frozen=True)
class Approval:
    ticket: str
    digest: str
    files: dict[str, str]

    def check(self, observed: dict[str, str]) -> None:
        if self.files != observed:
            raise InvalidRequestError(_REJECT)

    def check_file(self, name: str, digest: str) -> None:
        if self.files.get(name) != digest:
            raise InvalidRequestError(_REJECT)


def approval(settings: Settings, root: Path) -> Approval | None:
    if settings.knowledge_publication_mode != "reviewed":
        return None
    try:
        path = Path(settings.knowledge_review_file).resolve(strict=True)
        if path.is_relative_to(root) or not path.is_file() or path.stat().st_size > 2_000_000:
            raise ValueError("invalid approval location")
        raw = path.read_bytes()
        data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=_unique)
        if not isinstance(data, dict) or set(data) != {"schema", "ticket", "files", "collection"}:
            raise ValueError("invalid envelope")
        ticket = data["ticket"]
        files = data["files"]
        if (
            type(data["schema"]) is not int
            or data["schema"] != 1
            or data["collection"] != settings.qdrant_collection
            or not isinstance(ticket, str)
            or not _TICKET.fullmatch(ticket)
            or not isinstance(files, dict)
            or any(not isinstance(v, str) or not _HEX.fullmatch(v) for v in files.values())
        ):
            raise ValueError("invalid release record")
        return Approval(ticket, hashlib.sha256(raw).hexdigest(), files)
    except (OSError, RuntimeError, ValueError, RecursionError):
        raise InvalidRequestError(_REJECT) from None


def preflight(settings: Settings, root: Path) -> Approval | None:
    record = approval(settings, root)
    if record is not None:
        # Check the full set first so a missing last file cannot cause uploads
        # of earlier files. Individual bytes are matched again before parsing.
        record.check(file_digests(root))
    return record


def check_release(
    settings: Settings, root: Path, record: Approval | None, observed: dict[str, str]
) -> None:
    if record:
        record.check(observed)
        if approval(settings, root) != record:
            raise InvalidRequestError("发布审核单已变化，请重新审核。")
