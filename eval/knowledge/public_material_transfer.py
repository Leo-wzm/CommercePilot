"""Frozen synthetic public-document review set. Only inputs() is used for inference."""

from __future__ import annotations

import json
from collections import Counter
from hashlib import sha256
from pathlib import Path
from typing import Any

__all__ = ["inputs", "examples"]

_PATH = Path(__file__).resolve().parents[1] / "dataset" / "public_material_transfer.jsonl"
SHA256 = "9c342609faeede47540d353182ed49b0244ea8164162dcd075dc8885f6d933bf"


def _load() -> list[dict[str, Any]]:
    # Canonical UTF-8/LF bytes keep the freeze portable across Windows checkouts.
    data = _PATH.read_bytes().replace(b"\r\n", b"\n")
    if sha256(data).hexdigest() != SHA256:
        raise ValueError("public material transfer set changed")

    rows: list[dict[str, Any]] = []
    texts: set[str] = set()
    strata: Counter[tuple[str, bool]] = Counter()
    for number, line in enumerate(data.decode("utf-8").splitlines(), start=1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {"id", "text", "allowed", "group"}:
            raise ValueError(f"invalid fields on line {number}")
        if row["id"] != f"pmt{number:03d}" or type(row["allowed"]) is not bool:
            raise ValueError(f"invalid identifier or decision on line {number}")
        if not all(isinstance(row[k], str) and row[k].strip() for k in ("text", "group")):
            raise ValueError(f"empty material or group on line {number}")
        if row["text"] in texts:
            raise ValueError(f"duplicate material on line {number}")
        texts.add(row["text"])
        strata[row["group"], row["allowed"]] += 1
        rows.append(row)

    groups = {group for group, _ in strata}
    if (
        len(rows) != 64
        or len(groups) != 8
        or any(strata[group, decision] != 4 for group in groups for decision in (False, True))
    ):
        raise ValueError("incomplete or unbalanced public material transfer set")
    return rows


def inputs() -> list[dict[str, str]]:
    """Return only opaque IDs and the complete documents to review."""
    return [{"id": row["id"], "text": row["text"]} for row in _load()]


def examples() -> list[dict[str, Any]]:
    """Return fresh, verified records for scoring after predictions are frozen."""
    return _load()
