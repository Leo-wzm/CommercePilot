"""Frozen, offline retail-clause benchmark. Call examples() only after predictions are sealed."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

__all__ = ["audit", "inputs", "examples"]

_ROOT = Path(__file__).resolve().parents[2]
_FILE = _ROOT / "eval" / "dataset" / "retail_clauses_hidden.jsonl"
_SHA256 = "0d54ce8f1ba7c995918837f7304ba5065c017303e7a80a7dd406671b66e9a9cd"
_FIELDS = {"id", "query", "answerable", "required", "group", "reference", "gap"}


def _checked() -> list[dict[str, Any]]:
    raw = _FILE.read_bytes()
    if hashlib.sha256(raw).hexdigest() != _SHA256:
        raise ValueError("Dataset bytes do not match the frozen SHA-256.")
    sections = {
        f"{path.stem}#{line[3:].strip()}"
        for path in (_ROOT / "knowledge").glob("*.md")
        for line in path.read_text(encoding="utf-8-sig").splitlines()
        if line.startswith("## ")
    }
    records: list[dict[str, Any]] = []
    groups = {"single": 0, "sibling": 0, "cross": 0}
    known = dict.fromkeys(groups, 0)
    queries: set[str] = set()
    for n, line in enumerate(raw.decode("utf-8").splitlines(), start=1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != _FIELDS or row["id"] != f"rc{n:03d}":
            raise ValueError(f"Unexpected record at line {n}.")
        needed = row["required"]
        if (
            not isinstance(needed, list)
            or not needed
            or any(not isinstance(section, str) or section not in sections for section in needed)
            or len(set(needed)) != len(needed)
        ):
            raise ValueError(f"Invalid source binding at line {n}.")
        files = {section.split("#", 1)[0] for section in needed}
        category = "single" if len(needed) == 1 else "sibling" if len(files) == 1 else "cross"
        if (
            row["group"] != category
            or type(row["answerable"]) is not bool
            or not isinstance(row["gap"], str)
            or row["answerable"] == bool(row["gap"].strip())
            or any(
                not isinstance(row[k], str) or not row[k].strip() for k in ("query", "reference")
            )
        ):
            raise ValueError(f"Inconsistent record at line {n}.")
        question = "".join(row["query"].split()).casefold()
        if question in queries:
            raise ValueError(f"Repeated question at line {n}.")
        queries.add(question)
        groups[category] += 1
        known[category] += int(row["answerable"])
        records.append(row)
    if any(groups[g] != 24 or known[g] < 18 for g in groups):
        raise ValueError("Dataset does not meet the sampling plan.")
    return records


def audit() -> dict[str, int | str]:
    """Check the frozen bytes, schema, source references and sampling plan without showing labels."""
    return {"count": len(_checked()), "sha256": _SHA256}


def inputs() -> list[dict[str, str]]:
    """Expose only blind inputs. No source labels, hints or reference text."""
    return [{"id": row["id"], "query": row["query"]} for row in _checked()]


def examples() -> list[dict[str, Any]]:
    """Load references for scoring only after all systems' outputs have been frozen."""
    return _checked()


if __name__ == "__main__":
    print(json.dumps(audit()))
