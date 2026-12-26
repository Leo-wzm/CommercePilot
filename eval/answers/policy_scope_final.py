"""Read a frozen policy test set. Only the inputs command is for inference."""

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path

_DATASET = Path(__file__).resolve().parents[1] / "dataset" / "policy_scope_final.jsonl"
_KNOWLEDGE = _DATASET.parents[2] / "knowledge"
_SHA256 = "99025d231df8a1bbaf0e82f1ca4134f9d52278b649afdbdd814dd51d87ede784"
_SOURCE_SHA256 = "e0214170c387e5996d312765eec01bf7a2aae9b47334b7e87a022252687ab476"
_FIELDS = {
    "id",
    "query",
    "group",
    "answerable",
    "required",
    "relevant_doc_ids",
    "reference",
    "unsupported_reason",
}


def _check(ok, message):
    if not ok:
        raise ValueError(message)


def _load_frozen():
    raw = _DATASET.read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    _check(digest == _SHA256, "Policy test data differs from its frozen SHA-256")
    rows = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    return rows, digest


def examples():
    """Return fresh labeled records for scoring after inference is complete."""
    return _load_frozen()[0]


def _sources():
    digest = hashlib.sha256()
    headings = Counter()
    files = sorted(_KNOWLEDGE.glob("*.md"), key=lambda path: path.name)
    _check(len(files) == 39, "Expected 39 policy sources")
    for path in files:
        text = path.read_text(encoding="utf-8-sig")
        digest.update(path.name.encode() + b"\0" + text.encode() + b"\0")
        for heading in re.findall(r"^## (.+)$", text, flags=re.MULTILINE):
            headings[f"{path.stem}#{heading.strip()}"] += 1
    checksum = digest.hexdigest()
    _check(checksum == _SOURCE_SHA256, "Policy texts changed since annotation")
    return headings, {path.stem for path in files}, checksum


def _filled(value):
    return isinstance(value, str) and bool(value.strip())


def audit():
    """Verify checksums, unique questions, evidence anchors and balanced strata."""
    rows, digest = _load_frozen()
    headings, sources, source_digest = _sources()
    _check(len(rows) == 80, "Unexpected example count")
    groups = Counter()
    queries = set()
    cited = set()
    for index, row in enumerate(rows, 1):
        uid = f"psf{index:03d}"
        _check(set(row) == _FIELDS and row["id"] == uid, f"{uid} fields or ID")
        _check(all(_filled(row[k]) for k in ("query", "group", "reference")), f"{uid} text")
        key = re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", row["query"]).casefold())
        _check(key and key not in queries, f"{uid} empty or duplicate question")
        queries.add(key)
        label = row["answerable"]
        reason = row["unsupported_reason"]
        _check(type(label) is bool, f"{uid} invalid answerability")
        _check(reason is None if label else _filled(reason), f"{uid} inconsistent reason")
        required = row["required"]
        _check(isinstance(required, list) and required, f"{uid} missing evidence")
        _check(all(_filled(a) and headings[a] == 1 for a in required), f"{uid} invalid section")
        _check(len(set(required)) == len(required), f"{uid} repeated section")
        docs = list(dict.fromkeys(a.split("#", 1)[0] for a in required))
        _check(docs == row["relevant_doc_ids"], f"{uid} inconsistent documents")
        cited.update(docs)
        groups[row["group"], label, len(required) > 1] += 1

    names = sorted({row["group"] for row in rows})
    _check(len(names) == 8 and cited == sources, "Incomplete group or source coverage")
    for group in names:
        for label in (True, False):
            _check(groups[group, label, False] == 2, "Unexpected single-section count")
            _check(groups[group, label, True] == 3, "Unexpected multi-section count")
    return {
        "count": len(rows),
        "sha256": digest,
        "source_sha256": source_digest,
        "sources": len(sources),
        "groups": dict(sorted(Counter(row["group"] for row in rows).items())),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("inputs", "audit"))
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    if args.command == "audit":
        print(json.dumps(audit(), ensure_ascii=False))
        return
    rows, _ = _load_frozen()
    for row in rows:
        print(json.dumps({"id": row["id"], "query": row["query"]}, ensure_ascii=False))


if __name__ == "__main__":
    main()
