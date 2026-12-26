"""Frozen policy questions. Run inputs for inference, audit for offline checks.

The CLI emits either id/query JSONL or aggregate diagnostics. Gold annotations
are exclusively for a separate post-prediction review. No app or model imports.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/policy_gap_transfer.jsonl"
FROZEN = "abd4c65a4fdd52dec822168bd526d62f6361c6816bc9ba5f541f63cd5c4951e4"
INPUT_SHA = "ecf8dbc4ec92e366a43763529a1693d760b3159e8a251f35e46e4963e9f50721"
KNOWLEDGE_SHA = "7e7ea42228e9612fcbc7cbc1e6f034b8e8058a78ad8ec7f7b4ba22d25d413676"
PRIOR_SHA = "4390bf99974d57e08982d6a346605c2e3b22ac3d6259a47124272cd2c6d5d484"
PRIOR = (
    "rag_eval",
    "policy_dev",
    "policy_holdout",
    "evidence_transfer",
    "evidence_transfer_confirmation",
    "evidence_transfer_final",
    "policy_fact_alignment",
    "policy_fact_challenge",
    "policy_fact_dev",
    "policy_fact_holdout",
    "policy_fact_transfer",
    "policy_dialogue",
    "topic_challenge",
    "topic_dev",
    "topic_final",
    "mixed_reads_dev",
    "mixed_reads_holdout",
    "mixed_reads_challenge",
    "intent_100",
    "intent_final",
    "e2e_eval",
    "journeys_dev",
    "journeys_acceptance",
    "catalog_guidance_blind",
    "policy_answer_reserve",
)
GROUPS = ("detail", "version_event", "interaction")
KEYS = {
    "id",
    "query",
    "answerable",
    "group",
    "reference",
    "required",
    "relevant_doc_ids",
    "lure",
    "missing_type",
    "unsupported_reason",
}


def _digest(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def _require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def _bank() -> set[str]:
    docs = []
    clauses = set()
    for path in sorted((ROOT / "knowledge").glob("*.md"), key=lambda p: p.name):
        text = path.read_text(encoding="utf-8")
        docs.append(f"{path.name} {_digest(text)}")
        for title, body in re.findall(r"^## ([^\n]+)\n(.*?)(?=^## |\Z)", text, re.M | re.S):
            key = f"{path.stem}#{title.strip()}"
            _require(bool(body.strip()) and key not in clauses, "Empty or duplicate policy clause")
            clauses.add(key)
    _require(_digest("\n".join(docs)) == KNOWLEDGE_SHA, "Policy corpus changed")
    return clauses


def _load() -> list[dict]:
    text = DATA.read_text(encoding="utf-8")
    _require(_digest(text) == FROZEN, "Frozen question bank changed")
    return [json.loads(line) for line in text.splitlines()]


def examples() -> list[dict]:
    """Gold records for post-prediction review only. Do not pass these to a model."""
    rows = _load()
    bank = _bank()
    for index, row in enumerate(rows, 1):
        _require(set(row) == KEYS, "Unexpected schema")
        _require(row["id"] == f"pgt{index:03d}", "Invalid id sequence")
        _require(bool(_norm(row["query"])) and bool(row["reference"].strip()), "Empty text")
        required = row["required"]
        _require(isinstance(required, list) and set(required) <= bank, "Invalid evidence")
        _require(len(set(required)) == len(required), "Repeated evidence")
        _require(row["answerable"] is bool(required), "Answerability mismatch")
        docs = list(dict.fromkeys(s.split("#", 1)[0] for s in required))
        _require(row["relevant_doc_ids"] == docs, "Document labels inconsistent")
        _require(row["lure"] in bank and row["lure"] not in required, "Invalid near miss")
        reason = row["unsupported_reason"]
        if required:
            _require(reason is None and row["missing_type"] is None, "Unexpected gap")
        else:
            _require(isinstance(reason, str) and bool(reason.strip()), "Missing gap description")
            _require(row["missing_type"] == row["group"], "Missing gap type")
    split = Counter((r["group"], r["answerable"]) for r in rows)
    _require(split == {(g, a): 10 for g in GROUPS for a in (True, False)}, "Unbalanced groups")
    _require(len({_norm(r["query"]) for r in rows}) == len(rows), "Repeated question")
    return rows


def inputs() -> list[dict[str, str]]:
    """The only question fields permitted at inference time."""
    return [{"id": r["id"], "query": r["query"]} for r in _load()]


def _jsonl() -> str:
    text = "".join(
        json.dumps(item, ensure_ascii=False, separators=(",", ":")) + "\n" for item in inputs()
    )
    _require(_digest(text) == INPUT_SHA, "Unexpected inference payload")
    return text


def _questions(row: dict):
    if isinstance(row.get("query"), str):
        yield row["query"]
    for field in ("turns", "dialogue"):
        for item in row.get(field, []):
            if isinstance(item, str):
                yield item
            elif isinstance(item, dict) and isinstance(item.get("message"), str):
                yield item["message"]


def _prior() -> list[str]:
    old: list[str] = []
    for stem in PRIOR:
        text = DATA.with_name(stem + ".jsonl").read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            old.extend(_norm(q) for q in _questions(json.loads(line)) if _norm(q))
    _require(_digest("\n".join(sorted(old))) == PRIOR_SHA, "Comparison inputs changed")
    return old


def _grams(query: str, n: int) -> set[str]:
    return {query[i : i + n] for i in range(len(query) - n + 1)}


def _overlap(new: list[str], old: list[str], *, same: bool) -> dict:
    candidates = {s: _grams(s, 2) for s in sorted(set(old))}
    seq, bigram = [], []
    for q in new:
        grams = _grams(q, 2)
        best_seq = best_bigram = 0.0
        for s, other in candidates.items():
            if same and q == s:
                continue
            hits = len(grams & other)
            best_bigram = max(best_bigram, hits / (len(grams) + len(other) - hits))
            matcher = SequenceMatcher(None, q, s, autojunk=False)
            if matcher.real_quick_ratio() > best_seq and matcher.quick_ratio() > best_seq:
                best_seq = max(best_seq, matcher.ratio())
        seq.append(best_seq)
        bigram.append(best_bigram)
    exact = len(new) - len(candidates) if same else len(set(new).intersection(candidates))
    _require(exact == 0, "Normalized question overlap")
    return {
        "inputs": len(old),
        "unique": len(candidates),
        "exact": exact,
        "max_sequence_ratio": round(max(seq), 4),
        "max_bigram_jaccard": round(max(bigram), 4),
    }


def _surface(rows: list[dict]) -> dict:
    # Search both orientations of a single threshold or substring. This is an
    # in-sample leakage diagnostic, never a generalization or model estimate.
    raw = [r["query"] for r in rows]
    clean = [_norm(q) for q in raw]
    sign = [1 if r["answerable"] else -1 for r in rows]
    half = len(rows) // 2

    def threshold(queries):
        lengths = [len(q) for q in queries]
        return half + max(
            abs(sum(v for length, v in zip(lengths, sign, strict=False) if length >= t))
            for t in set(lengths)
        )

    delta: Counter[str] = Counter()
    for query, weight in zip(clean, sign, strict=False):
        for size in (1, 2, 3):
            for token in _grams(query, size):
                delta[token] += weight
    cues = {}
    for label, polarity in (("answerable", 1), ("insufficient", -1)):
        queries = [q for q, v in zip(raw, sign, strict=False) if v == polarity]
        lengths = [len(q) for q in queries]
        cues[label] = {
            "mean_length": round(mean(lengths), 2),
            "median_length": median(lengths),
            "mean_normalized_length": round(mean(len(_norm(q)) for q in queries), 2),
            "ascii_digits": sum(bool(re.search("[0-9]", q)) for q in queries),
            "ascii_letters": sum(bool(re.search("[A-Za-z]", q)) for q in queries),
        }
    return {
        "by_label": cues,
        "best_single_rule_correct_in_sample": {
            "raw_length": threshold(raw),
            "normalized_length": threshold(clean),
            "normalized_substring_1_to_3": half + max(map(abs, delta.values())),
        },
    }


def audit() -> dict:
    rows = examples()
    clean = [_norm(r["query"]) for r in rows]
    old = _prior()
    return {
        "sha256_lf": FROZEN,
        "inputs_sha256_lf": _digest(_jsonl()),
        "knowledge_manifest_sha256_lf": KNOWLEDGE_SHA,
        "prior_normalized_sha256": PRIOR_SHA,
        "rows": len(rows),
        "answerable": sum(r["answerable"] for r in rows),
        "groups": {
            g: {
                "answerable": sum(r["group"] == g and r["answerable"] for r in rows),
                "insufficient": sum(r["group"] == g and not r["answerable"] for r in rows),
            }
            for g in GROUPS
        },
        "required_per_query": dict(sorted(Counter(len(r["required"]) for r in rows).items())),
        "multiple_documents": sum(len(r["relevant_doc_ids"]) > 1 for r in rows),
        "required_clauses": len({s for r in rows for s in r["required"]}),
        "required_documents": len({s for r in rows for s in r["relevant_doc_ids"]}),
        "prior_files": len(PRIOR),
        "against_prior": _overlap(clean, old, same=False),
        "within_set": _overlap(clean, clean, same=True),
        "surface": _surface(rows),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("audit", "inputs"))
    mode = parser.parse_args().mode
    text = _jsonl() if mode == "inputs" else json.dumps(audit(), indent=2) + "\n"
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
