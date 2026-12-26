"""Offline reserve of Chinese customer policy questions with source-bound labels.

python -m eval.answers.answer_reserve audit      # hashes, evidence, overlap, no answer text
python -m eval.answers.answer_reserve summary    # counts only
python -m eval.answers.answer_reserve inputs     # JSONL with exactly id and query

Scores are deliberately named lexical checks. Passing them does not establish
entailment, especially after negation, hypotheticals or mixed correct/incorrect
claims. Both an explicit gap and the requested topic are required on negatives.
This module never imports the application, reads .env or calls a model.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import unicodedata
from collections import Counter
from collections.abc import Iterable, Iterator
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean, median
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/policy_answer_reserve.jsonl"
FROZEN = "4de99019b2089a9e9082663b7d496be340240f886ba07e6aeda46082cb145f91"
GROUPS = ("common", "conditional", "near_value", "exception", "unsupported")
# Only curated, synthetic, local questions. No traces, customer data, generated
# responses, documents or scripts. First six = the benchmark of 313 questions.
TRANSFER = (
    "rag_eval",
    "policy_dev",
    "policy_holdout",
    "evidence_transfer",
    "evidence_transfer_confirmation",
    "evidence_transfer_final",
)
OTHER = (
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
)
Row = dict[str, Any]


def digest(t: str) -> str:
    return hashlib.sha256(t.encode("utf-8")).hexdigest()


def normalized(s: str) -> str:
    """Remove spacing and punctuation, retain decimals, units and inequality signs."""
    return "".join(
        c for c in unicodedata.normalize("NFKC", s).lower() if c.isalnum() or c in ".%~/:-≥≤_"
    )


def _query(s: str) -> str:
    return "".join(c for c in normalized(s) if c.isalnum())


def _corpus() -> dict[str, Row]:
    parts = {}
    for p in sorted((ROOT / "knowledge").glob("*.md")):
        source = p.read_text("utf-8")
        for title, body in re.findall(r"^## (.+?)\n(.*?)(?=^## |\Z)", source, re.M | re.S):
            key = f"{p.stem}#{title.strip()}"
            if key in parts:
                raise ValueError(f"Ambiguous section in {p.name}")
            parts[key] = {"key": key, "text": body.strip(), "document_sha256_lf": digest(source)}
    return parts


def lexical(row: Row, answer: str) -> Row:
    """Prespecified checks. All intents are conjunctive; alternatives live in each regex."""
    text = normalized(answer)
    matched = [item["intent"] for item in row["checks"] if re.search(item["pattern"], text)]
    missing = [item["intent"] for item in row["checks"] if item["intent"] not in matched]
    conflict = any(re.search(pattern, text) for pattern in row["contradictions"])
    return {
        "matched": matched,
        "missing": missing,
        "counterexample_pattern": conflict,
        "intent_coverage": len(matched) / len(row["checks"]),
        "lexical_pass": not missing and not conflict,
    }


def retrieval(row: Row, keys: Iterable[str], *, k: int = 3) -> Row:
    """Canonical stem#section keys, raw positions, no free slots for duplicates."""
    if k < 1:
        raise ValueError("Expected positive k")
    if isinstance(keys, str | bytes):
        raise TypeError("Expected a sequence of evidence labels")
    prefix = list(keys)[:k]
    docs = {s.partition("#")[0] for s in prefix}
    wanted = set(row["required"])
    return {
        "document_complete": set(row["relevant_doc_ids"]) <= docs if wanted else None,
        "clause_complete": wanted <= set(prefix) if wanted else None,
        "clause_recall": len(wanted.intersection(prefix)) / len(wanted) if wanted else None,
        "lure_present": row["lure"] in prefix,
    }


def examples() -> list[Row]:
    text = DATA.read_text("utf-8")
    if digest(text) != FROZEN:
        raise ValueError("Question reserve changed")
    rows = [json.loads(x) for x in text.splitlines()]
    if Counter(r["group"] for r in rows) != Counter(dict.fromkeys(GROUPS, 10)):
        raise ValueError("Expected 10 questions per group")
    if len({_query(r["query"]) for r in rows}) != 50:
        raise ValueError("Duplicate queries")
    bank = _corpus()
    for n, r in enumerate(rows, 1):
        k = r["id"]
        if k != f"par{n:03d}" or not r["query"].strip():
            raise ValueError("Discontinuous id or empty query")
        yes = r["answerable"]
        if yes != (r["group"] != "unsupported") or yes != bool(r["required"]):
            raise ValueError(f"Inconsistent answerability on {k}")
        refs = r["required"]
        docs = list(dict.fromkeys(s.partition("#")[0] for s in refs))
        if (
            len(set(refs)) != len(refs)
            or r["lure"] in refs
            or r["evidence"] != [bank.get(key) for key in refs]
            or r["near_miss"] != bank.get(r["lure"])
            or r["relevant_doc_ids"] != docs
        ):
            raise ValueError(f"Source mismatch on {k}")
        if bool(r["unsupported_reason"]) == yes or bool(r["missing_type"]) == yes:
            raise ValueError(f"Inconsistent missing-field judgement on {k}")
        if len({c["intent"] for c in r["checks"]}) != len(r["checks"]) or len(r["checks"]) < 2:
            raise ValueError(f"Invalid checks on {k}")
        passed = lexical(r, r["reference"])
        invalid = lexical(r, r["counterexample"])
        if (
            not passed["lexical_pass"]
            or not invalid["counterexample_pattern"]
            or invalid["lexical_pass"]
            or lexical(r, "")["lexical_pass"]
        ):
            raise ValueError(f"Reference/counterexample consistency failure on {k}")
        if yes and not retrieval(r, refs)["clause_complete"]:
            raise ValueError(f"Too many required clauses on {k}")
        if yes and retrieval(r, [r["lure"]])["clause_complete"]:
            raise ValueError(f"Lure counted as sufficient on {k}")
        if not yes and retrieval(r, [r["lure"]])["clause_complete"] is not None:
            raise ValueError(f"Unknown question incorrectly scorable on {k}")
    return rows


def inputs() -> list[dict[str, str]]:
    """Only use these two fields in a user prompt. Never send the full annotation."""
    return [{"id": r["id"], "query": r["query"]} for r in examples()]


def _questions(row: Row) -> Iterator[str]:
    if isinstance(row.get("query"), str):
        yield row["query"]
    for field in ("turns", "dialogue"):
        for turn in row.get(field, []):
            if isinstance(turn, str):
                yield turn
            elif isinstance(turn, dict) and isinstance(turn.get("message"), str):
                yield turn["message"]


def _prior(files: Iterable[str]) -> tuple[list[str], set[str], set[str]]:
    old: list[str] = []
    clauses: set[str] = set()
    docs: set[str] = set()
    for stem in files:
        text = DATA.with_name(stem + ".jsonl").read_text(encoding="utf-8-sig")
        for line in text.splitlines():
            if not line.strip() or line.lstrip().startswith("#"):
                continue
            row = json.loads(line)
            old.extend(_query(q) for q in _questions(row) if _query(q))
            if stem in TRANSFER:
                tags = row.get("required", [])
                clauses.update(tags)
                docs.update(x.partition("#")[0] for x in tags)
                docs.update(row.get("relevant_doc_ids", []))
    return old, clauses, docs


def _stats(scores: list[float]) -> Row:
    return {
        "mean": round(mean(scores), 4),
        "median": round(median(scores), 4),
        "max": round(max(scores), 4),
        "at_least_0_5": sum(x >= 0.5 for x in scores),
    }


def _comparisons(new: list[str], other: list[str] | None) -> Row:
    old = sorted(set(other or new))

    def grams(q: str) -> set[tuple[str, str]]:
        return set(zip(q, q[1:], strict=False))

    all_grams = [grams(q) for q in old]
    sequence = []
    jaccard = []
    for s in new:
        g = grams(s)
        candidates = [i for i, item in enumerate(old) if other is not None or item != s]
        sequence.append(
            max(SequenceMatcher(None, s, old[i], autojunk=False).ratio() for i in candidates)
        )
        jaccard.append(max(len(g & all_grams[i]) / len(g | all_grams[i]) for i in candidates))
    return {
        "reference_count": len(other or new),
        "unique_reference": len(old),
        "exact_after_normalizing": len(set(new) & set(old))
        if other is not None
        else len(new) - len(old),
        "best_sequence_ratio": _stats(sequence),
        "best_bigram_jaccard": _stats(jaccard),
        "normalized_questions_sha": digest("\n".join(old)),
    }


def overlap(rows: list[Row]) -> Row:
    previous, clauses, docs = _prior(TRANSFER)
    rest, _, _ = _prior(OTHER)
    if len(previous) != 313:
        raise ValueError("Historical retrieval inputs differ")
    questions = [_query(r["query"]) for r in rows]
    labels = {tag for r in rows for tag in r["required"]}
    documents = {doc for r in rows for doc in r["relevant_doc_ids"]}
    stats: Row = {
        "retrieval_313": _comparisons(questions, previous),
        "all_reference_sets": _comparisons(questions, previous + rest),
        "within_reserve": _comparisons(questions, None),
        "retrieval_313_shared_clauses": len(clauses & labels),
        "retrieval_313_shared_documents": len(docs & documents),
        "reference_sets": [*TRANSFER, *OTHER],
    }
    if stats["all_reference_sets"]["exact_after_normalizing"]:
        raise ValueError("Duplicates in the frozen reference set")
    return stats


def summary(rows: list[Row]) -> Row:
    return {
        "sha256_lf": FROZEN,
        "rows": len(rows),
        "groups": dict(Counter(r["group"] for r in rows)),
        "answerable": sum(r["answerable"] for r in rows),
        "unsupported": dict(Counter(r["missing_type"] for r in rows if not r["answerable"])),
        "required_per_query": dict(Counter(len(r["required"]) for r in rows)),
        "multiple_documents": sum(len(r["relevant_doc_ids"]) >= 2 for r in rows),
        "required_documents": len({v for r in rows for v in r["relevant_doc_ids"]}),
        "required_clauses": len({v for r in rows for v in r["required"]}),
        "required_positions": sum(len(r["required"]) for r in rows),
        "all_intents": sum(len(r["checks"]) for r in rows),
        "rubric_consistency": {
            "references_accepted": len(rows),
            "counterexamples_rejected": len(rows),
            "empty_rejected": len(rows),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", nargs="?", default="audit", choices=("summary", "audit", "inputs"))
    args = parser.parse_args()
    if args.mode == "inputs":
        for item in inputs():
            print(json.dumps(item, ensure_ascii=False, separators=(",", ":")))
        return
    rows = examples()
    result = summary(rows)
    if args.mode == "audit":
        result["overlap"] = overlap(rows)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
