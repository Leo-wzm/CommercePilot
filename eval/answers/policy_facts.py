"""Offline policy grounding replay. No database, LLM or network requests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from app.core.enums import DocumentCategory
from app.guardrails.policy_facts import check_policy_facts
from app.retrieval.chunking import chunk_markdown
from app.schemas.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval" / "dataset"
SOURCES = [
    "app/guardrails/policy_values.py",
    "app/guardrails/policy_facts.py",
    "app/agents/nodes/faithfulness.py",
    "eval/answers/policy_facts.py",
]


class Replay(BaseModel):
    id: str
    query: str
    answer: str
    chunks: list[RetrievedChunk]
    citation_chunk_ids: list[str]
    refused: bool = False
    supported: bool | None = None
    judge_supported: bool | None = None
    knowledge_version: str | None = None
    split: str = "external"
    error: str = "unlabelled"


def digest(file: Path) -> str:
    return hashlib.sha256(file.read_bytes()).hexdigest()


def catalog() -> tuple[dict[str, RetrievedChunk], str]:
    """Use the application parser. Stem-based IDs avoid absolute-path hashes."""
    files = sorted((ROOT / "knowledge").glob("*.md"))
    bundle = hashlib.sha256()
    table = {}
    for file in files:
        text = file.read_text("utf-8")
        bundle.update(f"{file.name}\n{text}\n".encode())
        items = chunk_markdown(
            text,
            document_id=file.stem,
            title=text.splitlines()[0].lstrip("# "),
            category=DocumentCategory.FAQ,
            source=file.name,
        )
        table.update({chunk.chunk_id: chunk for chunk in items})
    version = bundle.hexdigest()
    for chunk in table.values():
        chunk.knowledge_version = version
    return table, version


def _jsonl(source: Path) -> Iterator[dict[str, Any]]:
    for line in source.read_text("utf-8-sig").splitlines():
        if line.strip():
            yield json.loads(line)


def cases(split: str, chunks: dict[str, RetrievedChunk]) -> Iterator[Replay]:
    for pair in _jsonl(DATA / f"policy_fact_{split}.jsonl"):
        assert pair["split"] == split
        refs = pair["refs"]
        selected = [chunks[name] for name in pair["uncited"] + refs]
        for kind in ("faithful", "mutated"):
            yield Replay(
                id=pair["id"] + "-" + kind,
                query=pair["query"],
                answer=pair[kind],
                chunks=selected,
                citation_chunk_ids=refs,
                split=split,
                error=pair["error"],
                supported=kind == "faithful",
            )


def _digits(text: str) -> set[str]:
    return set(re.findall(r"\d+(?:\.\d+)?", text))


def score(sample: Replay) -> dict[str, Any]:
    visible = [
        c
        for c in sample.chunks[:6]
        if not sample.knowledge_version or c.knowledge_version == sample.knowledge_version
    ]
    if len({c.knowledge_version for c in visible if c.knowledge_version}) > 1 or len(
        visible
    ) != len({c.chunk_id for c in visible}):
        visible = []
    cited = [c for c in visible if c.chunk_id in sample.citation_chunk_ids]
    stale = len(visible) < len(sample.chunks[:6])
    row: dict[str, Any] = {
        "id": sample.id,
        "split": sample.split,
        "error": sample.error,
        "supported": sample.supported,
        "judge_supported": sample.judge_supported,
        "refused": sample.refused,
        "stale_evidence": stale,
        "cited_chunks": len(cited),
        "unknown_citation_count": len(set(sample.citation_chunk_ids) - {c.chunk_id for c in cited}),
    }
    if sample.refused:
        return row
    if not cited:
        row["citation_error"] = True
        return row
    started = time.perf_counter_ns()
    naive = _digits(sample.answer) - _digits("\n".join(c.index_text for c in cited))
    after_digits = time.perf_counter_ns()
    typed = check_policy_facts(sample.answer, cited, query=sample.query, mode="typed")
    after_typed = time.perf_counter_ns()
    anchored = check_policy_facts(sample.answer, cited, query=sample.query)
    after_anchor = time.perf_counter_ns()
    v1 = check_policy_facts(sample.answer, cited, query=sample.query, mode="anchored_v1")
    after_v1 = time.perf_counter_ns()
    row["decisions"] = {
        "digits": "conflict" if naive else "pass",
        "typed": typed.decision,
        "anchored": anchored.decision,
        "anchored_v1": v1.decision,
    }
    row["time_us"] = {
        "digits": (after_digits - started) // 1000,
        "typed": (after_typed - after_digits) // 1000,
        "anchored": (after_anchor - after_typed) // 1000,
        "anchored_v1": (after_v1 - after_anchor) // 1000,
    }
    if sample.judge_supported is not None:
        row["decisions"]["semantic"] = "pass" if sample.judge_supported else "conflict"
        row["decisions"]["combined"] = anchored.decision if sample.judge_supported else "conflict"
    elif sample.split in {"dev", "holdout", "challenge"}:
        row["decisions"]["optimistic_control"] = "pass"
    row["claim_count"] = len(anchored.claims)
    row["reason"] = anchored.reason
    row["claims"] = [
        {
            "unit": item.unit,
            "span": item.span,
            "decision": item.decision,
            "reason": item.reason,
            "evidence": [{"chunk_id": ref.chunk_id, "span": ref.span} for ref in item.evidence],
        }
        for item in anchored.claims
    ]
    return row


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    result: dict[str, Any] = {
        "total": len(rows),
        "refused": sum(row["refused"] for row in rows),
        "no_valid_citations": sum(bool(row.get("citation_error")) for row in rows),
        "with_stale_chunks": sum(row["stale_evidence"] for row in rows),
        "unknown_citations": sum(row["unknown_citation_count"] > 0 for row in rows),
        "scored": sum("decisions" in row for row in rows),
        "methods": {},
    }
    methods = sorted({k for row in rows for k in row.get("decisions", {})})
    for method in methods:
        subset = [r for r in rows if method in r.get("decisions", {})]
        decisions = Counter(r["decisions"][method] for r in subset)
        bad = [r for r in subset if r["supported"] is False]
        good = [r for r in subset if r["supported"] is True]
        missed = [r["id"] for r in bad if r["decisions"][method] != "conflict"]
        false_flags = [r["id"] for r in good if r["decisions"][method] == "conflict"]
        hits = len(bad) - len(missed)
        summary: dict[str, Any] = {
            "n": len(subset),
            "decisions": dict(decisions),
            "labelled_errors": len(bad),
            "labelled_faithful": len(good),
            "errors_flagged": hits,
            "faithful_flagged": len(false_flags),
            "error_recall": round(hits / len(bad), 4) if bad else None,
            "alert_precision": round(hits / (hits + len(false_flags)), 4)
            if hits or false_flags
            else None,
            "false_flag_rate": round(len(false_flags) / len(good), 4) if good else None,
            "miss_ids": missed,
            "false_flag_ids": false_flags,
        }
        times = sorted(r["time_us"][method] for r in subset if method in r["time_us"])
        if times:
            summary["latency_us"] = {
                f"p{p}": times[math.ceil(len(times) * p / 100) - 1] for p in [50, 95]
            }
        if bad:
            summary["by_error"] = {
                k: {
                    "n": sum(row["error"] == k for row in bad),
                    "hits": sum(
                        row["error"] == k and row["decisions"][method] == "conflict" for row in bad
                    ),
                }
                for k in sorted({row["error"] for row in bad})
            }
        result["methods"][method] = summary
    return result


def export_pairs(output: Path, split: str) -> None:
    table, _ = catalog()
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8", newline="\n") as stream:
        for name in ["dev", "holdout", "challenge"] if split == "all" else [split]:
            for sample in cases(name, table):
                stream.write(sample.model_dump_json() + "\n")


def quote_control(chunks: dict[str, RetrievedChunk]) -> dict[str, int]:
    """Identity checks, not evidence of generalisation to paraphrases."""
    totals = Counter(
        check_policy_facts(text, [ref], query="相关政策").decision
        for ref in chunks.values()
        for text in (ref.content, ref.index_text)
    )
    return {
        "checks": sum(totals.values()),
        **{key: totals[key] for key in ("matched", "abstain", "conflict")},
    }


def evaluate(external: Path | None, split: str) -> dict[str, Any]:
    table, version = catalog()
    splits = ["dev", "holdout", "challenge"] if split == "all" else [split]
    if external:
        samples = [Replay.model_validate(item) for item in _jsonl(external)]
        for sample in samples:
            sample.split = "external"
        data = {"input": digest(external)}
        splits = ["external"]
    else:
        samples = [item for name in splits for item in cases(name, table)]
        data = {name: digest(DATA / f"policy_fact_{name}.jsonl") for name in splits}
        if len(splits) > 1:
            docs = {
                name: {c.document_id for s in samples if s.split == name for c in s.chunks}
                for name in splits
            }
            if sum(map(len, docs.values())) != len(set.union(*docs.values())):
                raise ValueError("a document crossed evaluation splits")
    if not samples or len({s.id for s in samples}) != len(samples):
        raise ValueError("Need non-empty rows with unique IDs")
    rows = [score(item) for item in samples]
    summary = {part: summarize([r for r in rows if r["split"] == part]) for part in splits}
    return {
        "scope": "Cited-claim contradiction detection before rewrite. Abstentions are not alerts. No paid/model calls.",
        "control": "optimistic_control is scripted acceptance, not actual model performance",
        "dataset_sha256": data,
        "verbatim_control": quote_control(table) if not external else None,
        "local_catalog_sha256": version if not external else None,
        "source_sha256": {p: digest(ROOT / p) for p in SOURCES},
        "summary": summary,
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--split", choices=["dev", "holdout", "challenge", "all"], default="dev")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export", type=Path)
    args = parser.parse_args()
    if args.export:
        if args.export.suffix != ".jsonl" or args.input or args.output:
            parser.error("use --export <path>.jsonl only with --split")
        export_pairs(args.export, args.split)
        return
    if not args.output:
        parser.error("provide --output <path>.json")
    if (
        args.output.suffix != ".json"
        or args.input
        and args.output.resolve() == args.input.resolve()
    ):
        parser.error("provide a separate .json output file")
    result = evaluate(args.input, args.split)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(
        json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    for name, stats in result["summary"].items():
        print(
            name, {key: stats[key] for key in ("total", "refused", "no_valid_citations", "scored")}
        )
        for method, metrics in stats["methods"].items():
            print(method, {k: v for k, v in metrics.items() if k != "by_error"})


if __name__ == "__main__":
    main()
