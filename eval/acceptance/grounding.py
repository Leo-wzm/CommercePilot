"""Rejudge the six frozen sets of cited statements with the application checker."""

from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

from app.config.settings import Settings
from app.core.task import ORDER
from app.guardrails.hallucination import FaithfulnessChecker
from app.providers.deepseek import DeepSeekProvider
from app.schemas.retrieval import RetrievedChunk
from eval.answers.entailment import examples
from eval.answers.grounding_compare import queries
from eval.answers.grounding_summary import PAIRS, ROOT, validate_pairs

Row = dict[str, Any]
FROZEN = ROOT / "eval/reports/persistent/grounding-first.json"


def _inputs() -> list[Row]:
    """Check the same evidence digest as grounding_compare before starting any requests."""
    frozen = json.loads(FROZEN.read_bytes())["splits"]
    items = []
    for split, count in PAIRS.items():
        questions = queries(split)
        samples = list(examples(split))
        material = [(k, a, [c.index_text for c in cs], y) for k, a, cs, y in samples]
        raw = json.dumps(material, ensure_ascii=False, separators=(",", ":")).encode()
        if (
            len(samples) != 2 * count
            or hashlib.sha256(raw).hexdigest() != frozen[split]["evidence_digest"]
        ):
            raise ValueError(f"Grounding evidence changed in {split}")
        group = []
        for ident, answer, chunks, supported in samples:
            if not 1 <= len(chunks) <= 8:
                raise ValueError("Each statement must fit in one checker request")
            group.append(
                dict(
                    split=split,
                    id=ident,
                    supported=supported,
                    query="" if split == "reserve" else questions[ident],
                    answer=answer,
                    chunks=chunks,
                )
            )
        validate_pairs(group)
        items.extend(group)
    return items


def _cited(chunks: list[RetrievedChunk]) -> list[RetrievedChunk]:
    # The original transfer/alignment chunk identifiers include the question ID.
    return [c.model_copy(update={"chunk_id": f"e{i}"}) for i, c in enumerate(chunks, 1)]


def _summary(rows: list[Row]) -> Row:
    good, bad = rows[::2], rows[1::2]
    pairs = list(zip(good, bad, strict=True))
    return {
        "n": len(rows),
        "available": sum(r["prediction"] is not None for r in rows),
        "unavailable": sum(r["prediction"] is None for r in rows),
        "unavailable_true": sum(r["prediction"] is None for r in good),
        "unavailable_wrong": sum(r["prediction"] is None for r in bad),
        "correct": sum(r["prediction"] is r["supported"] for r in rows),
        "blocked_wrong": sum(r["prediction"] is False for r in bad),
        "blocked_true": sum(r["prediction"] is False for r in good),
        "n_pairs": len(pairs),
        "available_pairs": sum(
            a["prediction"] is not None and b["prediction"] is not None for a, b in pairs
        ),
        "pairs": sum(a["prediction"] is True and b["prediction"] is False for a, b in pairs),
    }


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    from eval.acceptance.meter import case

    checker = FaithfulnessChecker(provider)

    async def judge(item: Row) -> Row:
        split, ident = item["split"], item["id"]
        with case("grounding", f"{split}-{ident}"):
            result = await checker.check(
                query=ORDER.sub("本单", item["query"]),
                answer=ORDER.sub("本单", item["answer"]),
                chunks=_cited(item["chunks"]),
                tool_results_text="",
            )
        unavailable = not result.supported and result.rationale == "checker_unavailable"
        return dict(
            split=split,
            id=ident,
            supported=item["supported"],
            prediction=None if unavailable else result.supported,
        )

    inputs = _inputs()
    async with asyncio.TaskGroup() as group:
        tasks = [group.create_task(judge(item)) for item in inputs]
    rows = [task.result() for task in tasks]
    return {
        "summary": _summary(rows),
        "splits": {s: _summary([r for r in rows if r["split"] == s]) for s in PAIRS},
        "rows": rows,
    }
