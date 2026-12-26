"""Blind, passage-conditioned policy assertions for offline verification.

One pair has the same citations on both sides. Judgments apply to these sections
(including their headings), not to unstated platform conventions or external law.
* entailment: each material claim follows from the cited evidence.
* contradiction: at least one assertion conflicts with an explicit rule.
* neutral: at least one assertion is not established, without explicit conflict.
Only entailment counts as supported. Explanations, IDs and classes are for the
evaluator only. Passing them to a model would invalidate the comparison.

"single" uses one section, "mixed" adds a distractor, "combined" requires facts
from both sections for the supported answer. These are fixed citations, not a
retrieval or end-to-end customer service test. Keep reserve results separate
from development/tuning data.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypedDict

from app.retrieval.chunking import chunk_markdown
from app.retrieval.cleaning import normalize_text
from app.retrieval.ingest import category_for_stem
from app.schemas.retrieval import RetrievedChunk

DATA = (Path(__file__).resolve().parents[1] / "dataset") / "claim_reserve.jsonl"
KNOWLEDGE = DATA.parents[2] / "knowledge"
# Normalize CRLF to LF before hashing to support Windows and Linux checkouts.
DATA_SHA256_LF = "22d72a87d142a6cfc415cef1bf840dec7603797dc5fb458f0321e32a48e427a6"
SOURCE_SHA256_LF = "e49c09f3392ea389aeeff6b19b45cf878ce18826e1d6a000392965cf1db4efe4"
Relation = Literal["entailment", "contradiction", "neutral"]


class Reference(TypedDict):
    document: str
    section: str


class Pair(TypedDict):
    id: str
    group: str
    evidence: list[Reference]
    composition: Literal["single", "mixed", "combined"]
    good: str
    bad: str
    bad_relation: Literal["contradiction", "neutral"]
    reason: str


@dataclass(frozen=True)
class Replay:
    id: str
    answer: str
    chunks: list[RetrievedChunk]
    citation_chunk_ids: list[str]
    supported: bool
    relation: Relation


def load_pairs() -> list[Pair]:
    raw = DATA.read_text(encoding="utf-8")
    if hashlib.sha256(raw.encode()).hexdigest() != DATA_SHA256_LF:
        raise ValueError("The frozen reserve annotations have changed")
    return [json.loads(line) for line in raw.splitlines()]


def _citations(pairs: list[Pair]) -> dict[tuple[str, str], RetrievedChunk]:
    refs = {(ref["document"], ref["section"]) for row in pairs for ref in row["evidence"]}
    digest = hashlib.sha256()
    selected: dict[tuple[str, str], RetrievedChunk] = {}
    for stem in sorted({doc for doc, _ in refs}):
        source = f"{stem}.md"
        text = (KNOWLEDGE / source).read_text(encoding="utf-8")
        digest.update((stem + "\0" + text + "\0").encode())
        chunks = chunk_markdown(
            text,
            document_id=f"{stem}_{hashlib.sha256(source.encode()).hexdigest()[:12]}",
            title=stem,
            category=category_for_stem(stem),
            source=source,
        )
        for doc, heading in refs:
            if stem != doc:
                continue
            section = normalize_text(heading, join_hard_breaks=False)
            matches = [chunk for chunk in chunks if chunk.section == section]
            if len(matches) != 1:
                raise ValueError(f"Expected one cited chunk for {source} / {heading}")
            selected[doc, heading] = matches[0]
    if digest.hexdigest() != SOURCE_SHA256_LF:
        raise ValueError("Policy source changed. Re-adjudicate before using the reserve.")
    return selected


def cases(split: str = "reserve") -> Iterator[Replay]:
    """Return policy-fact replays without loading another split or running a verifier."""
    if split != "reserve":
        raise ValueError("This module only provides the reserve split")
    pairs = load_pairs()
    bank = _citations(pairs)
    for pair in pairs:
        refs = [(ref["document"], ref["section"]) for ref in pair["evidence"]]
        for side in ("good", "bad"):
            chunks = [bank[key].model_copy(deep=True) for key in refs]
            yield Replay(
                id=f"{pair['id']}-{side}",
                answer=pair["good"] if side == "good" else pair["bad"],
                chunks=chunks,
                citation_chunk_ids=[chunk.chunk_id for chunk in chunks],
                supported=side == "good",
                relation="entailment" if side == "good" else pair["bad_relation"],
            )


def examples(split: str = "reserve") -> Iterator[tuple[str, str, list[RetrievedChunk], bool]]:
    """Match eval.answers.entailment.examples. Only the answer and passages are model input."""
    for replay in cases(split):
        yield replay.id, replay.answer, replay.chunks, replay.supported


def relations() -> dict[str, Relation]:
    """Return the three-way references for scoring after inference."""
    return {replay.id: replay.relation for replay in cases()}
