"""Assemble independently sealed, local, two-label probes without inference."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from app.services.speech_review import prompt
from eval.speech.review_replay import REPORT, bundle, identities, key
from eval.switch_transfer import digest, save

SPLITS = "dev,unseen,controls,validation,followup,challenge"
DEST = REPORT / "review-all-4b.json"


def read(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text("utf8"))


def combine() -> None:
    data = bundle(SPLITS)
    samples = identities()["samples"]
    items = {(k, x["id"]): x for k, rows in data.items() for x in rows}
    model: dict[str, Any] = {}
    fingerprints = {}
    scores = []
    for label in ("cal", "hold", "board"):
        src = REPORT / f"review-{label}-4b.json"
        probe = read(src)
        fingerprints[src.name] = digest(src)
        meta = probe["meta"]
        if not model:
            model = meta["model"]
        if meta["model"] != model or meta["review"] is not True:
            raise ValueError("model or protocol differs")
        for vote in probe["rows"]:
            split = vote["split"]
            rec = items.pop((split, vote["id"]))
            if samples[split] != meta["datasets"][split]:
                raise ValueError("input changed")
            for tag in "AB":
                if vote["wire_" + tag] != key(prompt(rec["q"], rec["track"], tag)):
                    raise ValueError("prompt changed")
            scores.append(vote)
    if items:
        raise ValueError("incomplete coverage")
    expected = {
        "meta": dict(review=True, model=model, sources=fingerprints, datasets=samples),
        "rows": scores,
    }
    if not DEST.exists():
        save(DEST, expected)
    if read(DEST) != expected:
        raise ValueError("different stored predictions")
    print(len(scores), "samples,", 2 * len(scores), "matching prompts")


if __name__ == "__main__":
    combine()
