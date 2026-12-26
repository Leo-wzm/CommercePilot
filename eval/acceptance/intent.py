"""Compare three prompt revisions, literal example overlap, and an independent final split."""

from __future__ import annotations

import asyncio
import re
from pathlib import Path

from app.agents.nodes.intent import IntentClassifier
from app.config.settings import Settings
from app.prompts.intent import INTENT_SYSTEM, INTENT_SYSTEM_V1, INTENT_SYSTEM_V2
from app.providers.deepseek import DeepSeekProvider
from eval.acceptance.meter import case
from eval.runner import INTENT_PATH, load_jsonl


class ObservedClassifier(IntentClassifier):
    original: str | None = None

    async def _resolve(self, query, fallback, parsed):
        self.original = parsed.label.value if parsed is not None else None
        return await super()._resolve(query, fallback, parsed)


def count(rows: list[dict]) -> dict:
    return dict(
        n=len(rows),
        raw_correct=sum(r["raw"] == r["gold"] for r in rows),
        correct=sum(r["predicted"] == r["gold"] for r in rows),
        fallback=sum(r["raw"] is None for r in rows),
        changed=sum(r["raw"] is not None and r["raw"] != r["predicted"] for r in rows),
    )


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    original = load_jsonl(INTENT_PATH)
    final = load_jsonl(INTENT_PATH.with_name("intent_final.jsonl"))
    examples = set(re.findall(r"「([^」]+)」\s*→", INTENT_SYSTEM))
    if (len(original), len(final), sum(row["query"] in examples for row in original)) != (
        100,
        112,
        15,
    ):
        raise ValueError("Unexpected routing cohort")

    async def one(group: str, row: dict, prompt: str, version: str, overlay: bool) -> dict:
        obs = ObservedClassifier(
            provider, system_prompt=prompt, prompt_version=version, apply_overlay=overlay
        )
        with case("intent", f"{group}-{row['id']}"):
            pred = await obs.classify(row["query"])
        return dict(
            split=group,
            id=row["id"],
            overlap=row["query"] in examples,
            gold=row["intent"],
            raw=obs.original,
            predicted=pred.label.value,
        )

    summary = {}
    items = []
    for group, src, prompt, version, overlay in [
        ("v1", original, INTENT_SYSTEM_V1, "intent_v1", False),
        ("v2", original, INTENT_SYSTEM_V2, "intent_v2", False),
        ("v3", original, INTENT_SYSTEM, "intent_v3", True),
        ("final", final, INTENT_SYSTEM, "intent_v3", True),
    ]:
        rows = list(
            await asyncio.gather(*(one(group, row, prompt, version, overlay) for row in src))
        )
        summary[group] = {
            **count(rows),
            "without_examples": count([r for r in rows if not r["overlap"]]),
        }
        items.extend(rows)
    return {"rows": items, "summary": summary}
