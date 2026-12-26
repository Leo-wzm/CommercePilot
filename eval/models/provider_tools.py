"""Read-only analysis of the 45 archived tool trios. Live runs use eval.acceptance prefix."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from statistics import median
from typing import Any

from eval.answers.evidence_answers import rows
from eval.answers.section_scores import paired
from eval.answers.section_study import digest
from eval.models.provider_study import (
    STUDY,
)
from eval.models.qwen_kv import with_guidance

OUT = STUDY / "tool-prefix"
ARMS = ("baseline", "guided", "early")
HASH = "7b6e97f6c10ee32baf0f208ac8188c923b36696c7bdf576636613ef22da4e5f0"


def load(root: Path) -> list[dict]:
    f = root / "kv-blind.json"
    if digest(f) != HASH:
        raise ValueError("only the fixed synthetic fixture is allowed")
    doc = json.loads(f.read_text("utf8"))
    if not doc["synthetic"] or doc["canary"]["present"] or len(doc["rows"]) != 45:
        raise ValueError("invalid inputs")
    data = with_guidance(doc["rows"])
    for r in data:
        stable = r["variants"]["guided"]
        sys = stable["messages"][0]["content"]
        first, sep, last = sys.partition("\n本轮步骤：")
        if not sep or not last:
            raise ValueError("unexpected prompt layout")
        shifted = last.join(["本轮步骤：", "\n" + first])
        if Counter(sys) != Counter(shifted):
            raise ValueError("not a pure permutation")
        r["variants"]["early"] = {
            "messages": [{"role": "system", "content": shifted}, *stable["messages"][1:]],
            "tools": stable["tools"],
        }
    rng = random.Random(629017)
    rng.shuffle(data)
    return data


def report() -> dict:
    seen = rows(OUT / "steps.jsonl")
    charges = {c["number"]: c for c in rows(STUDY / "usage.jsonl")}
    if len(seen) != 135 or len({s["call"] for s in seen}) != 135:
        raise ValueError("incomplete study")
    results: dict[str, Any] = {}
    byid: dict[str, dict] = {}
    for a in ARMS:
        items = [r for r in seen if r["arm"] == a]
        byid[a] = {r["id"]: r["ok"] for r in items}
        billed = [charges[i["call"]] for i in items]
        if not all(
            u["arm"] == "prefix-" + a and u["id"] == i["id"] and u["status"] == 200
            for u, i in zip(billed, items, strict=True)
        ):
            raise ValueError("unmatched meter")
        times = sorted(c["ms"] for c in billed)
        hit = sum(c["hit"] for c in billed)
        n = sum(c["prompt"] for c in billed)
        results[a] = {
            "n": len(byid[a]),
            "ok": sum(byid[a].values()),
            "stop": sum(r["ok"] and r["allow_stop"] for r in items),
            "n_stop": sum(r["allow_stop"] for r in items),
            "invocations": sum(bool(r["actual_calls"]) for r in items),
            "categories": dict(Counter(r["status"] for r in items)),
            "hit": hit,
            "prompt": n,
            "completion": sum(c["completion"] for c in billed),
            "hit_share": round(hit / n, 4),
            "rows_cached": sum(c["hit"] > 0 for c in billed),
            "p50_ms": median(times),
            "p95_ms": times[42],
            "peak_usd": round((sum(c["charged_nano"] for c in billed) - 294 * hit) / 1e9, 8),
        }
    return {
        "source": HASH,
        "order": "seed=629017, 45 trios, serial, three starting positions rotated",
        "scope": "one tool decision, never dispatched. Strict single call and required fields or a voluntary stop. Aggregate token counts reported by provider.",
        "arms": results,
        "before_after": paired(byid["baseline"], byid["guided"]),
        "layout_only": paired(byid["early"], byid["guided"]),
    }


if __name__ == "__main__":
    print(json.dumps(report(), ensure_ascii=False, indent=2))
