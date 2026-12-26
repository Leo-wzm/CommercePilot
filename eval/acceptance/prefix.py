"""Matched DeepSeek cache observations. A proposal is scored, never dispatched."""

from __future__ import annotations

from collections import Counter
from math import ceil
from pathlib import Path
from statistics import median

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider
from eval.acceptance.tools import proposal_wire
from eval.answers.section_scores import paired
from eval.models import provider_tools as study
from eval.models.qwen_kv import grade

INPUTS = Path(__file__).resolve().parents[1] / "reports/persistent/real-kv/inputs"


def _usage(events: list[dict]) -> dict:
    # A case can include failed transport attempts before the successful observation.
    successes = [e for e in events if e["status"] == 200]
    if len(successes) != 1:
        raise ValueError("Expected one successful prefix observation")
    event = successes[0]
    prompt = event["prompt_tokens"]
    hit = event.get("cache_hit_tokens")
    miss = event.get("cache_miss_tokens")
    if prompt <= 0 or any(x is not None and not 0 <= x <= prompt for x in (hit, miss)):
        raise ValueError("Invalid cache counters")
    if hit is not None and miss is not None and hit + miss != prompt:
        raise ValueError("Unbalanced cache counters")
    return {
        "prompt_tokens": prompt,
        "completion_tokens": event["completion_tokens"],
        "cache_hit_tokens": hit,
        "cache_miss_tokens": miss,
        "replayed": event["replayed"],
        "duration_ms": None if event["replayed"] else event["duration_ms"],
    }


def _summary(items: list[dict]) -> dict:
    times = sorted(i["duration_ms"] for i in items if not i["replayed"])
    prompt = sum(i["prompt_tokens"] for i in items)
    measured = [i for i in items if i["cache_hit_tokens"] is not None]
    hit = sum(i["cache_hit_tokens"] for i in measured)
    denominator = sum(i["prompt_tokens"] for i in measured)
    return {
        "n": len(items),
        "ok": sum(i["ok"] for i in items),
        "n_stop": sum(i["allow_stop"] for i in items),
        "stop": sum(i["allow_stop"] and i["ok"] for i in items),
        "invocations": sum(bool(i["actual_calls"]) for i in items),
        "categories": dict(Counter(i["status"] for i in items)),
        "prompt_tokens": prompt,
        "completion_tokens": sum(i["completion_tokens"] for i in items),
        "cache_observations": len(measured),
        "cache_hit_tokens": hit if measured else None,
        "cache_hit_share": round(hit / denominator, 6) if denominator else None,
        "replayed": len(items) - len(times),
        "live_n": len(times),
        "p50_ms": median(times) if times else None,
        "p95_ms": times[ceil(0.95 * len(times)) - 1] if times else None,
    }


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    from eval.acceptance.meter import case, receipts

    rows = []
    arms = study.ARMS
    # Keep the fixture's seeded shuffle and rotate the first arm in each serial trio.
    for n, row in enumerate(study.load(INPUTS)):
        offset = n % len(arms)
        for arm in arms[offset:] + arms[:offset]:
            with case("prefix", f"{row['id']}-{arm}"):
                request = row["variants"][arm]
                reply = await provider.generate(**request, temperature=0, max_tokens=128)
                usage = _usage(receipts())
                result = grade(proposal_wire(reply), row, arm)
            rows.append(
                {
                    "step": n + 1,
                    "id": row["id"],
                    "skill": row["skill"],
                    "arm": arm,
                    "allow_stop": row["allow_stop"],
                    "actual_calls": len(reply.tool_calls),
                    "ok": result["ok"],
                    "status": result["status"],
                    **usage,
                }
            )
    groups = {a: [r for r in rows if r["arm"] == a] for a in arms}
    outcomes = {a: {r["id"]: r["ok"] for r in items} for a, items in groups.items()}
    return {
        "summary": {
            "model": cfg.deepseek_model,
            "source_sha256": study.HASH,
            "arms": {a: _summary(items) for a, items in groups.items()},
            "before_after": paired(outcomes["baseline"], outcomes["guided"]),
            "layout_only": paired(outcomes["early"], outcomes["guided"]),
        },
        "rows": rows,
    }
