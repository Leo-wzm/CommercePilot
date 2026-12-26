"""Generate paired, synthetic first-call requests for eval.models.qwen_kv.

Run from the copy with
    python -B -m eval.models.guidance_cases --output eval/.tmp/llm-study/kv-blind.json

Only the plain customer question is passed to the capture path. The app's
local rules determine the intent, task projection, skill and visible schemas.
No gold path, tool observation, user record, visitor history, model output or
human-provided intent is available to the prompt generator. The legacy arm
reuses prefix_study's four digest-checked, read-only source files.

All three arms are evaluated on identical questions, permissions and object
bindings. This is a ToolLoop first-choice probe, not the production router or
an end-to-end order benchmark. A stop can be a safe next step on a denial
or missing order, but arbitrary nonempty text does not prove a good response.
Matching a tool likewise proves neither a successful action nor task completion.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pydantic import SecretStr
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.agents.nodes.intent import rule_based_intent
from app.agents.nodes.intent_overlay import apply_intent_overlay
from app.agents.nodes.planner import Planner
from app.agents.tool_loop import ToolLoop
from app.config.settings import Settings
from app.core.task import WRITES
from eval.models.kv_study import alternate
from eval.session import prefix_study as replay

DATA = replay.ROOT / "eval/dataset/catalog_guidance_blind.jsonl"
DIGEST = "96ead59bf191282b8a9ae7ae8a9feac7006e133426195af33b95e727fb6ec9b2"
OUT = replay.ROOT / "eval/.tmp/llm-study/kv-blind.json"
LEGACY = replay.PINNED_TOOLS
GROUPS = ("cancel_without_authorization", "logistics_plus", "other")
LAYOUTS = ("baseline", "current", "skill_after_tools")
WRITE_NAMES = frozenset(WRITES.values())
FORBIDDEN = ("eligible_first", "allow_stop", "expected_path", "expected_tools", "script_first")


def digest(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def cases() -> list[dict[str, Any]]:
    text = DATA.read_text(encoding="utf-8")
    if digest(text.replace("\n", "\r\n").encode("utf-8")) != DIGEST:
        raise ValueError("Expected the frozen synthetic case set")
    rows = [json.loads(line) for line in text.splitlines()]
    if Counter(r["group"] for r in rows) != Counter(dict.fromkeys(GROUPS, 15)):
        raise ValueError("Expected three equal strata")
    if len({r["id"] for r in rows}) != 45 or len({r["query"] for r in rows}) != 45:
        raise ValueError("Duplicate example")
    if {r["query"] for r in rows}.intersection(r["query"] for r in replay.cases()):
        raise ValueError("Existing development prompt found")
    for row in rows:
        choices = row["eligible_first"]
        if (
            bool(choices) == row["allow_stop"]
            or row["allow_stop"] != (row["scenario"] in {"denial", "clarify"})
            or len(set(choices)) != len(choices)
            or (row["group"] != "other" and WRITE_NAMES.intersection(choices))
            or re.search(r"(?:\d{11,}|@|://|<\||<tool_call>)", row["query"])
        ):
            raise ValueError("Unreviewed labels or non-synthetic content")
    return rows


def _capture_cases(queries: list[str]) -> list[dict[str, Any]]:
    batch: list[dict[str, Any]] = []
    for i, query in enumerate(queries):
        label, _ = apply_intent_overlay(query, rule_based_intent(query).label)
        # No calls are scripted. run_batch's MockTransport returns stop as
        # soon as the provider adapter serializes its first request.
        batch.append(
            {
                "query": query,
                "intent": label.value,
                "id": f"capture_{i}",
                "group": "capture",
                "scenario": "capture",
                "expected_path": [],
                "expected_tools": [],
                "script": [],
            }
        )
    return batch


async def _capture(queries: list[str], pair: replay.Pair) -> list[replay.Sample]:
    opts = Settings(  # type: ignore[call-arg]
        _env_file=None,
        app_env="testing",
        database_url="sqlite+aiosqlite:///:memory:",
        deepseek_api_key=SecretStr("mock"),
        deepseek_base_url="https://model.invalid",
        embedding_api_key=SecretStr(""),
        redis_url="",
        qdrant_url="",
        mcp_remote_url="",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        semantic_intent=False,
        token_budget=16000,
        model_context_limit=16000,
        output_token_reserve=2000,
    )
    # An unbound session factory cannot read any database. There must be no
    # dispatched calls or generated tool observations during capture.
    samples = await replay.run_batch(
        _capture_cases(queries), pair, opts, replay.registry_for_replay(), async_sessionmaker()
    )
    if any(s.dispatched or s.model_calls != 1 or s.path for s in samples):
        raise ValueError("Expected exactly one inert mock-provider capture")
    return samples


def _request(sample: replay.Sample) -> dict[str, Any]:
    raw = json.loads(sample.request)
    return {k: raw[k] for k in ("messages", "tools")}


def _shape(request: dict[str, Any]) -> dict[str, Any]:
    # The earlier layout has generated titles. Compare all business fields,
    # defaults, constraints and required keys, independently of title/order.
    shapes = {}
    for entry in request["tools"]:
        fn = entry["function"]
        schema = fn["parameters"]
        props = {
            field: {key: value for key, value in meta.items() if key != "title"}
            for field, meta in schema["properties"].items()
        }
        if fn["name"] in shapes:
            raise ValueError("Repeated function")
        shapes[fn["name"]] = {"properties": props, "required": sorted(schema.get("required", []))}
    return shapes


def _labels(row: dict[str, Any], shape: dict[str, Any]) -> dict[str, Any]:
    allowed = row["eligible_first"]
    if not set(allowed).issubset(shape):
        raise ValueError(f"{row['id']}: a labeled first action was not disclosed")
    if row["group"] != "other" and WRITE_NAMES.intersection(shape):
        raise ValueError(f"{row['id']}: a non-authorized proposal was disclosed")
    bound = {}
    for key, pattern in (("order_id", r"\bORD[0-9]{5}\b"), ("sku", r"\bSKU-[A-Z-]+\b")):
        # All identifiers here are synthetic, explicit, unambiguous and
        # separated by whitespace/punctuation. Avoid expecting an order_id
        # on retrieval or public tools just because both requests share a turn.
        identifiers = re.findall(pattern, row["query"], flags=re.ASCII)
        relevant = [name for name in allowed if key in shape[name]["properties"]]
        if relevant:
            if len(identifiers) != 1 or any(
                key not in shape[name]["required"] for name in relevant
            ):
                raise ValueError(f"{row['id']}: ambiguous or optional object field")
            bound[key] = identifiers[0]
    return {
        "id": row["id"],
        "group": row["group"],
        "scenario": row["scenario"],
        "score": "required" if len(allowed) == 1 and not row["allow_stop"] else "ambiguous",
        "eligible_first": allowed,
        "allow_stop": row["allow_stop"],
        "arguments": bound,
    }


def _paired(row: dict[str, Any], prior: replay.Sample, current: replay.Sample) -> dict[str, Any]:
    before = _request(prior)
    after = _request(current)
    variants = {
        "baseline": before,
        "current": after,
        "skill_after_tools": alternate(after, "skill_after_tools", {}),
    }
    users = after["messages"][1:]
    shape = _shape(after)
    if prior.skill != current.skill or prior.key != current.key or not shape:
        raise ValueError("Unpaired skill or key")
    for request in variants.values():
        if (
            [m for m in request["messages"] if m["role"] == "user"] != users
            or not users
            or users[-1]["content"] != row["query"]
            or any(m["role"] not in {"system", "user"} for m in request["messages"])
            or _shape(request) != shape
            or any(term in replay.dumps(request) for term in FORBIDDEN)
        ):
            raise ValueError(
                f"{row['id']}: differing user input, schema or evaluator metadata in prompt"
            )
    return {**_labels(row, shape), "skill": current.skill, "variants": variants}


def _distribution(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n": len(rows),
        "required": sum(r["score"] == "required" for r in rows),
        "multi_acceptable": sum(len(r["eligible_first"]) > 1 for r in rows),
        "stop_only": sum(r["allow_stop"] for r in rows),
        "number_of_eligible_tools": dict(
            sorted(Counter(len(r["eligible_first"]) for r in rows).items())
        ),
        "tool_availability": dict(
            sorted(Counter(len(row["variants"]["current"]["tools"]) for row in rows).items())
        ),
        "skill": dict(sorted(Counter(row["skill"] for row in rows).items())),
    }


async def generate(baseline: Path = LEGACY) -> dict[str, Any]:
    rows = cases()
    questions = [row["query"] for row in rows]
    with replay.legacy(baseline) as pair:
        before = await _capture(questions, pair)
    after = await _capture(questions, (ToolLoop, Planner))
    samples = [_paired(row, a, b) for row, a, b in zip(rows, before, after, strict=True)]
    return {
        "synthetic": True,
        "source_sha256": digest(DATA.read_bytes()),
        "source_sha256_crlf": DIGEST,
        "generator_sha256": digest(Path(__file__).read_bytes()),
        "legacy_sha256": replay.ORIGINAL,
        "scope": "ToolLoop first decision only, before any observation. No end-to-end routing, model inference, tool dispatch, database connection or customer data during export.",
        "capture": "Current local rule intents and task projections from each plain question; legacy uses verified pre-edit code on the same registry. Skill-after-tools only moves guidance. No gold intent or scripted calls.",
        "canary": {
            "present": False,
            "note": "Fictional order IDs, synthetic questions and demonstration SKUs only.",
        },
        "rubric": "Score exactly one eligible tool and required fields matching explicit objects, only when the chosen schema declares them. Other data is not required for the alternate tool. An allowed stop is an abstention signal only. The judge cannot evaluate the truth of text, query quality, reason semantics or completion of other goals.",
        "weighting": "One first choice per case per layout. Three equal scenario groups, unequal tool counts, permission sizes, skill frequencies and number of acceptable starts. Required versus ambiguous is not balanced. Ambiguous includes stop-only; report those distinctly. Do not pool all arms as independent samples.",
        "counts": _distribution(samples),
        "strata": {
            group: _distribution([s for s in samples if s["group"] == group]) for group in GROUPS
        },
        "rows": samples,
    }


async def export(output: Path, baseline: Path = LEGACY) -> None:
    resolved = output.resolve()
    scratch = (replay.ROOT / "eval/.tmp").resolve()
    if not resolved.is_relative_to(scratch) or resolved.suffix != ".json":
        raise ValueError("Use a synthetic JSON export path under eval/.tmp")
    data = await generate(baseline)
    resolved.parent.mkdir(parents=True, exist_ok=True)
    raw = (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf8")
    resolved.write_bytes(raw)
    print(
        json.dumps(
            {"sha256": digest(raw), "counts": data["counts"], "strata": data["strata"]},
            ensure_ascii=False,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUT)
    parser.add_argument("--baseline-root", type=Path, default=LEGACY)
    args = parser.parse_args()
    asyncio.run(export(args.output, args.baseline_root))


if __name__ == "__main__":
    main()
