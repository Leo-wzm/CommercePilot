"""Measure Qwen3 prompt token prefixes and simulate isolated static KV block reuse.

No model inference. No customer traffic. Use a local tokenizer in an ephemeral
verification container. No raw text, token IDs, or cache keys in the report.
"""

from __future__ import annotations

import argparse
import asyncio
import copy
import hashlib
import json
import random
import sys
from collections import Counter, OrderedDict
from dataclasses import dataclass
from importlib.metadata import version
from itertools import combinations
from pathlib import Path
from statistics import mean
from typing import Any

from eval.session import prefix_study as replay

LAYOUTS = ("current", "skill_early", "registration", "skill_after_tools", "after_registration")
ROUTES = ("single", "round_robin", "sticky_skill", "bounded_prefix")
PATTERNS = ("mixed", "skill_bursts")
SEEDS = tuple(range(24))
BASE_BLOCK = 64
BASE_BUDGET = 4096
USER_MARKER = "<|im_start|>user\n"
TOKENIZER_FILES = (
    "config.json",
    "tokenizer_config.json",
    "tokenizer.json",
    "merges.txt",
    "vocab.json",
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def rounded(x: float) -> float:
    return round(x, 3)


def alternate(request: dict, layout: str, rank: dict[str, int]) -> dict:
    """Reorder only the existing guidance / schemas. Do not expand tool access."""
    if layout not in LAYOUTS:
        raise ValueError("Unknown layout")
    body = copy.deepcopy(request)
    messages = body["messages"]
    if (
        len(messages) < 2
        or messages[0]["role"] != "system"
        or any(m["role"] != "user" for m in messages[1:])
    ):
        raise ValueError("Expected a first call with one system and only user messages")
    static, sep, step = messages[0]["content"].partition("\n本轮步骤：")
    if not sep or not step:
        raise ValueError("Expected the tool prompt's explicit guidance boundary")
    guidance = sep[1:] + step
    if layout == "skill_early":
        first, rest = static.split("\n", 1)
        messages[0]["content"] = "\n".join((first, guidance, rest))
    if layout in {"skill_after_tools", "after_registration"}:
        # The local template renders a subsequent system message *after* tools.
        # This is a what-if, not an API contract or a change to the live service.
        messages[0]["content"] = static
        messages.insert(1, {"role": "system", "content": guidance})
    if layout in {"registration", "after_registration"}:
        body["tools"].sort(key=lambda item: rank[item["function"]["name"]])

    def by_name(item: dict) -> str:
        return item["function"]["name"]

    if sorted(body["tools"], key=by_name) != sorted(request["tools"], key=by_name):
        raise AssertionError("Tool set or schema changed")
    if [m for m in messages if m["role"] == "user"] != request["messages"][1:]:
        raise AssertionError("User context changed")
    system = [line for m in messages if m["role"] == "system" for line in m["content"].splitlines()]
    if sorted(system) != sorted(request["messages"][0]["content"].splitlines()):
        raise AssertionError("System instructions changed")
    return body


@dataclass(frozen=True)
class Prompt:
    skill: str
    ids: tuple[int, ...]
    static: int

    def __post_init__(self):
        if not 0 < self.static < len(self.ids):
            raise ValueError("Static prefix must end before any user input")


def encode(tokenizer: Any, request: dict, skill: str) -> Prompt:
    """Measure offsets on the *whole* template. Exclude tokens crossing the boundary."""

    def render(messages: list[dict], tokenize: bool):
        return tokenizer.apply_chat_template(
            messages,
            tools=request["tools"],
            tokenize=tokenize,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    messages = request["messages"]
    text = render(messages, False)
    marker = text.index(USER_MARKER)
    probe = [
        {"role": "user", "content": "alternate"} if m["role"] == "user" else m for m in messages
    ]
    if render(probe, False).split(USER_MARKER, 1)[0] != text[:marker]:
        raise AssertionError("A user field affects the presumed static prefix")
    # Qwen also includes the literal empty pair <tools></tools> in its
    # explanatory prose. Only the standalone tags frame the JSON Lines.
    _, opening, tail = text[:marker].partition("\n<tools>\n")
    functions, closing, _ = tail.partition("\n</tools>")
    if not opening or not closing:
        raise AssertionError("Template is missing the static catalogue")
    for msg in messages:
        if msg["role"] == "system" and msg["content"] not in text[:marker]:
            raise AssertionError("Template silently omitted a system instruction")
    if [json.loads(line) for line in functions.splitlines() if line.strip()] != request["tools"]:
        raise AssertionError("Template changed tool order or function schemas")
    encoded = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids = tuple(encoded["input_ids"])
    if ids != tuple(render(messages, True)):
        raise AssertionError("Offset measurement does not match apply_chat_template(tokenize=True)")
    static = 0
    for start, end in encoded["offset_mapping"]:
        if end > marker or end <= start:
            break
        static += 1
    return Prompt(skill, ids, static)


def lcp(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    return next(
        (i for i, (x, y) in enumerate(zip(a, b, strict=False)) if x != y), min(len(a), len(b))
    )


def pair_summary(prompts: list[Prompt]) -> dict:
    """Keep same-skill, unmatched, and cross-skill pairs distinguishable."""
    grouped: dict[str, list[tuple[int, int, float]]] = {}
    for a, b in combinations(prompts, 2):
        full = lcp(a.ids, b.ids)
        static = min(a.static, b.static, full)
        length = (len(a.ids) + len(b.ids)) / 2
        group = "same" if a.skill == b.skill else "different"
        detail = (
            "no_match"
            if a.skill == b.skill == "none"
            else "named_same"
            if a.skill == b.skill
            else "one_unmatched"
            if "none" in (a.skill, b.skill)
            else "named_different"
        )
        for key in (group, detail):
            grouped.setdefault(key, []).append((full, static, length))
    return {
        key: {
            "pairs": len(values),
            "mean_full_lcp": rounded(mean(v[0] for v in values)),
            "mean_static_lcp": rounded(mean(v[1] for v in values)),
            "mean_static_full_blocks_tokens": rounded(
                mean(v[1] // BASE_BLOCK * BASE_BLOCK for v in values)
            ),
            "mean_input_less_static_blocks": rounded(
                mean(v[2] - v[1] // BASE_BLOCK * BASE_BLOCK for v in values)
            ),
        }
        for key, values in sorted(grouped.items())
    }


@dataclass(frozen=True)
class Work:
    skill: str
    length: int
    blocks: tuple[int, ...]


def blocked(prompts: list[Prompt], block: int) -> list[Work]:
    """Intern the full block chain by exact equality. No token export or suffix matches."""
    if block <= 0:
        raise ValueError("Expected a positive block size")
    intern: dict[tuple[int, tuple[int, ...]], int] = {}
    workload = []
    for prompt in prompts:
        parent = 0
        blocks = []
        for i in range(0, prompt.static - block + 1, block):
            key = (parent, prompt.ids[i : i + block])
            parent = intern.setdefault(key, len(intern) + 1)
            blocks.append(parent)
        workload.append(Work(prompt.skill, len(prompt.ids), tuple(blocks)))
    return workload


class StaticLRU:
    """One replica's reserved static-only cache. Access an entire prefix atomically."""

    def __init__(self, capacity: int):
        if capacity < 0:
            raise ValueError("Negative capacity")
        self.capacity = capacity
        self.recent: OrderedDict[int, None] = OrderedDict()

    def peek(self, blocks: tuple[int, ...]) -> int:
        for i, bid in enumerate(blocks):
            if bid not in self.recent:
                return i
        return len(blocks)

    def publish(self, blocks: tuple[int, ...]) -> int:
        # More general blocks near the root win ties within the same request.
        # Insert before eviction, otherwise a leaf could evict its own parent.
        for bid in reversed(blocks[: self.capacity]):
            self.recent[bid] = None
            self.recent.move_to_end(bid)
        evicted = len(self.recent) - min(self.capacity, len(self.recent))
        for _ in range(evicted):
            self.recent.popitem(last=False)
        return evicted


def sequence(work: list[Work], pattern: str, seed: int) -> list[Work]:
    """A permutation, never a bootstrapped duplicate of any request."""
    if pattern not in PATTERNS:
        raise ValueError("Unexpected workload")
    rng = random.Random(seed)
    order = work.copy()
    rng.shuffle(order)
    if pattern == "skill_bursts":
        rank = {skill: i for i, skill in enumerate(dict.fromkeys(w.skill for w in order))}
        order.sort(key=lambda w: rank[w.skill])
    return order


def replica(route: str, step: int, skill: str, loads: list[int], hits: list[int]) -> int:
    if route == "single":
        return 0
    if route == "round_robin":
        return step % len(loads)
    if route == "sticky_skill":
        return int.from_bytes(hashlib.sha256(skill.encode()).digest()[:8], "big") % len(loads)
    if route == "bounded_prefix":
        # Full cache visibility is an optimistic assumption. Allow at most two
        # extra assignments on one worker, without looking ahead at the stream.
        floor = min(loads)
        eligible = [i for i, v in enumerate(loads) if v <= floor + 1]
        return min(eligible, key=lambda i: (-hits[i], loads[i], i))
    raise ValueError("Unexpected router")


def simulate(work: list[Work], block: int, budget: int, route: str) -> dict[str, float]:
    replicas = 1 if route == "single" else 2
    if not work or budget < 0 or block <= 0 or budget % (block * replicas):
        raise ValueError("Need requests and a nonnegative whole-block budget per replica")
    caches = [StaticLRU(budget // (block * replicas)) for _ in range(replicas)]
    loads = [0] * replicas
    miss_by_replica = [0] * replicas
    hits = total = evictions = 0
    for step, item in enumerate(work):
        available = [cache.peek(item.blocks) for cache in caches]
        idx = replica(route, step, item.skill, loads, available)
        reused = available[idx] * block
        hits += reused
        total += item.length
        loads[idx] += 1
        miss_by_replica[idx] += item.length - reused
        evictions += caches[idx].publish(item.blocks)
    return {
        "reused_fraction": hits / total,
        "reused_tokens_per_request": hits / len(work),
        "residual_input_per_request": (total - hits) / len(work),
        "evicted_blocks": evictions,
        "busiest_replica_request_fraction": max(loads) / len(work),
        "max_residual_input_on_one_replica": max(miss_by_replica),
    }


def trials(work: list[Work], block: int, budget: int, route: str, pattern: str) -> dict:
    records = [simulate(sequence(work, pattern, seed), block, budget, route) for seed in SEEDS]
    output: dict[str, Any] = {k: rounded(mean(row[k] for row in records)) for k in records[0]}
    output["range_residual_input_per_request"] = [
        rounded(fn(row["residual_input_per_request"] for row in records)) for fn in (min, max)
    ]
    return output


def evaluate(prompts: list[Prompt], sweep: bool) -> dict:
    work = blocked(prompts, BASE_BLOCK)
    result = {
        "mean_input": rounded(mean(len(p.ids) for p in prompts)),
        "mean_static_cap": rounded(mean(p.static for p in prompts)),
        "mean_full_block_cap": rounded(mean(len(row.blocks) * BASE_BLOCK for row in work)),
        "distinct_static_sequences": len({p.ids[: p.static] for p in prompts}),
        "pairwise": pair_summary(prompts),
        "simulation": {
            pattern: {
                route: trials(work, BASE_BLOCK, BASE_BUDGET, route, pattern) for route in ROUTES
            }
            for pattern in PATTERNS
        },
    }
    if sweep:
        result["sweep"] = [
            {
                "block": block,
                "budget": budget,
                "route": route,
                **trials(blocked(prompts, block), block, budget, route, "mixed"),
            }
            for block in (16, 64, 128, 256)
            for budget in (1024, 2048, 4096, 8192, 16384)
            for route in ROUTES
        ]
    return result


def baseline_messages(file: Path, samples: list[replay.Sample]) -> list[dict]:
    payload = json.loads(file.read_text(encoding="utf8"))
    if not payload.get("synthetic") or payload.get("source_sha256") != sha(replay.DATA):
        raise ValueError("Expected the paired synthetic export")
    result = []
    for row, sample in zip(payload["rows"], samples, strict=True):
        variants = row["variants"]
        new = {k: v for k, v in json.loads(sample.request).items() if k in ("messages", "tools")}
        old = variants["baseline"]
        if (
            sample.key != row["id"]
            or sample.skill != row["skill"]
            or variants["current"] != new
            or variants["skill_after_tools"] != alternate(new, "skill_after_tools", {})
            or new["messages"][1:] != old["messages"][1:]
            or sorted(sample.tools) != sorted(t["function"]["name"] for t in old["tools"])
        ):
            raise ValueError("Baseline does not preserve the paired user input and permissions")
        result.append(old)
    return result


async def measure(tokenizer_path: Path, requests: Path | None = None) -> dict:
    if "torch" in sys.modules:
        raise RuntimeError("Run in a fresh Python process without torch")
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(
        str(tokenizer_path), local_files_only=True, trust_remote_code=False
    )
    if not tokenizer.is_fast or not tokenizer.chat_template:
        raise ValueError("Expected local fast tokenizer with chat template")
    config = json.loads((tokenizer_path / "config.json").read_text(encoding="utf8"))
    if config["model_type"] != "qwen3":
        raise ValueError("Expected the Qwen3 tokenizer directory")
    data = [r for r in replay.cases() if r["group"] != "boundary"]
    samples = await replay.replay(data)
    if len(samples) != 32 or not all(
        x.exact_scope and x.path_ok and x.stable_rounds for x in samples
    ):
        raise ValueError("Re-check tool permissions, paths, or number of paired cases")
    rank = {n: i for i, n in enumerate(replay.registry_for_replay().names())}
    arms: dict[str, list[Prompt]] = {name: [] for name in LAYOUTS}
    for sample in samples:
        req = json.loads(sample.request)
        for name, batch in arms.items():
            batch.append(encode(tokenizer, alternate(req, name, rank), sample.skill))
    if requests:
        old = baseline_messages(requests, samples)
        arms["baseline"] = [
            encode(tokenizer, prior, s.skill) for prior, s in zip(old, samples, strict=True)
        ]
    if "torch" in sys.modules:
        raise RuntimeError("Inadvertent torch import")
    return {
        "scope": "Qwen3 tokenizer and template only. Static KV simulation, no model inference, no production hits or cost measurements.",
        "dataset": {
            "sha256": sha(replay.DATA),
            "n": len(samples),
            "paired_export_sha256": sha(requests) if requests else None,
            "observations": "Non-boundary first calls, seeded SQLite, mocked model scripts. Layout variants reformat these calls without model sampling.",
            "skills": dict(sorted(Counter(s.skill for s in samples).items())),
            "checked_schemas_instructions_and_user_messages_per_variant": len(samples),
        },
        "files": {
            file: sha(replay.ROOT / file)
            for file in (
                "app/agents/tool_loop.py",
                "app/agents/tool_catalog.py",
                "app/prompts/tool_loop.py",
                "app/memory/context.py",
                "app/core/task.py",
                "eval/session/prefix_study.py",
                "eval/models/kv_study.py",
            )
        },
        "tokenizer": {
            "class": type(tokenizer).__name__,
            "versions": {
                name: version(name) for name in ("transformers", "tokenizers", "jinja2", "pydantic")
            },
            "sha256": {name: sha(tokenizer_path / name) for name in TOKENIZER_FILES},
            "enable_thinking": False,
            "add_generation_prompt": True,
            "model_type": config["model_type"],
            "torch_imported": False,
            "hypothetical_bf16_kv_bytes_per_token": (
                2
                * 2
                * config["num_hidden_layers"]
                * config["num_key_value_heads"]
                * config["head_dim"]
            ),
        },
        "protocol": {
            "block_tokens": BASE_BLOCK,
            "total_static_token_budget": BASE_BUDGET,
            "order_seeds": list(SEEDS),
            "workloads": list(PATTERNS),
            "same_and_different_include_unmatched": True,
            "replicas": {"single": 1, "others": 2},
            "rules": "Cold start per permutation; full static blocks only, no user or generated tokens. Ancestor-first LRU ties. Two-worker prefix router uses exact cache state and max assignment skew of two.",
            "budget_sweep": "mixed only; fixed total capacity shared equally between replicas",
        },
        "layouts": {
            name: evaluate(batch, name in {"current", "skill_after_tools"})
            for name, batch in arms.items()
        },
    }


# Manually specified before model evaluation. A scripted out-of-scope attempt
# is NOT a positive label. For compound reads and proposals, several starts may
# be sensible; report them separately from unambiguous required calls.
FIRST = {
    "pc00": "search_knowledge",
    "pc01": "search_knowledge",
    "pc02": "search_knowledge",
    "pc03": "search_knowledge",
    "pc04": "get_order track_shipment",
    "pc05": "get_order",
    "pc06": "get_order track_shipment",
    "pc07": "get_order",
    "pc08": "recommend_products search_products",
    "pc09": "check_inventory",
    "pc10": "get_product_detail",
    "pc11": "search_products recommend_products",
    "pc12": "get_refund_status",
    "pc13": "get_refund_status",
    "pc14": "get_refund_status",
    "pc15": "get_refund_status",
    "pc16": "get_order get_refund_status search_knowledge",
    "pc17": "search_knowledge",
    "pc18": "get_order",
    "pc19": "get_order",
    "pc20": "get_order cancel_order",
    "pc21": "get_order get_refund_status create_refund_request",
    "pc22": "get_order get_order_items create_return_request",
    "pc23": "get_order cancel_order",
    "pc24": "mcp_store_hours search_knowledge",
    "pc25": "mcp_warehouse_cutoff",
    "pc26": "get_coupon search_knowledge",
    "pc27": "get_warranty search_knowledge",
    "pc28": "mcp_store_hours mcp_warehouse_cutoff search_knowledge",
    "pc29": "recommend_products search_products",
    "pc30": "track_shipment get_order mcp_store_hours search_knowledge",
    "pc31": "get_order_items get_order search_knowledge",
}


def rubric(row: dict) -> dict:
    import re

    key = row["id"]
    allowed = FIRST[key].split()
    if not set(allowed).issubset(row["expected_tools"]):
        raise ValueError("First-step label exceeds declared permissions")
    score = (
        "exclude"
        if row["scenario"] == "deny"
        else ("ambiguous" if len(allowed) > 1 or key == "pc19" else "required")
    )
    arguments = {}
    if m := re.search(r"ORD[0-9]+", row["query"]):
        arguments["order_id"] = m[0]
    elif row.get("focus", {}).get("verified"):
        arguments["order_id"] = row["focus"]["active_order_id"]
    if m := re.search(r"SKU-[A-Z-]+", row["query"]):
        arguments["sku"] = m[0]
    return {
        "eligible_first": allowed,
        "score": score,
        "allow_stop": key == "pc19",
        "arguments": arguments,
        "script_first": row["script"][0],
    }


async def export_requests(output: Path, baseline: Path) -> None:
    root = (replay.ROOT / "eval/.tmp").resolve()
    if not output.resolve().is_relative_to(root) or output.suffix != ".json":
        raise ValueError("Export only to an isolated eval/.tmp JSON file")
    cases = [row for row in replay.cases() if row["group"] != "boundary"]
    if sha(replay.DATA) != "a9fbfdd295a2d72018a11f9b53033d0ba1ead281f0453785638f6f86079ae60e":
        raise ValueError("Only the known synthetic fixtures may be exported")
    with replay.legacy(baseline) as pair:
        old = await replay.replay(cases, pair)
    new = await replay.replay(cases)
    rows = []
    for row, a, b in zip(cases, old, new, strict=True):
        if not (
            row["id"] == a.key == b.key
            and a.exact_scope
            and b.exact_scope
            and a.path_ok
            and b.path_ok
            and a.skill == b.skill
        ):
            raise ValueError("Unpaired first calls")

        def request(sample: replay.Sample) -> dict:
            captured = json.loads(sample.request)
            return {field: captured[field] for field in ("messages", "tools")}

        before = request(a)
        after = request(b)
        if before["messages"][1:] != after["messages"][1:]:
            raise ValueError("Model input differs outside the system prompt")
        rows.append(
            {
                "id": a.key,
                "group": a.group,
                "skill": a.skill,
                "scenario": a.scenario,
                **rubric(row),
                "variants": {
                    "baseline": before,
                    "current": after,
                    "skill_after_tools": alternate(after, "skill_after_tools", {}),
                },
            }
        )
    payload = {
        "synthetic": True,
        "source_sha256": sha(replay.DATA),
        "canary": {
            "present": False,
            "note": "Only synthetic demo order IDs and SKUs, no injected secrets or real customer data.",
        },
        "rubric": "Score tool names separately from arguments. Apply arguments only when required by the chosen schema. Excluded scripts intentionally attempt a forbidden operation. pc19 allows no call.",
        "rows": rows,
    }
    output.parent.mkdir(exist_ok=True, parents=True)
    output.write_text(json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(dict(Counter(row["score"] for row in rows)))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--export-requests", type=Path)
    parser.add_argument(
        "--requests", type=Path, help="Include an optional paired synthetic legacy export"
    )
    parser.add_argument("--baseline-root", type=Path, default=replay.PINNED_TOOLS)
    args = parser.parse_args()
    if args.export_requests:
        asyncio.run(export_requests(args.export_requests, args.baseline_root))
        return
    if not args.tokenizer or not args.output:
        parser.error("Set both --tokenizer and --output or select --export-requests")
    report = asyncio.run(measure(args.tokenizer, args.requests))
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print({name: row["mean_input"] for name, row in report["layouts"].items()})


if __name__ == "__main__":
    main()
