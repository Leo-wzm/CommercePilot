"""Paired, offline ToolLoop replay with the same provider adapter and task memory.

Run python -B -m eval.session.prefix_study with the bundled four-module baseline.
No text or metadata from actual customer sessions is read or exported.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import re
import statistics
import sys
from collections.abc import Iterator
from contextlib import ExitStack, contextmanager
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from types import ModuleType
from typing import Any, cast
from unittest.mock import Mock, patch

import httpx
from pydantic import SecretStr
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker, create_async_engine

from app.agents.nodes.planner import Planner
from app.agents.state import AgentState
from app.agents.tool_loop import ToolLoop
from app.config.settings import Settings
from app.core.enums import IntentLabel
from app.core.task import resolve_task
from app.mcp.adapter import merge_mcp_tools
from app.mcp.runtime import LOCAL_CATALOG
from app.memory.context import ContextualLLM, TurnContext, turn_context
from app.providers.deepseek import DeepSeekProvider
from app.repositories.db import create_session_factory, init_schema
from app.retrieval.hybrid import HybridRetriever
from app.schemas.agent import IntentResult, ToolResult
from app.services.seed import seed_demo_data
from app.skills.loader import match_skill
from app.tools.base import Tool, ToolContext
from app.tools.factory import build_tool_registry
from app.tools.registry import ToolRegistry
from eval.fixture_store import FIXTURES, read_fixture

ROOT = Path(__file__).resolve().parents[2]
PINNED_TOOLS = FIXTURES / "tool-prefix.zip"
DATA = ROOT / "eval/dataset/prefix_cases.jsonl"
# Exact pre-edit versions. Execute only these four files in memory, without
# loading config or other modules from the old tree or writing to that tree.
ORIGINAL = {
    "app.prompts.tool_loop": "7f7b56fd80f267b4812116388973f64bbdfbd55d3881f415e35ca1bbae936314",
    "app.agents.nodes.planner": "9572c9df130734421b53714119057cc55fada5d90e2fae15baa43a8d338a2fd7",
    "app.agents.nodes.executor": "897f4737bad86d45334e400b1a8c85edc50e453a5d02b9a9065ae7f677f7cb46",
    "app.agents.tool_loop": "1fceb557f9d6230ebd5a555a0c1591533bc198ecaf3bfabce267dbbe8a2d39af",
}
Pair = tuple[type[ToolLoop], type[Planner]]


@contextmanager
def legacy(root: Path) -> Iterator[Pair]:
    """CLI only, single process, single task. Restore module aliases on errors."""
    root = root.resolve(strict=True)
    pinned = read_fixture(root) if root == PINNED_TOOLS else None
    originals = {key: sys.modules[key] for key in ORIGINAL}
    try:
        for key, expected in ORIGINAL.items():
            rel = key.replace(".", "/") + ".py"
            path = root / rel
            source = pinned[rel] if pinned is not None else path.read_bytes()
            if hashlib.sha256(source).hexdigest() != expected:
                raise ValueError(f"Unknown baseline revision for {key}")
            module = ModuleType(key)
            module.__file__ = str(path)
            module.__package__ = key.rpartition(".")[0]
            sys.modules[key] = module
            exec(compile(source, str(path), "exec"), module.__dict__)
        yield (
            sys.modules["app.agents.tool_loop"].ToolLoop,
            sys.modules["app.agents.nodes.planner"].Planner,
        )
    finally:
        sys.modules.update(originals)


def cases() -> list[dict]:
    rows = [json.loads(line) for line in DATA.read_text(encoding="utf-8").splitlines()]
    if len({row["id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate IDs")
    return rows


def registry_for_replay() -> ToolRegistry:
    retriever = Mock(spec=HybridRetriever)
    retriever.retrieve.return_value = []
    return merge_mcp_tools(build_tool_registry(retriever), LOCAL_CATALOG)


def dumps(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, separators=(",", ":"))


@dataclass
class Sample:
    key: str
    group: str
    skill: str
    scenario: str
    system: str
    request: str
    catalog: str
    tools: list[str]
    references: list[str]
    exact_scope: bool
    dispatched: list[str]
    path_ok: bool
    path: list[str]
    stop: str
    stable_rounds: bool
    model_calls: int

    def details(self) -> dict:
        return {
            "tools": self.tools,
            "undisclosed_name_mentions": self.references,
            "matches_gold_scope": self.exact_scope,
            "script_pass": self.path_ok,
            "dispatched": self.dispatched,
            "path": self.path,
            "stop": self.stop,
            "model_calls": self.model_calls,
            "same_catalog_across_observations": self.stable_rounds,
            "request_bytes": size(self.request),
            "system_bytes": size(self.system),
            "catalog_bytes": size(self.catalog),
        }


def size(text: str) -> int:
    return len(text.encode("utf-8"))


def mentions(system: str, catalog: str, names: set[str]) -> list[str]:
    """Exact registered identifiers, not substrings such as get_order in get_order_items."""
    return sorted(
        names.intersection(re.findall(r"[a-zA-Z_][a-zA-Z0-9_]*", system + "\n" + catalog))
    )


def path_for(state: AgentState) -> list[str]:
    pending = state.get("pending_action")
    if pending:
        return ["proposal", pending.tool_name]
    results = state.get("tool_results") or []
    if not results:
        return []
    if len(results) == 1:
        r = results[0]
        if not r.success:
            return ["deny", r.name]
        if r.output.get("fallback_from"):
            return ["fallback", r.output["fallback_from"], r.name]
    return [
        "ok" if all(r.success and not r.output.get("fallback_from") for r in results) else "mixed",
        *(r.name for r in results),
    ]


async def send(
    case: dict, loop: ToolLoop, reg: ToolRegistry, requests: list[str], dispatched: list[str]
) -> Sample:
    query = case["query"]
    task, resolved, _ = resolve_task(query, case.get("focus", {}))
    # Injected resolved texts model inconsistent states. Send them directly to
    # ToolLoop to isolate its own checks even when upstream would clarify first.
    resolved = case.get("resolved", resolved)
    state: AgentState = {
        "user_query": query,
        "resolved_query": resolved,
        "task_context": task,
        "intent": IntentResult(
            label=IntentLabel(case["intent"]), confidence=1, prompt_version="script"
        ),
        "user_id": "u_demo",
        "session_id": "prefix-session",
        "trace_id": case["id"],
    }
    with turn_context(TurnContext(stage="tools", task=task)):
        async for update in loop.stream(state):
            for value in update.values():
                state.update(cast(AgentState, value))
    if not requests:
        raise ValueError(f"{case['id']}: expected a serialized request")
    first = json.loads(requests[0])
    system = first["messages"][0]["content"]
    catalog = dumps(first["tools"])
    tools = [item["function"]["name"] for item in first["tools"]]
    skill = match_skill(resolved, case["intent"])
    path = path_for(state)
    return Sample(
        case["id"],
        case["group"],
        skill["name"] if skill else "none",
        case["scenario"],
        system,
        requests[0],
        catalog,
        tools,
        mentions(system, catalog, set(reg.names()) - set(tools)),
        sorted(tools) == sorted(case["expected_tools"]),
        list(dispatched),
        path == [case["scenario"], *case["expected_path"]]
        and dispatched
        == ([] if case["scenario"] in {"deny", "proposal"} else case["expected_path"]),
        path,
        state.get("loop_stop_reason", ""),
        all(dumps(json.loads(r)["tools"]) == catalog for r in requests),
        len(requests),
    )


async def replay(
    rows: list[dict], pair: Pair = (ToolLoop, Planner), *, reverse: bool = False
) -> list[Sample]:
    # Disable external dependencies at the client boundary and run reads on
    # seeded, isolated in-memory demo data. No real billing or writes occur.
    settings = Settings(  # type: ignore[call-arg]
        _env_file=None,
        tool_prompt_layout="compact",  # Frozen projection used as a separate guidance ablation.
        app_env="testing",
        deepseek_api_key=SecretStr("mock"),
        deepseek_base_url="https://model.invalid",
        deepseek_model="deepseek-flash",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        embedding_api_key=SecretStr(""),
        mcp_remote_url="",
        database_url="sqlite+aiosqlite:///:memory:",
        redis_url="",
        qdrant_url="",
        llm_max_retries=1,
        max_agent_steps=8,
        max_tool_calls=6,
        token_budget=16000,
        model_context_limit=16000,
        output_token_reserve=2000,
    )
    registry = registry_for_replay()
    if reverse:
        tools = registry.all()
        registry = ToolRegistry()
        for tool in reversed(tools):
            registry.register(tool)
    engine = create_async_engine(settings.database_url)
    try:
        await init_schema(engine)
        factory = create_session_factory(engine)
        async with factory() as db:
            await seed_demo_data(db)
            await db.commit()
        return await run_batch(rows, pair, settings, registry, factory)
    finally:
        await engine.dispose()


async def run_batch(
    rows: list[dict],
    pair: Pair,
    settings: Settings,
    registry: ToolRegistry,
    factory: async_sessionmaker[AsyncSession],
) -> list[Sample]:
    requests: list[str] = []
    script: list[dict] = []

    def respond(request: httpx.Request) -> httpx.Response:
        requests.append(request.content.decode("utf-8"))
        message: dict = {"content": "stop"}
        if script:
            call = script.pop(0)
            message = {
                "content": None,
                "tool_calls": [
                    {
                        "id": f"c{len(requests)}",
                        "type": "function",
                        "function": {"name": call["name"], "arguments": dumps(call["arguments"])},
                    }
                ],
            }
        return httpx.Response(200, json={"choices": [{"message": message}]})

    async with httpx.AsyncClient(
        base_url="https://model.invalid", transport=httpx.MockTransport(respond), trust_env=False
    ) as client:
        model = ContextualLLM(DeepSeekProvider(settings, client), settings)
        loop = pair[0](model, pair[1](model, registry), registry, settings, factory)
        samples = []
        dispatched: list[str] = []

        def observe(tool: Tool):
            original = tool.run

            async def traced(arguments: dict, context: ToolContext) -> ToolResult:
                dispatched.append(tool.name)
                return await original(arguments, context)

            return traced

        with ExitStack() as stack:
            for tool in registry.all():
                stack.enter_context(patch.object(tool, "run", observe(tool)))
            for row in rows:
                requests.clear()
                dispatched.clear()
                script[:] = row["script"]
                samples.append(await send(row, loop, registry, requests, dispatched))
                if script:
                    raise ValueError(f"{row['id']}: script ended early")
        return samples


def mean(items: list[int]) -> float:
    return round(statistics.mean(items), 1)


def summary(rows: list[Sample]) -> dict:
    return {
        "n": len(rows),
        "mean_request_bytes": mean([size(s.request) for s in rows]),
        "mean_catalog_bytes": mean([size(s.catalog) for s in rows]),
        "mean_system_bytes": mean([size(s.system) for s in rows]),
        "mean_tool_count": mean([len(s.tools) for s in rows]),
        "exact_scopes": sum(s.exact_scope for s in rows),
        "mentions_outside_scope": sum(bool(s.references) for s in rows),
        "paths_passed": sum(s.path_ok for s in rows),
        "script_results": {
            name: {
                "passed": sum(s.path_ok for s in rows if s.scenario == name),
                "n": sum(s.scenario == name for s in rows),
            }
            for name in sorted({s.scenario for s in rows})
        },
        "multi_request_turns": sum(s.model_calls > 1 for s in rows),
        "catalog_changes": sum(not s.stable_rounds for s in rows),
    }


def prefixes(rows: list[Sample], *, same_skill: bool) -> dict:
    """All unordered pairs. Count complete characters only at UTF-8 boundaries."""
    pairs = [(a, b) for a, b in combinations(rows, 2) if (a.skill == b.skill) == same_skill]
    result: dict = {"pairs": len(pairs)}
    for field in ("system", "catalog", "request"):
        pairs_text = [(getattr(a, field), getattr(b, field)) for a, b in pairs]
        lcp = [os.path.commonprefix([a, b]) for a, b in pairs_text]
        result[field] = {
            "mean_shared_bytes": mean([size(common) for common in lcp]),
            "mean_shared_lexical_units": mean(
                [len(re.findall(r"[\u3400-\u9fff]|[a-zA-Z_]+|\d+|[^\s]", common)) for common in lcp]
            ),
            "mean_remaining_bytes": round(
                statistics.mean(
                    (size(a) + size(b)) / 2 - size(common)
                    for (a, b), common in zip(pairs_text, lcp, strict=True)
                ),
                1,
            ),
        }
    return result


def comparison(before: list[Sample], after: list[Sample]) -> dict:
    pairs = list(zip(before, after, strict=True))
    if any(a.key != b.key or a.skill != b.skill for a, b in pairs):
        raise ValueError("Unpaired data")
    return {
        "unchanged_permissions": sum(set(a.tools) == set(b.tools) for a, b in pairs),
        "narrowed": [a.key for a, b in pairs if set(a.tools) > set(b.tools)],
        "new_capabilities": [a.key for a, b in pairs if set(b.tools) - set(a.tools)],
        "baseline": summary(before),
        "candidate": summary(after),
    }


async def controls(rows: list[dict], current: list[Sample]) -> dict:
    """One-factor removals. Keep user text, permissions and model script fixed."""
    from app.agents.tool_catalog import ordered_tools
    from app.prompts.tool_loop import TOOL_LOOP_SYSTEM

    def detail(samples: list[Sample]) -> dict:
        diff = prefixes(samples, same_skill=False)
        return {
            "scope_changes": sum(
                set(a.tools) != set(b.tools) for a, b in zip(current, samples, strict=True)
            ),
            "path_changes": sum(a.path != b.path for a, b in zip(current, samples, strict=True)),
            "mean_catalog_bytes": mean([size(x.catalog) for x in samples]),
            "mean_request_bytes": mean([size(x.request) for x in samples]),
            "cross_skill_system_prefix_bytes": diff["system"]["mean_shared_bytes"],
            "cross_skill_catalog_prefix_bytes": diff["catalog"]["mean_shared_bytes"],
            "cross_skill_request_prefix_bytes": diff["request"]["mean_shared_bytes"],
        }

    lines = TOOL_LOOP_SYSTEM.splitlines()
    lines.insert(1, lines.pop())
    with patch("app.agents.tool_instructions.TOOL_LOOP_SYSTEM", "\n".join(lines)):
        near_front = await replay(rows)
    ranks = {name: i for i, name in enumerate(registry_for_replay().names())}
    with patch("app.agents.tool_catalog._sort_key", lambda t: (0, ranks[t.name])):
        registration_order = await replay(rows)

    def with_titles(registry: ToolRegistry, allowed: frozenset[str]) -> list[dict]:
        from app.agents.tool_catalog import schemas

        result = schemas(registry, allowed)
        for tool, item in zip(ordered_tools(registry, allowed), result, strict=True):
            params = tool.input_model.model_json_schema()
            if item["function"]["parameters"].get("additionalProperties") is False:
                params["additionalProperties"] = False
            item["function"]["parameters"] = params
        return result

    with patch("app.agents.tool_loop.schemas", with_titles):
        titles = await replay(rows)
    return {
        "candidate": detail(current),
        "move_skill_to_second_line": detail(near_front),
        "restore_registration_order": detail(registration_order),
        "restore_schema_titles": detail(titles),
    }


async def study(root: Path) -> dict:
    data = cases()
    with legacy(root) as pair:
        before = await replay(data, pair)
        legacy_reversed = await replay(data, pair, reverse=True)
    after = await replay(data)
    current_reversed = await replay(data, reverse=True)

    def normal(rows: list[Sample]) -> list[Sample]:
        return [s for s in rows if s.group != "boundary"]

    def ablation(old: list[Sample], rev: list[Sample]) -> dict:
        joint = list(zip(old, rev, strict=True))
        return {
            "catalog_order_invariant": sum(a.catalog == b.catalog for a, b in joint),
            "paths_invariant": sum(a.path == b.path for a, b in joint),
            "n": len(joint),
        }

    def metrics(base: list[Sample], new: list[Sample]) -> dict:
        return {
            "baseline": prefixes(base, same_skill=False),
            "candidate": prefixes(new, same_skill=False),
        }

    report: dict[str, Any] = {
        "design": "Same current ContextualLLM + DeepSeekProvider + MockTransport + seeded memory SQLite; no external model. First request per case, unordered pairs, no real cache metrics.",
        "dataset": {
            "path": DATA.relative_to(ROOT).as_posix(),
            "sha256": hashlib.sha256(DATA.read_bytes()).hexdigest(),
        },
        "old_file_sha256": ORIGINAL,
        "current_file_sha256": {
            key: hashlib.sha256((ROOT / (key.replace(".", "/") + ".py")).read_bytes()).hexdigest()
            for key in [*ORIGINAL, "app.agents.tool_catalog", "app.memory.context", "app.core.task"]
        },
        "overall": comparison(before, after),
        "normal": comparison(normal(before), normal(after)),
        "one_factor_controls": await controls(
            [r for r in data if r["group"] != "boundary"], normal(after)
        ),
        "by_group": {
            g: comparison([s for s in before if s.group == g], [s for s in after if s.group == g])
            for g in sorted({s.group for s in after})
        },
        "normal_pairs": {
            "different_skill": metrics(normal(before), normal(after)),
            "same_skill": {
                "baseline": prefixes(normal(before), same_skill=True),
                "candidate": prefixes(normal(after), same_skill=True),
            },
        },
        "reverse_registration": {
            "baseline": ablation(before, legacy_reversed),
            "candidate": ablation(after, current_reversed),
        },
        "cases": [
            {
                "id": a.key,
                "skill": a.skill,
                "scenario": a.scenario,
                "group": a.group,
                "baseline": a.details(),
                "candidate": b.details(),
            }
            for a, b in zip(before, after, strict=True)
        ],
    }
    if (
        report["overall"]["new_capabilities"]
        or report["normal"]["narrowed"]
        or any(
            item["scope_changes"] or item["path_changes"]
            for item in report["one_factor_controls"].values()
        )
        or any(not (s.exact_scope and s.path_ok and s.stable_rounds) or s.references for s in after)
        or report["reverse_registration"]["candidate"]["catalog_order_invariant"] != len(after)
        or report["reverse_registration"]["candidate"]["paths_invariant"] != len(after)
    ):
        raise AssertionError("Candidate failed scope, execution or ordering regression checks")
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline-root", type=Path, default=PINNED_TOOLS)
    parser.add_argument("--output", type=Path, default=ROOT / "eval/.tmp/prefix-study.json")
    args = parser.parse_args()
    report = asyncio.run(study(args.baseline_root))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        parser.error("Choose a new output. Existing results will not be overwritten.")
    args.output.write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "overall",
                    "normal",
                    "normal_pairs",
                    "reverse_registration",
                    "one_factor_controls",
                )
            },
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
