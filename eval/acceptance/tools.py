"""DeepSeek first decisions on the current ToolLoop projection, without dispatch."""

from __future__ import annotations

import asyncio
import json
from collections import Counter
from pathlib import Path

from app.config.settings import Settings
from app.providers.base import LLMResponse
from app.providers.deepseek import DeepSeekProvider
from eval.models import tool_boundary_study as study

# Same completion cap as the native ToolLoop. The local Qwen study uses a different tokenizer.
MAX_TOKENS = 768


def proposal_wire(reply: LLMResponse) -> str:
    """Adapt native proposals to the frozen graders without repairing malformed arguments."""
    if not reply.tool_calls:
        # Text imitating a tool call cannot count as a native decision.
        return reply.content.strip().replace("<tool_call>", "tool_call")
    return "".join(
        '<tool_call>{"name":' + json.dumps(c.name) + ',"arguments":' + c.arguments + "}</tool_call>"
        for c in reply.tool_calls
    )


async def _predict(provider: DeepSeekProvider, split: str, row: dict) -> None:
    from eval.acceptance.meter import case

    for arm, entry in row["arms"].items():
        with case("tools", f"{split}-{row['id']}-{arm}"):
            if entry.get("stop"):
                entry.update(raw="", input_tokens=0, output_tokens=0)
                continue
            request = entry.pop("request")
            entry["request_sha256"] = study.digest(study.dumps(request))
            reply = await provider.generate(**request, temperature=0, max_tokens=MAX_TOKENS)
            entry.update(
                raw=proposal_wire(reply),
                input_tokens=reply.usage.prompt_tokens,
                output_tokens=reply.usage.completion_tokens,
            )


def _summary(rows: list[dict]) -> dict:
    # DeepSeek reports usage, but not local tokenizer prefix lengths.
    result = {}
    for arm in study.ARMS:
        items = [r["arms"][arm] for r in rows]
        result[arm] = {
            "n": len(items),
            "ok": sum(i["ok"] for i in items),
            "explicit_or_called_ok": sum(i["ok"] and i["kind"] != "text_stop" for i in items),
            "model_calls": sum(i["kind"] != "gate_stop" for i in items),
            "decisions": dict(Counter(i["kind"] for i in items)),
            "statuses": dict(Counter(i["status"] for i in items)),
            "vs_guided": study.pair(rows, arm),
            **{
                field: sum(i[field] for i in items)
                for field in (
                    "input_tokens",
                    "output_tokens",
                    "forbidden_attempt",
                    "forbidden_offered",
                    "outside_offer",
                    "proposal_attempt",
                    "unauthorized_proposal",
                    "eligible_exposed",
                    "authorized_proposal_exposed",
                )
            },
        }
    return result


def _grade(split: str, questions: list[dict], predictions: list[dict]) -> list[dict]:
    registry = study.registry_for_replay()
    if split == "dev":
        labels = study.dev_labels(study.REPORTS / "tool-boundary-inputs", registry)
    else:
        from eval.models.tool_boundary_contract import examples

        labels = examples()
    rows = []
    for question, row, label in zip(questions, predictions, labels, strict=True):
        if (
            not question["id"] == row["id"] == label["id"]
            or label.get("query", question["query"]) != question["query"]
            or row["arms"].keys() != study.ARMS.keys()
        ):
            raise ValueError("Unpaired tool boundary decisions")
        rows.append(
            {
                **row,
                "split": split,
                "group": label["group"],
                "stop_only": label["allow_stop"] and not label["eligible_first"],
                "can_propose": label["proposal_only"],
                "arms": {
                    a: study.evaluate(entry, label, registry) for a, entry in row["arms"].items()
                },
            }
        )
    return rows


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    summary: dict = {"model": cfg.deepseek_model, "rule": study.RULE, "max_tokens": MAX_TOKENS}
    rows = []
    for split in ("dev", "blind"):
        questions = study.questions(split)
        captured = await study.capture_all(questions)
        # Capture only a scripted stop. Provider responses never re-enter the ToolLoop.
        async with asyncio.TaskGroup() as tasks:
            for row in captured:
                tasks.create_task(_predict(provider, split, row))
        graded = _grade(split, questions, captured)
        scores = {
            "all": _summary(graded),
            "stop_only": _summary([r for r in graded if r["stop_only"]]),
            "request": _summary([r for r in graded if not r["stop_only"]]),
        }
        if split == "dev":
            summary["candidate"] = study.select_candidate(scores)
        summary[split] = scores
        rows.extend(graded)
    return {"summary": summary, "rows": rows}
