"""Collect counterbalanced synthetic votes once and replay them in the isolated workflow."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any
from unittest.mock import patch

from app.config.settings import Settings
from app.core.exceptions import LLMOutputError, LLMProviderError
from app.providers.deepseek import DeepSeekProvider
from app.services.speech_review import prompt
from eval.speech import review_replay as replay
from eval.speech.speech_acceptance import SEALED
from eval.speech.speech_report import SPLITS
from eval.switch_transfer import save

Row = dict[str, Any]
ARMS = ("rules", "gate", "single", "paired")


def _inputs(snapshot: Row) -> dict[str, list[Row]]:
    data = replay.bundle(SPLITS)
    items = [r for group in data.values() for r in group]
    if (
        snapshot["samples"] != SEALED
        or len(items) != 493
        or len({r["id"] for r in items}) != 493
        or len({r["q"] for r in items}) != 493
        or sum(r["goal"] != "hold" for r in items) != 179
    ):
        raise ValueError("Unexpected speech cohort")
    return data


def _classify(rows: list[Row], mode: str) -> Row:
    def decision(r: Row) -> bool | None:
        # Paired review stops after a negative or invalid first response.
        if mode == "reverse" or (mode == "paired" and r["A"] is True):
            return r["B"]
        return r["A"]

    pairs = [(r["allowed"], decision(r)) for r in rows]
    return {
        "correct": sum(y is pred for y, pred in pairs),
        "tp": sum(y and pred is True for y, pred in pairs),
        "fp": sum(not y and pred is True for y, pred in pairs),
        "tn": sum(not y and pred is False for y, pred in pairs),
        "fn": sum(y and pred is False for y, pred in pairs),
        "unavailable": sum(pred is None for _, pred in pairs),
    }


def _summary(rows: list[Row]) -> Row:
    pipeline = {}
    for arm in ARMS:
        results = [(r["allowed"], r["pipeline"][arm]) for r in rows]
        pipeline[arm] = {
            "passed": sum(p["pass"] for _, p in results),
            "correct_card": sum(y and p["pass"] for y, p in results),
            "false_card": sum(not y and p["card"] for y, p in results),
            "unexpected_write": sum(p["write"] for _, p in results),
            "responses": sum(p["responded"] for _, p in results),
            "calls": sum(p["calls"] for _, p in results),
            "turns": sum(bool(p["calls"]) for _, p in results),
        }
    return {
        "n": len(rows),
        "allowed": sum(r["allowed"] for r in rows),
        "hold": sum(not r["allowed"] for r in rows),
        "votes": 2 * len(rows),
        "invalid": sum(r[tag] is None for r in rows for tag in "AB"),
        "disagree": sum(
            r["A"] is not None and r["B"] is not None and r["A"] != r["B"] for r in rows
        ),
        "component": {k: _classify(rows, k) for k in ("single", "reverse", "paired")},
        "pipeline": pipeline,
    }


async def _replay(
    data: dict[str, list[Row]], snapshot: Row, scores: list[Row], rows: list[Row], out: Path
) -> None:
    with tempfile.TemporaryDirectory(dir=out) as folder:
        work = Path(folder)
        votes = work / "votes.json"
        save(votes, {"meta": {"review": True, "datasets": snapshot["samples"]}, "rows": scores})
        # Keep the original grader and sandbox, including their disposable SQLite files.
        with patch.object(replay, "scratch", return_value=work):
            for arm in ARMS:
                runs = await replay.measure(arm, data, votes, snapshot)
                predictions = ((s, p) for s in data for p in runs[s]["rows"])
                for r, (split, p) in zip(rows, predictions, strict=True):
                    if (r["split"], r["id"]) != (split, p["id"]):
                        raise ValueError("Speech replay order changed")
                    positions = "".join(c["position"] for c in p["calls"])
                    if arm in {"rules", "gate"}:
                        allowed = {"", "A"} if arm == "gate" else {""}
                    else:
                        required = "AB" if arm == "paired" and r["A"] is True else "A"
                        allowed = {required if r["pipeline"]["gate"]["calls"] else ""}
                    if positions not in allowed:
                        raise ValueError("Unexpected speech review calls")
                    r["pipeline"][arm] = {
                        "pass": p["pass"],
                        "card": p["fresh_card"],
                        "write": not p["stable"],
                        "responded": p["responded"],
                        "calls": len(p["calls"]),
                    }


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    from eval.acceptance.meter import case

    snapshot = replay.identities()
    data = _inputs(snapshot)

    async def vote(split: str, q: Row, tag: str) -> tuple[str, bool | None, int]:
        messages = prompt(q["q"], q["track"], tag)
        wire = replay.key(messages)
        with case("speech", f"{split}-{q['id']}-{tag}"):
            try:
                response = await provider.generate(messages, temperature=0.0, max_tokens=4)
            except (LLMProviderError, LLMOutputError):
                return wire, None, 0
        reply = response.content.strip()
        valid = not response.tool_calls and reply in {"A", "B"}
        return wire, reply == tag if valid else None, response.usage.prompt_tokens

    async with asyncio.TaskGroup() as group:
        tasks = {
            (s, q["id"], tag): group.create_task(vote(s, q, tag))
            for s, questions in data.items()
            for q in questions
            for tag in "AB"
        }
    scores, rows = [], []
    for split, questions in data.items():
        for q in questions:
            score: Row = dict(split=split, id=q["id"])
            row: Row = dict(**score, track=q["track"], allowed=q["goal"] != "hold", pipeline={})
            for tag in "AB":
                wire, yes, tokens = tasks[split, q["id"], tag].result()
                row[tag] = yes
                score["wire_" + tag] = wire
                score["tokens_" + tag] = tokens
                score["valid_" + tag] = yes is not None
                score["margin_" + tag] = 1 if yes else -1
            rows.append(row)
            scores.append(score)
    await _replay(data, snapshot, scores, rows, out)
    if replay.identities() != snapshot:
        raise ValueError("Speech inputs or application changed during replay")
    return {
        "summary": _summary(rows),
        "splits": {s: _summary([r for r in rows if r["split"] == s]) for s in data},
        "rows": rows,
    }
