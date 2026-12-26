"""Controlled, replayable synthetic after-sale comparison.

Use off / gate (always yes) / single / paired with identical state fixtures.
A model vote is keyed to exact masked messages including label assignment.
An extra prompt, unseen response or model tool call aborts that run.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
from pathlib import Path
from typing import Any, cast

if __name__ == "__main__" and "--code-root" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

from app.memory.context import ContextualLLM
from app.providers.base import LLMProvider, LLMResponse
from app.schemas.chat import ChatRequest
from eval.fixture_store import scratch
from eval.switch_transfer import REPORT, ROOT, digest, grade, inventory, predict, sandbox, save

Row = dict[str, Any]
SETS = {"dev", "unseen", "controls", "validation", "followup", "challenge"}
LOCK = REPORT / "review-lock.json"


def bundle(splits: str) -> dict[str, list[Row]]:
    result = {}
    for name in splits.split(","):
        if name not in SETS:
            raise ValueError("bad split")
        result[name] = list(
            map(
                json.loads,
                (ROOT / f"eval/dataset/commerce_switch_{name}.jsonl")
                .read_text("utf8")
                .splitlines(),
            )
        )
    return result


def identities() -> dict:
    return {
        "app": inventory(),
        "scripts": {
            s: digest(ROOT / "eval" / folder / (s + ".py"))
            for folder, s in (
                ("speech", "speech_probe"),
                ("speech", "review_replay"),
                ("", "journeys"),
                ("", "switch_transfer"),
            )
        },
        "samples": {
            s: digest(ROOT / f"eval/dataset/commerce_switch_{s}.jsonl")
            for s in sorted(SETS)
            if (ROOT / f"eval/dataset/commerce_switch_{s}.jsonl").is_file()
        },
    }


def key(messages: list) -> str:
    return hashlib.sha256(
        json.dumps(messages, ensure_ascii=False, sort_keys=True).encode()
    ).hexdigest()


class Playback:
    def __init__(self, arm: str, scores: dict[tuple[str, str], Row]):
        self.arm = arm
        self.index = scores
        self.active = ("", "")
        self.calls: list[Row] = []
        self.expected: dict[str, str] = {}

    def activate(self, split: str, rec: Row) -> None:
        self.active = (split, rec["id"])
        self.calls = []
        self.expected = {}
        if self.arm not in ("old", "base", "rules"):
            from app.services.speech_review import prompt

            for tag in "AB":
                self.expected[key(prompt(rec["q"], rec["track"], tag))] = tag

    async def generate(self, messages, **kwargs):
        wire = key(messages)
        if (
            self.arm == "rules"
            or wire not in self.expected
            or kwargs.get("tools")
            or kwargs.get("max_tokens") != 4
        ):
            raise AssertionError("unexpected provider call")
        position = self.expected[wire]
        reply = position
        tokens = 0
        if self.arm != "gate":
            row = self.index[self.active]
            if row["wire_" + position] != wire:
                raise ValueError("prompt mismatch")
            if not row["valid_" + position]:
                reply = "?"
            elif row["margin_" + position] <= 0:
                reply = "AB".replace(position, "")
            tokens = row["tokens_" + position]
        self.calls.append(dict(key=wire, position=position, reply=reply, tokens=tokens))
        return LLMResponse(reply)


async def measure(arm: str, data: dict, option: Path | None, info: dict) -> Row:
    index: dict[tuple[str, str], Row] = {}
    if option and arm in {"single", "paired"}:
        scores = json.loads(option.read_text("utf8"))
        if not scores["meta"]["review"] or any(
            info["samples"][s] != scores["meta"]["datasets"][s] for s in data
        ):
            raise ValueError("scores do not match samples")
        index = {(r["split"], r["id"]): r for r in scores["rows"]}
    runs: dict[str, Any] = {}
    adapter = Playback(arm, index)
    work = scratch(ROOT)
    with tempfile.TemporaryDirectory(dir=work) as folder:
        app = await sandbox(folder)
        svc = app.chat_service
        if arm not in ("rules", "old", "base"):
            mode = "paired" if arm == "paired" else "single"
            svc._settings.speech_review_mode = mode
            svc._loop._settings.speech_review_mode = mode
            # Swap only the speech-review adapter. Every other model path
            # stays on the same offline provider as the control group.
            provider = ContextualLLM(cast(LLMProvider, adapter), svc._settings)
            svc._loop.speech_reviewer = provider
        try:
            for split, inputs in data.items():
                predictions = []
                for r in inputs:
                    adapter.activate(split, r)
                    answer = await predict(app, r["track"], r["q"])
                    predictions.append({"id": r["id"], **answer, "calls": adapter.calls})
                result = grade(inputs, predictions)
                result["usage"] = dict(
                    count=sum(len(r["calls"]) for r in predictions),
                    turns=sum(bool(r["calls"]) for r in predictions),
                    inputs=sum(c["tokens"] for r in predictions for c in r["calls"]),
                )
                runs[split] = result
                print(split, arm, result["summary"]["both"], result["usage"], flush=True)
        finally:
            await app.aclose()
    return runs


async def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--code-root", type=Path, default=ROOT)
    p.add_argument("--splits", default="dev,unseen,controls")
    p.add_argument("--arms", default="rules,gate,single,paired")
    p.add_argument("--provider", type=Path)
    p.add_argument(
        "--tag",
        required=True,
        choices=[
            "cal",
            "accept",
            "base",
            "old",
            "release",
            "ds",
            "check",
            "transfer",
            "board",
            "board-base",
            "board-old",
            "board-final",
            "refit",
            "ds-board",
            "ds-repeat",
            "final-check",
            "verified-local",
            "verified-deepseek",
        ],
    )
    p.add_argument("--freeze", action="store_true")
    args = p.parse_args()
    if (
        Path(sys.modules[ChatRequest.__module__].__file__ or "").resolve().parents[2]
        != args.code_root.resolve()
    ):
        p.error("wrong checkout")
    logging.disable(logging.WARNING)
    start = identities()
    if args.freeze:
        if args.tag not in {"accept", "board"}:
            p.error("bad freeze label")
        save(LOCK if args.tag == "accept" else REPORT / "review-board-lock.json", start)
        return
    if "validation" in args.splits:
        sealed = json.loads(LOCK.read_text("utf8"))
        if start["samples"]["validation"] != sealed["samples"]["validation"] or (
            args.tag == "accept" and start != sealed
        ):
            p.error("freeze mismatch")
    if "challenge" in args.splits:
        board = json.loads((REPORT / "review-board-lock.json").read_text("utf8"))
        if start["samples"]["challenge"] != board["samples"]["challenge"] or (
            args.tag == "board" and start != board
        ):
            p.error("independent board freeze mismatch")
    data = bundle(args.splits)
    outputs = {}
    for arm in args.arms.split(","):
        if arm not in {"old", "base", "rules", "gate", "single", "paired"}:
            p.error("bad arm")
        if arm in {"single", "paired"} and not args.provider:
            p.error("need predictions")
        if (
            arm == "old"
            and start["app"]
            != json.loads((REPORT / "transfer-freeze.json").read_text("utf8"))["app"]
        ):
            p.error("not previous version")
        if (
            arm == "base"
            and start["app"]
            != json.loads((REPORT / "transfer-unseen-original.json").read_text("utf8"))["app"]
        ):
            p.error("not original version")
        outputs[arm] = await measure(arm, data, args.provider, start)
    if identities() != start:
        raise ValueError("program changed")
    save(
        REPORT / f"review-{args.tag}.json",
        dict(**start, runs=outputs, provider=digest(args.provider) if args.provider else None),
    )


if __name__ == "__main__":
    asyncio.run(main())
