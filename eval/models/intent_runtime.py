"""Match ablation labels to actual IntentClassifier calls, timing local work only."""

from __future__ import annotations

import argparse
import asyncio
import json
import os
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.agents.nodes.intent import IntentClassifier
from app.agents.nodes.intent_semantic import LocalVote
from app.config.settings import get_settings
from app.core.constants import PROMPT_VERSION_INTENT
from app.memory.context import ContextualLLM, TurnContext, prepare_messages, turn_context
from app.prompts.intent import INTENT_SYSTEM, INTENT_USER
from app.providers.base import LLMResponse
from app.providers.embeddings import BgeM3EmbeddingProvider
from app.providers.fake import OfflineLLMProvider
from eval.models.intent_study import HERE, digest


class Frozen:
    """No labels, fail if the classifier tries a different prompt."""

    def __init__(self, q, reply):
        self.q = q
        self.reply = reply
        self.calls = 0

    async def generate(self, messages, **kwargs):
        self.calls += 1
        assert self.calls == 1 and kwargs["max_tokens"] == 256
        assert messages == prepare_messages(
            [
                {"role": "system", "content": INTENT_SYSTEM},
                {
                    "role": "user",
                    "content": INTENT_USER.format(
                        query=self.q, prompt_version=PROMPT_VERSION_INTENT
                    ),
                },
            ],
            None,
            get_settings(),
            256,
            TurnContext(stage="intent"),
        )
        return LLMResponse(content=self.reply)


class Counted(LocalVote):
    calls = 0

    async def match(self, q):
        self.calls += 1
        return await super().match(q)


def quant(values):
    values = sorted(values)
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "mean_ms": round(mean(values), 3),
        "p50_ms": round(values[(len(values) - 1) // 2], 3),
        "p95_ms": round(values[(len(values) * 95 - 1) // 100], 3),
    }


async def run(args):
    s = get_settings()
    if (
        os.getenv("ISOLATED_BENCHMARK") != "1"
        or os.getenv("HF_HUB_OFFLINE") != "1"
        or s.llm_configured
        or s.embedding_configured
    ):
        raise RuntimeError("isolated offline benchmark required")
    e = BgeM3EmbeddingProvider(s)
    t = perf_counter()
    assert e.available
    model_s = perf_counter() - t
    votes = Counted(e)
    t = perf_counter()
    await votes._load()
    init_s = perf_counter() - t
    report = {
        "model_loading_seconds": round(model_s, 3),
        "anchors_seconds": round(init_s, 3),
        "rounds": args.rounds,
        "input": "actual model outputs replayed without any network calls",
        "splits": {},
    }
    for split, name in [("100", "intent"), ("final", "final"), ("public", "public")]:
        base = args.dir
        file = (
            base / "intent-queries.jsonl"
            if split == "public"
            else HERE / f"dataset/intent_{split}.jsonl"
        )
        cases = [json.loads(line) for line in file.read_text("utf8").splitlines() if line]
        source = base / f"local-{name}.json"
        metrics = base / f"intent-{split}{args.suffix}.json"
        responses = json.loads(source.read_text("utf8"))
        scores = json.loads(metrics.read_text("utf8"))
        assert digest(file) == responses["sha256"] == scores["questions"]
        assert digest(source) == scores["LLM"]
        timings = {key: [] for key in ["no_vote", "replay", "offline", "called", "skipped"]}
        rows = []
        for iteration in range(args.rounds):
            for position, (c, item, score) in enumerate(
                zip(cases, responses["rows"], scores["rows"], strict=True)
            ):
                assert c["id"] == item["id"] == score["id"]
                query = c["query"]
                labels = {}
                for arm in (
                    ["no_vote", "replay", "offline"]
                    if iteration % 2 == 0
                    else ["offline", "replay", "no_vote"]
                ):
                    adapter = Frozen(query, item["raw"])
                    llm = OfflineLLMProvider() if arm == "offline" else ContextualLLM(adapter, s)
                    classifier = IntentClassifier(
                        llm, local_vote=votes if arm != "no_vote" else None
                    )
                    start = votes.calls
                    with turn_context(TurnContext(stage="intent")):
                        t = perf_counter()
                        result = await classifier.classify(query)
                        ms = (perf_counter() - t) * 1000
                    actual = result.label.value
                    expected = score["labels"][
                        {
                            "no_vote": "selective",
                            "replay": "local_vote",
                            "offline": "fallback_only",
                        }[arm]
                    ]
                    timings[arm].append(ms)
                    if arm == "replay":
                        timings["called" if votes.calls > start else "skipped"].append(ms)
                    labels[arm] = {
                        "actual": actual,
                        "expected": expected,
                        "used_vote": votes.calls > start,
                    }
                if iteration == 0:
                    rows.append({"id": item["id"], "gold": item["gold"], "labels": labels})
                else:
                    assert rows[position]["labels"] == labels
        summary = {}
        for arm in ["no_vote", "replay", "offline"]:
            summary[arm] = {
                "n": len(rows),
                "actual_correct": sum(r["gold"] == r["labels"][arm]["actual"] for r in rows),
                "vote_used": sum(r["labels"][arm]["used_vote"] for r in rows),
                "different_ids": [
                    r["id"]
                    for r in rows
                    if r["labels"][arm]["actual"] != r["labels"][arm]["expected"]
                ],
            }
        assert not votes._disabled
        report["splits"][split] = {
            "judge_input": digest(metrics),
            "time": {k: quant(v) for k, v in timings.items()},
            "summary": summary,
            "rows": rows,
        }
        print(split, summary, report["splits"][split]["time"])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--dir", type=Path, default=Path("/benchmark"))
    p.add_argument("--suffix", default="02")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--output", type=Path, required=True)
    asyncio.run(run(p.parse_args()))
