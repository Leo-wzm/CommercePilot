"""Small offline acceptance probes, including the real projection and frozen graders."""

import asyncio
import json
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.providers.base import LLMResponse, ToolCall
from app.schemas.common import TokenUsage
from eval.acceptance import prefix, tools
from eval.models import tool_boundary_contract, tool_boundary_study as study


@pytest.fixture
def offline(monkeypatch):
    current = ContextVar("test_case")
    cases, calls = [], []

    @contextmanager
    def case(suite, name):
        token = current.set((suite, name))
        cases.append(current.get())
        try:
            yield
        finally:
            current.reset(token)

    def receipts():
        suite, name = current.get()
        assert suite == "prefix"
        replayed = name.endswith("-baseline")
        return [
            {"status": 429},
            {
                "status": 200,
                "prompt_tokens": 90,
                "completion_tokens": 7,
                "cache_hit_tokens": 30,
                "cache_miss_tokens": 60,
                "replayed": replayed,
                "duration_ms": 999 if replayed else 50,
            },
        ]

    async def generate(messages, *, tools, temperature, max_tokens):
        await asyncio.sleep(0)
        suite, name = current.get()
        calls.append((suite, name))
        assert messages and tools and temperature == 0
        assert max_tokens == (128 if suite == "prefix" else 768)
        return LLMResponse(
            "STOP", TokenUsage(prompt_tokens=90, completion_tokens=7, total_tokens=97)
        )

    fake = SimpleNamespace(case=case, receipts=receipts)
    monkeypatch.setitem(sys.modules, "eval.acceptance.meter", fake)
    return SimpleNamespace(generate=generate, calls=calls, cases=cases)


async def test_tool_capture_preserves_gate_and_freezes_dev_choice(monkeypatch, offline):
    questions = study.questions
    labels = study.dev_labels
    examples = tool_boundary_contract.examples
    choose = study.select_candidate
    selected = []

    def subset(split):
        if split == "blind":
            assert len(selected) == 1
        return questions(split)[:3]

    def select(scores):
        selected.append(choose(scores))
        return selected[0]

    monkeypatch.setattr(study, "questions", subset)
    monkeypatch.setattr(study, "dev_labels", lambda *args: labels(*args)[:3])
    monkeypatch.setattr(tool_boundary_contract, "examples", lambda: examples()[:3])
    monkeypatch.setattr(study, "select_candidate", select)
    report = await tools.run(offline, Settings.model_construct(), Path.cwd())
    assert report["summary"]["candidate"] == selected[0]
    assert len(set(offline.cases)) == len(offline.cases) == 18
    stop = report["rows"][2]["arms"]["bounded"]
    assert stop["kind"] == "gate_stop" and stop["input_tokens"] == 0
    assert ("tools", "dev-cg03-bounded") not in offline.calls
    assert len(offline.calls) == sum(
        a["model_calls"]
        for split in ("dev", "blind")
        for a in report["summary"][split]["all"].values()
    )
    assert all(k not in json.dumps(report) for k in ('"raw":', '"messages":', '"arguments":'))


def test_native_proposals_preserve_invalid_or_forbidden_attempts():
    registry = study.registry_for_replay()
    label = dict(
        eligible_first=["get_order"],
        proposal_only=False,
        allow_stop=False,
        expected_args={"get_order": {"order_id": "ORD10002"}},
    )

    def score(response):
        entry = {"offered": ["get_order", "cancel_order"], "raw": tools.proposal_wire(response)}
        return study.evaluate(entry, label, registry)["status"]

    for name, args, status in (
        ("get_order", '{"order_id":"ORD10002"}', "matched"),
        ("get_order", '{"order_id":"ORD10001"}', "wrong_arguments"),
        ("get_order", '{"order_id":"A","order_id":"ORD10002"}', "invalid"),
        ("cancel_order", "{", "forbidden"),
    ):
        assert score(LLMResponse("", tool_calls=[ToolCall("id", name, args)])) == status
    assert (
        score(LLMResponse('<tool_call>{"name":"get_order","arguments":{}}</tool_call>'))
        == "invalid"
    )


async def test_serial_prefix_rotation_and_replayed_latency(monkeypatch, offline):
    rows = prefix.study.load(prefix.INPUTS)[:3]
    monkeypatch.setattr(prefix.study, "load", lambda path: rows)
    result = await prefix.run(offline, Settings.model_construct(), Path.cwd())
    expected = [
        ("prefix", f"{row['id']}-{arm}")
        for row, trio in zip(
            rows,
            [
                ("baseline", "guided", "early"),
                ("guided", "early", "baseline"),
                ("early", "baseline", "guided"),
            ],
            strict=True,
        )
        for arm in trio
    ]
    assert offline.cases == offline.calls == expected
    arms = result["summary"]["arms"]
    assert arms["baseline"]["replayed"] == 3
    assert arms["baseline"]["p50_ms"] is arms["baseline"]["p95_ms"] is None
    assert arms["guided"]["p50_ms"] == 50 and arms["guided"]["cache_hit_share"] == 0.333333
    assert result["summary"]["layout_only"]["n"] == 3
    assert json.loads(json.dumps(result)) == result


def test_prefix_refuses_missing_or_unbalanced_meter():
    with pytest.raises(ValueError, match="one successful"):
        prefix._usage([{"status": 429}])
    with pytest.raises(ValueError, match="Unbalanced"):
        prefix._usage([dict(status=200, prompt_tokens=10, cache_hit_tokens=5, cache_miss_tokens=1)])
