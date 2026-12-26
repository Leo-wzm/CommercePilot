"""Subset runs with synthetic providers. No network, saved votes or provider settings."""

import json
import sys
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError
from app.core.task import ORDER
from app.providers.base import LLMResponse
from app.services.speech_review import prompt
from eval.acceptance import grounding, speech


@pytest.fixture
def calls(monkeypatch):
    seen = []

    @contextmanager
    def case(suite, name):
        seen.append((suite, name))
        yield

    monkeypatch.setitem(sys.modules, "eval.acceptance.meter", SimpleNamespace(case=case))
    return seen


async def test_speech_reuses_votes_and_abstains_on_invalid(monkeypatch, tmp_path, calls):
    data = speech._inputs(speech.replay.identities())
    selected = {"unseen": {"x017", "x002"}, "challenge": {"as001", "as038"}}
    subset = {s: [q for q in data[s] if q["id"] in ids] for s, ids in selected.items()}
    monkeypatch.setattr(speech, "_inputs", lambda snapshot: subset)
    invalid = next(q for q in subset["challenge"] if q["id"] == "as038")

    async def generate(messages, **kwargs):
        assert kwargs == {"temperature": 0.0, "max_tokens": 4}
        assert not ORDER.search(str(messages))
        assert set(json.loads(messages[1]["content"])) == {"事项", "消息"}
        if messages == prompt(invalid["q"], invalid["track"], "A"):
            return LLMResponse("not a vote")
        return LLMResponse("A")

    report = await speech.run(
        SimpleNamespace(generate=generate), Settings.model_construct(), tmp_path
    )
    assert len(calls) == len(set(calls)) == 8
    assert set(calls) == {
        ("speech", f"{s}-{ident}-{tag}")
        for s, ids in selected.items()
        for ident in ids
        for tag in "AB"
    }
    stats = report["summary"]
    assert stats["invalid"] == 1 and stats["disagree"] == 3
    assert stats["component"]["paired"]["unavailable"] == 1
    assert stats["component"]["single"]["fp"] == 1
    assert stats["pipeline"]["gate"]["false_card"] == 1
    assert stats["pipeline"]["single"]["false_card"] == 0
    assert stats["pipeline"]["single"]["correct_card"] == 2
    assert stats["pipeline"]["paired"]["correct_card"] == 0
    assert stats["pipeline"]["paired"]["calls"] == 5
    assert not any(p["unexpected_write"] for p in stats["pipeline"].values())
    assert "not a vote" not in json.dumps(report) and not list(tmp_path.iterdir())


async def test_grounding_hides_labels_and_keeps_unavailable_separate(monkeypatch, tmp_path, calls):
    inputs = grounding._inputs()
    assert len(inputs) == 516
    subset = [item for item in inputs if item["id"].startswith(("d38-", "FT001-"))]
    assert len(subset) == 4
    monkeypatch.setattr(grounding, "_inputs", lambda: subset)
    replies = iter(['{"supported":true}', '{"supported":false}', "not JSON", None])

    async def generate(messages, **kwargs):
        body = messages[1]["content"]
        assert "d38" not in body and "FT001" not in body and "[e1]" in body
        assert not ORDER.search(body) and kwargs["response_format"] == {"type": "json_object"}
        reply = next(replies)
        if reply is None:
            raise LLMProviderError("offline test")
        return LLMResponse(reply)

    report = await grounding.run(
        SimpleNamespace(generate=generate), Settings.model_construct(), tmp_path
    )
    assert set(calls) == {("grounding", f"{item['split']}-{item['id']}") for item in subset}
    stats = report["summary"]
    assert stats["available"] == stats["correct"] == stats["unavailable"] == 2
    assert stats["pairs"] == stats["available_pairs"] == stats["blocked_wrong"] == 1
    assert stats["blocked_true"] == 0
    assert [r["prediction"] for r in report["rows"]] == [True, False, None, None]
    assert "not JSON" not in json.dumps(report)
