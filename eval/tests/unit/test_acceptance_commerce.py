"""Exercise live acceptance orchestration with in-process replies and disposable accounts."""

import json
import re
import sys
from contextlib import contextmanager
from contextvars import ContextVar
from types import SimpleNamespace

import pytest

from app.config.settings import Settings
from app.prompts.answer import ANSWER_SYSTEM
from app.prompts.complexity import COMPLEXITY_SYSTEM
from app.prompts.faithfulness import FAITHFULNESS_SYSTEM
from app.prompts.intent import INTENT_SYSTEM
from app.prompts.query_rewrite import REWRITE_SYSTEM
from app.providers.base import LLMResponse
from eval.acceptance import commerce, dialogue


@pytest.fixture
def harness(tmp_path, monkeypatch):
    active = ContextVar("acceptance_case")
    seen = {}

    @contextmanager
    def case(module, ident):
        key = (module, ident)
        assert key not in seen
        seen[key] = []
        token = active.set(key)
        try:
            yield
        finally:
            active.reset(token)

    def receipts():
        return seen[active.get()]

    class Model:
        async def generate(self, messages, **kwargs):
            receipts().append({"status": 200, "prompt_tokens": 11, "completion_tokens": 3})
            system = messages[0]["content"]
            if system == ANSWER_SYSTEM:
                refs = re.findall(r"\[([^\]\n]+)\]", messages[-1]["content"])
                return LLMResponse(
                    json.dumps({"answer": "仅供测试", "citation_chunk_ids": refs[:1]})
                )
            return LLMResponse(
                json.dumps(
                    {
                        INTENT_SYSTEM: {"label": "faq_policy", "confidence": 1},
                        COMPLEXITY_SYSTEM: {
                            "complexity": "single_hop",
                            "strategy": "single",
                            "confidence": 1,
                        },
                        REWRITE_SYSTEM: {"queries": []},
                        FAITHFULNESS_SYSTEM: {"supported": True},
                    }[system]
                )
            )

        async def aclose(self):
            raise AssertionError("The caller owns the provider")

    meter = SimpleNamespace(case=case, receipts=receipts)
    monkeypatch.setitem(sys.modules, "eval.acceptance.meter", meter)
    untouched = tmp_path / "prior.db"
    untouched.write_bytes(b"must stay untouched")
    cfg = Settings(
        _env_file=None,
        database_url=f"sqlite+aiosqlite:///{untouched.as_posix()}",
        deepseek_api_key="",
        local_embedding_force=False,
        cross_encoder_force=False,
    )
    yield Model(), cfg, seen
    assert untouched.read_bytes() == b"must stay untouched"
    assert not list(tmp_path.glob("chat-*"))


async def test_confirmation_revision_and_wrong_card_are_scored(harness, tmp_path, monkeypatch):
    model, cfg, seen = harness
    study = commerce.study
    dev = {r["id"]: r for r in study.read_cases("dev")}
    first = dev["D01"]["turns"][0]
    bad = dict(dev["D01"], id="bad", turns=[{"message": first["message"]}], expected=[])
    monkeypatch.setattr(
        commerce, "_inputs", lambda: {"dev": [dev["D01"], dev["D43"], dev["D02"], bad]}
    )
    report = await commerce.run(model, cfg, tmp_path)
    assert report["summary"]["passed"] == 3
    assert report["summary"]["unexpected_card"] == 1
    assert report["summary"]["database_match"] == 4
    assert report["summary"]["local_cases"] == 4
    assert "1/wrong_card" in report["rows"][-1]["issues"]
    assert set(seen) == {("commerce", f"dev-{r['id']}") for r in report["rows"]}
    assert "answer" not in json.dumps(report)


async def test_dialogue_model_and_local_paths_have_separate_accounts(
    harness, tmp_path, monkeypatch
):
    model, cfg, seen = harness
    samples = [dialogue.study.cases()[i - 1] for i in (1, 9, 65, 66, 71, 72)]
    monkeypatch.setattr(dialogue.study, "cases", lambda: samples)
    report = await dialogue.run(model, cfg, tmp_path)
    by_id = {row["id"]: row for row in report["rows"]}
    assert set(seen) == {("dialogue", ident) for ident in by_id}
    assert report["summary"]["turns"] == sum(len(r["turns"]) for r in samples)
    assert report["summary"]["overall"]["error"] == 0
    assert report["summary"]["overall"]["business_write"] == 0
    assert by_id["pd001"]["model_stages"]["answer"] == 1
    assert by_id["pd065"]["score"]["pass"] and not by_id["pd065"]["attempts"]
    assert by_id["pd071"]["score"]["pass"] and by_id["pd072"]["score"]["pass"]
    assert report["summary"]["attempts"] == sum(map(len, seen.values()))
    assert report["summary"]["prompt_tokens"] == 11 * report["summary"]["attempts"]
    assert "仅供测试" not in json.dumps(report, ensure_ascii=False)


def test_incomplete_after_sales_set_is_refused(monkeypatch):
    assert sum(map(len, commerce._inputs().values())) == 168
    monkeypatch.setattr(commerce.study, "read_cases", lambda _: [])
    with pytest.raises(ValueError, match="Incomplete"):
        commerce._inputs()


async def test_bge_must_be_local_and_available(harness, tmp_path):
    model, cfg, seen = harness
    forced = cfg.model_copy(
        update={"local_embedding_force": True, "local_embedding_model": str(tmp_path / "missing")}
    )
    with pytest.raises(BaseExceptionGroup) as failure:
        await dialogue.run(model, forced, tmp_path)
    assert isinstance(failure.value.exceptions[0], FileNotFoundError)
    assert not seen


async def test_checker_failure_is_not_a_local_route(harness, tmp_path, monkeypatch):
    model, cfg, _ = harness
    sample = dialogue.study.cases()[0]
    monkeypatch.setattr(dialogue.study, "cases", lambda: [sample])
    generate = model.generate

    async def broken_check(messages, **kwargs):
        reply = await generate(messages, **kwargs)
        if messages[0]["content"] == FAITHFULNESS_SYSTEM:
            return LLMResponse("invalid JSON")
        return reply

    monkeypatch.setattr(model, "generate", broken_check)
    report = await dialogue.run(model, cfg, tmp_path)
    assert report["summary"]["model_cases"] == 1
    assert report["summary"]["checker_unavailable"] == 1
    assert report["summary"]["policy_fallback"] == 1
