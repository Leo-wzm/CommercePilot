"""Evaluation must not write customer state or make implicit provider calls."""

import sys

import pytest

from app.config import settings
from eval import runner


def test_offline_defaults_isolate_every_external_dependency(monkeypatch):
    original = settings.Settings(
        _env_file=None,
        database_url="sqlite+aiosqlite:///do-not-open.db",
        qdrant_url="http://vector.invalid",
        redis_url="redis://cache.invalid",
        mcp_remote_url="http://tool.invalid",
        embedding_base_url="http://embed.invalid",
        embedding_api_key="fixture",
        deepseek_api_key="fixture",
        customer_tokens={"user": "credential"},
        admin_api_token="fixture",
        local_embedding_force=True,
        cross_encoder_force=True,
        unstructured_force=True,
        knowledge_dir="outside",
    )
    monkeypatch.setattr(settings, "get_settings", lambda: original)
    isolated = runner._evaluation_settings()
    assert isolated.database_url.endswith("/:memory:")
    assert not (isolated.redis_url or isolated.qdrant_url or isolated.mcp_remote_url)
    assert not (isolated.llm_configured or isolated.embedding_configured)
    assert not isolated.customer_tokens and not isolated.admin_api_token.get_secret_value()
    assert not isolated.local_embedding_configured and not isolated.cross_encoder_configured
    assert not isolated.unstructured_configured
    assert isolated.knowledge_dir == str(runner.ROOT / "knowledge")
    assert original.llm_configured and original.embedding_configured
    assert original.database_url.endswith("do-not-open.db")
    opt_in = runner._evaluation_settings(llm=True)
    assert opt_in.llm_configured and not opt_in.embedding_configured
    assert opt_in.database_url == isolated.database_url


def test_generation_requires_explicit_consent(monkeypatch):
    monkeypatch.setattr(sys, "argv", ["runner", "--task", "generation"])
    with pytest.raises(SystemExit) as exc:
        runner.main()
    assert exc.value.code == 2


async def test_offline_e2e_scores_allowed_and_refused_questions(monkeypatch):
    from app.services import container

    build = container.build_container
    captured = []

    async def checked(config, seed=False):
        assert seed and not config.llm_configured
        assert config.database_url == "sqlite+aiosqlite:///:memory:"
        captured.append(config.database_url)
        return await build(config, seed=seed)

    monkeypatch.setattr(container, "build_container", checked)
    result = await runner.eval_e2e()
    gold = {q["id"]: q["expect_refused"] for q in runner.load_jsonl(runner.E2E_PATH)}
    assert result["mode"] == "offline" and len(captured) == 1
    assert result["n"] == result["refusal_labels"] == len(gold)
    assert set(gold.values()) == {True, False}
    correct = sum(r["refused"] == gold[r["id"]] for r in result["cases"])
    assert result["refuse_accuracy"] == round(correct / len(gold), 4)
