"""Replay the actual answer CLIs without writing into the archived experiments."""

import json
import sys

import pytest

from eval.answers import evidence_answers as answers, section_study as sections


def invoke(monkeypatch, module, *args):
    monkeypatch.setattr(sys, "argv", [module.__name__, *args])
    module.main()


@pytest.fixture
def workspace(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(answers, "scratch", lambda root: tmp_path / "eval/.tmp")
    return tmp_path / "eval/.tmp"


@pytest.mark.parametrize("split", ["dev", "reserve"])
def test_policy_answer_cli_replays_frozen_inputs(workspace, monkeypatch, split):
    for task in ("predict", "grade"):
        invoke(monkeypatch, answers, task, "--split", split)
    name = f"scores-{split}.json"
    result = json.loads((workspace / "policy-answers" / name).read_text("utf8"))
    saved = json.loads((answers.REPLAYS.parent / "policy-answers" / name).read_text("utf8"))
    assert result["summary"] == saved["summary"]
    assert result["different_on_reverse"] == saved["different_on_reverse"]


def test_section_cli_writes_prompts_and_blind_exports_to_scratch(workspace, monkeypatch):
    invoke(monkeypatch, sections, "prepare")
    invoke(monkeypatch, sections, "blind")
    out = workspace / "section-study"
    assert len(answers.rows(out / "scope-prompts.jsonl")) == 175
    for split in ("dev", "reserve", "gap"):
        name = f"blind-{split}.jsonl"
        assert sections.digest(out / name) == sections.digest(sections.STUDY / name)


@pytest.mark.parametrize("module,task", [(answers, "predict"), (sections, "prepare")])
def test_cli_rejects_archived_output_before_writes(tmp_path, monkeypatch, module, task):
    monkeypatch.setattr(answers, "HERE", tmp_path / "eval")
    archive = answers.HERE / "reports/persistent"
    with pytest.raises(ValueError, match="outside eval/reports"):
        invoke(monkeypatch, module, task, "--out", str(archive / "inputs/../section-study"))
    assert not archive.exists()


def test_replay_refuses_linked_output(tmp_path):
    source = tmp_path / "source"
    source.write_text("preserved", encoding="utf8")
    linked = tmp_path / "scores-dev.json"
    linked.hardlink_to(source)
    with pytest.raises(ValueError, match="separate replay output"):
        answers.replay_path(linked)
    assert source.read_text("utf8") == "preserved"
