"""Rerun outputs are disposable, separate from the read-only study evidence."""

import json
import sys
from unittest.mock import AsyncMock

import pytest

from eval.retail import mixed_reads, public_schedule
from eval.session import call_budget_study, context_reclaim, runtime_study, session_view


def _sample(split, mode, profile, revision):
    rows = [
        dict(
            id="fixture",
            group="fixture",
            complete=True,
            items=[],
            calls=[],
            all_values=True,
            omitted=[],
            violations=[],
            last_turn_ms=1,
            answer="",
            outcomes=[],
            effects={},
            proposal=None,
        )
    ]
    return dict(
        split=split,
        mode=mode,
        profile=profile,
        app_changed=False,
        dataset_sha256_crlf=mixed_reads.FROZEN[split],
        app_sha256_before=revision,
        app_sha256_after=revision,
        values=mixed_reads.PROFILES[profile],
        rows=rows,
        summary=mixed_reads.summary(rows),
        stress={},
    )


def test_mixed_review_never_fills_missing_reruns_from_history(tmp_path, monkeypatch):
    archive = tmp_path / "history"
    archive.mkdir()
    monkeypatch.setattr(mixed_reads, "ROOT", tmp_path)
    monkeypatch.setattr(mixed_reads, "ARCHIVE", archive)
    monkeypatch.setattr(mixed_reads.logging, "disable", lambda level: None)
    reports = tmp_path / "eval/.tmp/reports"
    originals = {}
    for split in mixed_reads.FROZEN:
        for mode, profile in (
            ("baseline", "default"),
            ("enabled", "default"),
            ("enabled", "shifted"),
        ):
            filename = f"mixed-{split}-{mode}-{profile}-repeat.json"
            originals[filename] = json.dumps(_sample(split, mode, profile, "old")).encode()
            (archive / filename).write_bytes(originals[filename])
    with pytest.raises(FileNotFoundError):
        mixed_reads.supplemental("repeat")
    for filename in originals:
        _, split, mode, profile, _ = filename.split("-")
        monkeypatch.setattr(
            mixed_reads, "run", AsyncMock(return_value=_sample(split, mode, profile, "new"))
        )
        monkeypatch.setattr(
            sys, "argv", ["mixed_reads", "--split", split, "--mode", mode, "--profile", profile]
        )
        mixed_reads.main()
        assert (reports / filename).is_file()
    for flags, suffix, source, revision in [
        ([], "", "fresh", "new"),
        (["--archive", "--run", "repeat"], "-archive", "archive", "old"),
    ]:
        monkeypatch.setattr(sys, "argv", ["mixed_reads", "--review", *flags])
        mixed_reads.main()
        report = json.loads((reports / f"mixed-review{suffix}-repeat.json").read_bytes())
        assert report["source"] == source
        assert len(report["series"]) == 9
        assert {item["app_sha256"] for item in report["series"]} == {revision}
    assert {p.name: p.read_bytes() for p in archive.iterdir()} == originals
    for name, content in originals.items():
        (archive / name.replace("-repeat.json", "-finalized.json")).write_bytes(content)
    monkeypatch.setattr(sys, "argv", ["mixed_reads", "--review", "--archive"])
    mixed_reads.main()
    assert (reports / "mixed-review-archive-finalized.json").is_file()
    monkeypatch.setattr(
        sys, "argv", ["mixed_reads", "--archive", "--split", "dev", "--mode", "enabled"]
    )
    with pytest.raises(SystemExit, match="2"):
        mixed_reads.main()


def test_hard_link_cannot_redirect_a_rerun_into_frozen_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr(public_schedule, "ROOT", tmp_path)
    old = tmp_path / "old.json"
    old.write_bytes(b"preserved")
    target = tmp_path / "eval/.tmp/reports/public-schedule.json"
    target.parent.mkdir(parents=True)
    target.hardlink_to(old)
    with pytest.raises(ValueError, match="report link"):
        public_schedule._save_report(target.name, {})
    assert old.read_bytes() == b"preserved"


async def test_public_schedule_outputs(tmp_path, monkeypatch):
    monkeypatch.setattr(public_schedule, "ROOT", tmp_path)
    monkeypatch.setattr(public_schedule, "build_container", AsyncMock())
    measured = {"timings": [], "functional_checks": []}
    monkeypatch.setattr(public_schedule, "experiment", AsyncMock(return_value=measured))
    await public_schedule.main(1)
    sample = _sample("dev", "enabled", "default", "new")
    monkeypatch.setattr(mixed_reads, "run", AsyncMock(return_value=sample))
    await public_schedule.mixed_regression()
    reports = tmp_path / "eval/.tmp/reports"
    assert json.loads((reports / "public-schedule.json").read_bytes()) == measured
    assert len(json.loads((reports / "public-schedule-mixed.json").read_bytes())["results"]) == 6


async def test_budget_and_replay_use_scratch(tmp_path, monkeypatch):
    relative = call_budget_study.REPORT.relative_to(call_budget_study.ROOT)
    monkeypatch.setattr(call_budget_study, "ROOT", tmp_path)
    monkeypatch.setattr(call_budget_study, "REPORT", tmp_path / relative)
    monkeypatch.setattr(call_budget_study, "run", AsyncMock(return_value={"study": True}))
    monkeypatch.setattr(
        call_budget_study, "timeout_replay", AsyncMock(return_value={"replay": True})
    )
    await call_budget_study.main()
    await call_budget_study.main(replay=True)
    reports = tmp_path / "eval/.tmp/reports"
    assert json.loads((reports / "call-budget-stop-reason.json").read_bytes()) == {"study": True}
    assert json.loads((reports / "call-budget-timeout-replay.json").read_bytes()) == {
        "replay": True
    }


@pytest.mark.parametrize(
    "module, prefix", [(session_view, "view"), (context_reclaim, "context-reclaim")]
)
def test_labeled_session_outputs(tmp_path, monkeypatch, module, prefix):
    monkeypatch.setattr(module, "ROOT", tmp_path)
    monkeypatch.setattr(sys, "argv", [module.__name__, "--label", "pre"])
    monkeypatch.setattr(context_reclaim, "run", lambda: {"details": []})
    monkeypatch.setattr(session_view, "measure", AsyncMock(return_value={"details": []}))
    module.main()
    path = tmp_path / f"eval/.tmp/reports/{prefix}-pre.json"
    assert json.loads(path.read_bytes()) == {"details": []}


async def test_runtime_output_and_explicit_paths_are_contained(tmp_path, monkeypatch):
    monkeypatch.setattr(runtime_study, "ROOT", tmp_path)
    app = sys.modules[runtime_study.ChatService.__module__]
    monkeypatch.setattr(app, "__file__", str(tmp_path / "app/services/chat_service.py"))
    rounds = AsyncMock(return_value={"checks": {"ok": {"pass": True}}, "postgres": "mock"})
    monkeypatch.setattr(runtime_study, "run_round", rounds)
    argv = ["runtime_study", "--label", "current", "--rounds", "1"]
    work = tmp_path / "eval/.tmp"
    for name in (tmp_path / "outside.json", work / "../escape.json"):
        monkeypatch.setattr(sys, "argv", [*argv, "--save-as", str(name)])
        with pytest.raises(SystemExit, match="2"):
            await runtime_study.main()
        assert not name.exists()
    rounds.assert_not_awaited()
    for flags, output in [
        (["--output"], "reports/runtime-current.json"),
        (["--save-as", "copy.json"], "reports/copy.json"),
        (["--save-as", str(work / "custom/data.json")], "custom/data.json"),
    ]:
        monkeypatch.setattr(sys, "argv", [*argv, *flags])
        await runtime_study.main()
        assert json.loads((work / output).read_bytes())["passes"] == {"ok": 1}
    with pytest.raises(SystemExit, match="2"):
        await runtime_study.main()
    assert rounds.await_count == 3
