"""Regression tests for clean-checkout replay. No customer data or model calls."""

import hashlib
import zipfile

import pytest

from eval import fixture_store as store
from eval.session import observation_transfer as observation, session_transfer as st


@pytest.mark.parametrize(("source", "count"), [(st.T0, 149), (st.CONSENT, 152)])
def test_replay_survives_checkout_rename(tmp_path, monkeypatch, source, count):
    root = tmp_path / "renamed-project"
    root.mkdir()
    monkeypatch.setattr(st, "ROOT", root)
    work = store.scratch(root) / "session-transfer-test"
    work.mkdir()
    result = st.snapshot(source, work)
    restored = work / "snapshot" / root.name
    expected = st.digest(source)
    assert st.digest(restored) == expected
    assert result["sha256"] == expected["sha256"] == st.FROZEN_APPS[source]
    assert len(expected["files"]) == count
    assert len(result["skills"]) == 6
    assert len([p for p in restored.rglob("*") if p.is_file()]) == count + 6
    assert store.scratch(root) == work.parent
    with pytest.raises(ValueError, match="snapshot exists"):
        st.snapshot(source, work)


def test_observation_baseline_reads_only_pinned_modules(tmp_path, monkeypatch):
    root = tmp_path / "isolated" / "eval"
    root.mkdir(parents=True)
    monkeypatch.setattr(observation, "ROOT", root)
    observation.snapshot.cache_clear()
    try:
        assert observation.original_hashes() == observation.ORIGINAL
        assert observation.snapshot("context.py").TurnContext
        assert observation.snapshot("settings.py").Settings
        assert not list((root.parent / "eval/.tmp").iterdir())
    finally:
        observation.snapshot.cache_clear()


def test_modified_archive_is_rejected_before_any_write(tmp_path, monkeypatch):
    monkeypatch.setattr(store, "FIXTURES", tmp_path)
    archive = tmp_path / st.T0.name
    archive.write_bytes(b"not a valid archive")
    with pytest.raises(ValueError, match="digest mismatch"):
        store.restore(archive, tmp_path / "destination")
    assert not (tmp_path / "destination").exists()


@pytest.mark.parametrize(
    "name", ["../outside.py", "/abs.py", r"app\..\bad.py", "app/.env", "C:/bad.py"]
)
def test_unsafe_archive_members_cannot_escape(tmp_path, monkeypatch, name):
    monkeypatch.setattr(store, "FIXTURES", tmp_path)
    archive = tmp_path / st.T0.name
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr(name, b"forbidden")
    monkeypatch.setitem(
        store.ARCHIVES, archive.name, hashlib.sha256(archive.read_bytes()).hexdigest()
    )
    target = tmp_path / "destination"
    with pytest.raises(ValueError, match="Invalid replay archive member"):
        store.restore(archive, target)
    assert not target.exists()
    assert not (tmp_path / "outside.py").exists()
