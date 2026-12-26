"""Exercise the full editorial publication boundary against a disposable store."""

from __future__ import annotations

import json
from pathlib import Path
from unittest.mock import patch

import pytest

from app.core.exceptions import InvalidRequestError, RetrievalError
from app.repositories.models import KnowledgeVersionRow
from app.retrieval.ingest import KnowledgeIngestor
from app.retrieval.review import candidate
from app.retrieval.snapshots import SnapshotManager
from eval.knowledge.publication_study import isolated

A = "# 送货说明\n\n## 基本运费\n\n普通运费为 8 元。"
B = "# 送货说明\n\n## 基本运费\n\n普通运费为 9 元。"


def reviewed(app):
    base = app.snapshots
    root = Path(app.settings.knowledge_dir)
    path = root.parent / "release.json"
    settings = app.settings.model_copy(
        update={"knowledge_publication_mode": "reviewed", "knowledge_review_file": str(path)}
    )
    return SnapshotManager(settings, app.session_factory, base.embedder, base.cache), root, path


def sign_off(manager, path, ticket="review-2026-A"):
    draft = candidate(manager.settings)
    assert not draft["ticket"]
    draft["ticket"] = ticket
    path.write_text(json.dumps(draft, ensure_ascii=False), encoding="utf8")
    return draft


@pytest.mark.asyncio
async def test_opt_in_creates_an_independent_publication_and_record(tmp_path):
    async with isolated(tmp_path / "shop", {"fees.md": A}) as app:
        legacy = await app.snapshots.current()
        manager, root, path = reviewed(app)
        assert manager.namespace != app.snapshots.namespace
        assert await manager.head() is None
        with pytest.raises(RetrievalError):
            await manager.current()
        with pytest.raises(InvalidRequestError):
            await manager.citation(legacy.version_id, legacy.chunks[0].chunk_id)
        with pytest.raises(InvalidRequestError):
            await KnowledgeIngestor(str(root), manager.embedder, manager.settings).load()
        sign_off(manager, path)
        await manager.sync()
        first = await manager.current()
        assert first.version_id != legacy.version_id
        assert first.chunks[0].policy_version != legacy.chunks[0].policy_version
        assert await app.snapshots.head() == legacy.version_id
        assert not (await manager.sync())["changed"]
        sign_off(manager, path, ticket="review-2026-B")
        result = await manager.sync()
        assert result["changed"] and result["embedded_chunks"] == 0
        async with app.session_factory() as db:
            old = await db.get(KnowledgeVersionRow, first.version_id)
            current = await db.get(KnowledgeVersionRow, result["version"])
            assert old.review_ticket == "review-2026-A"
            assert current.review_ticket == "review-2026-B"
            assert len(old.review_digest) == len(current.review_digest) == 64
            assert old.review_digest != current.review_digest
        assert (await manager.citation(first.version_id, first.chunks[0].chunk_id))[
            "status"
        ] == "current"
        await manager.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "change",
    [
        "missing",
        "damaged",
        "draft",
        "duplicate",
        "wrong_collection",
        "ticket",
        "inside",
        "extra",
        "edit",
        "remove",
        "new",
        "rename",
        "changed_during_embed",
        "withdraw_during_embed",
        "rule",
    ],
)
async def test_reject_unapproved_change_without_replacing_published_material(tmp_path, change):
    async with isolated(tmp_path / "shop", {"fees.md": A}) as app:
        manager, root, path = reviewed(app)
        sign_off(manager, path)
        await manager.sync()
        previous = await manager.current()
        fee = root / "fees.md"
        fee.write_text(B, encoding="utf8")
        draft = sign_off(manager, path, "release-second")
        if change == "missing":
            path.unlink()
        elif change == "damaged":
            path.write_text("{{", encoding="utf8")
        elif change == "draft":
            sign_off(manager, path, "")
        elif change == "duplicate":
            path.write_text('{"ticket":"ignored",' + json.dumps(draft)[1:], encoding="utf8")
        elif change in {"ticket", "wrong_collection", "extra"}:
            draft.update(
                {
                    "ticket": {"ticket": "test@example.invalid"},
                    "wrong_collection": {"collection": "other"},
                    "extra": {"other": 1},
                }[change]
            )
            path.write_text(json.dumps(draft), encoding="utf8")
        elif change == "inside":
            manager.settings.knowledge_review_file = str(root / "release.json")
            (root / "release.json").write_bytes(path.read_bytes())
        elif change == "edit":
            fee.write_text(B + "新条件。", encoding="utf8")
        elif change == "remove":
            fee.unlink()
        elif change == "new":
            (root / "other.md").write_text(A, encoding="utf8")
        elif change == "rename":
            fee.rename(root / "new.md")
        elif change == "rule":
            fee.write_text(B + "订单号 OD-2030-9876。", encoding="utf8")
            sign_off(manager, path, "bad-data")
        original = manager.embedder.embed

        async def embed(texts):
            if change == "changed_during_embed":
                fee.write_text(B + "再次更改。", encoding="utf8")
            if change == "withdraw_during_embed":
                path.write_text("{}", encoding="utf8")
            return await original(texts)

        with patch.object(manager.embedder, "embed", side_effect=embed) as spy:
            with pytest.raises(InvalidRequestError):
                await manager.sync()
            assert spy.await_count == int(change.endswith("during_embed"))
        assert await manager.head() == previous.version_id
        assert (
            "8 元"
            in (await manager.citation(previous.version_id, previous.chunks[0].chunk_id))["content"]
        )
        await manager.aclose()


@pytest.mark.asyncio
async def test_reviewed_withdrawal_removes_access_but_keeps_revision(tmp_path):
    async with isolated(tmp_path / "shop", {"fees.md": A}) as app:
        manager, root, path = reviewed(app)
        sign_off(manager, path)
        await manager.sync()
        previous = await manager.current()
        (root / "fees.md").unlink()
        sign_off(manager, path, "withdraw-fees")
        assert (await manager.sync())["deleted_documents"] == 1
        assert (await manager.citation(previous.version_id, previous.chunks[0].chunk_id))[
            "status"
        ] == "withdrawn"
        assert not (await manager.current()).chunks
        await manager.aclose()
