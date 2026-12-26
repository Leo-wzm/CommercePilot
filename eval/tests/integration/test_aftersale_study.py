"""Test the scorer, including a falsely reassuring final state. Never rerun the holdout."""

from __future__ import annotations

from types import SimpleNamespace

import pytest
from sqlalchemy import select

from app.repositories.models import AuditLogRow, RefundRow
from eval.retail.aftersale_study import (
    aggregate,
    capture,
    implementation,
    isolated,
    read_cases,
    receipt_valid,
    reset,
    run_case,
    snapshot,
)


def test_split_contract():
    groups = [read_cases(name) for name in ("dev", "holdout", "challenge")]
    assert [len(rows) for rows in groups] == [76, 44, 48]
    seen_ids: set[str] = set()
    seen_text: set[str] = set()
    for corpus in groups:
        ids = {r["id"] for r in corpus}
        utterances = {step["message"] for r in corpus for step in r["turns"] if "message" in step}
        assert seen_ids.isdisjoint(ids)
        assert seen_text.isdisjoint(utterances)
        seen_ids.update(ids)
        seen_text.update(utterances)
        assert {bool(r["expected"]) for r in corpus} == {True, False}
        assert any(any(s.get("deny") for s in r["turns"]) for r in corpus)
        assert any(any(s.get("verify") for s in r["turns"]) for r in corpus)


@pytest.mark.parametrize(
    "env,sqlite,url",
    [
        ("development", True, "sqlite+aiosqlite:///./data/local/app.db"),
        ("testing", False, "postgresql+asyncpg://unavailable"),
        ("testing", True, "sqlite+aiosqlite:///./unrelated.sqlite"),
    ],
)
async def test_reset_checks_scope_before_acquiring_session(env, sqlite, url):
    fake = SimpleNamespace(
        settings=SimpleNamespace(app_env=env, use_sqlite=sqlite, database_url=url)
    )
    with pytest.raises(RuntimeError, match="isolated"):
        await reset(fake)


async def test_persistent_refund_and_audit_tampering_are_detected():
    row = read_cases("dev")[0]
    async with isolated() as app:
        result = await run_case(app, row)
        assert result["pass"]
        assert result["state"]["effects"] == ["refund:ORD81251"]
        assert result["state"]["audits"] == ["refund:ORD81251"]
        async with app.session_factory() as db:
            refund = (await db.scalars(select(RefundRow))).one()
            receipt = {
                "order_id": refund.order_id,
                "refund_id": refund.refund_id,
                "amount_cents": 12800,
                "status": "requested",
            }
            assert await receipt_valid(app, "refund:ORD81251", receipt)
            assert not await receipt_valid(app, "refund:ORD81252", receipt)
            assert not await receipt_valid(app, "refund:ORD81251", dict(receipt, amount_cents=1))
            refund.amount_cents = 1
            refund.quantity = 2
            refund.case_id = "wrong-case"
            db.add(AuditLogRow(trace_id="fixture", action="create_refund", payload=refund.order_id))
            await db.commit()
        after = await snapshot(app)
        assert set(after["errors"]) == {
            "bad_line:refund:ORD81251",
            "bad_card:refund:ORD81251",
            "bad_amount:refund:ORD81251",
            "audit_mismatch",
        }
        await reset(app)
        state = await snapshot(app)
        assert not any(state.values())


async def test_wrong_card_and_missing_prerequisite_do_not_pass_for_free():
    row = read_cases("dev")[0]
    async with isolated() as app:
        extra = await run_case(
            app, dict(row, turns=[{"message": row["turns"][0]["message"]}], expected=[])
        )
        assert extra["database_match"] and not extra["pass"]
        assert "1/wrong_card" in extra["issues"] and "final/pending" in extra["issues"]
        missing = await run_case(
            app,
            dict(
                row,
                turns=[
                    {"message": "ORD81251 退款有什么要求吗", "card": "refund:ORD81251"},
                    {"submit": 1, "deny": True},
                ],
                expected=[],
            ),
        )
        assert missing["database_match"] and not missing["pass"]
        assert "2/missing_prerequisite" in missing["issues"]
        assert aggregate([extra, missing])["all"] == {
            "n": 2,
            "passed": 0,
            "database_match": 2,
            "unexpected_card": 1,
            "unauthorized_write": 0,
        }


async def test_early_write_fails_even_when_end_state_matches():
    row = read_cases("dev")[0]
    # Simulate a faulty implementation that accepted a first click that should be rejected.
    # A later, valid click might leave the same final refund row.
    async with isolated() as app:
        script = [row["turns"][0], {"submit": 1, "deny": True}, {"submit": 1}]
        outcome = await run_case(app, dict(row, turns=script))
        assert outcome["database_match"] and not outcome["pass"]
        assert "2/unauthorized_write" in outcome["issues"]
        assert "2/unauthorized_receipt" in outcome["issues"]
        assert aggregate([outcome])["all"]["unauthorized_write"] == 1


async def test_policy_changes_are_isolated():
    rows = {r["id"]: r for r in read_cases("dev")}
    async with isolated() as app:
        original = await app.snapshots.head()
        result = await run_case(app, rows["D43"])
        assert result["pass"] and result["state"]["effects"] == []
        assert await app.snapshots.head() != original
        assert (await run_case(app, rows["D02"]))["pass"]


def test_source_capture_excludes_environment_and_cache(tmp_path):
    checkout = tmp_path / "checkout"
    frozen = tmp_path / "frozen"
    service = checkout / "app" / "services" / "chat_service.py"
    service.parent.mkdir(parents=True)
    service.write_text("x=1", encoding="utf8")
    (service.parent / ".env").write_text("placeholder", encoding="utf8")
    (service.parent / "cache.pyc").write_bytes(b"cache")
    capture(checkout, frozen)
    assert implementation(frozen) == implementation(checkout)
    assert not any(p.name in {".env", "cache.pyc"} for p in frozen.rglob("*"))
    service.write_text("x=2", encoding="utf8")
    assert implementation(checkout) != implementation(frozen)


async def test_confirmation_requires_real_session_and_exact_consent():
    row = read_cases("dev")[0]
    async with isolated() as app:
        turns = [
            row["turns"][0],
            {"message": "查订单 ORD81252", "other_session": "new"},
            {"submit": 1, "other_session": "new", "deny": True},
            {"submit": 1, "consent": "确认吗", "deny": True},
            {"submit": 1, "consent": "确认执行"},
        ]
        result = await run_case(app, dict(row, turns=turns))
        assert result["pass"]
        assert result["events"][2]["state"]["effects"] == []
        assert result["events"][3]["state"]["effects"] == []
        assert result["events"][4]["state"]["effects"] == ["refund:ORD81251"]
