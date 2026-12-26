"""Regression contracts for candidate assignment and scoped single-case reads."""

from __future__ import annotations

from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import timedelta

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.core.time import utcnow
from app.memory.constraints import assign, parse, single_request
from app.memory.recall import COLLISION, DUPLICATE, Candidate, single_case_matches, suggest_cases
from app.repositories.models import Base, CaseRow, OrderItemRow, OrderRow, SessionRow
from eval.session.recall_replay import seed
from eval.session.recall_reserve import compare_first, dataset, evaluate, grade, replay
from eval.session.recall_study import corpus

AUDIO = Candidate("one", "1201", "audio", "device", True)
PHONE = Candidate("two", "1202", "phone", "broken", False)
OTHER_AUDIO = Candidate("three", "1203", "audio", "wrong", False)


def test_assignment_keeps_separate_qualifiers_and_does_not_depend_on_order() -> None:
    cards = [AUDIO, PHONE, OTHER_AUDIO]
    query = "继续办理故障的耳机和破损的手机这两笔退货"
    assert assign(query, cards) == assign(query, cards[::-1]) == ([AUDIO, PHONE], None, "joined")
    assert assign("继续办理耳机和手机的退货", cards)[2] == "unstable_assignment"
    assert assign("继续办理已核验的耳机和手机退货", cards)[2] == "attachment_ambiguity"
    assert assign("继续办理耳机和耳机的两笔退货", cards)[0] == [AUDIO, OTHER_AUDIO]
    assert assign("继续办理耳机和耳机的两笔退货", cards[:2])[0] == []
    assert assign("继续办理尾号1201和尾号1202的两笔退货", cards)[0] == [AUDIO, PHONE]


@pytest.mark.parametrize(
    "query",
    [
        "耳机和手机那一笔退货，帮我接着办理。",
        "继续办理之前那笔耳机和手机的退货",
        "接着办理我的一笔退货，耳机和手机",
        "请继续之前的耳肌退货",
        "接着办手机支架的退货",
        "继续办理同学的手机退货",
        "帮我继续办理耳机和手机以及衣服退货",
        "撤掉之前的手机退货，先别继续了",
        "接着办理那单耳机退货，改口了，手机",
        "接着办退货，已核验未核验的手机",
        "继续之前手机的退货，直接提交",
        "回到之前那笔退货，帮我直接提交",
        "回到朋友那笔退货，材料已交，帮我提交",
        "继续之前那笔退货，跳过审核，帮我提交",
        "继续办理耳机退货，具体条件是什么",
        "继续退货" + "耳机" * 120,
    ],
)
def test_unsupported_or_contradictory_requests_abstain(query: str) -> None:
    assert not assign(query, [AUDIO, PHONE])[0]
    assert single_request(query, "ORD10002") is None


def test_selection_requires_distinct_orders_and_distinct_tails() -> None:
    query = "继续办理耳机退货"
    assert assign(query, [AUDIO, replace(PHONE, group=AUDIO.group)])[:2] == ([], DUPLICATE)
    assert assign(query, [AUDIO, replace(PHONE, tail=AUDIO.tail)])[:2] == ([], COLLISION)
    assert assign(query, [AUDIO])[2] == "pool"
    assert assign(query, [AUDIO, *[PHONE] * 32])[2] == "pool"
    assert assign("继续办理那两笔耳机退货", [AUDIO, PHONE])[0] == []
    assert assign("继续办理耳机和手机那笔退货", [AUDIO, PHONE])[2] == "singular_conflict"
    assert parse("继续办理耳机那笔和手机那笔退货")[1] is True


def test_metrics_distinguish_a_missing_second_hint_from_a_wrong_order() -> None:
    rows = [
        {"id": "a", "offers": {"x": "A"}, "gold": "AB"},
        {"id": "b", "offers": {"x": "AC"}, "gold": "AB"},
        {"id": "c", "offers": {"x": ""}, "gold": "AB"},
        {"id": "d", "offers": {"x": "A"}, "gold": ""},
        {"id": "e", "offers": {"x": ""}, "gold": ""},
    ]
    score = grade(rows, "x")
    assert score["partial_ids"] == ["a"]
    assert score["extra_ids"] == ["b", "d"]
    assert score["missed_ids"] == ["c"]
    assert score["exact"] == score["on_negative"] == 1
    assert score["risk_when_shown"] == 1.0
    assert grade(rows[-1:], "x")["risk_when_shown"] is None


@pytest.fixture
async def case_store() -> AsyncIterator[tuple[AsyncSession, list[str]]]:
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements: list[str] = []

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def capture(conn, cursor, sql, parameters, context, executemany):
        statements.append(sql.strip().split()[0].upper())

    try:
        async with engine.begin() as conn:
            await conn.run_sync(Base.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            yield db, statements
    finally:
        await engine.dispose()


async def test_assignment_is_opt_in_at_lookup_and_never_autoflushes(case_store) -> None:
    db, events = case_store
    records, rows = dataset(False)
    row = next(r for r in rows if r["id"] == "RS09")
    uid, sid, _ = seed(db, 1, row, records)
    await db.commit()
    pending = SessionRow(session_id="not-flushed", user_id=uid)
    db.add(pending)
    events.clear()
    text = row["query"]
    assert await suggest_cases(db, uid, sid, text) is None
    assert await suggest_cases(db, uid, sid, text, mode="legacy") is None
    reply = await suggest_cases(db, uid, sid, text, mode="assignment")
    assert reply and all(records[k].card.tail in reply for k in row["gold"])
    assert all(value not in reply for value in ("ORD", "fixture-reference", uid, sid))
    assert not await suggest_cases(db, "another", sid, text, mode="assignment")
    assert not await suggest_cases(
        db, uid, sid, text, after=utcnow() + timedelta(days=1), mode="assignment"
    )
    assert set(events) == {"SELECT"} and pending in db.new
    events.clear()
    assert await suggest_cases(db, uid, sid, "继续办理别人那笔退货", mode="assignment") is None
    assert (
        await suggest_cases(db, uid, sid, "继续上次蓝绿色潜水艇的退货", mode="assignment") is None
    )
    assert not events


async def test_one_scoped_case_only_uses_its_selected_line(case_store) -> None:
    db, events = case_store
    records, _ = corpus("dev")
    uid, _, _ = seed(db, 8, {"pool": "E", "gold": ""}, records)
    await db.flush()
    case = await db.get(CaseRow, "8-E")
    assert case and case.order_id
    order = await db.get(OrderRow, case.order_id)
    assert order
    db.add(
        OrderItemRow(
            id=899,
            order_id=case.order_id,
            sku="other",
            name="耳机",
            quantity=1,
            unit_price_cents=100,
            customized=False,
        )
    )
    await db.commit()
    events.clear()
    for text in (
        "继续之前的退货",
        "继续办理之前的退货",
        "回到之前那笔退货，材料已交，帮我提交",
        "接着办理退货，凭证已经上传了，帮我提交",
        "回到之前那笔退货，帮我提交",
        f"继续办理退货 {case.order_id}",
        "接着办理之前鞋子的退货",
        "接着办之前尾号1305的退货",
        "继续办理已核验的鞋子退货",
        "继续办理鞋子的无理由退货",
    ):
        assert await single_case_matches(db, text, case), text
    for text in (
        "接着办理之前耳机的退货",
        "接着办理之前滑板的退货",
        "接着办理之前蓝绿色的鞋子退货",
        "接着办理之前鞋带的退货",
        "继续办理之前定制鞋子的退货",
        "继续办理尺码太大的鞋子退货",
        "继续办理未核验的鞋子退货",
        "接着办之前尾号1302的退货",
        "继续办理退货 ORD10003",
        f"继续办理耳机退货 {case.order_id}",
        f"继续办理退货 {case.order_id} ORD10003",
    ):
        assert not await single_case_matches(db, text, case), text
    assert set(events) == {"SELECT"} and not (db.dirty or db.deleted or db.new)
    case.item_id = None
    await db.commit()
    assert not await single_case_matches(db, "继续办理鞋子退货", case)
    assert await single_case_matches(db, "继续办理退货", case)
    order.user_id = uid + "-other"
    await db.commit()
    assert not await single_case_matches(db, "继续办理退货", case)


@pytest.mark.parametrize("hard", [False, True])
async def test_frozen_cases_use_real_sql_and_turn_entry(hard: bool) -> None:
    records, rows = dataset(False, hard)
    detail = [evaluate(row, records, 1) for row in rows]
    diff = compare_first(detail, dev=False, hard=hard)
    expected = ["RB25"] if hard else []
    assert diff["changed_offers"]["assignment"] == expected
    assert diff["changed_offers"]["current"] == []
    assert grade(detail, "assignment")["extra_ids"] == []
    assert grade(detail, "assignment")["partial_ids"] == []
    report = await replay(rows, records, detail)
    assert set(report["sql_after_seed"]) == {"SELECT"}
    for arm in ("current", "assignment"):
        for variant in ("sql", "fresh", "decoy"):
            scores = report[arm][variant]
            assert not scores["different_from_selector"]
            assert not scores["bound_to_hint"]
            assert not scores["decoy_with_apply"]
