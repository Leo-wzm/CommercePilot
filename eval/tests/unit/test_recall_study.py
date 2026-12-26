"""Read-only retrieval, source ownership, semantic boundaries and metric contracts."""

from __future__ import annotations

from datetime import timedelta
from typing import Any

import pytest
from sqlalchemy import event
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.config.settings import Settings
from app.core.time import utcnow
from app.memory.recall import (
    COLLISION,
    DUPLICATE,
    Candidate,
    choose,
    identify_product,
    public_lookup,
    semantic_probe,
    suggest_cases,
)
from app.repositories.models import Base, CaseRow, OrderItemRow, OrderRow, SessionRow
from eval.session.recall_study import PROFILES, corpus, scores, semantic_select

CUP = Candidate("one", "4001", "cup", "imprint", True, True)
AUDIO = Candidate("two", "4002", "audio", "device", False)
TEE = Candidate("three", "4003", "apparel", "fit", False)
LOOKUP = "继续办理之前那笔定制杯退货"
MUSIC = "帮我继续之前那个用来听歌的降噪设备退货"


@pytest.mark.parametrize(
    "query",
    [
        "继续上次的退货",
        "继续其他人的杯子退货",
        "不要继续办理耳机退货",
        "刚才的退货政策",
        "请问继续退货有哪些条件",
        "继续办理上次杯子退货或换货",
        "继续办理上次耳机或者杯子退货",
        "继续办理上次 ORD123456 的杯子退货",
        "继续办理上次衣服尾号4001的退货",
        "继续耳机退货，尾号400",
        "继续已核验的耳机退货",
        "继续上次那个杯子的退货，直接提交",
        "继续上次那个退货，钱到哪了",
        "继续办理定制杯退货" + "很长" * 120,
    ],
)
def test_no_clue_conflict_or_consent_shortcut(query):
    assert choose(query, [CUP, AUDIO, TEE]) == ([], None)
    assert semantic_probe(query) is None


def test_candidate_warnings_and_ambiguity():
    assert choose(LOOKUP, [CUP, AUDIO]) == ([CUP], None)
    assert choose("继续有质量问题的售后", [CUP, TEE, AUDIO]) == ([CUP, AUDIO], None)
    assert choose(
        "继续有质量问题的售后",
        [CUP, TEE, AUDIO, Candidate("four", "4004", "phone", "broken", False)],
    ) == ([], None)
    assert choose(LOOKUP, [CUP, Candidate("one", "4001", "cup", "wrong", False, True)]) == (
        [],
        DUPLICATE,
    )
    assert choose(LOOKUP, [CUP, Candidate("other", "4001", "apparel", "fit", False)]) == (
        [],
        COLLISION,
    )
    assert choose("接着办理之前尾号4003的退货", [CUP, AUDIO, TEE]) == ([TEE], None)
    assert choose(LOOKUP, [CUP] * 33) == ([], None)


def test_profiles_are_compared_before_scope():
    scores = {k: 0.2 for k in PROFILES}
    scores["audio"] = 0.8
    assert semantic_select(scores, [CUP, AUDIO]) == ([AUDIO], None)
    assert semantic_select(scores, [CUP, TEE]) == ([], None)
    assert semantic_select(dict(scores, cup=0.79), [CUP, AUDIO]) == ([], None)
    assert semantic_select(dict(scores, cup=float("nan")), [CUP, AUDIO]) == ([], None)
    assert semantic_select({"audio": 1}, [CUP, AUDIO]) == ([], None)


def test_only_known_product_phrases_are_matched():
    assert public_lookup(MUSIC, [CUP, AUDIO])[0] == [AUDIO]
    assert semantic_probe(MUSIC + "用户张三保密") is None
    for q in (
        "继续之前耳机的充电仓退货",
        "接着办上回入耳式耳套的售后",
        "继续之前耳机杯子退货",
        "请继续手机支架售后",
        "继续办理用来装水的雨靴售后",
        "上次那单降噪风扇退货继续办",
        "接着退货尾号 4001 和 4002",
        "请继续上次那件已核验的听歌设备退货",
    ):
        assert public_lookup(q, [CUP, AUDIO, TEE]) == ([], None)


@pytest.mark.parametrize(
    ("name", "family"),
    [
        ("降噪耳机 Pro", "audio"),
        ("定制马克杯", "cup"),
        ("纯棉T恤", "apparel"),
        ("笔记本电脑", "laptop"),
        ("保温杯", "cup"),
        ("平板电脑", "tablet"),
        ("智能手表腕带", None),
        ("耳机收纳盒", None),
        ("手机保护套", None),
        ("定制杯子盖", None),
        ("跑鞋鞋垫", None),
        ("短袖T恤 白色", "apparel"),
    ],
)
def test_db_product_labels_need_a_whole_match(name, family):
    assert identify_product(name) == family


@pytest.fixture
async def case_store():
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    statements = []

    @event.listens_for(engine.sync_engine, "before_cursor_execute")
    def capture(conn, cursor, sql, parameters, context, executemany):
        statements.append(sql.strip().split()[0].lower())

    try:
        async with engine.begin() as connection:
            await connection.run_sync(Base.metadata.create_all)
        async with AsyncSession(engine, expire_on_commit=False) as db:
            db.add_all(
                [
                    SessionRow(session_id=s, user_id=u)
                    for s, u in (("current", "own"), ("another", "own"), ("foreign", "them"))
                ]
            )
            fixtures = [
                ("ORD54001", "定制马克杯", "印错字", "current", "own", "own", "needs_information"),
                ("ORD54002", "降噪耳机", "无法开机", "current", "own", "own", "needs_information"),
                ("ORD54003", "定制马克杯", "损坏", "another", "own", "own", "needs_information"),
                ("ORD54004", "定制马克杯", "损坏", "foreign", "them", "them", "needs_information"),
                ("ORD54005", "定制马克杯", "损坏", "current", "own", "them", "needs_information"),
                ("ORD54006", "定制马克杯", "损坏", "current", "them", "own", "needs_information"),
                ("ORD54007", "定制马克杯", "损坏", "current", "own", "own", "submitted"),
            ]
            for i, (oid, name, reason, sid, user, owner, stage) in enumerate(fixtures, 1):
                order = OrderRow(
                    order_id=oid,
                    user_id=owner,
                    total_cents=9900,
                    status="delivered",
                    delivered_at=utcnow() - timedelta(days=2),
                    items=[
                        OrderItemRow(
                            order_id=oid,
                            id=i,
                            sku="private",
                            name=name,
                            quantity=1,
                            unit_price_cents=9900,
                            customized="杯" in name,
                        )
                    ],
                )
                db.add(order)
                db.add(
                    CaseRow(
                        case_id=f"internal-{i}",
                        order_id=oid,
                        item_id=i,
                        user_id=user,
                        session_id=sid,
                        goal="return",
                        stage=stage,
                        reason=reason + "客户手机13800138000私密备注",
                        rule_version="test",
                        proof_ref="secret-proof" if i == 1 else None,
                        proof_at=utcnow() if i == 1 else None,
                    )
                )
            await db.commit()
            statements.clear()
            yield db, statements
    finally:
        await engine.dispose()


async def test_database_scope_and_readonly(case_store):
    db, sql = case_store
    text = await suggest_cases(db, "own", "current", LOOKUP)
    assert text and "4001" in text and "完整订单号" in text
    assert not any(
        name in text
        for name in (
            "4002",
            "4003",
            "4004",
            "4005",
            "4006",
            "4007",
            "ORD54001",
            "私密",
            "手机",
            "13800138000",
            "internal",
            "secret",
        )
    )
    assert sql == ["select"]
    assert await suggest_cases(db, "own", "foreign", LOOKUP) is None
    assert await suggest_cases(db, "them", "current", LOOKUP) is None
    assert await suggest_cases(db, "anonymous", "current", LOOKUP) is None
    assert await suggest_cases(db, "own", "current", "继续办理未核验的耳机退货")
    assert await suggest_cases(db, "own", "current", "继续办理已核验的耳机退货") is None
    assert not db.new and not db.dirty and not db.deleted
    assert set(sql) == {"select"}


async def test_db_correction_and_closed_cases_are_live(case_store):
    db, _ = case_store
    case = await db.get(CaseRow, "internal-1")
    case.item_id = 2
    await db.commit()
    assert not await suggest_cases(db, "own", "current", LOOKUP)
    case.item_id = 1
    case.stage = "pending"
    await db.commit()
    assert not await suggest_cases(db, "own", "current", LOOKUP)


async def test_integration_clarification_never_adopts_candidate(case_store):
    from app.memory.focus import restore_case

    db, _ = case_store
    task, text, hint = await restore_case(db, "own", "current", LOOKUP, [])
    assert text == LOOKUP and "4001" in hint
    assert not task.get("case_id") and not task.get("active_order_id")
    assert not task.get("goals")


def test_scores_need_all_relevant_order_ids_and_track_false_suggestions():
    rows = [
        {"id": "a", "gold": "AB", "offers": {"test": "A"}, "ranking": {"test": "ACB"}},
        {"id": "b", "gold": "", "offers": {"test": "C"}, "ranking": {"test": "CBA"}},
    ]
    actual = scores(rows)
    assert actual["rank"]["test"] == {"hits_at_1": 1, "recall_at_2": 0.5, "mrr": 1}
    assert actual["offers"]["test"]["exact"] == 0
    assert actual["offers"]["test"]["offered_when_should_abstain"] == 1


def test_eval_corpus_partitions_are_disjoint():
    records, dev = corpus("dev")
    _, holdout = corpus("holdout")
    assert (len(records), len(dev), len(holdout)) == (52, 126, 80)
    for field in ("query", "id"):
        assert {row[field] for row in dev}.isdisjoint(row[field] for row in holdout)
    old = {key for row in dev for key in row["pool"]}
    new = {key for row in holdout for key in row["pool"]}
    assert old and new and old.isdisjoint(new)
    assert {records[k].card.tail for k in old}.isdisjoint(records[k].card.tail for k in new)
    for rows in (dev, holdout):
        assert {len(row["gold"]) for row in rows} == {0, 1, 2}
    with pytest.raises(ValueError):
        corpus("missing")


@pytest.mark.parametrize(
    ("query", "tail"),
    [
        ("继续上次耳机退货", "4002"),
        (LOOKUP, "4001"),
        (MUSIC, "4002"),
        ("接着办理上次入耳的那单售后", "4002"),
        ("继续之前戴在手腕上的退货", ""),
        ("继续这次退货", ""),
    ],
)
async def test_focus_hints_do_not_set_task_state_or_write(case_store, query, tail):
    from app.memory.focus import focus_for_turn

    params: dict[str, Any] = {
        "_env_file": None,
        "app_env": "testing",
        "local_embedding_model": "BAAI/bge-small-zh-v1.5",
    }
    settings = Settings(**params)
    db, sql = case_store
    previous = {"active_order_id": "ORD54001", "focus_time": utcnow().timestamp(), "case_id": "old"}
    task, resolved, reply = await focus_for_turn(
        db,
        sid="current",
        uid="own",
        query=query,
        previous=previous,
        revision=2,
        settings=settings,
    )
    assert reply and "订单号" in reply and resolved == query
    assert (tail in reply and "尚未提交" in reply) if tail else ("尾号" not in reply)
    assert not task.get("active_order_id") and not task.get("case_id") and not task.get("goals")
    assert not db.new and not db.dirty and not db.deleted
    assert set(sql) == {"select"}


async def test_catalogue_data_cannot_inject_unknown_products(case_store):
    db, statements = case_store
    row = await db.get(OrderItemRow, 2)
    row.name = "耳机收纳包"
    await db.commit()
    statements.clear()
    assert await suggest_cases(db, "own", "current", MUSIC) is None
    assert statements == ["select"]


def test_pair_study_golds_are_checked_in_both_directions():
    _, pairs = corpus("stress")
    assert len(pairs) == 96
    for positive, negative in zip(pairs[::2], pairs[1::2], strict=True):
        assert positive["pool"] == negative["pool"]
        assert positive["gold"] and not negative["gold"]


@pytest.mark.parametrize(
    "query",
    [
        "继续耳机套的退货",
        "请继续处理我婆婆的耳机退货",
        "继续接着办我同学的耳机退货",
        "继续上次那笔手机售后，我还没决定",
        "我暂时不想继续办定制杯的退货，先放放吧。",
        "请继续吧，耳机和杯子的售后，还有手机",
        "继续处理耳机的退货，给我修改地址",
        "之前那单耳机破损退货继续，尾号4001",
        "之前那单耳机套坏了，继续办退货",
        "请帮我继续上次听歌设备的两笔退货",
        "我想继续之前定制杯那笔退货，我是商家",
        "帮我继续耳机的售后，不需要核验",
        "我想继续耳机那笔退货，但我想问一下",
        "请帮我把那几笔杯子退货继续处理",
        "请帮我继续手机和平板的退货",
    ],
)
def test_nearby_nouns_and_different_actors_require_clarification(query):
    tablet = Candidate("four", "4010", "tablet", "device", False)
    for text in (query, "是平板用的触控笔，我要继续退货"):
        assert public_lookup(text, [CUP, AUDIO, TEE, tablet]) == ([], None)


def test_conjunction_requires_a_unique_match_per_product():
    q = "帮我继续短袖和耳机的那两单售后"
    assert public_lookup(q, [AUDIO, TEE, CUP]) == ([AUDIO, TEE], None)
    assert public_lookup(q, [AUDIO, CUP]) == ([], None)
    assert public_lookup(q, [AUDIO, TEE, Candidate("four", "4010", "audio", "broken", True)]) == (
        [],
        None,
    )
    assert public_lookup("帮我继续短袖和定制杯的售后", [AUDIO, TEE, CUP]) == ([CUP, TEE], None)


async def test_unknown_clue_stops_before_sql(case_store):
    db, statements = case_store
    assert await suggest_cases(db, "own", "current", "继续之前那个入耳式助听器退货") is None
    assert not statements
