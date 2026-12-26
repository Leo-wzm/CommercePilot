"""Independent counterexamples for request narrowing and minimum receipt fields."""

from __future__ import annotations

import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import event

from app.core.exceptions import InvalidRequestError
from app.core.ids import new_trace_id
from app.core.request_intent import local_calculation, scope_turn
from app.core.task import card_help, goals_for, keeps_quote
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatRequest
from app.schemas.order import Order, OrderItem
from app.services.operations import for_turn
from app.services.order_facts import render, split_reads, valid_observation


@pytest.mark.parametrize(
    "text",
    [
        "不要取订单资料，也别查物流。",
        "不用再帮我查 ORD20455 了，谢谢。",
        "退款进度不用看了，已经没有其他问题。",
        "我想查剩余库存，等我核对好货号再看吧。",
        "我原本想查 ORD20342 的运单。算了，先不查了。",
        "订单 ORD74320 我决定留下，这个问题先到这里。",
        "等我找好订单号再查退款进度。",
        "我先说的查询作罢。",
    ],
)
def test_closed_turn_does_not_resolve_entities(text):
    decision = for_turn(text, enabled=True, previous={"active_order_id": "ORD10003"})
    assert decision.matched and decision.reply and not decision.private and not decision.facts


@pytest.mark.parametrize(
    "text,keep,discard",
    [
        ("不要取消订单 ORD64225，只查它的物流。", "ORD64225", "取消"),
        ("实付先放一边，帮我列出订单 ORD53124 每行货号和数量。", "数量", "实付"),
        ("先核对 ORD29751 的付款时间，快递先别查。", "付款时间", "快递"),
        ("我之前提过取消 ORD15889，这次只查物流。", "ORD15889", "取消"),
        ("别看库存，SKU-LAMP 只查价格。", "SKU-LAMP", "库存"),
        ("申请先别提交，帮我查 ORD37551 的付款时间以及物流。", "物流", "提交"),
        ("帮我查退款进度，不要申请退款。", "退款进度", "申请"),
        ("不需要再推荐鞋子，帮我挑两副耳机。", "挑", "鞋"),
        ("先别查商品，麻烦你推荐一下优惠券。", "优惠券", "商品"),
    ],
)
def test_explicit_reads_survive_independently(text, keep, discard):
    scoped = scope_turn(text)
    assert keep in scoped.text and discard not in scoped.text and not scoped.reply
    assert all(g.mode != "apply" for g in goals_for(scoped.text))


@pytest.mark.parametrize(
    "text",
    [
        "请帮我申请整单退款 ORD33561，我自己来确认。",
        "这单 ORD88912 不需要了，帮我申请整单退款。",
        "ORD35129 未发货就取消，已发货查物流，别退款。",
        "等他同意再申请退 ORD43519 这笔钱。",
        "别给我退款，改为退货。",
        "怎么撤销已经提交的退款申请？",
        "请撤回退货申请。",
        "如果想暂缓退款该如何操作？",
    ],
)
def test_positive_and_conditional_commands_are_not_rewritten(text):
    assert scope_turn(text).text == text


@pytest.mark.parametrize("text", ["怎么撤销确认卡？", "请问如何撤销这张确认卡", "确认卡怎么取消？"])
def test_card_help_is_a_standalone_question(text):
    assert card_help(text) and keeps_quote(text)
    assert (
        scope_turn(text, pending=True).reply == "在待确认的卡片上点取消。若已经确认，请先查进度。"
    )


@pytest.mark.parametrize(
    "text",
    [
        "帮我撤销确认卡",
        "撤回确认卡",
        "怎么撤销这张确认卡？请帮我撤销确认卡。",
        "如何撤销已提交的退款申请",
    ],
)
def test_no_card_preservation_for_commands_or_other_targets(text):
    assert not card_help(text) and not keeps_quote(text)


@pytest.mark.parametrize(
    "query,answer",
    [
        ("将 203 分换算成元。", "2.03 元"),
        ("就这两行 16 分和 19 分相加。", "35 分"),
        ("只算 09:48 和 12:12 的时间差。", "144 分钟"),
    ],
)
def test_literal_calculation(query, answer):
    assert answer in (local_calculation(query) or "")
    assert answer in (scope_turn(query).reply or "")


@pytest.mark.parametrize(
    "query",
    [
        "订单 ORD38119 总计多少分，换算成元。",
        "折扣后是多少，200 分换算为元。",
        "把负9 分换算成元。",
        "把 1.5 分换算成元。",
        "只算 23:59 和次日 00:01 时间差。",
        "12:30 与 24:80 的时间差。",
        "把 2 元 18 分换算成元。",
    ],
)
def test_unresolved_or_filtered_amounts_are_not_computed(query):
    assert local_calculation(query) is None


@pytest.fixture
def parcel():
    when = datetime(2025, 10, 3, 8, 40, tzinfo=UTC)
    lines = [
        OrderItem(
            item_id=i + 1, sku=f"SKU-LAMP{i}", name=f"台灯{i}", quantity=i + 1, unit_price_cents=342
        )
        for i in range(3)
    ]
    return Order(
        order_id="ORD19528",
        user_id="receiver",
        status="shipped",
        items=lines,
        created_at=when,
        paid_at=when,
        shipped_at=when,
        total_cents=2052,
        tracking_no="SYNTH-PARCEL",
    )


def test_projected_receipts_are_scoped_to_the_requested_fact(parcel):
    detail, receipt = render(parcel, "order", "帮我查订单 ORD19528 的状态")
    assert set(receipt) == {"order_id", "status"}
    assert "元" not in detail and "SYNTH" not in detail
    detail, receipt = render(parcel, "order", "对账，订单 ORD19528 这单到底付了多少钱？")
    assert set(receipt) == {"order_id", "status", "total_cents"} and receipt["total_cents"] == 2052
    assert "20.52 元" in detail and "SYNTH" not in detail
    detail, receipt = render(parcel, "order", "查付款时间 ORD19528")
    assert set(receipt) == {"order_id", "status", "paid_at"}
    assert receipt["paid_at"] in detail
    detail, receipt = render(parcel, "logistics", "这单物流最新记录时间")
    assert set(receipt) == {"order_id", "status", "tracking_no", "last_event_at"}
    assert receipt["last_event_at"] in detail and "元" not in detail
    detail, receipt = render(parcel, "order", "列出订单 ORD19528 的货号和数量")
    assert (
        set(receipt) == {"order_id", "aggregate"}
        and "已发货" not in detail
        and "台灯" not in detail
    )
    assert receipt["aggregate"]["lines"] == [
        {"sku": i.sku, "quantity": i.quantity} for i in parcel.items
    ]
    assert "SYNTH" not in detail and "元" not in detail


def test_explicit_filters_never_broaden_to_the_entire_order(parcel):
    for text in ("只查蓝色商品明细", "查 ORD19528 的第二行货号和数量", "订单 ORD39528 的商品明细"):
        _, r = render(parcel, "order", text)
        assert r["aggregate"]["sufficient"] is False and "lines" not in r["aggregate"]
    for text in ("这单蓝色款实付多少", "请告诉我 SKU-LAMP0 实付多少钱", "优惠后分摊的实付金额"):
        assert "total_cents" not in render(parcel, "order", text)[1]
    assert not split_reads("查 ORD19121 实付和 ORD74132 物流记录")
    assert not split_reads("查询优惠后的实付和订单物流")


def test_item_evidence_cannot_supply_header_or_wrong_line(parcel):
    query = "订单 ORD19528 各行货号和数量"
    result = ToolResult(
        name="get_order_items",
        success=True,
        output={"order_id": parcel.order_id, "items": [i.model_dump() for i in parcel.items]},
    )
    assert valid_observation(parcel, "items", result, query=query)
    assert not valid_observation(parcel, "items", result, query="订单实付多少钱")
    assert not valid_observation(parcel, "order", result, query=query)
    result.output["items"][-1]["quantity"] += 1
    assert not valid_observation(parcel, "items", result, query=query)


async def ask(backend, text, sid=None, **extra):
    return await backend.chat_service.chat(
        ChatRequest(user_id="u_demo", session_id=sid, message=text, **extra),
        trace_id=new_trace_id(),
    )


@pytest.mark.asyncio
async def test_help_then_explicit_revoke_preserves_real_card_lifecycle(backend):
    first = await ask(backend, "请取消订单 ORD10003")
    sid = first.session_id
    aid = first.pending_action.action_id
    help_reply = await ask(backend, "请问如何撤销这张确认卡？", sid)
    assert "点取消" in help_reply.answer and not help_reply.pending_action
    assert (await backend.chat_service.actions.inspect(aid, "u_demo", sid))["status"] == "pending"
    explicit = await ask(backend, "帮我撤销确认卡", sid)
    assert not explicit.pending_action
    assert (await backend.chat_service.actions.inspect(aid, "u_demo", sid))["status"] == "revoked"
    with pytest.raises(InvalidRequestError):
        await ask(backend, "确认", sid, confirm_action_id=aid)


@pytest.mark.asyncio
async def test_stopping_and_policy_reads_never_restore_personal_order(backend):
    prior = await ask(backend, "查一下订单 ORD10001 的物流")
    sql = []

    def spy(conn, cursor, statement, params, context, many):
        sql.append(" ".join(statement.lower().split()))

    engine = backend.engine.sync_engine
    event.listen(engine, "before_cursor_execute", spy)
    try:
        stop = await ask(backend, "ORD10001 的快递这次别查，也别调订单资料。", prior.session_id)
        rule = await ask(backend, "不必查 ORD10001，只问普通商品退货规则。", prior.session_id)
    finally:
        event.remove(engine, "before_cursor_execute", spy)
    assert not stop.receipt and not rule.receipt
    assert "ORD10001" not in rule.answer and "SF1234567890" not in rule.answer
    assert not any(
        any(f"from {table} " in q for table in ("orders", "order_items", "refunds", "returns"))
        for q in sql
    )


@pytest.mark.asyncio
async def test_mixed_reads_stay_separate_without_proposals(backend):
    reply = await ask(backend, "订单 ORD10001 暂缓取消，我要看这单实付和最新物流进度。")
    assert not reply.pending_action
    reads = {row["goal"]: row["receipt"] for row in reply.outcomes}
    assert reads["order"]["total_cents"] == 29900 and "tracking_no" not in reads["order"]
    assert (
        reads["logistics"]["tracking_no"] == "SF1234567890"
        and "total_cents" not in reads["logistics"]
    )
    assert all(row["checked_at"] for row in reply.outcomes)
    answer = await ask(backend, "别核对订单 ORD10001 金额，只查买过的货号和数量。")
    assert "29900" not in json.dumps(answer.receipt)
    assert answer.outcomes[0]["source"] == "order_items"
    assert answer.receipt["aggregate"]["lines"] == [{"sku": "SKU-HEADSET", "quantity": 1}]


@pytest.mark.asyncio
async def test_cancel_progress_does_not_open_a_new_case(backend):
    result = await ask(backend, "请帮我查取消进度 ORD10003")
    assert result.receipt["status"] == "paid" and not result.pending_action
    assert not result.case_id and "total_cents" not in result.receipt
