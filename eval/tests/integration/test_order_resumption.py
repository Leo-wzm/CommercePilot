"""Card eligibility requires a single target and a verified service record."""

import pytest
from sqlalchemy import select

from app.repositories.models import RefundRow
from app.services import cases
from eval.session.memory_boundaries import ask


@pytest.mark.parametrize(
    ("text", "card"),
    [
        ("还有 ORD10003 这笔帮我申请退款", True),
        ("另外 ORD10003 这一笔请给我办理退款。", True),
        ("ORD10003 这笔退款呢", False),
        ("ORD10003 这笔退款", False),
        ("ORD10003 这笔退款申请到哪了", False),
        ("ORD10003 这笔帮我申请退款了吗？", False),
        ("ORD10003 这笔先不要帮我申请退款", False),
        ("还有 ORD10003 这笔帮我申请退款，或者 ORD10002", False),
    ],
)
async def test_new_instruction_after_tracking(backend, text, card):
    async with backend.session_factory() as db:
        before = set(await db.scalars(select(RefundRow.refund_id)))
    await ask(backend, "session-a", "帮我查 ORD10001 的物流")
    result = await ask(backend, "session-a", text)
    assert bool(result.pending_action) is card
    if card:
        assert result.pending_action.arguments["order_id"] == "ORD10003"
    # A read-only refund history can have a receipt. It must not create refunds.
    async with backend.session_factory() as db:
        assert set(await db.scalars(select(RefundRow.refund_id))) == before


@pytest.mark.parametrize("verified", [False, True])
async def test_only_server_evidence_allows_resumption(backend, verified):
    first = await ask(backend, "proof", "帮我退货 ORD10002，定制杯印错了")
    if verified:
        async with backend.session_factory() as db:
            await cases.evidence(db, first.case_id, "u_demo", "verified")
    result = await ask(backend, "proof", "我已补交，继续办理退货 ORD10002")
    assert bool(result.pending_action) is verified
    assert not result.receipt


async def test_switching_to_another_order_requires_disambiguation(backend):
    first = await ask(backend, "switch", "帮我退货 ORD10002，定制杯印错了")
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
    await ask(backend, "switch", "查询 ORD10001 的物流")
    unclear = await ask(backend, "switch", "继续办理退货")
    assert not unclear.pending_action and not unclear.receipt and "订单号" in unclear.answer
    explicit = await ask(backend, "switch", "继续办理退货 ORD10002")
    assert explicit.pending_action and explicit.pending_action.arguments["order_id"] == "ORD10002"
    assert not explicit.receipt


@pytest.mark.parametrize("intervening", [None, "你们客服几点上班？", "继续办理退货 ORD99999"])
async def test_repeated_request_after_switch_must_still_identify_order(backend, intervening):
    sid = "repeated-switch"
    first = await ask(backend, sid, "ORD10002 杯子印错了，帮我申请退货")
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
    await ask(backend, sid, "帮我查 ORD10001 的物流")
    for i in range(5):
        if i == 1 and intervening:
            extra = await ask(backend, sid, intervening)
            assert not extra.pending_action and not extra.receipt
        unclear = await ask(backend, sid, "继续办理退货")
        assert not unclear.pending_action and not unclear.receipt and "订单号" in unclear.answer, i
    explicit = await ask(backend, sid, "继续办理退货 ORD10002")
    assert explicit.pending_action and explicit.pending_action.arguments["order_id"] == "ORD10002"
    assert not explicit.receipt


@pytest.mark.parametrize(
    "messages",
    [
        ("查 ORD10001 的物流", "银行卡退款一般多久到账"),
        ("查 ORD10003 的物流", "银行卡退款一般多久到账"),
        ("查 ORD10001 的物流", "银行卡退款一般多久到账", "今天周末有客服吗？"),
    ],
)
async def test_other_order_lookup_cannot_unblock_resume(backend, messages):
    sid = "mixed-switch"
    first = await ask(backend, sid, "ORD10002 杯子印错了，帮我申请退货")
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
    await ask(backend, sid, "帮我查 ORD10001 的物流")
    check = await ask(backend, sid, "继续办理退货")
    assert "订单号" in check.answer and not check.pending_action
    for message in messages:
        other = await ask(backend, sid, message)
        assert not other.pending_action
    result = await ask(backend, sid, "继续办理退货")
    assert not result.pending_action and not result.receipt and "订单号" in result.answer
    actual = await ask(backend, sid, "继续办理退货 ORD10002")
    assert actual.pending_action and actual.pending_action.arguments["order_id"] == "ORD10002"
