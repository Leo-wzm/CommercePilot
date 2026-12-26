"""Asking about eligibility must never amend or retire a verified return."""

import pytest

from app.services import cases
from eval.session.memory_boundaries import ask, case_state, setup_case


@pytest.mark.parametrize(
    ("question", "expected"),
    [
        ("普通商品已拆封还可以退货吗？", "public"),
        ("普通商品破损能退货吗？", "public"),
        ("普通商品出现质量问题还能退货吗？", "public"),
        ("请问，数码产品已经拆封还能退吗？", "public"),
        ("定制商品未拆封可以无理由退货吗？", "public"),
        ("这个订单未拆封可以无理由退货吗？", "blocked"),
        ("我想知道，ORD10002 无理由退货可以吗？", "blocked"),
        ("ORD10002 如果不是质量问题能退货吗？", "blocked"),
        ("这单还可以退货吗？", "eligible"),
    ],
)
async def test_return_question_preserves_verified_evidence(backend, question, expected):
    sid = "return-consult"
    first = await ask(backend, sid, "帮我退货 ORD10002，定制杯印错了")
    assert first.case_id and not first.pending_action
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
    before = await case_state(backend, first.case_id)
    reply = await ask(backend, sid, question)
    assert not reply.pending_action and not reply.receipt
    assert await case_state(backend, first.case_id) == before
    if expected == "public":
        assert all(not item.get("order_id") for item in reply.outcomes)
        assert "ORD10002" not in reply.answer
    else:
        assert reply.outcomes[0]["status"] == expected
    resumed = await ask(backend, sid, "继续办理退货 ORD10002")
    assert resumed.case_id == first.case_id and resumed.pending_action
    assert "印错" in resumed.pending_action.summary


async def test_other_line_consult_cannot_supersede_verified_case(backend):
    sid, oid = "line-consult", "ORD76001"
    cid = await setup_case(backend, sid, oid)
    async with backend.session_factory() as db:
        await cases.evidence(db, cid, "u_demo", "verified")
    before = await case_state(backend, cid)
    reply = await ask(backend, sid, f"{oid} SKU-MUG-CUSTOM 未拆封可以无理由退货吗？")
    assert not reply.pending_action and reply.outcomes[0]["status"] == "blocked"
    assert await case_state(backend, cid) == before
    resumed = await ask(backend, sid, f"继续办理退货 {oid}")
    assert resumed.case_id == cid and resumed.pending_action
    assert "SKU-HEADSET" in resumed.pending_action.summary


async def test_explicit_correction_in_question_still_invalidates_evidence(backend):
    sid = "return-correction"
    first = await ask(backend, sid, "帮我退货 ORD10002，定制杯印错了")
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
    reply = await ask(backend, sid, "更正，定制商品没有质量问题还能退货吗？")
    assert not reply.pending_action and not reply.receipt
    after = await case_state(backend, first.case_id)
    assert not after["proof_ref"] and after["reason"] == "没有质量问题"


@pytest.mark.parametrize(
    ("question", "status"),
    [
        ("普通商品已拆封还可以退货吗？", "pending"),
        ("这单已拆封还可以退货吗？", "revoked"),
        ("普通商品已拆封还可以退货吗？先不取消了", "revoked"),
    ],
)
async def test_only_standalone_public_questions_preserve_the_card(backend, question, status):
    sid = "return-card"
    card = (await ask(backend, sid, "请取消订单 ORD10003")).pending_action
    reply = await ask(backend, sid, question)
    assert not reply.pending_action and not reply.receipt
    state = await backend.chat_service.actions.inspect(card.action_id, "u_demo", sid)
    assert state["status"] == status
