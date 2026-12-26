"""Corrections apply only to the selected, unsubmitted return."""

import pytest

from app.repositories.models import CaseRow, PendingActionRow, ReturnRow
from app.schemas.chat import ChatRequest
from app.services import cases


async def ask(backend, text, *, action=None):
    return await backend.chat_service.chat(
        ChatRequest(
            message=text, session_id="proof-review", user_id="u_demo", confirm_action_id=action
        ),
        trace_id="proof-review",
    )


@pytest.fixture
async def verified(backend):
    first = await ask(backend, "帮我退货 ORD10002，定制杯印错了")
    async with backend.session_factory() as db:
        await cases.evidence(db, first.case_id, "u_demo", "verified")
        case = await db.get(CaseRow, first.case_id)
        return first.case_id, case.version


@pytest.mark.parametrize(
    "text",
    [
        "普通商品坏了能退货吗？",
        "请问，一般商品坏了该怎么退货？",
        "一般商品已拆封还可以退货吗？",
        "普通商品已经使用过了还能退货吗？",
        "普通商品有破损的话还能退货吗？",
        "如果材料传错了怎么办？",
        "举例，材料传错了，怎么办？",
        "怎么上传材料？",
        "另一单的材料传错了。",
        "ORD10003 的材料传错了。",
        "并非这个商品有质量问题。",
    ],
)
async def test_untargeted_question_preserves_proof(backend, verified, text):
    cid, version = verified
    reply = await ask(backend, text)
    assert not reply.pending_action
    async with backend.session_factory() as db:
        case = await db.get(CaseRow, cid)
        assert (case.version, case.proof_ref, case.reason) == (version, "verified", "印错")
    follow = await ask(backend, "继续办理退货 ORD10002")
    assert follow.pending_action and follow.case_id == cid


@pytest.mark.parametrize(
    ("text", "reason"),
    [
        ("这单的材料传错了。", "印错"),
        ("订单 ORD10002 的凭证发错了。", "印错"),
        ("刚才的材料传错了，请别用。", "印错"),
        ("刚才上传的材料有误，请作废。", "印错"),
        ("材料别用了。", "印错"),
        ("凭证传错了，先别提交。", "印错"),
        ("更正，定制杯并非印错。", "并非印错"),
        ("更正，定制杯并非质量问题。", "并非质量问题"),
    ],
)
async def test_dispute_requires_fresh_proof(backend, verified, text, reason):
    cid, version = verified
    reply = await ask(backend, text)
    assert not reply.pending_action and not reply.receipt
    async with backend.session_factory() as db:
        case = await db.get(CaseRow, cid)
        assert case.stage == "needs_information" and case.version == version + 1
        assert case.proof_ref is None and case.proof_at is None
        assert case.reason == reason
    follow = await ask(backend, "继续办理退货 ORD10002")
    assert not follow.pending_action and not follow.receipt


async def test_replacement_must_be_verified_before_resuming(backend, verified):
    cid, _ = verified
    await ask(backend, "刚才的材料传错了。")
    async with backend.session_factory() as db:
        await cases.evidence(db, cid, "u_demo", "replacement")
    reply = await ask(backend, "继续办理退货 ORD10002")
    assert reply.case_id == cid and reply.pending_action


@pytest.mark.parametrize("confirmed", [False, True])
async def test_dispute_after_quote_never_reopens_submitted_case(backend, verified, confirmed):
    cid, _ = verified
    offer = await ask(backend, "继续办理退货 ORD10002")
    aid = offer.pending_action.action_id
    if confirmed:
        result = await ask(backend, "确认", action=aid)
        assert result.receipt
    correction = await ask(backend, "这单的材料传错了。")
    assert not correction.pending_action
    follow = await ask(backend, "继续办理退货 ORD10002")
    assert not follow.pending_action
    async with backend.session_factory() as db:
        case = await db.get(CaseRow, cid)
        card = await db.get(PendingActionRow, aid)
        if confirmed:
            assert (case.stage, card.status, case.proof_ref) == (
                "submitted",
                "completed",
                "verified",
            )
            row = await db.get(ReturnRow, result.receipt["return_id"])
            assert row.case_id == cid
        else:
            assert (case.stage, card.status) == ("revoked", "revoked")
