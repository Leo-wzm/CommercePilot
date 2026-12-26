"""A case link offers another review. Only a new confirmation commits a return."""

from __future__ import annotations

import asyncio
from unittest.mock import patch
from uuid import uuid4

import pytest
from pydantic import ValidationError
from sqlalchemy import select

from app.core.exceptions import InvalidRequestError
from app.repositories.models import CaseRow, OrderItemRow, OrderRow, PendingActionRow, ReturnRow
from app.schemas.chat import CaseSelection, ChatRequest
from app.services import cases, turns

USER = "u_demo"
SID = "pick-case"


async def send(app, request):
    return await app.chat_service.chat(request, trace_id=uuid4().hex)


async def review(app, case_id, session=SID):
    async with app.session_factory() as db:
        return await cases.visible_status(
            db, case_id, USER, session, namespace=app.settings.knowledge_namespace
        )


async def selection(app, proof=True):
    first = await send(
        app,
        ChatRequest(message="帮我申请退货 ORD10002，定制杯印错了", session_id=SID, user_id=USER),
    )
    cid = first.case_id
    assert cid and not first.pending_action
    assert "resume_version" not in await review(app, cid)
    if proof:
        async with app.session_factory() as db:
            await cases.evidence(db, cid, USER, "evidence-tag")
    data = await review(app, cid)
    other = await send(app, ChatRequest(message="查询 ORD10001", user_id=USER, session_id=SID))
    return ChatRequest(
        session_id=SID,
        user_id=USER,
        idempotency_key=uuid4().hex,
        message="继续办理退货",
        expected_session_version=other.session_version,
        resume_case=CaseSelection(case_id=cid, version=data.get("resume_version", 1)),
    )


async def test_selection_does_not_commit_and_retry_never_switches_target(backend):
    req = await selection(backend)
    r1 = await send(backend, req)
    assert r1.pending_action and r1.case_id == req.resume_case.case_id
    assert r1.pending_action.arguments["order_id"] == "ORD10002"
    assert "resume_version" not in await review(backend, r1.case_id)
    assert (await send(backend, req)) == r1
    assert (
        await turns.recover(
            backend.session_factory, req, namespace=backend.settings.knowledge_namespace
        )
    )["response"] == r1
    async with backend.session_factory() as db:
        assert not await db.scalar(select(ReturnRow))
        assert len(list(await db.scalars(select(PendingActionRow)))) == 1
    for other in [
        None,
        CaseSelection(case_id="case_" + uuid4().hex, version=2),
        CaseSelection(case_id=r1.case_id, version=655),
    ]:
        altered = req.model_copy(update={"resume_case": other})
        with pytest.raises(InvalidRequestError):
            await send(backend, altered)
        with pytest.raises(InvalidRequestError):
            await turns.recover(
                backend.session_factory, altered, namespace=backend.settings.knowledge_namespace
            )
    done = await send(
        backend,
        ChatRequest(
            message="确认执行",
            session_id=SID,
            user_id=USER,
            confirm_action_id=r1.pending_action.action_id,
        ),
    )
    assert done.receipt and done.receipt["return_id"]
    async with backend.session_factory() as db:
        result = (await db.scalars(select(ReturnRow))).one()
        assert result.order_id == "ORD10002" and result.case_id == r1.case_id
    assert not (await send(backend, req)).pending_action
    assert "resume_version" not in await review(backend, r1.case_id)


@pytest.mark.parametrize(
    "patches",
    [
        {"expected_session_version": None},
        {"idempotency_key": None},
        {"session_id": None},
        {"message": "请取消订单 ORD10001"},
        {"message": "确认执行", "confirm_action_id": "other"},
        {"message": "不用了，先不要退"},
        {"user_id": "anonymous"},
        {"user_id": "other"},
        {"session_id": "other", "expected_session_version": 0},
        {"expected_session_version": 1},
    ],
)
async def test_selection_cannot_be_mixed_or_transplanted(backend, patches):
    req = await selection(backend)
    with pytest.raises(InvalidRequestError):
        await send(backend, req.model_copy(update=patches))
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(ReturnRow))


@pytest.mark.parametrize(
    "extra",
    [
        {"order_id": "ORD10001"},
        {"tool": "cancel_order"},
        {"arguments": {}},
        {"version": True},
        {"version": 0},
        {"case_id": "bad"},
    ],
)
def test_selection_is_not_an_arbitrary_action(extra):
    with pytest.raises(ValidationError):
        CaseSelection.model_validate({"case_id": "case_" + uuid4().hex, "version": 2, **extra})


@pytest.mark.parametrize(
    "reason",
    [
        "no_proof",
        "wrong_version",
        "closed",
        "wrong_owner",
        "wrong_order",
        "incorrect_line",
        "no_longer_delivered",
    ],
)
async def test_invalid_selection_cannot_fall_back_to_most_recent_order(backend, reason):
    req = await selection(backend, reason != "no_proof")
    async with backend.session_factory() as db:
        c = await db.get(CaseRow, req.resume_case.case_id)
        changes = {
            "wrong_version": ("version", c.version + 1),
            "closed": ("stage", "cancelled"),
            "wrong_owner": ("user_id", "u_other"),
            "wrong_order": ("order_id", "ORD10001"),
            "incorrect_line": ("quantity", 99),
        }
        if reason in changes:
            setattr(c, *changes[reason])
        if reason == "no_longer_delivered":
            (await db.get(OrderRow, c.order_id)).status = "shipped"
        await db.commit()
    with pytest.raises(InvalidRequestError):
        await send(backend, req)
    assert (
        await turns.recover(
            backend.session_factory, req, namespace=backend.settings.knowledge_namespace
        )
    )["status"] == "superseded"
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))


@pytest.mark.parametrize("drift", ["replaced", "proof_lost", "quantity", "sku", "proof_time"])
async def test_case_is_verified_again_after_preparation(backend, drift):
    req = await selection(backend)
    original = backend.chat_service._persist

    async def change(*args):
        async with backend.session_factory() as db:
            c = await db.get(CaseRow, req.resume_case.case_id)
            if drift == "replaced":
                c.version += 1
            elif drift == "proof_lost":
                c.proof_ref = None
            elif drift == "proof_time":
                c.proof_at = None
            elif drift == "quantity":
                c.quantity += 1
            else:
                (await db.get(OrderItemRow, c.item_id)).sku = "SKU-new"
            await db.commit()
        await original(*args)

    with patch.object(backend.chat_service, "_persist", change):
        answer = await send(backend, req)
    assert not answer.pending_action and answer.outcomes[0]["status"] == "stale"
    async with backend.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))


async def test_two_clicks_in_one_revision_create_one_pending_action(backend):
    req = await selection(backend)
    copies = [req.model_copy(update={"idempotency_key": uuid4().hex}) for _ in range(2)]
    results = await asyncio.gather(*(send(backend, c) for c in copies), return_exceptions=True)
    assert len([x for x in results if isinstance(x, turns.SupersededTurn)]) == 1
    assert len([x for x in results if getattr(x, "pending_action", None)]) == 1
    async with backend.session_factory() as db:
        assert len(list(await db.scalars(select(PendingActionRow)))) == 1
        assert not await db.scalar(select(ReturnRow))
