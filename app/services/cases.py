"""In-process support desk. Only an authenticated operator can acknowledge a ticket."""

import json

from sqlalchemy import and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.ids import new_id
from app.core.request_scope import begin_local_write
from app.core.time import utcnow
from app.repositories.models import (
    AuditLogRow,
    CaseRow,
    HandoffSessionRow,
    OrderItemRow,
    OrderRow,
    PendingActionRow,
    SessionRow,
    TicketRow,
)
from app.schemas.chat import CaseSelection
from app.services.actions import display_status
from app.services.eligibility import RULE, ticket_key


async def open_case(db: AsyncSession, user: str, session: str, goal: str, order=None) -> CaseRow:
    line = order.items[0] if order and len(order.items) == 1 else None
    case = CaseRow(
        case_id=new_id("case_"),
        user_id=user,
        session_id=session,
        order_id=order.order_id if order else None,
        goal=goal,
        stage="checking",
        version=1,
        rule_version=RULE,
        item_id=line.item_id if line else None,
        quantity=line.quantity if line else None,
    )
    db.add(case)
    await db.flush()
    return case


async def register(
    db: AsyncSession, user: str, session: str, order, case: CaseRow | None, reason: str
) -> TicketRow:
    key = ticket_key(user, order.order_id if order else session)
    # Match handle()'s case -> ticket lock order before inserting a case FK.
    # The operator may resolve the ticket between reads, so recheck active_key.
    original = await db.scalar(
        select(CaseRow)
        .join(TicketRow, TicketRow.case_id == CaseRow.case_id)
        .where(TicketRow.active_key == key)
        .with_for_update(of=CaseRow)
    )
    ticket = await db.scalar(select(TicketRow).where(TicketRow.active_key == key).with_for_update())
    if not ticket:
        if not case or case.stage in {"submitted", "resolved", "failed", "revoked", "expired"}:
            case = await open_case(db, user, session, "handoff", order)
        case.stage = "handoff"
        case.version += 1
        ticket = TicketRow(
            ticket_id=new_id("ht_"),
            case_id=case.case_id,
            active_key=key,
            summary=json.dumps(
                {
                    "order_id": case.order_id,
                    "goal": case.goal,
                    "reason": reason,
                    "has_proof": bool(case.proof_ref),
                    "verified_status": order.status if order else None,
                    "required_next": "verify_order" if not order else "operator_review",
                    "item_id": case.item_id,
                    "quantity": case.quantity,
                },
                ensure_ascii=False,
            ),
        )
        db.add(ticket)
        await db.flush()
    else:
        # The active ticket is already locked. Only an actual re-entry for this
        # order may grant status access, in the same transaction as its reply.
        if (
            not original
            or original.case_id != ticket.case_id
            or original.user_id != user
            or original.order_id != (order.order_id if order else None)
        ):
            raise InvalidRequestError("无法核对原工单。")
        if original.session_id != session:
            target = await db.get(SessionRow, session)
            if not order or order.user_id != user or not target or target.user_id != user:
                raise InvalidRequestError("无法核对办理会话。")
            link = await db.get(HandoffSessionRow, (ticket.case_id, session))
            if link is None:
                db.add(
                    HandoffSessionRow(
                        case_id=ticket.case_id,
                        ticket_id=ticket.ticket_id,
                        user_id=user,
                        session_id=session,
                    )
                )
                await db.flush()
            elif link.user_id != user or link.ticket_id != ticket.ticket_id:
                raise InvalidRequestError("无法核对原工单。")
    return ticket


def resumable(case: CaseRow | None, uid: str, sid: str, version: int) -> bool:
    """A status read may offer a new review, never authorize submission."""
    return bool(
        case
        and uid
        and uid != "anonymous"
        and case.user_id == uid
        and case.session_id == sid
        and case.order_id
        and case.goal == "return"
        and case.stage == "needs_information"
        and case.version == version
        and case.item_id
        and case.quantity
        and case.quantity > 0
        and case.proof_ref
        and case.proof_at
    )


async def resume_target(
    db: AsyncSession, uid: str, sid: str, selection: CaseSelection
) -> dict | None:
    """Check the exact case, buyer and line. Only trusted columns form the task."""
    result = (
        await db.execute(
            select(CaseRow, OrderItemRow)
            .join(OrderRow, OrderRow.order_id == CaseRow.order_id)
            .join(
                OrderItemRow,
                and_(
                    OrderItemRow.order_id == OrderRow.order_id, OrderItemRow.id == CaseRow.item_id
                ),
            )
            .where(
                CaseRow.case_id == selection.case_id,
                CaseRow.version == selection.version,
                CaseRow.user_id == uid,
                CaseRow.session_id == sid,
                OrderRow.user_id == uid,
                OrderRow.status == "delivered",
                OrderItemRow.quantity >= CaseRow.quantity,
            )
        )
    ).one_or_none()
    if not result:
        return None
    case, item = result
    if not resumable(case, uid, sid, selection.version):
        return None
    return {
        "source": "case",
        "verified": True,
        "case_id": case.case_id,
        "case_version": case.version,
        "active_order_id": case.order_id,
        "case_line": {"item_id": item.id, "quantity": case.quantity, "sku": item.sku},
        "stage": case.stage,
        "goals": [{"kind": "resume", "mode": "apply", "when": "always"}],
    }


async def visible_status(
    db: AsyncSession, case_id: str, user: str, session: str, *, namespace: str
) -> dict:
    """Read a service case without advancing it or reviving a previous authorization."""
    # Read the case and current version's card together, so a simultaneous
    # revocation cannot leave us pairing a previous stage with a newer card.
    rows = (
        await db.execute(
            select(CaseRow, PendingActionRow)
            .outerjoin(
                PendingActionRow,
                and_(
                    CaseRow.stage == "pending",
                    CaseRow.session_id == session,
                    PendingActionRow.case_id == CaseRow.case_id,
                    PendingActionRow.case_version == CaseRow.version,
                    PendingActionRow.user_id == user,
                    PendingActionRow.session_id == session,
                    PendingActionRow.status == "pending",
                ),
            )
            .where(CaseRow.case_id == case_id, CaseRow.user_id == user)
            .limit(2)
        )
    ).all()
    if not rows:
        raise InvalidRequestError("服务单不存在。")
    case, card = rows[0]

    ticket: TicketRow | None = None
    stage = case.stage
    if case.session_id != session:
        # A moving conversation focus is not evidence of a shared handoff.
        ticket = await db.scalar(
            select(TicketRow)
            .join(HandoffSessionRow, HandoffSessionRow.ticket_id == TicketRow.ticket_id)
            .join(SessionRow, SessionRow.session_id == HandoffSessionRow.session_id)
            .where(
                TicketRow.case_id == case_id,
                HandoffSessionRow.case_id == case_id,
                HandoffSessionRow.session_id == session,
                HandoffSessionRow.user_id == user,
                SessionRow.user_id == user,
            )
        )
        if not ticket:
            raise InvalidRequestError("服务单不存在。")
    elif stage == "pending":
        # Missing or ambiguous historical cards are never presented as actionable.
        stage = await display_status(db, card, namespace) if card and len(rows) == 1 else "stale"
    else:
        ticket = await db.scalar(select(TicketRow).where(TicketRow.case_id == case_id))

    return {
        **(
            {"resume_version": case.version}
            if resumable(case, user, session, case.version) and ticket is None
            else {}
        ),
        "case_id": case_id,
        "stage": stage,
        "order_id": case.order_id,
        "verified": bool(case.proof_ref),
        "ticket_id": ticket.ticket_id if ticket else None,
        "status": ticket.status if ticket else stage,
        "result": ticket.result if ticket else None,
    }


async def handle(db: AsyncSession, ticket_id: str, operator: str, result: str | None) -> dict:
    # Same lock order as the transaction that files a ticket.
    await begin_local_write(db)
    original = await db.get(TicketRow, ticket_id)
    if not original:
        raise InvalidRequestError("工单不存在。")
    case = await db.get(CaseRow, original.case_id, with_for_update=True)
    ticket = await db.get(TicketRow, ticket_id, with_for_update=True, populate_existing=True)
    if (
        not case
        or not ticket
        or ticket.status == "resolved"
        or ticket.assignee not in (None, operator)
    ):
        raise InvalidRequestError("工单已结束或由其他坐席处理。")
    if result is None:
        ticket.status, ticket.assignee = "claimed", operator
    else:
        if ticket.status != "claimed":
            raise InvalidRequestError("请先领取工单。")
        ticket.status, ticket.result, ticket.active_key = "resolved", result, None
        case.stage = "resolved"
    case.version += 1
    db.add(AuditLogRow(trace_id=ticket_id, action=ticket.status, payload=operator))
    await db.commit()
    return {"ticket_id": ticket_id, "status": ticket.status}


async def evidence(db: AsyncSession, case_id: str, user: str, reference: str) -> dict:
    await begin_local_write(db)
    case = await db.get(CaseRow, case_id, with_for_update=True)
    if (
        not case
        or case.user_id != user
        or case.stage != "needs_information"
        or case.goal != "return"
    ):
        raise InvalidRequestError("服务单不支持补充凭证。")
    if case.proof_ref and case.proof_ref != reference:
        raise InvalidRequestError("已有凭证，变更需重新审核。")
    if not case.proof_ref:
        case.proof_ref, case.proof_at = reference, utcnow()
        case.version += 1
        db.add(AuditLogRow(trace_id=case_id, action="evidence_verified", payload="verified"))
        await db.commit()
    return {"case_id": case_id, "verified": True}
