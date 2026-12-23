"""In-process support desk. Only an authenticated operator can acknowledge a ticket."""

import json

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.ids import new_id
from app.core.time import utcnow
from app.repositories.models import AuditLogRow, CaseRow, TicketRow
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
    return ticket


async def handle(db: AsyncSession, ticket_id: str, operator: str, result: str | None) -> dict:
    # Same lock order as the transaction that files a ticket.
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
