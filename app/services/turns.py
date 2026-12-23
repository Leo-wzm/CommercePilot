"""A retry may arrive before the first response has returned a session ID."""

from __future__ import annotations

from datetime import timedelta

from sqlalchemy import select
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.ids import new_id
from app.core.time import utcnow
from app.repositories.models import PendingActionRow, TurnRow
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.actions import action_fingerprint
from app.services.eligibility import aware


async def lookup(db: AsyncSession, user: str, key: str) -> TurnRow | None:
    return await db.scalar(
        select(TurnRow).where(TurnRow.user_id == user, TurnRow.request_key == key).with_for_update()
    )


async def claim(factory, req: ChatRequest, owner: str) -> tuple[ChatRequest, ChatResponse | None]:
    if not req.idempotency_key:
        return req, None
    key = req.idempotency_key
    fp = action_fingerprint(
        req.user_id,
        req.session_id or "",
        req.confirm_action_id or "",
        {"message": req.message.strip()},
    )
    async with factory() as db:
        row = await lookup(db, req.user_id, key)
        deadline = utcnow() + timedelta(minutes=5)
        if not row:
            row = TurnRow(
                user_id=req.user_id,
                request_key=key,
                session_id=req.session_id or new_id("sess_"),
                owner=owner,
                fingerprint=fp,
                deadline=deadline,
            )
            db.add(row)
            try:
                await db.commit()
                return req.model_copy(update={"session_id": row.session_id}), None
            except IntegrityError:
                await db.rollback()
                row = await lookup(db, req.user_id, key)
        if row is None or row.fingerprint != fp:
            raise InvalidRequestError("请求编号已用于其他内容，请更换编号。")
        if row.response_json:
            answer = ChatResponse.model_validate_json(row.response_json)
            if answer.pending_action:
                card = await db.get(PendingActionRow, answer.pending_action.action_id)
                if not card or card.status != "pending" or aware(card.expires_at) <= utcnow():
                    answer.pending_action = None
                    status = card.status if card and card.status != "pending" else "expired"
                    answer.answer = "原确认卡已失效或已处理，请查看服务单进度。"
                    answer.outcomes = [{"goal": "action", "status": status}]
            return req, answer
        if row.status == "running" and aware(row.deadline) > utcnow():
            raise InvalidRequestError("请求处理中，请稍后用相同编号重试。")
        row.owner, row.status, row.deadline = owner, "running", deadline
        await db.commit()
        return req.model_copy(update={"session_id": row.session_id}), None


async def abandon(factory, req: ChatRequest, owner: str) -> None:
    if req.idempotency_key:
        async with factory() as db:
            row = await lookup(db, req.user_id, req.idempotency_key)
            if row and row.owner == owner and row.status == "running":
                row.status = "retry"
                await db.commit()
