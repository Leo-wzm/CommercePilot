"""Chat routes: single-shot JSON and SSE streaming."""

import hmac

from fastapi import APIRouter, Depends, Request
from sqlalchemy import select
from sse_starlette import JSONServerSentEvent
from sse_starlette.sse import EventSourceResponse

from app.api.dependencies import get_container
from app.core.exceptions import InvalidRequestError, UnauthorizedError
from app.core.time import utcnow
from app.repositories.models import CaseRow, PendingActionRow, TicketRow
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.container import AppContainer
from app.services.eligibility import aware

router = APIRouter(tags=["chat"])


def identity(request: Request, container: AppContainer, user_id: str) -> str:
    settings = container.settings
    if settings.customer_tokens:
        auth = request.headers.get("authorization", "")
        for name, key in settings.customer_tokens.items():
            if key.get_secret_value() and hmac.compare_digest(
                auth.encode(), ("Bearer " + key.get_secret_value()).encode()
            ):
                return name
        raise UnauthorizedError("需要有效的用户凭据。")
    if user_id == "anonymous":
        return user_id
    if user_id == "u_demo" and (settings.demo_customer or settings.app_env != "production"):
        return user_id
    raise UnauthorizedError("请登录后访问个人订单。")


@router.get("/actions/{action_id}")
@router.post("/actions/{action_id}/revoke")
async def action_status(
    action_id: str,
    session_id: str,
    request: Request,
    user_id: str = "u_demo",
    container: AppContainer = Depends(get_container),
) -> dict:
    return await container.chat_service.actions.inspect(
        action_id,
        identity(request, container, user_id),
        session_id,
        revoke=request.method == "POST",
    )


async def _linked_ticket(db, session_id: str, uid: str, case_id: str) -> bool:
    import json

    from app.repositories.models import SessionRow

    row = await db.get(SessionRow, session_id)
    return bool(row and row.user_id == uid and json.loads(row.task_json).get("case_id") == case_id)


@router.get("/cases/{case_id}")
async def case_status(
    case_id: str,
    session_id: str,
    request: Request,
    user_id: str = "u_demo",
    container: AppContainer = Depends(get_container),
) -> dict:
    uid = identity(request, container, user_id)
    async with container.session_factory() as db:
        case = await db.get(CaseRow, case_id)
        if (
            not case
            or case.user_id != uid
            or (
                case.session_id != session_id
                and not await _linked_ticket(db, session_id, uid, case_id)
            )
        ):
            raise InvalidRequestError("服务单不存在。")
        stage = case.stage
        if stage == "pending":
            expires = await db.scalar(
                select(PendingActionRow.expires_at).where(
                    PendingActionRow.case_id == case_id,
                    PendingActionRow.case_version == case.version,
                    PendingActionRow.status == "pending",
                )
            )
            if expires and aware(expires) <= utcnow():
                stage = "expired"
        ticket = await db.scalar(select(TicketRow).where(TicketRow.case_id == case_id))
        return {
            "case_id": case_id,
            "stage": stage,
            "order_id": case.order_id,
            "verified": bool(case.proof_ref),
            "ticket_id": ticket.ticket_id if ticket else None,
            "status": ticket.status if ticket else stage,
            "result": ticket.result if ticket else None,
        }


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Answer one turn and return the full JSON response."""
    payload.user_id = identity(request, container, payload.user_id)
    return await container.chat_service.chat(payload, trace_id=request.state.trace_id)


@router.post("/chat/stream")
async def chat_stream(
    payload: ChatRequest,
    request: Request,
    container: AppContainer = Depends(get_container),
) -> EventSourceResponse:
    """Answer one turn as an SSE stream of node, token and answer events."""

    payload.user_id = identity(request, container, payload.user_id)

    async def events():
        try:
            async for item in container.chat_service.stream(
                payload, trace_id=request.state.trace_id
            ):
                yield JSONServerSentEvent(item)
        except InvalidRequestError as exc:
            yield JSONServerSentEvent({"event": "error", "message": exc.message})

    return EventSourceResponse(events())
