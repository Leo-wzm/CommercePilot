"""Chat routes: single-shot JSON and SSE streaming."""

import hmac
from contextlib import aclosing

import anyio
from fastapi import APIRouter, Depends, Request
from sse_starlette import JSONServerSentEvent
from sse_starlette.sse import EventSourceResponse
from starlette.types import Receive, Scope, Send

from app.api.dependencies import get_container
from app.core.exceptions import InvalidRequestError, RateLimitError, UnauthorizedError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services import cases, turns
from app.services.container import AppContainer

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
        return await cases.visible_status(
            db, case_id, uid, session_id, namespace=container.settings.knowledge_namespace
        )


@router.post("/chat", response_model=ChatResponse)
async def chat(
    payload: ChatRequest,
    request: Request,
    container: AppContainer = Depends(get_container),
) -> ChatResponse:
    """Answer one turn and return the full JSON response."""
    payload.user_id = identity(request, container, payload.user_id)
    return await container.chat_service.chat(payload, trace_id=request.state.trace_id)


@router.post("/chat/recover")
async def recover_turn(
    payload: ChatRequest, request: Request, container: AppContainer = Depends(get_container)
) -> dict:
    """Match the original authenticated request body without executing it."""
    payload.user_id = identity(request, container, payload.user_id)
    return await turns.recover(
        container.session_factory, payload, namespace=container.settings.knowledge_namespace
    )


class ChatEventStream(EventSourceResponse):
    """Also close a suspended event producer if the transport was blocked in send."""

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        try:
            await super().__call__(scope, receive, send)
        finally:
            # The sending task has exited, so the iterator is no longer running.
            close = getattr(self.body_iterator, "aclose", None)
            if close:
                with anyio.CancelScope(shield=True):
                    await close()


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
            stream = container.chat_service.stream(payload, trace_id=request.state.trace_id)
            async with aclosing(stream):
                async for item in stream:
                    yield JSONServerSentEvent(item)
        except turns.SupersededTurn as exc:
            yield JSONServerSentEvent(
                {"event": "error", "message": exc.message, "status": "superseded"}
            )
        except RateLimitError:
            yield JSONServerSentEvent({"event": "error", "message": "请求过于频繁，请稍后重试。"})
        except InvalidRequestError as exc:
            yield JSONServerSentEvent({"event": "error", "message": exc.message})

    return ChatEventStream(events())
