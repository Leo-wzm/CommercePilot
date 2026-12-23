"""Admin routes for tool and skill introspection."""

import hmac

from fastapi import APIRouter, Depends, Request
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy import select

from app.api.dependencies import get_container
from app.core.exceptions import UnauthorizedError
from app.repositories.models import TicketRow
from app.services.cases import evidence, handle
from app.services.container import AppContainer
from app.skills.loader import load_skills

router = APIRouter(prefix="/admin", tags=["admin"])


async def require_admin(request: Request, container: AppContainer = Depends(get_container)) -> None:
    token = container.settings.admin_api_token.get_secret_value()
    if not token:
        if container.settings.app_env == "production":
            raise UnauthorizedError("admin API is disabled")
        return
    provided = request.headers.get("x-admin-token", "")
    if not hmac.compare_digest(provided, token):
        raise UnauthorizedError("invalid admin token")


@router.get("/tools", dependencies=[Depends(require_admin)])
async def list_tools(container: AppContainer = Depends(get_container)) -> dict:
    names = container.chat_service.registry.names()
    return {"tools": names, "count": len(names)}


@router.get("/skills", dependencies=[Depends(require_admin)])
async def list_skills() -> dict:
    return {"skills": load_skills()}


class OperatorUpdate(BaseModel):
    model_config = ConfigDict(str_strip_whitespace=True)
    operator: str = Field(min_length=1, max_length=64)
    result: str | None = Field(default=None, min_length=1, max_length=1000)


class ProofInput(BaseModel):
    user_id: str = Field(min_length=1, max_length=64)
    reference: str = Field(pattern=r"^[a-zA-Z0-9_-]{4,128}$")


async def desk(request: Request, container: AppContainer = Depends(get_container)) -> None:
    if not container.settings.admin_api_token.get_secret_value():
        raise UnauthorizedError("未配置客服授权，操作已关闭。")
    await require_admin(request, container)


@router.get("/tickets", dependencies=[Depends(desk)])
async def tickets(container: AppContainer = Depends(get_container)) -> list[dict]:
    async with container.session_factory() as db:
        records = await db.scalars(
            select(TicketRow)
            .where(TicketRow.status != "resolved")
            .order_by(TicketRow.created_at)
            .limit(100)
        )
        return [
            {
                "ticket_id": t.ticket_id,
                "case_id": t.case_id,
                "status": t.status,
                "assignee": t.assignee,
                "summary": t.summary,
            }
            for t in records
        ]


@router.post("/tickets/{ticket_id}", dependencies=[Depends(desk)])
async def update_ticket(
    ticket_id: str, data: OperatorUpdate, container: AppContainer = Depends(get_container)
) -> dict:
    async with container.session_factory() as db:
        return await handle(db, ticket_id, data.operator, data.result)


@router.post("/cases/{case_id}/evidence", dependencies=[Depends(desk)])
async def verify(
    case_id: str, data: ProofInput, container: AppContainer = Depends(get_container)
) -> dict:
    async with container.session_factory() as db:
        return await evidence(db, case_id, data.user_id, data.reference)
