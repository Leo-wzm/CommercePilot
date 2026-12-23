"""Resolve a citation against the exact immutable published version."""

from fastapi import APIRouter, Depends, Query

from app.api.dependencies import get_container
from app.core.exceptions import InvalidRequestError
from app.services.container import AppContainer

router = APIRouter(prefix="/knowledge", tags=["knowledge"])


@router.get("/citations/{chunk_id}")
async def citation(
    chunk_id: str,
    knowledge_version: str = Query(min_length=1, max_length=64),
    container: AppContainer = Depends(get_container),
) -> dict:
    if container.snapshots is None:
        raise InvalidRequestError("知识版本服务不可用。")
    return await container.snapshots.citation(knowledge_version, chunk_id)
