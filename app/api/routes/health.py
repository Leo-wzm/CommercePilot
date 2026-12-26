"""Liveness and readiness probes."""

import asyncio

from fastapi import APIRouter, Depends

from app.api.dependencies import get_container
from app.providers.fake import OfflineLLMProvider
from app.providers.reranker import CrossEncoderRerankProvider
from app.schemas.health import DependencyStatus, LivenessResponse, ReadinessResponse
from app.services.container import AppContainer

router = APIRouter(tags=["health"])


@router.get("/health", response_model=LivenessResponse)
async def liveness() -> LivenessResponse:
    return LivenessResponse()


@router.get("/ready", response_model=ReadinessResponse)
async def readiness(
    container: AppContainer = Depends(get_container),
) -> ReadinessResponse:
    """Hard dependency: database. Redis / Qdrant / LLM key are reported but optional."""
    deps: list[DependencyStatus] = []
    try:
        from sqlalchemy import text

        async with container.engine.connect() as conn:
            await conn.execute(text("SELECT 1"))
        deps.append(DependencyStatus(name="database", ready=True))
    except Exception as exc:
        deps.append(DependencyStatus(name="database", ready=False, detail=type(exc).__name__))

    offline = isinstance(container.llm, OfflineLLMProvider)
    try:
        llm_ok = not offline and await container.llm.ping()
    except Exception:
        llm_ok = False
    deps.append(
        DependencyStatus(
            name="llm",
            ready=llm_ok,
            detail="offline" if offline else ("configured" if llm_ok else "unavailable"),
        )
    )
    if container.redis is not None:
        try:
            await container.redis.ping()
            deps.append(DependencyStatus(name="redis", ready=True))
        except Exception as exc:
            deps.append(DependencyStatus(name="redis", ready=False, detail=type(exc).__name__))
    else:
        deps.append(DependencyStatus(name="redis", ready=True, detail="not_configured"))

    if manager := container.snapshots:
        dense = getattr(manager.embedder, "backend", "unknown")
        deps.append(
            DependencyStatus(name="embedding", ready=dense not in {"hash", "unknown"}, detail=dense)
        )
        try:
            ok, info = await manager.vector_status()
            deps.append(DependencyStatus(name="vector_store", ready=ok, detail=info))
        except Exception:
            deps.append(DependencyStatus(name="vector_store", ready=False, detail="unavailable"))
    elif container.vector_store:
        try:
            ok = await asyncio.to_thread(container.vector_store.ping)
            deps.append(
                DependencyStatus(
                    name="vector_store", ready=ok, detail=type(container.vector_store).__name__
                )
            )
        except Exception:
            deps.append(DependencyStatus(name="vector_store", ready=False, detail="unavailable"))

    provider = container.chat_service.rerank_provider
    if isinstance(provider, CrossEncoderRerankProvider):
        state = provider.load_state
        deps.append(DependencyStatus(name="reranker", ready=state == "loaded", detail=state))

    ready = all(item.ready for item in deps if item.name == "database")
    return ReadinessResponse(ready=ready, dependencies=deps)
