"""Lazy public imports keep infrastructure, agent and service modules independent."""

from typing import Any

__all__ = ["AppContainer", "ChatService", "build_container"]


def __getattr__(name: str) -> Any:
    if name == "ChatService":
        from app.services.chat_service import ChatService

        return ChatService
    if name in {"AppContainer", "build_container"}:
        from app.services.container import AppContainer, build_container

        return {"AppContainer": AppContainer, "build_container": build_container}[name]
    raise AttributeError(name)
