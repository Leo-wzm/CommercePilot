"""Export the loop without loading business services for a type-only import."""

from typing import TYPE_CHECKING

from app.agents.state import AgentState

if TYPE_CHECKING:
    from app.agents.loop import AgentLoop, build_loop

__all__ = ["AgentLoop", "AgentState", "build_loop"]


def __getattr__(name: str):
    if name in {"AgentLoop", "build_loop"}:
        from app.agents.loop import AgentLoop, build_loop

        return {"AgentLoop": AgentLoop, "build_loop": build_loop}[name]
    raise AttributeError(name)
