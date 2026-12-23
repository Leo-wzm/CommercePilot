"""Tool permission checks by risk level."""

from app.core.enums import ToolRisk
from app.core.exceptions import ToolPermissionError
from app.tools.base import Tool

WRITE_RISKS = {ToolRisk.WRITE, ToolRisk.DESTRUCTIVE}


def can_offer(tool: Tool) -> bool:
    """External adapters are opt-in. Action tools can only propose a card."""
    if tool.risk == ToolRisk.EXTERNAL or hasattr(tool, "transport"):
        return (
            getattr(tool, "transport", None) == "local"
            and getattr(tool, "read_only", False)
            and tool.name in {"mcp_store_hours", "mcp_warehouse_cutoff"}
        )
    return tool.risk in WRITE_RISKS or tool.risk == ToolRisk.READ


def assert_permitted(tool: Tool, *, confirmed: bool) -> None:
    if not can_offer(tool):
        raise ToolPermissionError("该工具未获得调用授权。")
    if tool.risk in WRITE_RISKS and not confirmed:
        raise ToolPermissionError(
            f"{tool.name} is {tool.risk.value} and requires explicit user confirmation"
        )
