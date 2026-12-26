"""Optional, permission-aware positive guidance and compatible prompt layout.

Render one system message unless the caller explicitly opts into a tested
template that places the second system message after tool declarations.
"""

from __future__ import annotations

from collections.abc import Set
from typing import Any

from app.prompts.tool_loop import TOOL_LOOP_SYSTEM


def advise(skill: str, names: Set[str], step: str) -> str:
    if skill == "order_cancellation" and "get_order" in names and "cancel_order" not in names:
        return "对已指定的订单，先用 get_order 查本单状态。有条件时只查询，明确说不办时停止。"
    if skill == "order_tracking" and "get_order" in names:
        return (
            step
            + "。一次只调用一个工具。有多个问题时先核对本单，付款状态用 get_order。"
            + ("物流查询用 track_shipment。" if "track_shipment" in names else "")
        )
    return step


def decision_messages(query: str, step: str, *, separate: bool = False) -> list[dict[str, Any]]:
    body = TOOL_LOOP_SYSTEM.format(skill_context=step)
    result = [{"role": "system", "content": body}]
    if separate:
        header, boundary, guidance = body.partition("\n本轮步骤：")
        if not boundary or not guidance:
            raise ValueError("Expected a stable system prompt and an explicit step")
        result = [
            {"role": "system", "content": header},
            {"role": "system", "content": boundary[1:] + guidance},
        ]
    return [*result, {"role": "user", "content": query}]
