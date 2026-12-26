import pytest

from app.agents.nodes.planner import Planner, planner_node
from app.core.enums import ToolRisk
from app.core.exceptions import InvalidRequestError
from app.providers.fake import OfflineLLMProvider
from app.schemas.chat import ActionProposal
from app.services.actions import ActionStore
from app.tools.aftersale_tools import CancelOrderTool
from app.tools.order_tools import GetOrderTool
from app.tools.registry import ToolRegistry


def _action() -> ActionProposal:
    return ActionProposal(
        action_id="act_test",
        tool_name="cancel_order",
        arguments={"order_id": "ORD10003"},
        risk=ToolRisk.DESTRUCTIVE,
        summary="确认后将取消订单 ORD10003。",
    )


@pytest.mark.asyncio
async def test_cancellation_needs_explicit_request_and_confirmation() -> None:
    registry = ToolRegistry()
    registry.register(GetOrderTool())
    registry.register(CancelOrderTool())
    planner = Planner(OfflineLLMProvider(), registry)

    proposal = await planner_node({"user_query": "取消订单 ORD10003"}, planner)
    assert proposal["pending_action"].tool_name == "cancel_order"
    assert "cancel_order" not in proposal["pending_action"].summary

    question = await planner_node({"user_query": "取消订单有什么规则？"}, planner)
    assert question["pending_action"] is None

    plain = await planner_node({"user_query": "确认执行"}, planner)
    assert plain.get("pending_action") is None
    assert all(s.tool_name != "cancel_order" for s in plain["plan"].steps)


@pytest.mark.asyncio
async def test_confirmation_is_bound_to_session_and_user(backend) -> None:
    service = ActionStore(backend.session_factory, backend.chat_service.registry, backend.settings)
    async with backend.session_factory() as db:
        await service.save(db, _action(), session_id="sess_demo", user_id="u_demo")
        await db.commit()
    for user, session in (("someone_else", "sess_demo"), ("u_demo", "another_session")):
        with pytest.raises(InvalidRequestError):
            await service.execute("act_test", session_id=session, user_id=user, trace_id="test")
    result = await service.execute(
        "act_test", session_id="sess_demo", user_id="u_demo", trace_id="valid"
    )
    assert result.success
