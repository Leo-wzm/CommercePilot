"""Coverage for the active budget and task projections."""

from app.config.settings import Settings
from app.memory.context import TurnContext, prepare_messages, project_result
from app.schemas.chat import ChatMessage


def test_verify_is_not_grounded_in_history():
    context = TurnContext(stage="verify", summary="stale", task={"active_order_id": "old"})
    messages = [{"role": "user", "content": "visible evidence"}]
    assert prepare_messages(messages, None, Settings(_env_file=None), 256, context) == messages


def test_compress_long_tool_results_without_losing_business_fields():
    item = project_result({"order_id": "ORD10003", "events": [{"long": "x" * 3000}] * 20})
    assert item["order_id"] == "ORD10003" and len(item["events"]) == 3
    assert len(item["events"][0]["long"]) < 650


def test_routing_uses_only_recent_turn_and_no_stale_focus():
    ctx = TurnContext(
        stage="route",
        summary="old",
        task={"active_order_id": "OLD", "source": "none"},
        history=[ChatMessage(role="user", content=f"msg{x}") for x in range(9)],
    )
    data = str(
        prepare_messages(
            [{"role": "user", "content": "current"}], None, Settings(_env_file=None), 256, ctx
        )
    )
    assert "msg6" not in data and "msg7" in data and "msg8" in data and "OLD" not in data
