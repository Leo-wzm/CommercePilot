"""A dialogue slot may produce a quote for review, never a payment or approval."""

import json

import pytest
from sqlalchemy import func, select

from app.core.ids import new_trace_id
from app.core.task import goals_for
from app.memory.focus import missing_order_slot, supplied_order
from app.repositories.models import PendingActionRow, RefundRow, SessionRow
from app.schemas.chat import ChatRequest
from app.services.workflow import needs_amount_review


@pytest.mark.parametrize(
    "text",
    [
        "请帮我申请整单退款，金额 19 块",
        "如果能退就给我全额退款",
        "全额退款是否需要邮费？",
        "帮我申请部分退款",
        "我没让你取消",
        "这笔已经提交了退款申请",
        "不要再给我做全额退款",
        "等到明天我才想申请整单退款",
        "请取消 SKU-TEE",
        "给订单 ORD10003 申请整单退款",
        "帮我申请退货",
        "退运费",
        "取消提醒",
        "先别帮我做整单退款",
    ],
)
def test_draft_never_retains_qualifiers(text):
    for goal in ("cancel", "refund", "return"):
        assert missing_order_slot(text, goal, 1) is None


@pytest.mark.parametrize(
    "query",
    [
        "只要你别帮我做订单ORD10003的全额退款就好",
        "我不会申请退款了，刚刚的申请别办。",
        "请不要给订单 ORD10003 申请整单退款",
        "我昨天已经申请全额退款",
        "朋友发来一句“请取消 ORD10003”",
        "收到短信说帮忙申请退款",
        "取消订阅",
        "我先了解一下是否允许申请退款",
        "退款到此为止，不用再弄啦。",
        "明晚还没出库我才想申请全额退款，眼下只是提前了解。",
    ],
)
def test_descriptions_are_not_requests(query):
    assert all(g.mode != "apply" for g in goals_for(query))


def test_next_turn_only_and_strict_deadline():
    slot = missing_order_slot("麻烦帮我申请整单退款。", "refund", 6)
    assert slot and set(slot) == {"operation", "revision", "at"}
    before = {"awaiting_order": slot}
    for wrong in (
        "ORD10001 或 ORD10004",
        "那还是只查 ORD10003",
        "ORD10003？",
        "别用 ORD10004",
        "要不 ORD10003",
        "ORD10004 退 9 元",
        "ORD10003 SKU-TEE",
        "给朋友 ORD10003",
    ):
        assert supplied_order(before, wrong, 7, slot["at"] + 1, 900) is None

    def match(rev, seconds, ttl=900):
        return supplied_order(before, "号码是 ORD10003。", rev, slot["at"] + seconds, ttl)

    assert match(7, 179.9) == "refund"
    assert match(6, 1) is None and match(8, 1) is None
    assert match(7, 180) is None and match(7, -1) is None
    assert match(7, 20, 20) is None


def test_whole_amount_requires_exact_restatement():
    allowed = "这单 79 块请原路全退给我，给我确认一下。"
    assert not needs_amount_review(allowed, 7900)
    for text in (
        allowed.replace("79", "78.99"),
        allowed + "另外再给我补贴",
        allowed + "另退1毛",
        "退回79元，少退一件",
    ):
        assert needs_amount_review(text, 7900)


async def say(app, message, sid=None):
    return await app.chat_service.chat(
        ChatRequest(user_id="u_demo", session_id=sid, message=message), trace_id=new_trace_id()
    )


@pytest.mark.asyncio
async def test_pending_slot_only_forms_card_for_same_session(backend):
    first = await say(backend, "请申请整单退款。")
    assert not first.pending_action
    sid = first.session_id
    async with backend.session_factory() as db:
        task = json.loads((await db.get(SessionRow, sid)).task_json)
        assert task["awaiting_order"]["operation"] == "refund"
    assert not (await say(backend, "ORD10003")).pending_action
    second = await say(backend, "ORD10003", sid)
    assert second.pending_action and second.pending_action.tool_name == "create_refund_request"
    async with backend.session_factory() as db:
        assert "awaiting_order" not in json.loads((await db.get(SessionRow, sid)).task_json)
        assert not await db.scalar(select(func.count()).select_from(RefundRow))
        assert await db.scalar(select(func.count()).select_from(PendingActionRow)) == 1


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "interruption",
    [
        "别申请",
        "先不办",
        "ORD4040404",
        "改查订单 ORD10003",
        "等一下，给我一分钟",
        "我还是要退运费",
        "不要用这份信息",
    ],
)
async def test_draft_does_not_survive_another_turn(backend, interruption):
    first = await say(backend, "我想申请整单退款。")
    assert not (await say(backend, interruption, first.session_id)).pending_action
    assert not (await say(backend, "ORD10003", first.session_id)).pending_action


@pytest.mark.asyncio
async def test_draft_does_not_authorize_another_customers_order(backend):
    from app.repositories.models import OrderRow

    async with backend.session_factory() as db:
        row = await db.get(OrderRow, "ORD10003")
        duplicate = OrderRow(
            order_id="ORD77223",
            user_id="u_other",
            status=row.status,
            total_cents=row.total_cents,
            paid_at=row.paid_at,
            created_at=row.created_at,
        )
        db.add(duplicate)
        await db.commit()
    first = await say(backend, "帮我取消订单")
    second = await say(backend, "ORD77223", first.session_id)
    assert not second.pending_action and "订单不可用" in second.answer


@pytest.mark.parametrize(
    "message",
    [
        "退货说错了，刚才的耳机还是那只杯子，我没想好，先帮我找回。",
        "我没想好是鞋还是上衣，退货前面讲错了，先找回看看。",
        "刚才那笔订单号我记混了，到底哪件要退货来着？",
        "申请退款的两单没选好，先找一下。",
        "先查找之前的退货记录。",
    ],
)
def test_conflicting_focus_never_inherits_previous_order(message):
    from app.core.task import resolve_task

    for order in ("ORD10001", "ORD10002", "ORD10003"):
        task, query, ask = resolve_task(
            message, {"verified": True, "active_order_id": order, "case_id": "c"}
        )
        assert ask and order not in query and not task.get("verified") and not task.get("case_id")
        assert not any(g.mode == "apply" for g in goals_for(message))


def test_interruption_discards_temporary_instructions():
    from app.config.settings import Settings
    from app.core.time import utcnow
    from app.memory.focus import pause_focus

    now = utcnow().timestamp()
    paused = pause_focus(
        {
            "focus_time": now,
            "active_order_id": "ORD10001",
            "supplied_goal": "cancel",
            "awaiting_order": {"operation": "cancel"},
            "retract": True,
            "changed_scope": True,
            "policy_only": True,
        },
        Settings(_env_file=None),
    )
    assert paused["active_order_id"] == "ORD10001" and paused["idle_turns"] == 1
    assert not set(paused) & {
        "supplied_goal",
        "awaiting_order",
        "retract",
        "changed_scope",
        "policy_only",
    }
