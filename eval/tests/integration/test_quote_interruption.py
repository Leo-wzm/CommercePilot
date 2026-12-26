"""The user's wording can preserve a pending quote but can never confirm it."""

import pytest

from app.core.exceptions import InvalidRequestError
from app.core.task import keeps_quote
from app.schemas.chat import ChatRequest


@pytest.mark.parametrize(
    "prompt",
    [
        "先别动这张确认卡，查下物流，然后换成退货",
        "请保留这个卡，先不要取消，查物流",
        "先别动这个卡，查一下 ORD10001 的快递",
        "先别动这个卡，我要撤销",
        "别动订单，查下物流",
        "退款申请先放一边，物流到哪了？",
        "取消先暂缓，我要查物流",
        "我收回申请，先查物流",
    ],
)
def test_preservation_cannot_override_subsequent_instructions(prompt):
    assert not keeps_quote(prompt)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "prompt,keep",
    [
        ("先别动这个卡，查下物流", True),
        ("保留这张确认卡，看一下订单状态", True),
        ("如何撤销这张确认卡？", True),
        ("暂缓取消，我要查物流", False),
        ("这笔取消先放一边，查下物流", False),
        ("申请退款那句我收回，现在查金额", False),
        ("先别动这个卡，查一下 ORD10001 的快递", False),
    ],
)
async def test_quote_survives_only_for_same_order_explicit_read(backend, prompt, keep):
    svc = backend.chat_service

    async def ask(text, sid=None, aid=None):
        return await svc.chat(
            ChatRequest(user_id="u_demo", message=text, session_id=sid, confirm_action_id=aid),
            trace_id="interrupt",
        )

    proposal = await ask("请取消订单 ORD10003")
    sid = proposal.session_id
    aid = proposal.pending_action.action_id
    reply = await ask(prompt, sid)
    assert reply.pending_action is None and "已取消订单" not in reply.answer
    status = (await svc.actions.inspect(aid, "u_demo", sid))["status"]
    if keep:
        assert status == "pending" and "原确认卡已失效" not in reply.answer
        if "撤销" not in prompt:
            assert any(o.get("status") == "completed" for o in reply.outcomes), reply.answer
        done = await ask("确认", sid, aid)
        assert done.receipt and done.receipt.get("order_id") == "ORD10003"
    else:
        assert status in ("revoked", "superseded")
        with pytest.raises(InvalidRequestError):
            await ask("确认", sid, aid)
