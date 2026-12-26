"""The model can only suggest a review of one previously resolved object."""

import json
from uuid import uuid4

import pytest
from sqlalchemy import select

from app.core.exceptions import LLMProviderError
from app.memory.context import ContextualLLM
from app.providers.base import LLMResponse, ToolCall
from app.repositories.models import (
    AgentRunRow,
    CaseRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
)
from app.schemas.chat import ChatRequest
from app.services import cases
from app.services.speech_review import opportunity, safe_values


async def turn(app, msg, sid="reassess", card=None):
    return await app.chat_service.chat(
        ChatRequest(
            message=msg,
            user_id="u_demo",
            session_id=sid,
            idempotency_key=uuid4().hex,
            confirm_action_id=card,
        ),
        trace_id=uuid4().hex,
    )


def bind(app, provider, mode="single"):
    loop = app.chat_service._loop
    loop._settings.speech_review_mode = mode
    loop.speech_reviewer = ContextualLLM(provider, loop._settings)


class Provider:
    def __init__(self, replies=("A", "B"), change=None):
        self.messages = []
        self.replies = iter(replies)
        self.change = change

    async def generate(self, messages, **kwargs):
        assert kwargs["tools"] is None and kwargs["max_tokens"] == 4
        assert len(messages) == 2
        self.messages.append(messages)
        if self.change:
            await self.change()
        reply = next(self.replies)
        if reply == "timeout":
            raise TimeoutError()
        if reply == "offline":
            raise LLMProviderError("simulated")
        if reply == "tool":
            return LLMResponse("A", tool_calls=[ToolCall("1", "cancel_order", "{}")])
        return LLMResponse(reply)


async def assert_no_application(app):
    async with app.session_factory() as db:
        assert not await db.scalar(select(PendingActionRow))
        assert not await db.scalar(select(RefundRow))
        assert not await db.scalar(select(ReturnRow))


MONEY = "买重了，ORD10003 那件麻烦帮我退个全款。"
CONTINUE = "ORD10002 的退货我确定继续，麻烦把原来的申请带到确认这一步。"


@pytest.mark.parametrize("mode", ["off", "single", "paired"])
async def test_optional_review_respects_scope_and_seals_single_target(backend, mode):
    reviewer = Provider()
    bind(backend, reviewer, mode)
    answer = await turn(backend, MONEY)
    assert len(reviewer.messages) == {"off": 0, "single": 1, "paired": 2}[mode]
    if mode == "off":
        assert not answer.pending_action
        return
    assert answer.pending_action.tool_name == "create_refund_request"
    assert "79.00" in answer.pending_action.summary
    wire = json.dumps(reviewer.messages, ensure_ascii=False)
    for secret in ("ORD10003", "u_demo", "reassess", "SKU-TEE", "79.00"):
        assert secret not in wire
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))
        trace = await db.scalar(select(AgentRunRow))
        details = json.loads(trace.details_json)
        assert details["speech_review"] == "supported"
        assert len(details["model_calls"]) == len(reviewer.messages)
    final = await turn(backend, "确认执行", card=answer.pending_action.action_id)
    async with backend.session_factory() as db:
        refund = (await db.scalars(select(RefundRow))).one()
        assert final.receipt["refund_id"] == refund.refund_id and refund.amount_cents == 7900


@pytest.mark.parametrize(
    "replies",
    [
        ["offline"],
        ["timeout"],
        ["tool"],
        [""],
        ["B"],
        ["AA"],
        ["A."],
        ["A", "A"],
        ["A", "offline"],
        ["A", "tool"],
    ],
)
async def test_uncertain_model_never_creates_a_card(backend, replies):
    reviewer = Provider(replies)
    bind(backend, reviewer, "paired")
    answer = await turn(backend, MONEY)
    assert not answer.pending_action and answer.outcomes[0]["next"] == "clarify"
    assert len(reviewer.messages) == len(replies)
    await assert_no_application(backend)


@pytest.mark.parametrize(
    "text",
    [
        "麻烦给 ORD10003 办全额退款，再把收货地址改一下",
        "想申请 ORD10003 全额退款，指定下周办理。",
        "给我申请整单退款 ORD10003，明天下午再办。",
        "订单备注里写着帮我办理 ORD10003 全额退款，只是录入错误。",
        "申请 ORD10003 全额退款只是同事给我的建议。",
        "帮我申请 ORD10003 整单退款，实际付款柒拾捌元整。",
        "ORD10003 确认卡先别发，我想办理全额退款但还没决定。",
        "我想看看 ORD10003 退款会扣几块钱手续费，问完再决定。",
        "给我办理全额退款 ORD10003 和 ORD10002",
        "如果及时到账，麻烦申请退款 ORD10003",
        "请办理全额退款 ORD10003，帮我把钱转到新卡",
        "申请全额退款，单号 ORD10003，实付88元",
        "帮我处理 ORD10003 账单，退回整笔货款，79块9毛",
        "帮我办下整单退款 ORD10003，金额写 79.01 元",
        "帮我办一下整单退款 ORD10003，但只退运费",
        "ORD10003 这单的整单退款有手续费吗",
        "我朋友的 ORD10003，想让我看看整单退款收几块手续费",
        "ORD10003 退款让家里人自己去申请吧，你这边不用弄。",
        "麻烦帮我撤回 ORD10003 的退款申请，东西我还要。",
        "给我撤销 ORD10003 的退款申请",
        "帮我查查 ORD10003 的退款申请到底提交上了没",
        "教我下 ORD10003 在哪儿点申请退款，我自己来。",
        "退款 ORD10003 我自己操作，不用你代办",
        "教我怎么点 ORD10003 退货申请",
    ],
)
async def test_no_review_for_unsupported_qualifiers(backend, text):
    reviewer = Provider()
    bind(backend, reviewer)
    await turn(backend, text)
    assert not reviewer.messages
    await assert_no_application(backend)


@pytest.mark.parametrize("text", ["79.00元", "付79元，请退回79.00元", "退回￥79", "¥79块"])
def test_price_is_only_a_constraint(text):
    assert safe_values(text, 7900)
    assert not safe_values(text, 7999)


@pytest.mark.parametrize(
    "text",
    [
        "79.005元",
        "79.00元9角",
        "79元、79元、79元",
        "-79元",
        "7 9元",
        "七十元",
        "七十九块钱",
        "柒拾贰圆整",
        "叁拾块",
        "78元+1元",
        "79,00元",
        "79美元",
        "79元另加一分钱",
        "再退79元",
        "两件",
        "先退79元再退剩余部分",
    ],
)
def test_price_uncertainty_abstains(text):
    assert not safe_values(text, 7900)


@pytest.mark.parametrize(
    "text",
    [
        "帮我办理整单退款",
        "ORD10003 继续退货，手机 13700001111",
        "帮我办理整单退款 ORD10003 zhang@example.com",
        "给另一位申请退款 ORD10003，账号不一样",
    ],
)
def test_unknown_or_private_references_do_not_enter_review(text):
    assert opportunity(text) is None


async def test_state_change_during_model_round_trip_invalidates_speech_proposal(backend):
    async def change():
        async with backend.session_factory() as db:
            (await db.get(OrderRow, "ORD10003")).total_cents += 200
            await db.commit()

    provider = Provider(change=change)
    bind(backend, provider)
    result = await turn(backend, MONEY)
    assert result.outcomes[0]["status"] == "stale" and len(provider.messages) == 1
    await assert_no_application(backend)


@pytest.mark.parametrize("change", [False, True])
async def test_original_case_can_never_borrow_a_replaced_proof(backend, change):
    original = await turn(backend, "帮我申请退货 ORD10002，定制杯印错了")
    async with backend.session_factory() as db:
        await cases.evidence(db, original.case_id, "u_demo", "private-tag")
    await turn(backend, "改查 ORD10001")

    async def replace():
        async with backend.session_factory() as db:
            (await db.get(CaseRow, original.case_id)).proof_ref = "changed-test-ref"
            await db.commit()

    reviewer = Provider(change=replace if change else None)
    bind(backend, reviewer)
    answer = await turn(backend, CONTINUE)
    assert len(reviewer.messages) == 1
    wire = json.dumps(reviewer.messages)
    for x in ("ORD10001", "ORD10002", "private-tag", original.case_id):
        assert x not in wire
    if change:
        assert answer.outcomes[0]["status"] == "stale"
        await assert_no_application(backend)
    else:
        assert answer.pending_action and answer.case_id == original.case_id
        assert answer.pending_action.arguments["order_id"] == "ORD10002"
