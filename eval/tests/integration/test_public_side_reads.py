from unittest.mock import AsyncMock
from uuid import uuid4

import pytest

from app.schemas.agent import ToolResult
from app.schemas.chat import ChatRequest
from app.services.operations import render, split


async def ask(app, text, sid="public"):
    return await app.chat_service.chat(
        ChatRequest(user_id="u_demo", message=text, session_id=sid), trace_id=uuid4().hex
    )


@pytest.mark.parametrize(
    "q",
    [
        "如果客服还在营业才取消 ORD10003",
        "取消 ORD10003 吗？顺便问一下，周末客服几点下班？",
        "别取消 ORD10003，查询仓库截单时间",
        "问一下，客服上班再取消 ORD10003",
        "订单 ORD10003 的退款进度，另问客服工作时间",
        "如果没发货，先看客服几点上班，再决定要不要取消订单 ORD10003",
        "订单 ORD10003 不申请退款，晚上审核退款吗",
    ],
)
async def test_separation_never_changes_condition_or_negation_to_application(backend, q):
    answer = await ask(backend, q)
    assert not answer.pending_action


async def test_late_public_lookup_uses_no_private_parameters(backend, monkeypatch):
    tool = backend.chat_service.registry.get("mcp_store_hours")
    spy = AsyncMock(wraps=tool.execute)
    monkeypatch.setattr(tool, "execute", spy)
    first = await ask(backend, "帮我查 ORD10003 已付多少钱？")
    assert first.receipt and first.receipt["order_id"] == "ORD10003"
    ans = await ask(backend, "周末客服几点上班？晚上能审核退款吗？")
    assert "周末" in ans.answer and "夜间" in ans.answer and not ans.receipt
    assert spy.await_count == 1
    arg, ctx = spy.await_args.args
    assert not arg.payload and ctx.user_id == "anonymous" and ctx.session_id == "public"
    short = await ask(backend, "那这单的物流呢？")
    assert short.receipt and short.receipt["order_id"] == "ORD10003"


@pytest.mark.parametrize(
    "change", ["missing", "foreign", "unsound", "remote", "stale", "truncated"]
)
async def test_read_failure_is_local(backend, monkeypatch, change):
    tool = backend.chat_service.registry.get("mcp_store_hours")
    observation = ToolResult(
        name=tool.name, success=True, output={"weekday": "10:05-23:37", "weekend": "12:00-16:18"}
    )
    if change == "missing":
        observation.output = {}
    if change == "foreign":
        observation.name = "other"
    if change == "unsound":
        observation.output["weekday"] = "28:05-10:41"
    if change == "remote":
        monkeypatch.setattr(tool, "transport", "http")
    if change == "stale":
        observation.output["fallback_from"] = "failed"
    if change == "truncated":
        observation.truncated = True
    mocked = AsyncMock(return_value=observation)
    monkeypatch.setattr(tool, "run", mocked)
    reply = await ask(backend, "查 ORD10001 的物流，工作日客服营业时间？")
    assert reply.receipt and "ORD10001" in reply.answer
    assert "暂时无法" in reply.answer and "10:05" not in reply.answer
    assert "09:00" not in reply.answer
    if change == "remote":
        mocked.assert_not_called()


def test_only_known_values_are_displayed():
    assert split("只问客服时间，仓库几点截单？").facts == ("hours", "cutoff")
    assert split("今天发货截止到几点？").facts == ("cutoff",)
    assert split("不用问客服时间，取消订单 ORD10003").private == "取消订单 ORD10003"
    assert not split("取消订单 ORD10003，客服电话是多少？").facts
    with pytest.raises(ValueError):
        render("night", {"night_refund_review": "no"})


@pytest.mark.parametrize(
    "q,expected",
    [
        ("周六几点能找人工客服？", "周末"),
        ("我不是请你转接人工，我只是想知道客服几点上班？", "周末"),
        ("我不是要转人工，只是问人工客服周一几点上班。", "工作日"),
        ("你家晚上也有人审核退款申请吗？", "夜间"),
        ("想当天发出的话，今天付款要赶在几点之前？", "仓库"),
        ("麻烦看下这单的状态，想今天发得几点前付款？", "仓库"),
    ],
)
async def test_public_query_does_not_grant_ticket_or_write(backend, q, expected):
    reply = await ask(backend, q)
    assert not reply.receipt and not reply.pending_action and not reply.case_id
    assert expected in reply.answer, reply
    assert not reply.citations


@pytest.mark.parametrize(
    "q",
    [
        "工作日客服几点开始营业？另外请取消我的订单 ORD10003。",
        "仓库几点截单？另外请取消订单 ORD10002。",
    ],
)
async def test_connective_does_not_narrow_cancel_scope(backend, q):
    reply = await ask(backend, q)
    assert not any(row.get("next") == "cancel_scope" for row in reply.outcomes)
    assert any(row["goal"] == "cancel" for row in reply.outcomes)


@pytest.mark.parametrize(
    "q",
    [
        "订单 ORD10003 不要申请退款，看看订单进度，再说下仓库几点截单。",
        "客服几点下班不用查了，只要 ORD10002 的订单状态。",
    ],
)
async def test_scoped_denial_keeps_private_read(backend, q):
    reply = await ask(backend, q)
    assert not reply.pending_action
    assert any(row["goal"] == "order" and row["status"] == "completed" for row in reply.outcomes)
    assert all(row["goal"] != "hours" for row in reply.outcomes)


@pytest.mark.parametrize(
    "q",
    [
        "预售商品今天几点发货",
        "客服什么时候回电",
        "订单发货了没有",
        "今天发货的运费是多少？",
        "客服几点可以帮我改发票",
    ],
)
def test_store_information_must_be_authoritative_for_question(q):
    assert not split(q).facts


@pytest.mark.parametrize(
    "q",
    [
        "如果退款失败才转人工",
        "不是要人工客服",
        "人工客服怎么联系呢？",
        "联系客服入口在哪里，能转人工吗？",
        "值班经理几点上班？",
        "我不需要联系人工客服",
    ],
)
def test_no_implicit_ticket(q):
    from app.core.task import goals_for

    assert "handoff" not in {g.kind for g in goals_for(q)}


@pytest.mark.parametrize(
    "query,keys",
    [
        ("夜间退款会审核吗，另外再说下仓库截单是几点。", ("night", "cutoff")),
        ("我准备下午四点半才付款，还能确保今天发货吗？仓库截单怎么规定的？", ("cutoff",)),
        ("网传周一到周五客服19点就下班，实际几点下班呢？", ("hours",)),
        ("我不打算联系人工客服，工作日在线客服是几点到几点？", ("hours",)),
        ("周末客服什么时候上班？别转给人工坐席，我就先了解下。", ("hours",)),
    ],
)
def test_irrelevant_tail_does_not_start_policy_lookup(query, keys):
    selection = split(query)
    assert selection.facts == keys and not selection.private


async def test_later_refund_is_not_physical_return(backend):
    reply = await ask(
        backend, "周六客服营业时段是几点到几点？等我爸点头了再申请退 ORD10003 这笔钱。"
    )
    assert not reply.pending_action
    assert any(o["goal"] == "refund" and o.get("next") == "condition" for o in reply.outcomes)


@pytest.mark.parametrize(
    "q",
    [
        "别帮我退款或取消订单，看看 ORD10003 的状态，还有周日客服几点下班？",
        "到明天中午还不出库才帮我申请 ORD10003 的退款，仓库几点截单？",
        "没赶上截单我才考虑取消 ORD10003，仓库几点截单？",
    ],
)
async def test_condition_not_removed_with_supplement(backend, q):
    r = await ask(backend, q)
    assert not r.pending_action and not any(o.get("goal") == "handoff" for o in r.outcomes)


@pytest.mark.parametrize(
    "preamble",
    [
        "要是半夜才有空来问",
        "如果我晚上才有时间来问",
        "我只有深夜有空咨询",
        "我夜里才有空问",
        "要是凌晨才方便咨询",
    ],
)
async def test_availability_context_only_needs_verified_hours(backend, preamble):
    text = preamble + "，真人客服几点开始上班"
    plan = split(text)
    assert plan.facts == ("hours",) and not plan.private
    ans = await ask(backend, text, "schedule")
    assert not ans.case_id and not ans.pending_action and not ans.receipt
    assert ans.answer == "客服工作日 09:00-24:00，周末 09:00-24:00。"


@pytest.mark.parametrize(
    "extra",
    [
        "要是夜里还没发货，再帮我取消 ORD10003",
        "要是周末客服都不上班，请转人工",
        "如果我晚上才有时间联系仓库，物流多久能到",
        "别帮我退货",
        "什么时候能收到工单回电",
        "我夜里才有空问，能留言吗",
        "我会在晚上来问，订单 ORD10002 退货条件是什么",
    ],
)
def test_schedule_does_not_consume_other_requests(extra):
    plan = split(extra + "，真人客服几点开始上班")
    assert plan.private, plan
