import json
from unittest.mock import AsyncMock

import pytest
from sqlalchemy import select

from app.agents.nodes.faithfulness import faithfulness_node
from app.agents.nodes.planner import prepare_plan
from app.core.enums import RetrievalStrategy
from app.core.exceptions import InvalidRequestError, ToolExecutionError
from app.core.ids import new_trace_id
from app.core.task import goals_for
from app.guardrails.hallucination import FaithfulnessResult
from app.providers.base import LLMResponse
from app.repositories.models import AgentRunRow, OrderRow, SessionRow
from app.retrieval.evidence import citation
from app.schemas.agent import AgentPlan, PlanStep
from app.schemas.chat import ChatRequest
from app.schemas.retrieval import RetrievedChunk


async def call(b, msg, sid=None, **kwargs):
    return await b.chat_service.chat(
        ChatRequest(user_id="u_demo", session_id=sid, message=msg, **kwargs),
        trace_id=new_trace_id(),
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "text",
    [
        "帮我取消退款申请",
        "撤回退货申请",
        "退款申请帮我取消",
        "申请退款五十元",
        "申请退款50",
        "申请退款￥19.9",
        "申请部分退款",
        "退货申请到哪一步了",
        "退货地址发我",
        "这单能不能退款",
    ],
)
async def test_no_full_order_card_for_a_different_goal(backend, text):
    response = await call(backend, "ORD10003 " + text)
    assert not response.pending_action
    if "到哪一步" in text:
        assert "尚无退货" in response.answer


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "question",
    [
        "看看订单 ORD10003 当前状态和金额",
        "查一下 ORD10003 目前的订单状态和实付金额",
        "核对 ORD10003 金额和现在的状态",
    ],
)
async def test_order_status_and_total_share_the_same_order(backend, question):
    response = await call(backend, question)
    assert not response.pending_action
    assert "79.00" in response.answer and "未发货" in response.answer
    assert response.receipt and response.receipt["order_id"] == "ORD10003"


@pytest.mark.parametrize(
    "query",
    [
        "看看订单 ORD10003 当前状态和优惠金额",
        "ORD10003 现在的状态和运费金额",
        "ORD10003 当前状态和昨天的价格",
    ],
)
def test_status_read_cannot_erase_price_scope(query):
    from app.core.statement import order_price

    assert order_price(query) == "unknown"


@pytest.mark.asyncio
@pytest.mark.parametrize("word,action", [("取消", "cancel"), ("退款", "refund")])
async def test_excluded_goal_is_audit_only(backend, word, action):
    response = await call(backend, f"ORD10003 别{word}，查下物流")
    assert not response.pending_action and response.receipt
    assert response.receipt == {"order_id": "ORD10003", "status": "paid", "tracking_no": None}
    assert [r["status"] for r in response.outcomes] == ["completed"]
    assert response.outcomes[0]["goal"] == "logistics"
    async with backend.session_factory() as db:
        row = await db.scalar(select(AgentRunRow).where(AgentRunRow.trace_id == response.trace_id))
        audited = json.loads(row.details_json)["outcomes"]
    assert audited[0] == {"goal": action, "status": "excluded", "source": "request_scope"}
    assert [o["status"] for o in audited[1:]] == ["completed"]


@pytest.mark.asyncio
async def test_asked_status_no_card(backend):
    a = await call(backend, "请不要取消订单 ORD10003，我只想查发货状态")
    assert "未发货" in a.answer and not a.pending_action
    assert goals_for("刚付完能不能取消")[0].mode == "consult"
    assert not (await call(backend, "ORD10003申请退款20元")).pending_action


@pytest.mark.asyncio
async def test_revoke_from_text_and_new_order_invalidates_card(backend):
    for message, status in [
        ("撤回确认卡", "revoked"),
        ("别取消", "revoked"),
        ("查订单ORD10001", "superseded"),
    ]:
        a = await call(backend, "取消订单 ORD10003")
        sid = a.session_id
        await call(backend, message, sid)
        info = await backend.chat_service.actions.inspect(a.pending_action.action_id, "u_demo", sid)
        assert info["status"] == status
        with pytest.raises(InvalidRequestError):
            await call(backend, "确认", sid, confirm_action_id=a.pending_action.action_id)


@pytest.mark.asyncio
async def test_tool_errors_are_per_goal(backend, monkeypatch):
    for tool, text in [
        ("track_shipment", "如果没发货就取消，发货了帮我查物流，别退款。"),
        ("get_refund_status", "查退款进度"),
    ]:
        monkeypatch.setattr(
            backend.chat_service.registry.get(tool),
            "run",
            AsyncMock(side_effect=ToolExecutionError("offline")),
        )
        res = await call(backend, "ORD10001" + text)
        assert res.outcomes[-1]["status"] == "incomplete" and not res.pending_action
        assert "没查到" in res.answer


@pytest.mark.asyncio
async def test_high_value_dispute(backend):
    async with backend.session_factory() as db:
        (await db.get(OrderRow, "ORD10003")).total_cents = 200000
        await db.commit()
    res = await call(backend, "ORD10003 这笔钱有争议，帮我退款")
    assert res.receipt["ticket_id"] and not res.pending_action


@pytest.mark.asyncio
async def test_wrong_object_from_model(backend):
    plan = AgentPlan(
        steps=[
            PlanStep(
                step_id=1,
                goal="cancel",
                tool_name="cancel_order",
                arguments={"order_id": "ORD10001"},
            )
        ]
    )
    result = prepare_plan(
        {"user_query": "帮我取消订单 ORD10003"}, plan, backend.chat_service.registry
    )
    assert not result["pending_action"] and not result["plan"].steps


@pytest.mark.asyncio
async def test_late_result_cannot_overwrite(backend):
    first = await call(backend, "查订单ORD10003")
    sid = first.session_id
    service = backend.chat_service
    req = ChatRequest(message="你好", user_id="u_demo", session_id=sid)
    state, ctx = await service._prepare(req, new_trace_id())
    state["owner"] = new_trace_id()
    await call(backend, "查订单ORD10001", sid)
    # An obsolete generation is now fenced out entirely, including its history.
    from time import perf_counter

    from sqlalchemy import func, select

    from app.repositories.models import MessageRow

    with pytest.raises(InvalidRequestError, match="过期|接管|已更新"):
        await service._run(req, state, ctx, AsyncMock(), [], perf_counter())
    async with backend.session_factory() as db:
        assert (
            await db.scalar(
                select(func.count()).select_from(MessageRow).where(MessageRow.session_id == sid)
            )
            == 4
        )
    async with backend.session_factory() as db:
        row = await db.get(SessionRow, sid)
        assert json.loads(row.task_json)["active_order_id"] == "ORD10001"


@pytest.mark.asyncio
@pytest.mark.parametrize("refused", [False, True])
async def test_rewrite_changes_sources_and_refusal(refused):
    chunks = [
        RetrievedChunk(
            chunk_id=k, document_id="doc", title="title", content=k, score=1, knowledge_version="v2"
        )
        for k in ["old", "exception"]
    ]
    state = {
        "retrieved_chunks": chunks,
        "user_query": "q",
        "strategy": RetrievalStrategy.MULTI,
        "final_answer": "wrong",
        "citations": [citation(chunks[0])],
    }
    provider = AsyncMock()
    provider.generate.return_value = LLMResponse(
        json.dumps(
            {
                "answer": "updated",
                "citation_chunk_ids": ["exception", "invented"],
                "refused": refused,
            }
        )
    )
    checker = AsyncMock()
    checker.check.side_effect = [
        FaithfulnessResult(supported=False, rationale="missing"),
        FaithfulnessResult(supported=True),
    ]
    output = await faithfulness_node(state, checker, provider)
    assert output["refused"] == refused
    assert [x.chunk_id for x in output["citations"]] == ([] if refused else ["exception"])
    if not refused:
        assert checker.check.call_args.kwargs["chunks"] == chunks[1:]


@pytest.mark.asyncio
async def test_policy_public_query_never_authorizes(backend):
    assert not (await call(backend, "怎样申请退款？")).pending_action
    assert not (await call(backend, "申请退款需要什么条件？")).pending_action


@pytest.mark.asyncio
async def test_guest_cannot_open_case(backend):
    result = await backend.chat_service.chat(ChatRequest(message="转人工"), trace_id=new_trace_id())
    assert not result.case_id and result.outcomes[0]["next"] == "login"


@pytest.mark.asyncio
async def test_fabricated_receipt_cannot_commit(backend, monkeypatch):
    from sqlalchemy import select

    from app.repositories.models import RefundRow
    from app.schemas.agent import ToolResult

    proposal = await call(backend, "ORD10003 申请退款")
    tool = backend.chat_service.registry.get("create_refund_request")
    execute = tool.execute

    async def wrong_id(parsed, context):
        result: ToolResult = await execute(parsed, context)
        result.output["refund_id"] = "fabricated"
        return result

    monkeypatch.setattr(tool, "execute", wrong_id)
    result = await call(
        backend, "确认", proposal.session_id, confirm_action_id=proposal.pending_action.action_id
    )
    assert not result.receipt and result.outcomes[0]["status"] == "failed"
    async with backend.session_factory() as db:
        assert not await db.scalar(select(RefundRow))


@pytest.mark.asyncio
async def test_policy_change_expires_card(backend):
    from app.repositories.models import KnowledgeHeadRow

    proposal = await call(backend, "ORD10003 申请退款")
    async with backend.session_factory() as db:
        head = await db.get(KnowledgeHeadRow, backend.settings.qdrant_collection)
        head.version_id = "kb_new"
        await db.commit()
    result = await call(
        backend, "确认", proposal.session_id, confirm_action_id=proposal.pending_action.action_id
    )
    assert "更新" in result.answer and not result.receipt
