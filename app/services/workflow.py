"""Bounded order workflows. No network requests while holding a business row lock."""

from __future__ import annotations

import re
import time
from typing import Any

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.state import AgentState
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.core.exceptions import AppError, InvalidRequestError
from app.core.ids import new_id
from app.core.task import CONDITIONAL, ORDER, SKU, WRITES, Goal, goals_for
from app.core.time import utcnow
from app.repositories.models import CaseRow, PendingActionRow, ReturnRow
from app.schemas.agent import IntentResult
from app.schemas.chat import ActionProposal, ChatResponse
from app.services.cases import open_case, register
from app.services.eligibility import NO_REASON, QUALITY, RULE, check, lock_order
from app.skills.loader import skill_by_name
from app.tools.base import ToolContext

LABEL = {
    "revoke": "cancel_order",
    "order": "order_inquiry",
    "logistics": "logistics",
    "refund_status": "refund",
    "return_status": "return_exchange",
    "withdraw_after_sale": "return_exchange",
    "refund": "refund",
    "return": "return_exchange",
    "cancel": "cancel_order",
    "handoff": "human_handoff",
}
SKILLS = {"return": "return_handling", "refund": "refund", "cancel": "order_cancellation"}
STATUS = {
    "paid": "已付款，未发货",
    "created": "待付款",
    "delivered": "已签收",
    "shipped": "已发货",
    "cancelled": "已取消",
    "refunded": "已退款",
    "refunding": "退款中",
}


def dispatch(state: AgentState, offline: bool) -> dict | None:
    text = state["user_query"]
    task = state.get("task_context", {})
    goals = goals_for(text)
    if (
        (not goals or (len(goals) == 1 and goals[0].kind == "order"))
        and task.get("case_id")
        and re.search(
            "帮我提交|材料|确认稿|未激活|未使用|未拆封|不喜欢|不想要|继续办理|买错|不合适|质量问题|印错",
            text,
        )
    ):
        goals = [Goal("resume", "apply")]
    if re.search("争议|纠纷|投诉", text) and task.get("source") != "none" and not goals:
        goals = [Goal("order")]
    if not goals:
        if re.fullmatch(r"(你好|您好|hello|hi)[!！。\s]*", text, re.I):
            return {
                "strategy": RetrievalStrategy.DIRECT,
                "query_complexity": QueryComplexity.SIMPLE,
                "intent": IntentResult(
                    label=IntentLabel.GREETING, confidence=1, prompt_version="direct-v1"
                ),
                "final_answer": "你好，我可以帮你查看商品政策、订单、物流和售后问题。",
                "loop_stop_reason": "greeting",
            }
        return None
    goal = goals[0]
    if len(goals) == 1 and goal.kind != "handoff":
        if goal.mode == "consult" and (
            "政策" in text or "规则" in text or task.get("source") == "none"
        ):
            return None
        if goal.kind in {"order", "logistics"} and not re.search("争议|纠纷|投诉", text):
            if task.get("source") == "none" or re.search("政策|规则|运费|发票|保修", text):
                return None
            if not offline and (
                goal.kind == "logistics"
                and "订单" in text
                or goal.kind == "order"
                and not re.fullmatch(r"(?:查询?|看下)(?:一下)?(?:订单)?\s*ORD\d+", text, re.I)
            ):
                return None
        if (
            goal.kind == "cancel"
            and goal.mode == "apply"
            and not offline
            and not re.search(CONDITIONAL, text)
            and task.get("verified")
            and task.get("source") == "reference"
        ):
            return None
    task["goals"] = [vars(g) for g in goals]
    return {
        "workflow": True,
        "strategy": RetrievalStrategy.AGENT,
        "query_complexity": QueryComplexity.TOOL_REQUIRED,
        "intent": IntentResult(
            label=IntentLabel(LABEL.get(goal.kind, "return_exchange")),
            confidence=1,
            prompt_version="order-v1",
        ),
        "loop_stop_reason": "business_rules",
    }


async def retire_cards(
    db: AsyncSession,
    user: str,
    session: str,
    status: str,
    *,
    order_id: str | None = None,
    tool: str | None = None,
) -> int:
    stmt = select(PendingActionRow).where(
        PendingActionRow.user_id == user,
        PendingActionRow.session_id == session,
        PendingActionRow.status == "pending",
    )
    if tool:
        stmt = stmt.where(PendingActionRow.tool_name == tool)
    if order_id:
        stmt = stmt.where(
            PendingActionRow.case_id.in_(
                select(CaseRow.case_id).where(CaseRow.order_id == order_id)
            )
        )
    cards = list(await db.scalars(stmt.with_for_update()))
    for card in cards:
        card.status = status
        if card.case_id:
            old = await db.get(CaseRow, card.case_id, with_for_update=True)
            if old and old.stage == "pending" and old.version == card.case_version:
                old.stage = status
                old.version += 1
    await db.flush()
    return len(cards)


async def process(
    db: AsyncSession, state: AgentState, response: ChatResponse, registry, limit: int
) -> CaseRow | None:
    text = state["user_query"]
    uid, sid = state["user_id"], state["session_id"]
    task = state["task_context"]
    goals = [Goal(**g) for g in task["goals"]]
    order_id = task.get("active_order_id") if task.get("source") != "none" else None
    response.pending_action = None
    response.citations = []
    messages = []
    outcomes: list[dict[str, Any]] = []

    checked = time.perf_counter()

    def add(
        goal: Goal, status: str, msg: str, missing: str | None = None, receipt: dict | None = None
    ) -> None:
        nonlocal checked
        elapsed = (time.perf_counter() - checked) * 1000
        checked = time.perf_counter()
        source = {
            "logistics": "track_shipment",
            "refund_status": "get_refund_status",
            "return_status": "returns",
            "handoff": "handoff_tickets",
            "order": "orders",
        }.get(goal.kind, "eligibility")
        outcomes.append(
            {
                "goal": goal.kind,
                "source": source if status not in {"excluded", "skipped"} else "task",
                "latency_ms": round(elapsed, 3),
                "status": status,
                "order_id": order_id,
                "next": missing,
                "receipt": receipt,
                "detail": msg,
                "checked_at": utcnow().isoformat(),
            }
        )
        messages.append(msg)
        if receipt:
            response.receipt = receipt

    order = None
    if uid == "anonymous":
        response.answer = "请登录后办理个人业务。"
        response.outcomes = [
            {"goal": g.kind, "status": "needs_information", "next": "login"} for g in goals
        ]
        return None
    if goals and goals[0].kind == "revoke":
        count = await retire_cards(db, uid, sid, "revoked", order_id=order_id)
        response.answer = (
            "已撤销待确认操作。" if count else "没有可撤销的待确认操作，请查看已有申请进度。"
        )
        response.outcomes = [{"goal": "revoke", "status": "revoked" if count else "not_pending"}]
        task.update(stage="revoked" if count else "not_pending", missing=None)
        return None
    if order_id:
        try:
            order = await lock_order(db, order_id, uid)
            task["verified"] = True
        except InvalidRequestError:
            task.clear()
            task.update(stage="needs_information", missing="order_id")
            response.answer = "订单不可用，请核对订单号。"
            response.outcomes = [
                {"goal": g.kind, "status": "needs_information", "next": "order_id"} for g in goals
            ]
            return None
    # Lock all cards before touching their cases, just as revoke/confirm do.
    if any(g.mode in {"apply", "excluded"} for g in goals):
        await db.execute(
            select(PendingActionRow.action_id)
            .where(
                PendingActionRow.user_id == uid,
                PendingActionRow.session_id == sid,
                PendingActionRow.status == "pending",
            )
            .with_for_update()
        )
    case = (
        await db.get(CaseRow, task["case_id"], with_for_update=True)
        if task.get("case_id")
        else None
    )
    if case and (case.user_id != uid or case.session_id != sid or case.order_id != order_id):
        case = None
    urgent = bool(
        re.search("盗用|盗刷|被盗|非本人|投诉.{0,10}(?:没解决|未解决|未闭环)", text)
        or order
        and order.total_cents >= 200000
        and re.search("争议|纠纷|投诉", text)
    )
    if urgent or any(g.kind == "handoff" for g in goals):
        ticket = await register(
            db, uid, sid, order, case, "需人工复核" if urgent else "用户请求人工服务"
        )
        response.case_id = ticket.case_id
        task.update(stage="handoff", case_id=ticket.case_id, missing=None)
        label = "已由坐席接手" if ticket.status == "claimed" else "已登记，等待坐席领取"
        add(
            Goal("handoff"),
            ticket.status,
            f"人工工单 {ticket.ticket_id} {label}。",
            receipt={"ticket_id": ticket.ticket_id, "status": ticket.status},
        )
        for g in goals:
            if g.kind != "handoff":
                add(g, "deferred", "该事项交由人工处理，未自动执行。")
        goals = []
    writes = [g for g in goals if g.mode == "apply"]
    for goal in goals:
        kind = goal.kind
        if goal.mode == "excluded":
            if order:
                await retire_cards(db, uid, sid, "revoked", order_id=order_id, tool=WRITES[kind])
            add(
                goal,
                "excluded",
                f"未执行{ {'refund':'退款','return':'退货','cancel':'取消订单'}[kind] }。",
            )
            continue
        if order is None:
            add(goal, "needs_information", "请提供要办理的订单号。", "order_id")
            continue
        if kind == "withdraw_after_sale":
            add(
                goal,
                "needs_information",
                "撤回售后申请不会取消订单。待确认的操作请在原卡上撤销，已提交的申请请提供申请号并联系人工复核。",
                "application_id",
            )
            continue
        if kind == "resume":
            if (
                not case
                or case.stage != "needs_information"
                or re.search("别提交|不要|不申请|不提交|不想退|先不|能否|可以|能不能|[吗？?]", text)
            ):
                add(goal, "needs_information", "请说明要提交哪项售后申请。", "goal")
                continue
            kind = case.goal
            goal = Goal(kind, "apply")
        shipped = bool(order.shipped_at or order.status in {"delivered", "shipped"})
        if goal.when != "always" and (goal.when == "shipped") != shipped:
            add(goal, "skipped", "已发货，不执行取消。" if shipped else "尚未发货，无需查物流。")
            continue
        if state.get("step_count", 0) >= limit and kind in {
            "logistics",
            "refund_status",
            "return_status",
        }:
            add(goal, "incomplete", "已达到本轮查询上限，未核实该项。", "retry")
            continue
        if kind in {"logistics", "refund_status", "return_status"}:
            state["step_count"] = state.get("step_count", 0) + 1
        if kind in {"order", "logistics"}:
            detail = f"订单 {order_id} {STATUS.get(order.status,'状态待核实')}。"
            if kind == "logistics":
                try:
                    tracking = await registry.get("track_shipment").run(
                        {"order_id": order.order_id},
                        ToolContext(user_id=uid, session_id=sid, trace_id=state["trace_id"]),
                    )
                    state.setdefault("tool_results", []).append(tracking)
                    if not tracking.success or tracking.output.get("order_id") != order.order_id:
                        raise InvalidRequestError("物流查询失败")
                except AppError:
                    add(goal, "incomplete", detail + "暂时没查到后续物流轨迹。", "retry")
                    continue
                events = tracking.output.get("events", [])
                if events:
                    detail += {
                        "warehouse": "等待出库。",
                        "in_transit": "运输中。",
                        "delivered": "已签收。",
                    }.get(events[-1]["status"], "")
                detail += (
                    f"物流单号 {order.tracking_no}。" if order.tracking_no else "暂无物流单号。"
                )
            add(
                goal,
                "completed",
                detail,
                receipt={
                    "order_id": order_id,
                    "status": order.status,
                    "tracking_no": order.tracking_no,
                },
            )
            continue
        if kind == "return_status":
            rows = list(
                await db.scalars(
                    select(ReturnRow)
                    .where(ReturnRow.order_id == order.order_id)
                    .order_by(ReturnRow.created_at.desc())
                    .limit(5)
                )
            )
            add(
                goal,
                "completed",
                "、".join(f"退货单 {r.return_id}，状态 {r.status}" for r in rows)
                or "尚无退货申请记录。",
                receipt={"returns": [r.return_id for r in rows]},
            )
            continue
        if kind == "refund_status":
            try:
                result = await registry.get("get_refund_status").run(
                    {"order_id": order.order_id},
                    ToolContext(user_id=uid, session_id=sid, trace_id=state["trace_id"]),
                )
                state.setdefault("tool_results", []).append(result)
                if (
                    not result.success
                    or result.output.get("order_id") != order_id
                    or "refunds" not in result.output
                ):
                    raise InvalidRequestError("未取得记录")
            except AppError:
                add(goal, "incomplete", "没查到这笔退款的进度，请稍后重试。", "retry")
                continue
            rows = result.output["refunds"]
            add(
                goal,
                "completed",
                "、".join(f"退款单 {r['refund_id']}，状态 {r['status']}" for r in rows)
                or "尚无退款记录。",
                receipt={"refunds": [r["refund_id"] for r in rows]},
            )
            continue
        if goal.mode == "apply" and case and case.stage == "pending":
            await retire_cards(db, uid, sid, "superseded")
        if (
            goal.mode == "apply"
            and kind in {"refund", "return"}
            and re.search(
                r"部分|其中|只退一|退一半|半价|[￥¥]|\d|[零一二两三四五六七八九十百千万]+(?:元|块|件|个|份)|退(?:款)?[零一二两三四五六七八九十百千万]+",
                ORDER.sub("", SKU.sub("", text)),
            )
        ):
            add(goal, "blocked", "部分售后需核对明细及金额，请转人工。")
            continue
        if (
            goal.mode == "apply"
            and task.get("active_sku")
            and task["active_sku"] not in {i.sku for i in order.items}
        ):
            add(goal, "needs_information", "该商品与所选订单不一致，请核对订单号及商品。", "item")
            continue
        if goal.mode == "apply" and len(text) > 200:
            add(goal, "needs_information", "请简要说明本次申请的订单及原因。", "reason")
            continue
        if goal.mode == "apply" and (
            len(writes) > 1
            or re.search(CONDITIONAL, text)
            and (
                goal.when == "always"
                or re.search("除非|金额|超过|价格|明天|今天|小时|且|并且|或者", text)
            )
        ):
            add(
                goal,
                "needs_information",
                "存在多个操作或未核实的条件，请单独说明本次要办理的事项。",
                "condition",
            )
            continue
        prior = case if case and case.goal == kind and case.stage == "needs_information" else None
        reason = prior.reason if prior else ""
        if re.search(
            QUALITY
            + "|"
            + NO_REASON
            + "|未拆封|未使用|已激活|已洗|已使用|未开封|部分|只退一|退[0-9]+元",
            text,
        ):
            reason = (reason + " " + text).strip()[:200]
        if not reason and kind == "refund":
            reason = "用户申请整单退款"
        if kind == "return" and re.search("不想退|不要提交|先别提交|不提交|不办了", text):
            add(goal, "excluded", "未提交退货申请。")
            continue
        skill = skill_by_name(SKILLS[kind]) or {}
        if skill.get("policy_check") != kind or "checking" not in skill.get("stages", []):
            raise InvalidRequestError("未找到可用的售后规则，未创建操作。")
        decision = await check(db, order, kind, reason, prior)
        if goal.mode == "consult" or decision.status in {"blocked", "existing"}:
            add(
                goal,
                decision.status,
                decision.message
                + (
                    str(decision.receipt.get("refund_id") or decision.receipt.get("return_id"))
                    if decision.receipt
                    else ""
                ),
                decision.missing,
                decision.receipt,
            )
            continue
        case = prior or await open_case(db, uid, sid, kind, order)
        if prior and reason != case.reason:
            case.proof_ref, case.proof_at = None, None
            case.version += 1
        case.reason = reason
        response.case_id = case.case_id
        task.update(case_id=case.case_id, missing=decision.missing)
        if decision.status == "needs_information":
            case.stage = "needs_information"
            add(goal, decision.status, decision.message, decision.missing)
            continue
        name = skill.get("action")
        args = {"order_id": order.order_id}
        if kind != "cancel":
            args["reason"] = reason
        if (
            name != WRITES[kind]
            or name not in skill["tools"]
            or not all(args.get(k) for k in skill["required"])
        ):
            raise InvalidRequestError("技能配置不完整，未创建操作。")
        await retire_cards(db, uid, sid, "superseded")

        version = state.get("knowledge_version")
        case.rule_version = f"{RULE}@{version}" if version else RULE
        case.stage = "pending"
        case.version += 1
        description = {"return": "提交退货审核", "cancel": "取消订单", "refund": "提交退款申请"}[
            kind
        ]
        label = f"{order.order_id} · {description}。{decision.message}"
        if kind == "refund":
            label += f" 原因：{reason}。仅提交审核，不代表已到账。"
        if kind == "return":
            label += f" {order.items[0].name} × 1，{reason}。"
        response.pending_action = ActionProposal(
            action_id=new_id("act_"),
            tool_name=name,
            arguments=args,
            risk=registry.get(name).risk,
            summary=label,
        )
        add(goal, "pending", label + "请确认后再提交。", "confirmation")
    response.outcomes = outcomes
    response.answer = "\n".join(messages)
    if response.pending_action:
        task["stage"] = "pending"
    elif outcomes and not response.case_id:
        task["stage"] = outcomes[0]["status"]
    elif case and case.stage == "needs_information":
        task["stage"] = case.stage
    state["loop_stop_reason"] = task.get("stage", "business_rules")
    return case


def verify_results(state: AgentState, response: ChatResponse) -> list[dict]:
    """Fallback knowledge is not proof of business completion."""
    task = state.get("task_context", {})
    goals = task.get("goals") or []
    required = {
        "logistics": "track_shipment",
        "order": "get_order",
        "refund_status": "get_refund_status",
    }
    results = state.get("tool_results", [])
    outcomes = []
    for goal in goals:
        tool = required.get(goal["kind"])
        if not tool or task.get("source") == "none":
            continue
        oid = task.get("active_order_id")
        match = next(
            (
                r
                for r in results
                if r.name == tool
                and r.success
                and r.output.get("order_id") == oid
                and not r.output.get("fallback_from")
            ),
            None,
        )
        if not match:
            response.answer = {
                "logistics": "暂时没查到该订单的物流轨迹。",
                "order": "暂时没查到订单状态。",
                "refund_status": "没查到这笔退款的进度。",
            }[goal["kind"]]
            response.citations = []
        outcomes.append(
            {
                "goal": goal["kind"],
                "order_id": oid,
                "source": tool,
                "status": "completed" if match else "incomplete",
                "checked_at": utcnow().isoformat(),
            }
        )
    if not outcomes and all(not r.success or r.output.get("fallback_from") for r in results):
        outcomes.append({"goal": "query", "status": "incomplete", "next": "retry"})
    return outcomes
