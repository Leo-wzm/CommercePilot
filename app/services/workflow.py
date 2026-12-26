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
from app.core.items import conflicting_item, families, needs_cancel_scope
from app.core.merchandise import merchandise_text
from app.core.refund_scope import conflicting_effect, whole_refund
from app.core.request_intent import line_read_order
from app.core.return_scope import (
    SCOPE,
    ReturnSlice,
    disputed_proof,
    from_case,
    parse_return,
    validated_line,
)
from app.core.statement import item_count_question
from app.core.task import (
    AFTER_SALE_QUESTION,
    CONDITIONAL,
    ORDER,
    REDUCE_SCOPE,
    SKU,
    WRITES,
    Goal,
    goals_for,
    orders_in,
)
from app.core.time import utcnow
from app.memory.focus import missing_order_slot
from app.repositories.models import CaseRow, PendingActionRow, ReturnRow
from app.repositories.order_repository import OrderRepository
from app.schemas.agent import IntentResult
from app.schemas.chat import ActionProposal, ChatResponse
from app.schemas.order import Order
from app.services import catalogue, operations, order_facts
from app.services.cases import open_case, register, resumable
from app.services.eligibility import (
    CORRECT,
    RULE,
    changes_facts,
    check,
    fingerprint,
    lock_order,
    policy_current,
    state_facts,
)
from app.services.speech_review import safe_values
from app.skills.loader import skill_by_name
from app.tools.base import ToolContext
from app.tools.permissions import assert_permitted

LABEL = {
    "revoke": "cancel_order",
    "product": "product_consult",
    "recommendation": "recommendation",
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
# These branches finish on local business records alone. New actions,
# resumes and eligibility checks require a pinned policy version.
_LOCAL_ONLY = {
    "order",
    "recommendation",
    "product",
    "logistics",
    "refund_status",
    "return_status",
    "handoff",
    "revoke",
    "withdraw_after_sale",
}


def needs_policy(plan: dict | None) -> bool:
    if not plan:
        return True
    if plan.get("loop_stop_reason") == "greeting":
        return False
    goals = plan.get("task_context", {}).get("goals") or []
    return not goals or any(g["kind"] not in _LOCAL_ONLY and g["mode"] != "excluded" for g in goals)


def dispatch(state: AgentState, offline: bool) -> dict | None:
    text = state["user_query"]
    task = state.get("task_context", {})
    if task.get("subject_use") == "followup" or task.get("policy_only"):
        return None
    goals = goals_for(text)
    if (task.get("review_fact") and task.get("case_id")) or (
        disputed_proof(text) and all(g.kind in {"order", "return"} for g in goals)
    ):
        goals = [Goal("review_fact", "amend")]
    elif (
        task.get("verified")
        and task.get("source") == "explicit"
        and task.get("supplied_goal") in ("cancel", "refund")
    ):
        goals = [Goal(task["supplied_goal"], "apply")]
    elif task.get("retract"):
        goals = [Goal("revoke")]
    elif (
        task.get("source") in {"explicit", "reference"}
        and REDUCE_SCOPE.search(text)
        and not item_count_question(text)
        and not AFTER_SALE_QUESTION.search(text)
        and all(g.kind == "order" for g in goals)
    ):
        goals = [Goal("refund", "apply")]
    elif task.get("source") == "case":
        goals = [Goal("resume", "apply")]
    elif task.get("goals") and task["goals"][0]["kind"] in {"product", "recommendation"}:
        goals = [Goal(task["goals"][0]["kind"])]
    if (
        (not goals or (len(goals) == 1 and goals[0].kind == "order"))
        and task.get("case_id")
        and (
            re.search(
                "帮我提交|确认稿|未激活|未使用|未拆封|不喜欢|不想要|继续办理|买错|不合适|质量问题|印错",
                merchandise_text(text),
            )
            or changes_facts(text)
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
                # Keep item lists local even when the general order fast path is off.
                and not line_read_order(text)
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
    if (
        len(goals) == 1
        and goal.kind in {"order", "logistics", "refund_status"}
        and goal.mode == "read"
        and goal.when == "always"
        and task.get("verified")
    ):
        # Distinct reads keep distinct evidence and receipts on the same order.
        questions = order_facts.split_reads(text)
        if goal.kind in questions:
            goals = [Goal(kind) for kind in questions]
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
    across_sessions: bool = False,
) -> int:
    stmt = select(PendingActionRow).where(
        PendingActionRow.user_id == user,
        PendingActionRow.status == "pending",
    )
    if not across_sessions:
        stmt = stmt.where(PendingActionRow.session_id == session)
    elif not order_id:
        raise InvalidRequestError("跨会话撤销需要已核实的订单。")
    if tool:
        stmt = stmt.where(PendingActionRow.tool_name == tool)
    if order_id:
        stmt = stmt.where(
            PendingActionRow.case_id.in_(
                select(CaseRow.case_id).where(CaseRow.order_id == order_id)
            )
        )
    cards = list(await db.scalars(stmt.order_by(PendingActionRow.action_id).with_for_update()))
    for card in cards:
        card.status = status
        if card.case_id:
            old = await db.get(CaseRow, card.case_id, with_for_update=True)
            if old and old.stage == "pending" and old.version == card.case_version:
                old.stage = status
                old.version += 1
    await db.flush()
    return len(cards)


async def product_lookup(state: AgentState, response: ChatResponse, registry, limit: int) -> None:
    """Fetch live catalogue values and render them without a second model call."""
    sku = state["task_context"]["active_sku"]
    query = state["user_query"]
    inventory_only = re.search(
        "库存|现货|有货|几件|多少件|卖完|剩余|还有吗", query
    ) and not re.search("价格|售价|多少元|多少钱|现价|卖多少|规格", query)
    name = "check_inventory" if inventory_only else "get_product_detail"
    skill = skill_by_name("product_recommend") or {}
    event = {"goal": "product", "source": name, "status": "incomplete"}
    response.outcomes = [event]
    response.answer = "暂未查到这件商品，请核对商品编号或稍后重试。"
    state["loop_stop_reason"] = "missing_product"
    if name not in skill.get("tools", []) or state.get("step_count", 0) >= limit:
        return
    state["step_count"] = state.get("step_count", 0) + 1
    try:
        tool = registry.get(name)
        assert_permitted(tool, confirmed=False)
        result = await tool.run(
            {"sku": sku},
            ToolContext(
                user_id=state["user_id"], session_id=state["session_id"], trace_id=state["trace_id"]
            ),
        )
    except AppError:
        return
    state.setdefault("tool_results", []).append(result)
    data = result.output
    if not result.success or data.get("sku") != sku or type(data.get("inventory")) is not int:
        return
    stock = data["inventory"]
    availability = f"库存 {stock} 件" if stock > 0 else "暂无库存"
    if inventory_only:
        response.answer = f"{sku} 当前{availability}。"
    elif type(data.get("price_cents")) is int:
        amount = catalogue.price(data["price_cents"], data.get("tags") or [])
        if amount is None:
            return
        response.answer = f"{data.get('name','')}（{sku}）售价 {amount}，{availability}。"
    else:
        return
    event["status"] = "completed"
    state["loop_stop_reason"] = "product_checked"


def needs_amount_review(text: str, cents: int) -> bool:
    """Only exempt one explicit paid-total restatement matching the locked order."""
    clean = ORDER.sub("", SKU.sub("", text))
    for oid in orders_in(text):
        if oid.isdigit() and len(oid) < 12:
            clean = clean.replace(oid, "", 1)
    if re.search(
        r"[壹贰叁肆伍陆柒捌玖拾佰仟萬億圆角毛]|(?:[零〇一二两三四五六七八九十百千万\d]+)\s*分(?:钱|整|不?退|[，。!！]|$)",
        clean,
    ):
        return True
    if REDUCE_SCOPE.search(clean):
        return True
    full = whole_refund(text, ORDER)
    if full and full.amount_cents is not None:
        return full.amount_cents != cents
    if re.search("整单|全额|全退", clean):
        paid = re.search(
            r"实付(?:金额)?(?:为|是)?\s*[￥¥]?\s*(\d{1,10})(?:\.(\d{1,2}))?\s*元", clean
        )
        if not paid and re.search("原路全退|全额退款|整单退款", clean):
            # A bare restatement is safe only for a single exact paid amount
            # adjacent to whole-order intent. Keep every other number visible.
            paid = re.search(
                r"(?:^|这单|本单|订单|那单|这笔)\s*[￥¥]?\s*(\d{1,10})(?:\.(\d{1,2}))?\s*(?:块钱?|元)(?=\s*(?:请|帮我|麻烦)?(?:原路全退|全额退款|整单退款))",
                clean,
            )
        if paid and (int(paid[1]) * 100 + int((paid[2] or "").ljust(2, "0"))) == cents:
            clean = clean[: paid.start()] + clean[paid.end() :]
    return bool(
        re.search(
            r"部分|其中|一半|半价|差价|邮费|运费|快递费|退(?:款|给我|我|回)?(?:几|些|一点|一点点|点|一部分|少量|小额)|[￥¥]|\d|[零一二两三四五六七八九十百千万]+(?:成|折|元|块|件|个|份)|退(?:款)?[零一二两三四五六七八九十百千万]+",
            clean,
        )
    )


def updated_reason(old: str, text: str) -> str:
    cues = state_facts(text)
    if CORRECT.search(merchandise_text(text)):
        return cues
    return " ".join(dict.fromkeys((old + " " + cues).split()))


def close_prior(case: CaseRow) -> None:
    case.proof_ref, case.proof_at = None, None
    case.reason = ""
    case.stage = "superseded"
    case.version += 1


def _case_line(selected: ReturnSlice) -> dict[str, Any]:
    # Session-only comparison data. Never use this as the source of an order line.
    return {"item_id": selected.item_id, "quantity": selected.quantity, "sku": selected.sku}


def _current_return(task: dict, case: CaseRow | None, order: Order) -> ReturnSlice | None:
    """Recheck the locked case and order, allowing one intervening proof attachment."""
    if (
        not case
        or case.case_id != task.get("case_id")
        or case.goal != "return"
        or case.stage != "needs_information"
        or case.order_id != order.order_id
    ):
        return None
    line = from_case(order, case.item_id, case.quantity)
    if line is None:
        return None
    bound = task.get("case_line")
    if bound is not None and bound != _case_line(line):
        return None
    version = task.get("case_version")
    if version is not None and version != case.version:
        # evidence() increments the version while the conversation is idle.
        # A stale pointer alone cannot establish an unchanged target.
        if not (
            type(version) is int
            and case.version == version + 1
            and bound is not None
            and task.get("missing") == "proof"
            and case.proof_ref
            and case.proof_at
        ):
            return None
    return line


def _amendment_matches(
    text: str, order: Order, selected: ReturnSlice, active_sku: str | None
) -> bool:
    """Validate a product statement against the selected line, not the whole basket."""
    if not (state_facts(text) or disputed_proof(text)) or conflicting_item(text, order, active_sku):
        return False
    if active_sku and active_sku.upper() != selected.sku.upper():
        return False
    # Negating a defect leaves the line unchanged. Preserve all negations
    # of an item or a quantity for the stricter return scope check.
    scope = re.sub(r"并非(?=(?:商品)?质量问题|印错)", "不是", text)
    if disputed_proof(text):
        scope = re.sub(r"先别(?=提交|办理|用)", "别", scope)
    if parse_return(scope, order, resume=selected) != selected:
        return False
    if SKU.search(text) or len(order.items) == 1:
        return True
    # A relative product name cannot choose between two lines of the same family.
    mentioned = families(merchandise_text(text))
    candidates = [i for i in order.items if mentioned and mentioned <= families(i.name)]
    return len(candidates) == 1 and candidates[0].item_id == selected.item_id


async def process(
    db: AsyncSession,
    state: AgentState,
    response: ChatResponse,
    registry,
    limit: int,
    *,
    namespace: str | None = None,
) -> CaseRow | None:
    text = state["user_query"]
    uid, sid = state["user_id"], state["session_id"]
    task = state["task_context"]
    goals = [Goal(**g) for g in task["goals"]]
    questions = order_facts.split_reads(text) if len(goals) == 2 else {}
    if set(questions) != {g.kind for g in goals}:
        questions = {}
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
        if goal.kind == "order" and receipt and "aggregate" in receipt and "status" not in receipt:
            source = "order_items"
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
    if goals and goals[0].kind == "recommendation":
        await catalogue.recommend(state, response, registry, limit)
        return None
    if goals and goals[0].kind == "product":
        await product_lookup(state, response, registry, limit)
        return None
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
        if task.get("changed_scope"):
            response.answer += " 部分售后需核对商品及金额，请转人工。"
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
    urgent = bool(
        re.search("盗用|盗刷|被盗|非本人|投诉.{0,10}(?:没解决|未解决|未闭环)", text)
        or order
        and order.total_cents >= 200000
        and re.search("争议|纠纷|投诉", text)
    )
    handover = urgent or any(g.kind == "handoff" for g in goals)
    if handover and order:
        # The locked order serializes all its new proposals. A ticket is an
        # authorization boundary, even after it is resolved in another session.
        await retire_cards(db, uid, sid, "handoff", order_id=order.order_id, across_sessions=True)
    # Lock all cards before touching their cases, just as revoke/confirm do.
    if any(g.mode in {"apply", "excluded", "amend"} for g in goals):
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
    if "speech_facts" in state and (
        not order
        or fingerprint(order, case) != state["speech_facts"]
        or len(goals) != 1
        or goals[0].kind not in {"resume", "refund"}
        or goals[0].mode != "apply"
    ):
        task.clear()
        task.update(source="none", goals=[])
        response.answer = "订单、凭证或服务单已变化，请重新核对后申请。"
        response.outcomes = [{"goal": "review", "status": "stale", "next": "refresh"}]
        return None
    if "selected_case_version" in state and (
        not resumable(case, uid, sid, state["selected_case_version"])
        or not order
        or not _current_return(task, case, order)
    ):
        response.answer = "服务单或商品信息已变化，请刷新服务单进度后再核对。"
        response.outcomes = [{"goal": "resume", "status": "stale", "next": "refresh"}]
        task.clear()
        task.update(source="none", goals=[])
        return None
    if handover:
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
            if order or not orders_in(text):
                revoked = await retire_cards(
                    db, uid, sid, "revoked", order_id=order_id, tool=WRITES[kind]
                )
                if revoked:
                    add(goal, "revoked", "已撤销待确认操作。")
                    task.update(stage="revoked", missing=None)
                    continue
            add(
                goal,
                "excluded",
                f"未执行{ {'refund':'退款','return':'退货','cancel':'取消订单'}[kind] }。",
            )
            continue
        if kind == "withdraw_after_sale":
            revoked = 0
            if not AFTER_SALE_QUESTION.search(text):
                for target, word in (("refund", "退款"), ("return", "退货")):
                    if word in text or "售后" in text:
                        revoked += await retire_cards(
                            db, uid, sid, "revoked", order_id=order_id, tool=WRITES[target]
                        )
            if revoked:
                add(goal, "revoked", "已撤销待确认的售后操作，原订单未取消。")
            else:
                add(
                    goal,
                    "needs_information",
                    "已提交的售后申请请提供申请号并联系人工复核。可在确认卡上撤销尚未提交的操作。",
                    "application_id",
                )
            continue
        if order is None:
            if len(goals) == 1 and goal.mode == "apply" and not state.get("operational_facts"):
                draft = missing_order_slot(text, kind, state.get("task_version", 0))
                if draft:
                    task["awaiting_order"] = draft
                    if draft["operation"] == "refund_scope":
                        add(
                            goal,
                            "needs_information",
                            "请提供订单号，并说明是整单退款还是只退部分商品或费用。",
                            "order_id",
                        )
                        continue
            add(goal, "needs_information", "请提供要办理的订单号。", "order_id")
            continue
        if kind == "review_fact":
            # Parse the scope only to validate the bound line. A correction
            # never prepares a confirmation or submits a return.
            line = _current_return(task, case, order)
            if (
                not case
                or not case.item_id
                or not line
                or not task.get("case_line")
                or not _amendment_matches(text, order, line, task.get("active_sku"))
            ):
                add(goal, "needs_information", "请核对需要补充的服务单和商品。", "item")
                continue
            invalid = disputed_proof(text)
            # "材料发错" disputes the upload, not the delivered product.
            product = text
            if invalid:
                product = "，".join(
                    part for part in re.split("[，,。；;！!]", text) if not disputed_proof(part)
                )
            new = updated_reason(case.reason, product) if state_facts(product) else case.reason
            if new != case.reason or (invalid and case.proof_ref):
                case.reason = new if len(new) <= 200 else ""
                case.proof_ref, case.proof_at = None, None
                case.version += 1
            task.update(
                missing="proof" if not case.proof_ref else None,
                stage="needs_information",
                case_version=case.version,
                case_line=_case_line(line),
            )
            response.case_id = case.case_id
            add(
                goal,
                "needs_information",
                "本次退货不再使用原凭证。请重新提交正确的材料，等待客服核验。"
                if invalid
                else "已核对这笔退货的商品情况。请补充与当前情况一致的说明或凭证，暂未提交申请。"
                if not case.proof_ref
                else "本次说明与已登记情况一致，原凭证仍关联此服务单。暂未提交申请。",
                "proof" if not case.proof_ref else "goal",
            )
            continue
        if kind == "resume":
            if (
                case is None
                or not _current_return(task, case, order)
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
            if kind == "logistics":
                try:
                    tracking = await registry.get("track_shipment").run(
                        {"order_id": order.order_id},
                        ToolContext(user_id=uid, session_id=sid, trace_id=state["trace_id"]),
                    )
                    state.setdefault("tool_results", []).append(tracking)
                    if not order_facts.valid_observation(order, kind, tracking):
                        raise InvalidRequestError("物流明细暂不可核验")
                except AppError:
                    add(goal, "incomplete", "暂时没查到后续物流轨迹。", "retry")
                    continue
            detail, receipt = order_facts.render(order, kind, questions.get(kind, text))
            if receipt.get("aggregate", {}).get("sufficient", True):
                add(goal, "completed", detail, receipt=receipt)
            else:
                add(goal, "needs_information", detail, "item", receipt)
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
                "、".join(
                    f"退货单 {r.return_id}，明细 {r.item_id or '待核对'} × {r.quantity or '待核对'}，状态 {r.status}"
                    for r in rows
                )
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
                refund_rows = await OrderRepository(db).get_refunds(order.order_id)
                if (
                    not result.success
                    or result.output.get("order_id") != order_id
                    or result.name != "get_refund_status"
                    or result.truncated
                    or result.output.get("fallback_from")
                    or result.output.get("refunds")
                    != [
                        {
                            "refund_id": r.refund_id,
                            "status": r.status,
                            "amount_cents": r.amount_cents,
                        }
                        for r in refund_rows
                    ]
                ):
                    raise InvalidRequestError("未取得记录")
            except AppError:
                add(goal, "incomplete", "没查到这笔退款的进度，请稍后重试。", "retry")
                continue
            detail, receipt, status = order_facts.refund_summary(
                result, questions.get(kind, text), order=order, persisted=refund_rows
            )
            add(
                goal,
                status,
                detail,
                None if status == "completed" else "refund_scope",
                receipt or None,
            )
            continue
        if kind == "return" and task.get("case_line") and not _current_return(task, case, order):
            add(goal, "needs_information", "服务单已变更，请重新核对商品和退货申请。", "item")
            continue
        if goal.mode == "apply":
            # A changed request replaces every outstanding quote on this order,
            # including changes that require human review and produce no new card.
            await retire_cards(db, uid, sid, "superseded", order_id=order_id)
        if (
            goal.mode == "apply"
            and kind == "refund"
            and (
                needs_amount_review(text, order.total_cents)
                if "speech_facts" not in state
                else not safe_values(ORDER.sub("", text), order.total_cents)
            )
        ):
            add(goal, "blocked", "部分售后需核对明细及金额，请转人工。")
            continue
        if goal.mode == "apply" and conflicting_item(text, order, task.get("active_sku")):
            add(goal, "needs_information", "该商品与所选订单不一致，请核对订单号及商品。", "item")
            continue
        if (
            goal.mode == "apply"
            and kind == "cancel"
            and needs_cancel_scope(text, order, task.get("active_sku"))
        ):
            add(
                goal,
                "needs_information",
                "目前仅支持整单取消。要保留其他商品，请转人工核对明细。",
                "cancel_scope",
            )
            continue
        if goal.mode == "apply" and len(text) > 200:
            add(goal, "needs_information", "请简要说明本次申请的订单及原因。", "reason")
            continue
        if (
            state.get("operational_facts")
            and operations.conditional(state.get("original_query") or text)
            and kind in SKILLS
            and (
                goal.mode == "apply"
                or re.search(
                    "再取消|才取消|就取消|再退|才(?:考虑|帮我|给我|替我|申请|退|取消)|再申请", text
                )
            )
        ):
            add(
                goal,
                "needs_information",
                "条件仍需核对，本轮未提交操作，请单独说明办理要求。",
                "condition",
            )
            continue
        if goal.mode == "apply" and (
            len(writes) > 1
            or conflicting_effect(text)
            or (
                kind in {"return", "refund"}
                and conflicting_effect(state.get("original_query") or text)
            )
            or re.search("换货|调换|换成别的|改尺码|换尺码|二选一|选一个|任选|还是换", text)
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
        if state.get("policy_unavailable"):
            add(
                goal,
                "incomplete",
                "办理政策暂时无法核实，本轮未创建确认卡。请稍后重新申请或转人工。",
                "retry",
            )
            continue
        version = state.get("knowledge_version")
        if namespace is not None and (
            not version or not await policy_current(db, version, namespace, lock_policy=True)
        ):
            add(
                goal,
                "incomplete",
                "办理政策已更新或无法核实，请重新核对后再申请。本轮未创建确认卡。",
                "retry",
            )
            continue
        # A question may use the verified line and its unchanged evidence, but only an
        # application may edit, replace or retire the open case. Explicit corrections
        # are handled separately by review_fact above.
        related = case if case and case.goal == kind and case.stage == "needs_information" else None
        prior = related if goal.mode == "apply" else None
        selected = None
        if kind == "return":
            resume = (
                from_case(order, related.item_id, related.quantity)
                if related and related.item_id
                else None
            )
            if related and not resume:
                add(goal, "needs_information", SCOPE, "item")
                continue
            selected = parse_return(text, order, resume=resume)
            if not selected:
                if prior and "speech_facts" not in state and changes_facts(text):
                    close_prior(prior)
                add(goal, "needs_information", SCOPE, "item")
                continue
            if "speech_facts" in state and (not prior or selected != resume):
                add(goal, "needs_information", "请从原服务单中核对商品及件数。", "item")
                continue
            if resume and resume != selected:
                # A new line never inherits material linked to another quantity or SKU.
                if prior:
                    close_prior(prior)
                prior = related = None
        previous = prior.reason if prior else ""
        reason = updated_reason(previous, text) if kind != "cancel" else ""
        if goal.mode == "consult" and related:
            if re.search("如果|假如|要是|假设|万一|假定|若是", text):
                # A hypothetical condition is not covered by a real case's proof.
                related = None
            elif not reason:
                reason = related.reason
        if "speech_facts" in state and prior and prior.reason != reason:
            add(goal, "needs_information", "原因与原退货记录不同，需先核对凭证。", "reason")
            continue
        if len(reason) > 200:
            if prior:
                close_prior(prior)
            add(goal, "needs_information", "请重新简述完整退货原因及商品状态。", "reason")
            continue
        if prior and prior.reason != reason:
            prior.proof_ref, prior.proof_at = None, None
            prior.reason = reason
            prior.version += 1
        if not reason and kind == "refund":
            reason = "用户申请整单退款"
        if kind == "return" and re.search("不想退|不要提交|先别提交|不提交|不办了", text):
            add(goal, "excluded", "未提交退货申请。")
            continue
        skill = skill_by_name(SKILLS[kind]) or {}
        if skill.get("policy_check") != kind or "checking" not in skill.get("stages", []):
            raise InvalidRequestError("未找到可用的售后规则，未创建操作。")
        decision = await check(db, order, kind, reason, related, selected=selected)
        if prior and decision.status in {"blocked", "existing"}:
            close_prior(prior)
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
        if selected:
            case.item_id, case.quantity = selected.item_id, selected.quantity
        case.reason = reason
        response.case_id = case.case_id
        task.update(case_id=case.case_id, missing=decision.missing)
        if decision.status == "needs_information":
            case.stage = "needs_information"
            if selected:
                task.update(case_line=_case_line(selected), case_version=case.version)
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
        if kind == "cancel":
            label += f" 将取消整单，共 {sum(i.quantity for i in order.items)} 件。"
        if kind == "refund":
            label += f" 原因：{reason}。仅提交审核，不代表已到账。"
        if kind == "return":
            item = validated_line(order, selected) if selected else None
            if item is None or selected is None:
                raise InvalidRequestError("请重新核对商品和退货件数。")
            label += f" {item.name}（{item.sku}）× {selected.quantity}，{reason}。仅提交退货审核。"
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
    elif case and case.goal == "return" and case.stage == "needs_information":
        # A lookup during an open return does not complete the case.
        task["stage"] = case.stage
    elif outcomes and not response.case_id:
        task["stage"] = outcomes[0]["status"]
    if not case or case.stage != "needs_information" or task.get("case_id") != case.case_id:
        task.pop("case_line", None)
        task.pop("case_version", None)
    state["loop_stop_reason"] = task.get("stage", "business_rules")
    return case
