"""One decision used by quoting and committing. All amounts are cents."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta, timezone

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError
from app.core.items import families
from app.core.merchandise import merchandise_text
from app.core.return_scope import ReturnSlice, disputed_proof, from_case, validated_line
from app.core.task import WRITES
from app.core.time import utcnow
from app.repositories.models import (
    CaseRow,
    KnowledgeHeadRow,
    KnowledgeVersionRow,
    OrderRow,
    PendingActionRow,
    RefundRow,
    ReturnRow,
    TicketRow,
)
from app.repositories.order_repository import OrderRepository
from app.schemas.order import Order

RULE = "return-2024-12-v4.0"
LOCAL = timezone(timedelta(hours=8))
QUALITY = r"印刷错[误字]|错印|印错|漏印|图案(?:颠倒|倒置)|[与和跟]确认稿不(?:符|一致|一样)|无法开机|开不了机|原厂功能失效|错发|发错|破损|损坏|坏了|质量问题|严重不符"
CONDITION = r"配件|充电线|耳塞套|激活|用过|拆了|已拆|未拆封|未使用|未开封|全新未使用|已(?:经)?(?:激活|洗|使用|拆封|开封|穿着)|吊牌|洗涤|防伪贴|涂层|绑定|配件缺|冷链|加热"
NO_QUALITY = r"(?:不属于|不是|并非|无|没有)(?:商品)?质量问题|[和与]确认稿一致|自己(?:写错|印错|填错)|文案填错|我写错|没(?:有)?(?:质量)?问题|没有印错|没印错|没有错印|并未印错|不是印错|并非印错"
UNSEALED = re.compile(
    r"(?:并非|不是|不算|不属于|不能算|没法保证)(?:全新|未用|未拆封|未开封)|"
    r"(?<!未)(?<!没有)(?<!没)(?:激活|拆封|开封|拆开|用|拆|穿|清洗|洗|使用)(?:过|了)|"
    r"(?:SN|IMEI|序列号)\s*(?:已经|已)?绑定(?:过|了)?|"
    r"已(?:经)?(?:激活|洗|开封|使用|拆封|剪掉吊牌)|吊牌(?:已|已经)?剪|穿着.{0,5}(?:汗渍|褶皱)|"
    r"(?<!未)(?<!没有)(?<!没)绑定(?:了|过)?\s*(?:SN|IMEI|序列号)|(?:SN|IMEI|序列号)(?:已|已经)?绑定|"
    r"防伪贴(?:已|已经|被)?撕|撕(?:掉|毁|开|了)?.{0,3}防伪贴|涂层(?:已经|已|被)?刮|刮(?:掉|开|了)?.{0,5}涂层|"
    r"密封条(?:已经|已|被)?剪开|已加热",
    re.I,
)
NO_REASON = r"无理由|不喜欢|不想要|买错|不合适|拍错|色差|多买|买多"
MISSING_PARTS = re.compile(
    r"(?:没有|不含|找不到|丢了|少了|缺(?:失|了|少)?).{0,5}(?:配件|充电线|耳塞套)|(?:配件|充电线|耳塞套).{0,4}(?:不全|丢了|缺|没有|少了|找不到)"
)
CORRECT = re.compile(
    NO_QUALITY
    + r"|更正|改口|其实|我发现|我确认(?!一下.{0,10}(?:时间|多久|几天|时效|进度|到款))|说错|改为|与之前不符|补充说明|弄错了"
)
CONFLICT = re.compile(r"不是未|没有未|没法保证|不能确定|不确定|并非未")


def state_facts(text: str) -> str:
    """Minimise stored/echoed reasons. Preserve only whitelisted factual cues."""
    text = merchandise_text(text)
    facts = []
    for pattern in (NO_REASON, NO_QUALITY, QUALITY):
        for match in re.finditer(pattern, text):
            if pattern == QUALITY and re.search(NO_QUALITY, text):
                continue
            if pattern == QUALITY and re.search(
                "并非|(?:没|没有|不|不是)$", text[max(0, match.start() - 4) : match.start()]
            ):
                facts.append("不是质量问题")
            else:
                facts.append(match[0])
    if MISSING_PARTS.search(text):
        facts.append("配件缺失")
    if UNSEALED.search(text) or CONFLICT.search(text):
        facts.append("已拆封")
    else:
        for cue in ("全新未使用", "未拆封", "未开封", "未使用", "未激活", "配件齐全"):
            if cue in text:
                facts.append(cue)
    return " ".join(dict.fromkeys(facts))


def current_product_change(text: str) -> bool:
    """A scoped correction or observed condition can invalidate an old attachment."""
    part = merchandise_text(text)
    return bool(
        disputed_proof(text)
        or CORRECT.search(part)
        or UNSEALED.search(part)
        or MISSING_PARTS.search(part)
        or re.search(QUALITY, part)
        or CONFLICT.search(part)
    )


def changes_facts(text: str) -> bool:
    """A statement can change eligibility even when it ends with a question."""
    return bool(
        current_product_change(text)
        or re.search(
            "更换|换成|少退|只退|仅退|只取消|只要退|退错|改退|变更数量|改数量|收回|不算数", text
        )
    )


INACTIVE = {"rejected", "cancelled", "denied", "withdrawn"}


def aware(ts: datetime) -> datetime:
    return ts if ts.tzinfo else ts.replace(tzinfo=UTC)


def days(start: datetime, end: datetime) -> int:
    return (aware(end).astimezone(LOCAL).date() - aware(start).astimezone(LOCAL).date()).days


def ticket_key(user: str, object_id: str) -> str:
    return hashlib.sha256(json.dumps([user, object_id]).encode()).hexdigest()


def fingerprint(order: Order, case: CaseRow | None) -> str:
    facts = [
        RULE,
        order.order_id,
        order.user_id,
        order.status,
        order.total_cents,
        *[
            aware(dt).timestamp() if dt else None
            for dt in (order.paid_at, order.shipped_at, order.delivered_at)
        ],
        sorted(
            (i.item_id, i.sku, i.name.strip(), i.quantity, i.customized, i.unit_price_cents)
            for i in order.items
        ),
        (
            case.case_id,
            case.version,
            case.rule_version,
            case.item_id,
            case.quantity,
            case.proof_ref,
            aware(case.proof_at).timestamp() if case.proof_at else None,
            case.reason,
        )
        if case
        else None,
    ]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


async def consent_snapshot(db: AsyncSession, order: Order, case: CaseRow | None, tool: str) -> str:
    """Bind previously closed applications for this operation and target only.

    Active applications are handled in check(): a duplicate may return an
    existing receipt. A new rejection or withdrawal needs fresh consent.
    """
    base = fingerprint(order, case)
    # Cancellation and full refund affect the entire order; a return is scoped
    # to its selected line. An old row without line metadata has order scope.
    refunds = select(RefundRow.refund_id.label("ref"), RefundRow.status).where(
        RefundRow.order_id == order.order_id, RefundRow.status.in_(INACTIVE)
    )
    returns = select(ReturnRow.return_id.label("ref"), ReturnRow.status).where(
        ReturnRow.order_id == order.order_id, ReturnRow.status.in_(INACTIVE)
    )
    if tool == WRITES["return"]:
        item_id = (
            case.item_id if case else order.items[0].item_id if len(order.items) == 1 else None
        )
        returns = returns.where((ReturnRow.item_id == item_id) | ReturnRow.item_id.is_(None))
        refunds = refunds.where(
            (RefundRow.item_id == item_id)
            | RefundRow.item_id.is_(None)
            | (RefundRow.amount_cents >= order.total_cents)
        )
    prior = await db.execute(refunds.union_all(returns))
    closed = sorted((key, status) for key, status in prior)
    if not closed:
        return base
    return hashlib.sha256(json.dumps([base, closed]).encode()).hexdigest()


@dataclass(frozen=True)
class Decision:
    status: str
    message: str
    missing: str | None = None
    receipt: dict | None = None


def return_rule(order: Order, reason: str, proof_at: datetime | None, now: datetime) -> Decision:
    if (
        order.status != "delivered"
        or not order.delivered_at
        or aware(order.delivered_at) > aware(now)
    ):
        return Decision("blocked", "尚无有效签收记录，暂不能提交退货。")
    kinds = families(" ".join(i.name for i in order.items))
    digital = bool(kinds & {"audio", "phone", "laptop", "tablet"})
    if digital and MISSING_PARTS.search(reason):
        return Decision("blocked", "配件不全，需人工核对扣减金额。")
    if re.search(QUALITY, reason) and not re.search(NO_QUALITY, reason):
        if "food" in kinds:
            return Decision("blocked", "食品售后需核对冷链交接与凭证，请转人工复核。")
        if days(order.delivered_at, proof_at or now) > 15:
            return Decision("blocked", "质量问题凭证已超出签收后 15 日的提交期限，可申请人工复核。")
        if (
            not proof_at
            or aware(proof_at) < aware(order.delivered_at)
            or aware(proof_at) > aware(now)
        ):
            return Decision(
                "needs_information",
                (
                    "请提供故障视频，等待客服核验关联。"
                    if digital
                    else "请提供商品问题照片和下单时的确认稿，等待客服核验关联。"
                    if any(i.customized for i in order.items)
                    else "请提供商品问题照片，等待客服核验关联。"
                ),
                "proof",
            )
        return Decision("eligible", "质量问题材料已关联，可提交退货审核。")
    if any(i.customized for i in order.items):
        return Decision("blocked", "定制商品不适用七天无理由。如与确认稿不符，可提交质量问题凭证。")
    if "food" in kinds:
        # Demo order lines do not contain a trusted cold-chain flag.
        return Decision("blocked", "食品需区分冷链与常温，核对签收时间和包装状态，请转人工复核。")
    if days(order.delivered_at, now) > 7:
        return Decision("blocked", "已超过签收次日起 7 个自然日的无理由退货期限。")
    if not re.search(NO_REASON, reason):
        return Decision("needs_information", "请说明具体退货原因。", "reason")
    if UNSEALED.search(reason):
        return Decision("blocked", "商品状态可能影响二次销售，请申请人工复核。")
    if not re.search("未拆封|未开封|全新未使用", reason):
        return Decision(
            "needs_information", "请说明是否未拆封、未使用且不影响二次销售。", "condition"
        )
    return Decision("eligible", "可提交无理由退货审核。")


async def lock_order(db: AsyncSession, order_id: str, user: str | None = None) -> Order:
    row = await db.scalar(
        select(OrderRow)
        .where(OrderRow.order_id == order_id)
        .with_for_update()
        .execution_options(populate_existing=True)
    )
    if not row or user and row.user_id != user:
        raise InvalidRequestError("订单不可用，请核对订单号。")
    return await OrderRepository(db).get_visible_order(order_id, row.user_id)


async def check(
    db: AsyncSession,
    order: Order,
    kind: str,
    reason: str,
    case: CaseRow | None = None,
    *,
    selected: ReturnSlice | None = None,
) -> Decision:
    key = ticket_key(order.user_id, order.order_id)
    if await db.scalar(select(TicketRow).where(TicketRow.active_key == key)):
        return Decision("blocked", "该订单已登记人工工单，处理结束前暂停自动办理。")
    refunds = [
        r for r in await OrderRepository(db).get_refunds(order.order_id) if r.status not in INACTIVE
    ]
    returns = select(ReturnRow).where(
        ReturnRow.order_id == order.order_id, ReturnRow.status.not_in(INACTIVE)
    )
    if kind == "return":
        selected = selected or from_case(
            order, case.item_id if case else None, case.quantity if case else None
        )
        if selected is None or (line := validated_line(order, selected)) is None:
            return Decision("needs_information", "请指定一个明确的商品编号和件数。", "item")
        # The full order remains locked, while the selected line determines eligibility.
        # Legacy returns without line metadata block the entire order for manual review.
        returns = returns.where(
            (ReturnRow.item_id == selected.item_id) | ReturnRow.item_id.is_(None)
        )
        order = order.model_copy(update={"items": [line]})
    returned = await db.scalar(returns)
    if refunds:
        rf = refunds[0]
        if kind == "refund" and len(refunds) == 1 and rf.amount_cents == order.total_cents:
            return Decision(
                "existing",
                "已有关联退款记录，无需重复申请。",
                receipt={
                    "order_id": order.order_id,
                    "refund_id": rf.refund_id,
                    "amount_cents": rf.amount_cents,
                    "status": rf.status,
                },
            )
        return Decision("blocked", "已有退款或部分额度被占用，暂停自动办理，请人工核实剩余额度。")
    if returned:
        if kind == "return" and selected:
            if returned.item_id != selected.item_id or returned.quantity != selected.quantity:
                return Decision("blocked", "该商品已有申请，变更件数需人工核对。")
            return Decision(
                "existing",
                "该商品已有退货记录。",
                receipt={
                    "order_id": order.order_id,
                    "return_id": returned.return_id,
                    "item_id": returned.item_id,
                    "quantity": returned.quantity,
                    "sku": selected.sku,
                    "status": returned.status,
                },
            )
        return Decision("blocked", "已有关联退货，请先核实处理进度。")
    if kind == "cancel":
        if order.status not in {"created", "paid"} or order.shipped_at or order.delivered_at:
            return Decision("blocked", "订单已发货或状态不支持取消。")
        return Decision("eligible", "当前可以申请取消。")
    if (
        kind == "refund"
        and (len(order.items) != 1 or order.items[0].quantity != 1)
        or re.search("部分|只退一|其中|退[0-9]+元", reason)
    ):
        return Decision("blocked", "多件或部分售后需核对商品和金额，请转人工。")
    if kind == "refund":
        if (
            order.status != "paid"
            or order.total_cents <= 0
            or not order.paid_at
            or order.shipped_at
            or order.delivered_at
        ):
            return Decision(
                "blocked", "自动全额退款仅支持已付款且未发货订单，其余情况请转人工复核。"
            )
        return Decision("eligible", f"本次可申请全额退款 {order.total_cents/100:.2f} 元。")
    if kind != "return":
        raise InvalidRequestError("未知办理事项。")
    return return_rule(
        order,
        reason,
        case.proof_at if case and case.proof_ref and case.reason == reason else None,
        utcnow(),
    )


async def authorize(
    db: AsyncSession, order_id: str, kind: str, reason: str, action_id: str | None
) -> tuple[Order, CaseRow | None, dict | None]:
    order = await lock_order(db, order_id)
    card = await db.get(PendingActionRow, action_id) if action_id else None
    if (
        not card
        or db.info.get("executing_action") != (action_id, card.user_id, card.session_id)
        or aware(card.expires_at) <= utcnow()
    ):
        raise InvalidRequestError("确认记录不可用。")
    case = (
        await db.get(CaseRow, card.case_id, with_for_update=True) if card and card.case_id else None
    )
    decision = await review(
        db,
        card,
        order,
        case,
        kind,
        reason,
        namespace=db.info.get("knowledge_namespace"),
        lock_policy=True,
    )
    return order, case, decision.receipt


async def policy_current(
    db: AsyncSession, version: str, namespace: str | None, *, lock_policy: bool = False
) -> bool:
    """Verify the active, nonempty publication at proposal and confirmation."""
    stmt = (
        select(KnowledgeHeadRow.name)
        .join(KnowledgeVersionRow, KnowledgeHeadRow.version_id == KnowledgeVersionRow.version_id)
        .where(
            KnowledgeHeadRow.name == namespace,
            KnowledgeHeadRow.version_id == version,
            KnowledgeVersionRow.namespace == KnowledgeHeadRow.name,
            KnowledgeVersionRow.published.is_(True),
            KnowledgeVersionRow.chunk_count > 0,
        )
    )
    if lock_policy:
        stmt = stmt.with_for_update(read=True)
    return bool(await db.scalar(stmt))


async def review(
    db: AsyncSession,
    card: PendingActionRow,
    order: Order,
    case: CaseRow | None,
    kind: str,
    reason: str,
    *,
    namespace: str | None,
    lock_policy: bool = False,
) -> Decision:
    """Check the presented facts. Only the execution path authorizes a business write."""
    order_id = order.order_id
    if (
        card.status != "pending"
        or aware(card.expires_at) <= utcnow()
        or (card.case_id is not None and (case is None or case.case_id != card.case_id))
        or card.tool_name != WRITES.get(kind)
        or json.loads(card.arguments_json).get("order_id") != order_id
        or json.loads(card.arguments_json).get("reason", "") != reason
        or card.user_id != order.user_id
        or not card.facts_hash
        or card.facts_hash != await consent_snapshot(db, order, case, card.tool_name)
    ):
        raise InvalidRequestError("订单、材料或政策已更新，请重新核对后申请。")
    if case and (
        case.stage != "pending"
        or case.version != card.case_version
        or case.user_id != card.user_id
        or case.session_id != card.session_id
        or (kind == "return" and (case.item_id is None or case.quantity is None))
        or case.goal != kind
        or case.order_id != order_id
        or case.rule_version.split("@", 1)[0] != RULE
    ):
        raise InvalidRequestError("服务单状态已变化，请重新办理。")
    if case and "@" in case.rule_version:
        version = case.rule_version.split("@", 1)[1]
        if not await policy_current(db, version, namespace, lock_policy=lock_policy):
            raise InvalidRequestError("办理依据已更新，请重新核对政策后申请。")
    decision = await check(db, order, kind, reason, case)
    if decision.status not in {"eligible", "existing"}:
        raise InvalidRequestError(decision.message)
    return decision
