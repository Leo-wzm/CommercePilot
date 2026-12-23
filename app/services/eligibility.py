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
from app.core.task import WRITES
from app.core.time import utcnow
from app.repositories.models import (
    CaseRow,
    KnowledgeHeadRow,
    OrderRow,
    PendingActionRow,
    ReturnRow,
    TicketRow,
)
from app.repositories.order_repository import OrderRepository
from app.schemas.order import Order

RULE = "return-2024-12-v3.1"
LOCAL = timezone(timedelta(hours=8))
QUALITY = r"印刷错误|印错|与确认稿不符|和确认稿不一样|错发|发错|破损|损坏|坏了|质量问题|严重不符"
NO_REASON = r"无理由|不喜欢|不想要|买错|不合适|拍错|色差|多买"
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
            (i.item_id, i.sku, i.quantity, i.customized, i.unit_price_cents) for i in order.items
        ),
        (case.case_id, case.version, case.rule_version, case.proof_ref, case.reason)
        if case
        else None,
    ]
    return hashlib.sha256(json.dumps(facts).encode()).hexdigest()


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
    if re.search(QUALITY, reason) and not re.search("不是质量问题|没有质量问题|无质量问题", reason):
        if days(order.delivered_at, proof_at or now) > 15:
            return Decision("blocked", "质量问题凭证已超出签收后 15 日的提交期限，可申请人工复核。")
        if (
            not proof_at
            or aware(proof_at) < aware(order.delivered_at)
            or aware(proof_at) > aware(now)
        ):
            return Decision(
                "needs_information",
                "请提供商品问题照片，定制印字问题还需下单时的确认稿，等待客服核验关联。",
                "proof",
            )
        return Decision("eligible", "质量问题材料已关联，可提交退货审核。")
    if any(i.customized for i in order.items):
        return Decision("blocked", "定制商品不适用七天无理由。如与确认稿不符，可提交质量问题凭证。")
    if days(order.delivered_at, now) > 7:
        return Decision("blocked", "已超过签收次日起 7 个自然日的无理由退货期限。")
    if not re.search(NO_REASON, reason):
        return Decision("needs_information", "请说明具体退货原因。", "reason")
    if re.search("已激活|已洗|已开封|已使用|已拆封", reason):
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
    db: AsyncSession, order: Order, kind: str, reason: str, case: CaseRow | None = None
) -> Decision:
    key = ticket_key(order.user_id, order.order_id)
    if await db.scalar(select(TicketRow).where(TicketRow.active_key == key)):
        return Decision("blocked", "该订单已登记人工工单，处理结束前暂停自动办理。")
    refunds = [
        r for r in await OrderRepository(db).get_refunds(order.order_id) if r.status not in INACTIVE
    ]
    returned = await db.scalar(
        select(ReturnRow).where(
            ReturnRow.order_id == order.order_id, ReturnRow.status.not_in(INACTIVE)
        )
    )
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
        if kind == "return":
            return Decision(
                "existing",
                "已有退货记录。",
                receipt={
                    "order_id": order.order_id,
                    "return_id": returned.return_id,
                    "status": returned.status,
                },
            )
        return Decision("blocked", "已有关联退货，请先核实处理进度。")
    if kind == "cancel":
        if order.status not in {"created", "paid"} or order.shipped_at or order.delivered_at:
            return Decision("blocked", "订单已发货或状态不支持取消。")
        return Decision("eligible", "当前可以申请取消。")
    if (
        len(order.items) != 1
        or order.items[0].quantity != 1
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
    if (
        card.status != "pending"
        or card.tool_name != WRITES.get(kind)
        or json.loads(card.arguments_json).get("order_id") != order_id
        or json.loads(card.arguments_json).get("reason", "") != reason
        or card.user_id != order.user_id
        or not card.facts_hash
        or card.facts_hash != fingerprint(order, case)
    ):
        raise InvalidRequestError("订单、材料或政策已更新，请重新核对后申请。")
    if case and (
        case.stage != "pending"
        or case.version != card.case_version
        or case.goal != kind
        or case.order_id != order_id
        or case.rule_version.split("@", 1)[0] != RULE
    ):
        raise InvalidRequestError("服务单状态已变化，请重新办理。")
    if case and "@" in case.rule_version:
        version = case.rule_version.split("@", 1)[1]
        published = await db.scalar(
            select(KnowledgeHeadRow.name)
            .where(KnowledgeHeadRow.version_id == version)
            .with_for_update(read=True)
        )
        if not published:
            raise InvalidRequestError("办理依据已更新，请重新核对政策后申请。")
    decision = await check(db, order, kind, reason, case)
    if decision.status not in {"eligible", "existing"}:
        raise InvalidRequestError(decision.message)
    return order, case, decision.receipt
