"""Persisted confirmations. All database effects of one action share a short UoW."""

from __future__ import annotations

import asyncio
import hashlib
import json
import weakref
from contextlib import asynccontextmanager
from datetime import UTC, timedelta

from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.config.settings import Settings
from app.core.exceptions import AppError, InvalidRequestError
from app.core.request_scope import begin_local_write, request_session
from app.core.task import WRITES
from app.core.time import utcnow
from app.repositories.idempotency import IdempotencyRepository
from app.repositories.models import CaseRow, OrderRow, PendingActionRow, RefundRow, ReturnRow
from app.repositories.order_repository import OrderRepository
from app.schemas.agent import ToolResult
from app.schemas.chat import ActionProposal
from app.services.eligibility import aware, consent_snapshot, lock_order, review
from app.tools.base import ToolContext
from app.tools.permissions import assert_permitted
from app.tools.registry import ToolRegistry

# SQLite is a single-process development backend. PG row locks are authoritative
# across processes; the local lock just prevents duplicate writes in SQLite demos.
_sqlite_locks: weakref.WeakValueDictionary[str, asyncio.Lock] = weakref.WeakValueDictionary()


async def verify_receipt(
    db: AsyncSession,
    name: str,
    order_id: str,
    user: str,
    result: ToolResult,
    card: PendingActionRow,
) -> None:
    """Only commit an operation if the receipt matches persisted business facts."""
    data = result.output
    from app.skills.loader import ACTIONS

    receipt_key = next(key for tool, key, _, _ in ACTIONS.values() if tool == name)
    valid = (
        result.success
        and result.name == name
        and data.get("order_id") == order_id
        and bool(data.get(receipt_key))
    )
    order = await db.get(OrderRow, order_id, populate_existing=True)
    if not valid or not order or order.user_id != user:
        raise InvalidRequestError(result.error or "操作回执与订单不匹配，未提交。")
    reused = False
    if name == "create_refund_request":
        refund = await db.get(RefundRow, data["refund_id"]) if data.get("refund_id") else None
        reused = bool(refund and refund.action_id != card.action_id)
        valid = bool(
            refund
            and refund.order_id == order_id
            and refund.status == data.get("status")
            and refund.amount_cents == order.total_cents == data.get("amount_cents")
        )
    elif name == "create_return_request":
        ret = await db.get(ReturnRow, data["return_id"]) if data.get("return_id") else None
        reused = bool(ret and ret.action_id != card.action_id)
        case = await db.get(CaseRow, card.case_id) if card.case_id else None
        valid = bool(
            ret
            and ret.order_id == order_id
            and ret.status == data.get("status")
            and ret.item_id == data.get("item_id")
            and ret.quantity == data.get("quantity")
            and (not case or ret.item_id == case.item_id and ret.quantity == case.quantity)
        )
    else:
        valid = order.status == data.get("status") == "cancelled"
    if not valid:
        raise InvalidRequestError("未能核实业务回执，操作已回滚。")
    # Derive reuse from the row's producer, never from a model or tool flag.
    data.pop("reused", None)
    if reused:
        data["reused"] = True


def action_fingerprint(user_id: str, session_id: str, tool: str, arguments: dict) -> str:
    text = json.dumps([user_id, session_id, tool, arguments], sort_keys=True, ensure_ascii=False)
    return hashlib.sha256(text.encode()).hexdigest()


async def display_status(db: AsyncSession, card: PendingActionRow, namespace: str | None) -> str:
    """No reservation or updates. The write path always checks again under locks."""
    if card.status != "pending":
        return card.status
    if aware(card.expires_at) <= utcnow():
        return "expired"
    kind = next((kind for kind, name in WRITES.items() if name == card.tool_name), None)
    try:
        args = json.loads(card.arguments_json)
        if not kind or not isinstance(args, dict) or not isinstance(args.get("order_id"), str):
            return "stale"
        if card.fingerprint != action_fingerprint(
            card.user_id, card.session_id, card.tool_name, args
        ):
            return "stale"
        order = await OrderRepository(db).get_visible_order(args["order_id"], card.user_id)
        case = await db.get(CaseRow, card.case_id) if card.case_id else None
        decision = await review(
            db, card, order, case, kind, args.get("reason", ""), namespace=namespace
        )
    except (InvalidRequestError, ValueError, TypeError):
        return "stale"
    return "existing" if decision.status == "existing" else "pending"


class InvalidAction(InvalidRequestError):
    """This confirmation can never become eligible for a new submission."""


class ExpiredAction(InvalidAction):
    """Only the card and its case have changed. The caller may commit this tombstone."""


class ActionStore:
    def __init__(
        self, factory: async_sessionmaker[AsyncSession], registry: ToolRegistry, settings: Settings
    ) -> None:
        self.factory, self.registry, self.settings = factory, registry, settings

    async def save(
        self,
        db: AsyncSession,
        action: ActionProposal,
        *,
        session_id: str,
        user_id: str,
        case: CaseRow | None = None,
    ) -> ActionProposal:
        self.registry.get(action.tool_name).parse(action.arguments)
        order = await lock_order(db, action.arguments["order_id"], user_id)
        expires = utcnow() + timedelta(seconds=self.settings.confirmation_ttl_seconds)
        saved = action.model_copy(update={"expires_at": expires})
        db.add(
            PendingActionRow(
                action_id=action.action_id,
                facts_hash=await consent_snapshot(db, order, case, action.tool_name),
                case_id=case.case_id if case else None,
                case_version=case.version if case else None,
                session_id=session_id,
                user_id=user_id,
                tool_name=action.tool_name,
                arguments_json=json.dumps(action.arguments, ensure_ascii=False),
                fingerprint=action_fingerprint(
                    user_id, session_id, action.tool_name, action.arguments
                ),
                summary=action.summary,
                risk=action.risk.value,
                expires_at=expires,
                status="pending",
            )
        )
        return saved

    @asynccontextmanager
    async def _serialize_sqlite(self, action_id: str):
        if not self.settings.use_sqlite:
            yield
            return
        key = f"{id(asyncio.get_running_loop())}:{self.settings.database_url}:{action_id}"
        lock = _sqlite_locks.setdefault(key, asyncio.Lock())
        async with lock:
            yield

    async def inspect(
        self, action_id: str, user: str, session: str, *, revoke: bool = False
    ) -> dict:
        async with self._serialize_sqlite("writes"), self.factory() as db:
            await begin_local_write(db)
            row = await db.get(PendingActionRow, action_id, with_for_update=True)
            if not row or row.user_id != user or row.session_id != session:
                raise InvalidRequestError("找不到该确认卡。")
            if row.status == "pending":
                if aware(row.expires_at) <= utcnow():
                    row.status = "expired"
                elif revoke:
                    row.status = "revoked"
                if row.status != "pending" and row.case_id:
                    case = await db.get(CaseRow, row.case_id, with_for_update=True)
                    if case and case.version == row.case_version:
                        case.stage = row.status
                        case.version += 1
            status = await display_status(db, row, self.settings.knowledge_namespace)
            result = {
                "action_id": action_id,
                "status": status,
                "case_id": row.case_id,
                "result": json.loads(row.result_json) if row.result_json else None,
            }
            await db.commit()
            return result

    async def execute(
        self, action_id: str, *, session_id: str, user_id: str, trace_id: str
    ) -> ToolResult:
        async with self._serialize_sqlite("writes"), request_session(self.factory) as db:
            try:
                result = await self.execute_in_session(
                    db,
                    action_id,
                    session_id=session_id,
                    user_id=user_id,
                    trace_id=trace_id,
                    mark_replay=False,
                )
            except ExpiredAction:
                await db.commit()
                raise
            await db.commit()
            return result

    async def execute_in_session(
        self,
        db: AsyncSession,
        action_id: str,
        *,
        session_id: str,
        user_id: str,
        trace_id: str,
        mark_replay: bool = True,
    ) -> ToolResult:
        """The caller publishes the receipt, history and turn result in the same transaction."""
        # All paths that take both locks use order then card. A plain
        # projection avoids caching a stale card while waiting on the order.
        await begin_local_write(db)
        raw = await db.scalar(
            select(PendingActionRow.arguments_json).where(
                PendingActionRow.action_id == action_id,
                PendingActionRow.session_id == session_id,
                PendingActionRow.user_id == user_id,
                PendingActionRow.status == "pending",
            )
        )
        if raw:
            await db.scalar(
                select(OrderRow)
                .where(OrderRow.order_id == json.loads(raw).get("order_id"))
                .with_for_update()
            )
        row = await db.scalar(
            select(PendingActionRow)
            .where(PendingActionRow.action_id == action_id)
            .with_for_update()
        )
        if row is None or row.session_id != session_id or row.user_id != user_id:
            raise InvalidAction("待确认操作不存在或不属于当前会话。")
        # A completed retry still returns its result after the original TTL.
        if row.status in {"completed", "failed"} and row.result_json:
            # Chat needs to distinguish a newly submitted action from replay of
            # a successful card. Keep both the stored result and execute() exact.
            saved = ToolResult.model_validate_json(row.result_json)
            if mark_replay and row.status == "completed" and saved.success:
                saved._completed_replay = True
            return saved
        expires = (
            row.expires_at.replace(tzinfo=UTC) if row.expires_at.tzinfo is None else row.expires_at
        )
        if row.status == "handoff":
            return ToolResult(
                name=row.tool_name,
                success=False,
                error="人工已接手该订单，原确认卡已失效，请重新申请。",
                risk=self.registry.get(row.tool_name).risk,
            )
        if row.status != "pending":
            raise InvalidAction("确认卡已撤销、失效或被替代。")
        if expires <= utcnow():
            row.status = "expired"
            if row.case_id:
                expired_case = await db.get(CaseRow, row.case_id, with_for_update=True)
                if expired_case and expired_case.version == row.case_version:
                    expired_case.stage = "expired"
                    expired_case.version += 1
            raise ExpiredAction("待确认操作已过期，请重新发起。")
        arguments = json.loads(row.arguments_json)
        fingerprint = action_fingerprint(user_id, session_id, row.tool_name, arguments)
        if fingerprint != row.fingerprint:
            raise InvalidRequestError("确认操作参数校验失败。")
        tool = self.registry.get(row.tool_name)
        tool.parse(arguments)
        assert_permitted(tool, confirmed=True)
        if tool.name not in {"cancel_order", "create_return_request", "create_refund_request"}:
            raise InvalidRequestError("未知确认操作。")
        try:
            async with db.begin_nested():
                db.info["executing_action"] = (action_id, user_id, session_id)
                db.info["knowledge_namespace"] = self.settings.knowledge_namespace
                try:
                    result = await tool.run(
                        arguments,
                        ToolContext(
                            user_id=user_id,
                            session_id=session_id,
                            trace_id=trace_id,
                            confirmed_action_id=action_id,
                            idempotency_key=action_id,
                        ),
                    )
                finally:
                    db.info.pop("executing_action", None)
                    db.info.pop("knowledge_namespace", None)
                await verify_receipt(db, tool.name, arguments["order_id"], user_id, result, row)
        except AppError as exc:
            if exc.retryable:
                raise  # Outer transaction rolls back, leaving a valid pending action.
            result = ToolResult(name=tool.name, success=False, error=exc.message, risk=tool.risk)
        if row.case_id:
            case = await db.get(CaseRow, row.case_id, with_for_update=True)
            if case and case.version == row.case_version:
                case.stage = "submitted" if result.success else "failed"
                case.receipt = result.model_dump_json()
                case.version += 1
        row.status = "completed" if result.success else "failed"
        row.result_json = result.model_dump_json()
        await IdempotencyRepository(db).put(action_id, fingerprint, result.model_dump(mode="json"))
        return result
