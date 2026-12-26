"""A retry may arrive before the first response has returned a session ID."""

from __future__ import annotations

import json
from dataclasses import dataclass
from datetime import timedelta

from sqlalchemy import literal, select, text, update
from sqlalchemy.exc import IntegrityError
from sqlalchemy.ext.asyncio import AsyncSession

from app.core.exceptions import InvalidRequestError, RetrievalError
from app.core.ids import new_id
from app.core.task import orders_in
from app.core.time import utcnow
from app.repositories.models import (
    AgentRunRow,
    KnowledgeHeadRow,
    KnowledgeVersionRow,
    PendingActionRow,
    SessionLease,
    SessionRow,
    TurnRow,
)
from app.retrieval.snapshots import SnapshotManager, citation_location
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.actions import action_fingerprint, display_status
from app.services.cases import resume_target
from app.services.eligibility import aware


class SupersededTurn(InvalidRequestError):
    """Terminal conflict. The old request must never follow a new order focus."""

    def __init__(self) -> None:
        super().__init__("会话已更新。请核对订单，在新会话中提供完整订单号。此次请求没有执行。")
        self.http_status = 409


async def lookup(db: AsyncSession, user: str, key: str) -> TurnRow | None:
    return await db.scalar(
        select(TurnRow).where(TurnRow.user_id == user, TurnRow.request_key == key).with_for_update()
    )


@dataclass(frozen=True)
class Observation:
    revision: int | None
    predecessor: str | None


async def observe(db: AsyncSession, req: ChatRequest) -> Observation:
    """A lease can predate the first session row. Read both in one snapshot."""
    if not req.session_id:
        return Observation(0, None)
    wanted = select(literal(req.session_id).label("sid")).subquery()
    row = (
        await db.execute(
            select(SessionRow.task_version, SessionLease.owner, SessionLease.expires_at)
            .select_from(wanted)
            .outerjoin(
                SessionRow,
                (SessionRow.session_id == wanted.c.sid) & (SessionRow.user_id == req.user_id),
            )
            .outerjoin(SessionLease, SessionLease.session_id == wanted.c.sid)
        )
    ).one()
    follows = req.expected_session_version is None and not req.confirm_action_id
    if row.owner and row.expires_at and aware(row.expires_at) <= utcnow():
        # A new explicit lookup can take over from a dead worker. Do not
        # let an ambiguous instruction silently fall back to an older focus.
        follows = follows and bool(row.task_version) and not orders_in(req.message)
    return Observation(row.task_version or 0, row.owner if follows else None)


async def claim(
    factory, req: ChatRequest, owner: str, *, namespace: str | None = None
) -> tuple[ChatRequest, ChatResponse | None]:
    if not req.session_id and req.expected_session_version is not None:
        raise InvalidRequestError("会话版本需要匹配的会话编号。")
    if not req.idempotency_key:
        return req, None
    key = req.idempotency_key
    fp = fingerprint(req)
    async with factory() as db:
        if db.get_bind().dialect.name == "sqlite":
            await db.execute(text("BEGIN IMMEDIATE"))
        row = await lookup(db, req.user_id, key)
        deadline = utcnow() + timedelta(minutes=5)
        if not row:
            seen = await observe(db, req)
            row = TurnRow(
                user_id=req.user_id,
                request_key=key,
                session_id=req.session_id or new_id("sess_"),
                owner=owner,
                fingerprint=fp,
                status="claimed",
                bound_revision=seen.revision,
                predecessor=seen.predecessor,
                deadline=deadline,
            )
            db.add(row)
            try:
                await db.commit()
                return req.model_copy(update={"session_id": row.session_id}), None
            except IntegrityError:
                await db.rollback()
                row = await lookup(db, req.user_id, key)
        if row is None or row.fingerprint != fp:
            raise InvalidRequestError("请求编号已用于其他内容，请更换编号。")
        if row.response_json:
            return req, await replay(
                db, row.response_json, user=row.user_id, session=row.session_id, namespace=namespace
            )
        if row.status == "superseded":
            raise SupersededTurn()
        if row.status in {"claimed", "running"} and aware(row.deadline) > utcnow():
            raise InvalidRequestError("请求处理中，请稍后用相同编号重试。")
        row.owner, row.status, row.deadline = owner, "running", deadline
        await db.commit()
        return req.model_copy(update={"session_id": row.session_id}), None


async def abandon(factory, req: ChatRequest, owner: str, *, superseded: bool = False) -> None:
    if req.idempotency_key:
        async with factory() as db:
            # A worker that lost ownership cannot reset the new owner's claim.
            await db.execute(
                update(TurnRow)
                .where(
                    TurnRow.user_id == req.user_id,
                    TurnRow.request_key == req.idempotency_key,
                    TurnRow.owner == owner,
                    TurnRow.status.in_(["claimed", "running"]),
                )
                .values(status="superseded" if superseded else "retry")
                .execution_options(synchronize_session=False)
            )
            await db.commit()


async def _matches(
    db: AsyncSession, seen: Observation, sid: str, current: int, *, live: bool = False
) -> bool:
    if not seen.predecessor:
        return seen.revision == current
    # Only a live waiter may follow a switch from an established order.
    # After a timeout, never reinterpret a relative command against a new order.
    if seen.revision is None or current != seen.revision + 1 or (not live and seen.revision != 0):
        return False
    prior = await db.get(AgentRunRow, seen.predecessor)
    if not prior or prior.session_id != sid:
        return False
    try:
        details = json.loads(prior.details_json)
    except (TypeError, ValueError):
        return False
    return (
        isinstance(details, dict)
        and details.get("status") == "done"
        and details.get("task_version") == current
    )


async def _retryable_card(
    db: AsyncSession, req: ChatRequest, sid: str, namespace: str | None
) -> bool:
    if req.resume_case:
        return await resume_target(db, req.user_id, sid, req.resume_case) is not None
    if not req.confirm_action_id:
        return True
    card = await db.get(PendingActionRow, req.confirm_action_id)
    if not card or card.session_id != sid or card.user_id != req.user_id:
        return False
    if card.status in {"completed", "failed"}:
        # A retry retrieves a receipt even if the original proposal has now expired.
        return bool(card.result_json)
    if card.status != "pending" or aware(card.expires_at) <= utcnow():
        return False
    # In production we can also detect an outdated policy or changed facts.
    return namespace is None or await display_status(db, card, namespace) in {"pending", "existing"}


async def bind_revision(
    db: AsyncSession,
    req: ChatRequest,
    owner: str,
    current: int,
    *,
    seen: Observation | None = None,
    namespace: str | None = None,
) -> None:
    """Fail closed if retrying a relative instruction would reinterpret its referent."""
    if req.expected_session_version is not None and req.expected_session_version != current:
        raise SupersededTurn()
    if not req.idempotency_key:
        if seen and not await _matches(db, seen, req.session_id or "", current, live=True):
            raise SupersededTurn()
        return
    turn = await lookup(db, req.user_id, req.idempotency_key)
    if (
        not turn
        or turn.owner != owner
        or turn.status not in {"claimed", "running"}
        or turn.session_id != req.session_id
    ):
        raise InvalidRequestError("请求已被接管，请读取最新结果。")
    live = turn.status == "claimed"
    seen = Observation(turn.bound_revision, turn.predecessor)
    # First submissions of an explicit card have their own locked identity check.
    # A supplied client revision has already been checked above.
    if not (live and (req.confirm_action_id or req.expected_session_version is not None)):
        if not await _matches(db, seen, turn.session_id, current, live=live):
            raise SupersededTurn()
    if not live and not await _retryable_card(db, req, turn.session_id, namespace):
        raise SupersededTurn()
    turn.predecessor = None
    turn.status = "running"
    turn.bound_revision = current


def fingerprint(req: ChatRequest) -> str:
    return action_fingerprint(
        req.user_id,
        req.session_id or "",
        req.confirm_action_id or "",
        {
            "message": req.message.strip(),
            **({"resume_case": req.resume_case.model_dump()} if req.resume_case else {}),
            **(
                {"expected_session_version": req.expected_session_version}
                if req.expected_session_version is not None
                else {}
            ),
        },
    )


async def replay_policy(db: AsyncSession, answer: ChatResponse, namespace: str | None) -> None:
    """Invalidate a user-visible cache entry without mutating the audit record.

    One head read, one bounded metadata query. Never read vectors or text.
    Only active revisions may replay as a current answer. A user who explicitly
    asks to review history may consult superseded (never withdrawn) revisions.
    """
    refs = answer.citations
    if not refs:
        return
    allowed = False
    if (
        namespace
        and len(refs) <= 6
        and all(r.document_version and r.knowledge_version for r in refs)
    ):
        head = await db.scalar(
            select(KnowledgeVersionRow)
            .join(KnowledgeHeadRow, KnowledgeHeadRow.version_id == KnowledgeVersionRow.version_id)
            .where(
                KnowledgeHeadRow.name == namespace,
                KnowledgeVersionRow.namespace == namespace,
                KnowledgeVersionRow.published.is_(True),
            )
        )
        if head:
            try:
                current = SnapshotManager.manifest(head)
                ids = {r.knowledge_version for r in refs}
                sources = {head.version_id: current}
                if ids - {head.version_id}:
                    versions = await db.scalars(
                        select(KnowledgeVersionRow).where(
                            KnowledgeVersionRow.namespace == namespace,
                            KnowledgeVersionRow.published.is_(True),
                            KnowledgeVersionRow.version_id.in_(ids - {head.version_id}),
                        )
                    )
                    sources.update({v.version_id: SnapshotManager.manifest(v) for v in versions})
                history = any(
                    o.get("goal") == "policy_history" and o.get("status") == "answered"
                    for o in answer.outcomes
                )
                allowed = True
                superseded = False
                for ref in refs:
                    path, rev, doc = citation_location(
                        sources.get(ref.knowledge_version or "", {}), ref.chunk_id
                    )
                    if (
                        doc != ref.document_id
                        or rev != ref.document_version
                        or path not in current
                        or (not history and current[path] != rev)
                    ):
                        allowed = False
                        break
                    superseded |= current[path] != rev
                if allowed and superseded and "历史版本已被替换" not in answer.answer:
                    answer.answer = "历史版本已被替换，请勿作为现行规则使用。\n" + answer.answer
            except (InvalidRequestError, RetrievalError):
                allowed = False
    if not allowed:
        answer.citations = []
        answer.refused = True
        answer.answer = "原引用已撤下、已更新或暂时无法核实。请重新提问，以便核对现行条款。"
        answer.outcomes = [{"goal": "policy", "status": "incomplete", "next": "retry"}]


async def replay(
    db: AsyncSession, payload: str, *, user: str, session: str, namespace: str | None
) -> ChatResponse:
    answer = ChatResponse.model_validate_json(payload)
    if answer.session_id != session:
        raise InvalidRequestError("无法核对历史会话。")
    await replay_policy(db, answer, namespace)
    if proposal := answer.pending_action:
        card = await db.get(PendingActionRow, proposal.action_id)
        if not card or card.user_id != user or card.session_id != session:
            status = "stale"
        elif (
            card.tool_name != proposal.tool_name
            or card.summary != proposal.summary
            or card.case_id != answer.case_id
            or card.risk != proposal.risk.value
            or card.fingerprint
            != action_fingerprint(user, session, proposal.tool_name, proposal.arguments)
        ):
            status = "stale"
        else:
            status = await display_status(db, card, namespace)
        if status != "pending":
            answer.pending_action = None
            answer.answer = {
                "stale": "订单、材料或办理条件已更新，请重新核对后申请。",
                "existing": "该订单已有对应申请，无需重复提交，请查看售后进度。",
            }.get(status, "原确认卡已失效或已处理，请查看服务单进度。")
            answer.outcomes = [{"goal": "action", "status": status}]
    return answer


async def recover(factory, req: ChatRequest, *, namespace: str | None = None) -> dict:
    """A read never starts a turn or repeats a business action."""
    if not req.idempotency_key:
        raise InvalidRequestError("请提供原请求编号。")
    async with factory() as db:
        row = await db.get(TurnRow, (req.user_id, req.idempotency_key))
        if not row or row.fingerprint != fingerprint(req):
            raise InvalidRequestError("没有匹配的请求。")
        if row.response_json:
            return {
                "status": "done",
                "response": await replay(
                    db,
                    row.response_json,
                    user=row.user_id,
                    session=row.session_id,
                    namespace=namespace,
                ),
            }
        active = row.status in {"claimed", "running"} and aware(row.deadline) > utcnow()
        if active:
            return {"status": "running", "response": None}
        if row.status == "superseded":
            return {"status": "superseded", "response": None}
        current = await db.scalar(
            select(SessionRow.task_version).where(
                SessionRow.session_id == row.session_id, SessionRow.user_id == req.user_id
            )
        )
        # A claim may survive a disconnect before a new session is inserted.
        # Match exactly the revision that admission will check on retry.
        current = 0 if current is None else current
        if (
            (req.expected_session_version is not None and req.expected_session_version != current)
            or not await _matches(
                db, Observation(row.bound_revision, row.predecessor), row.session_id, current
            )
            or not await _retryable_card(db, req, row.session_id, namespace)
        ):
            return {"status": "superseded", "response": None}
        return {"status": "retry", "response": None}
