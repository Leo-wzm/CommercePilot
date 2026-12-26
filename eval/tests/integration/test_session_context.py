import json

import pytest
from sqlalchemy import select

from app.core.exceptions import LLMOutputError
from app.repositories.models import MessageRow, SessionRow
from app.repositories.session_repository import SessionRepository
from app.schemas.chat import ChatRequest


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["普通商品退货政策是什么", "这单的退货政策是什么"])
async def test_policy_questions_after_order_lookup_retain_versioned_citations(backend, query):
    first = await backend.chat_service.chat(
        ChatRequest(message="查订单 ORD10003", user_id="u_demo"), trace_id="order-topic"
    )
    policy = await backend.chat_service.chat(
        ChatRequest(message=query, user_id="u_demo", session_id=first.session_id),
        trace_id="policy-topic",
    )
    assert policy.citations and all(c.knowledge_version for c in policy.citations)
    assert policy.pending_action is None


@pytest.mark.asyncio
async def test_summary_covers_old_prefix_without_replaying_personal_data(backend):
    service = backend.chat_service
    session = None
    for i in range(7):
        response = await service.chat(
            ChatRequest(message=f"你好，我的问题编号是 {i}", user_id="u_demo", session_id=session),
            trace_id=f"t_{i}",
        )
        session = response.session_id
    async with backend.session_factory() as db:
        row = await db.get(SessionRow, session)
        assert row.summary_through > 0
        digest = json.loads(row.summary)
        assert digest == {"schema": "topics-v1", "user_turns": 2, "recent": ["other", "other"]}
        assert "编号" not in row.summary
        covered = list(
            (
                await db.scalars(
                    select(MessageRow).where(
                        MessageRow.session_id == session, MessageRow.id <= row.summary_through
                    )
                )
            ).all()
        )
        assert len(covered) == 4
        assert "编号是 0" in covered[0].content
        assert all("编号是 6" not in m.content for m in covered)
    state, context = await service._prepare(
        ChatRequest(message="继续", user_id="u_demo", session_id=session), "next"
    )
    assert context.summary == ""
    assert all("编号是 0" not in m.content for m in context.history)
    assert state["summary"] == "" and not state["messages"]


@pytest.mark.asyncio
async def test_failed_summary_keeps_history_uncovered_and_stale_cas_cannot_overwrite(
    backend, monkeypatch
):
    async def fail(*args, **kwargs):
        raise LLMOutputError("model unavailable")

    monkeypatch.setattr(backend.chat_service._summarizer, "summarize", fail)
    session = None
    for i in range(6):
        response = await backend.chat_service.chat(
            ChatRequest(message=f"你好 {i}", user_id="u_demo", session_id=session),
            trace_id=f"sum_{i}",
        )
        session = response.session_id
    async with backend.session_factory() as db:
        row = await db.get(SessionRow, session)
        assert row.summary_through == row.summary_revision == 0
        repo = SessionRepository(db)
        assert len(await repo.recent_messages(session, limit=20, after=0)) == 12
        assert await repo.save_summary_if_revision(session, revision=0, through=2, summary="first")
        await db.commit()
    async with backend.session_factory() as db:
        assert not await SessionRepository(db).save_summary_if_revision(
            session, revision=0, through=4, summary="stale"
        )
        await db.commit()
        row = await db.get(SessionRow, session)
        assert (row.summary, row.summary_through, row.summary_revision) == ("first", 2, 1)
