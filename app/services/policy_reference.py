"""The only bridge from session citation pointers back to a published policy.

Session ownership is checked by ChatService before constructing candidate().
The model never receives the index, earlier messages, or historical wording.
"""

from __future__ import annotations

import asyncio
from typing import Any

from app.agents.nodes.guardrail import guardrail_node
from app.agents.state import AgentState
from app.config.settings import Settings
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.core.time import utcnow
from app.memory.focus import pause_focus
from app.memory.policy_history import (
    depends_on_implicit_focus,
    history_request,
    record_citations,
    resolve_history,
)
from app.memory.subjects import BY_KEY
from app.retrieval.evidence import citation
from app.retrieval.snapshots import KnowledgeSnapshot, SnapshotManager
from app.schemas.agent import IntentResult
from app.schemas.chat import ChatResponse


def candidate(
    query: str, previous: dict, task: dict, settings: Settings, *, authenticated: bool
) -> dict | None:
    if (
        not authenticated
        or not settings.policy_reference_history
        or task.get("reset")
        or task.get("retract")
        or task.get("review_fact")
        or not history_request(query)
    ):
        return None
    # Subject resolution already checked elapsed time, conversation gaps and
    # competing topics. A lone citation must not overrule a request to clarify.
    # An immediately preceding deliberate quotation has its own one-turn focus.
    if (
        not previous.get("policy_history_focus")
        and depends_on_implicit_focus(query)
        and (
            previous.get("ambiguous_subject")
            or previous.get("subject_reset")
            or task.get("subject_reset")
        )
    ):
        return None
    # Account-private state stays opaque. No transaction can be triggered here.
    return {
        k: previous[k]
        for k in (
            "policy_history",
            "policy_history_focus",
            "active_order_id",
            "active_sku",
            "subject",
            "focus_time",
            "idle_turns",
            "focus_turn",
            "case_id",
            "case_version",
            "case_line",
            "stage",
            "verified",
            "missing",
            "recall_after",
            "shown_skus",
            "order_candidates",
            "refund_scope_required",
        )
        if k in previous
    }


async def resolve_reference(
    state: AgentState, manager: SnapshotManager | None, settings: Settings
) -> str | None:
    prev = state.pop("reference_candidate", None)
    if prev is None or await guardrail_node(state):
        return None

    async def load(version: str, chunk_id: str) -> dict | None:
        if manager is None or not state.get("knowledge_version") or state.get("policy_unavailable"):
            return None
        return await manager.citation(version, chunk_id)

    try:
        async with asyncio.timeout(settings.snapshot_timeout_seconds):
            result = await resolve_history(state["user_query"], prev, load)
    except TimeoutError:
        from app.memory.policy_history import HistoryAnswer

        result = HistoryAnswer("unavailable", "暂时无法核对当时引用的政策，请稍后重试。")
    if result is None:
        return None
    task = pause_focus(prev, settings)
    state["policy_reference"] = result.kind
    state["task_context"] = task
    state["clarification"] = None
    state.pop("business_plan", None)
    # Re-enter only the current, read-only policy route, with a whitelisted subject.
    if result.kind == "refresh" and result.query and result.subject_key in BY_KEY:
        task.update(
            subject={
                "key": result.subject_key,
                "turn": state["task_version"],
                "at": utcnow().timestamp(),
                "idle": 0,
            },
            subject_use="followup",
            policy_only=True,
        )
        state["resolved_query"] = result.query
        return result.kind
    if result.kind == "quote" and result.subject_key in BY_KEY:
        task["policy_history_focus"] = result.subject_key
    status = {"quote": "answered", "clarify": "needs_information", "unavailable": "incomplete"}[
        result.kind
    ]
    state["reference_response"] = {
        "intent": IntentResult(
            label=IntentLabel.FAQ_POLICY, confidence=1, prompt_version="history-v1"
        ),
        "strategy": RetrievalStrategy.DIRECT,
        "query_complexity": QueryComplexity.SIMPLE,
        "final_answer": result.answer,
        "citations": result.citations,
        "loop_stop_reason": "policy_" + result.kind,
        "outcomes": [{"goal": "policy_history", "status": status}],
    }
    return result.kind


def canonicalize(state: AgentState, snapshot: KnowledgeSnapshot | None) -> None:
    """A search heading is useful in prompts. Public citation IDs and titles come from the manifest."""
    refs = state.get("citations") or []
    if not refs or not snapshot or state.get("policy_reference") == "quote":
        return
    wanted = {c.chunk_id for c in refs}
    published = {c.chunk_id: c for c in snapshot.chunks if c.chunk_id in wanted}
    seen = {
        c.chunk_id: c for c in (state.get("retrieved_chunks") or [])[:6] if c.chunk_id in wanted
    }
    if not (
        len(refs) == len(wanted) == len(published) == len(seen)
        and all(
            ref.knowledge_version == snapshot.version_id
            and ref.document_id == published[ref.chunk_id].document_id
            and ref.document_version == published[ref.chunk_id].policy_version
            and ref.section == published[ref.chunk_id].section
            and seen[ref.chunk_id].content == published[ref.chunk_id].content
            for ref in refs
        )
    ):
        state["final_answer"] = "暂时无法核实引文的来源和版本，请稍后重试。"
        state["refused"] = True
        state["citations"] = []
        state["loop_stop_reason"] = "invalid_citation"
        return
    state["citations"] = [citation(published[ref.chunk_id]) for ref in refs]
    state["verified_references"] = True


def keep_history(
    state: AgentState, previous: dict, reply: ChatResponse, settings: Settings
) -> dict[str, Any]:
    task = dict(state["task_context"])
    if state.get("policy_reference") != "quote":
        task.pop("policy_history_focus", None)
    if (
        not settings.policy_reference_history
        or state["user_id"] == "anonymous"
        or task.get("reset")
    ):
        task.pop("policy_history", None)
        task.pop("policy_history_focus", None)
        return task
    if previous.get("policy_history"):
        task["policy_history"] = previous["policy_history"]
    allowed = (
        state.get("verified_references")
        and not reply.refused
        and not reply.pending_action
        and not reply.receipt
        and not state.get("confirm_action_id")
        and not state.get("workflow")
        and state.get("strategy") in (RetrievalStrategy.SINGLE, RetrievalStrategy.MULTI)
    )
    query = (
        (state.get("resolved_query") or state["user_query"]) if allowed else state["original_query"]
    )
    return record_citations(task, query, reply.citations if allowed else [], state["task_version"])
