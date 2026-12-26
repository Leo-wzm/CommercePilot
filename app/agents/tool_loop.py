"""Bounded model/tool/observation loop. Tool permissions are enforced by code."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from typing import cast

from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

from app.agents.nodes.executor import executor_node
from app.agents.nodes.planner import (
    Planner,
    planner_node,
    prepare_plan,
)
from app.agents.state import AgentState
from app.agents.tool_boundary import STOP_GUIDANCE, narrow
from app.agents.tool_catalog import schemas, selection
from app.agents.tool_instructions import advise, decision_messages
from app.config.settings import Settings
from app.core.enums import ToolRisk
from app.core.exceptions import AppError, LLMOutputError, LLMProviderError
from app.core.model_budget import BudgetExceeded
from app.core.request_scope import request_session
from app.core.task import orders_in
from app.memory.context import observation_for_model
from app.providers.base import LLMProvider
from app.providers.fake import OfflineLLMProvider
from app.retrieval.snapshots import current_snapshot
from app.schemas.agent import AgentPlan, PlanStep, ToolResult
from app.schemas.retrieval import RetrievedChunk
from app.tools.permissions import WRITE_RISKS
from app.tools.registry import ToolRegistry


def knowledge_chunks(state: AgentState, results: list[ToolResult]) -> list[RetrievedChunk]:
    """Only attach evidence present in this request's pinned knowledge snapshot."""
    prior = {c.chunk_id: c for c in state.get("retrieved_chunks") or []}
    snapshot = current_snapshot()
    if snapshot:
        found = {
            item.get("chunk_id")
            for result in results
            if result.success and result.name == "search_knowledge"
            for item in result.output.get("chunks", [])
            if isinstance(item, dict)
        }
        prior.update({c.chunk_id: c for c in snapshot.chunks if c.chunk_id in found})
    return list(prior.values())


class ToolLoop:
    def __init__(
        self,
        llm: LLMProvider,
        planner: Planner,
        registry: ToolRegistry,
        settings: Settings,
        session_factory: async_sessionmaker[AsyncSession] | None = None,
    ) -> None:
        self.llm, self.planner, self.registry, self.settings = llm, planner, registry, settings
        self.session_factory = session_factory

    async def _execute(self, state: AgentState, offered: frozenset[str] | None = None) -> dict:
        if self.session_factory is None:
            return await executor_node(
                state, registry=self.registry, settings=self.settings, offered=offered
            )
        async with request_session(self.session_factory) as db:
            result = await executor_node(
                state, registry=self.registry, settings=self.settings, offered=offered
            )
            await db.commit()
            return result

    async def stream(self, initial: AgentState) -> AsyncIterator[dict[str, dict]]:
        state = initial.copy()

        def emit(stage: str, update: dict) -> dict[str, dict]:
            state.update(cast(AgentState, update))
            return {stage: update}

        if state.get("clarification"):
            yield emit("plan_tasks", {"loop_stop_reason": "needs_information"})
            return
        if isinstance(self.llm, OfflineLLMProvider):
            yield emit("plan_tasks", await planner_node(state, self.planner))
            # Offline mode uses existing deterministic skill plans, never fake reasoning.
            update = await self._execute(state)
            update["retrieved_chunks"] = knowledge_chunks(state, update.get("tool_results") or [])
            yield emit("execute_tools", update)
            return

        query = state.get("resolved_query") or state["user_query"]
        selected = selection(state, self.registry)
        allowed = selected.names
        mode = getattr(self.settings, "tool_boundary_mode", "legacy")
        if mode == "bounded" and allowed:
            boundary = narrow(state["user_query"], allowed)
            allowed = boundary.names
            if not allowed:
                yield emit("plan_tasks", {"loop_stop_reason": boundary.reason})
                return
        if not allowed:
            yield emit(
                "plan_tasks",
                {
                    "loop_stop_reason": "no_allowed_tools",
                    "tool_results": [
                        ToolResult(name="tool_policy", success=False, error="当前没有授权工具")
                    ],
                },
            )
            return
        # Freeze the disclosed subset across observations. The executor independently
        # rechecks permissions and can narrow the original scope, never extend it.
        catalog = schemas(self.registry, allowed)
        layout = self.settings.tool_prompt_layout
        guidance = (
            advise(selected.skill, allowed, selected.guidance)
            if layout in ("guided", "guided_split")
            else selected.guidance
        )
        if mode == "prompt":
            guidance += STOP_GUIDANCE
        elif mode == "bounded" and allowed != selected.names:
            guidance = "只核对用户仍要求查证的事项，每次只选一个工具。"
        messages = decision_messages(query, guidance, separate=layout in ("split", "guided_split"))
        results = list(state.get("tool_results") or [])
        seen: set[str] = set()
        attempts = state.get("step_count", 0)
        duplicates = 0
        for round_index in range(self.settings.max_agent_steps):
            if attempts >= self.settings.max_tool_calls:
                break
            try:
                response = await self.llm.generate(messages, tools=catalog, max_tokens=768)
            except BudgetExceeded:
                # A local admission denial is distinct from an upstream outage.
                yield emit("plan_tasks", {"loop_stop_reason": "model_budget_exhausted"})
                return
            except (LLMProviderError, LLMOutputError):
                yield emit("plan_tasks", {"loop_stop_reason": "model_unavailable"})
                return
            if not response.tool_calls:
                yield emit("plan_tasks", {"loop_stop_reason": "model_finished"})
                return
            messages.append(response.as_message())
            yield emit("plan_tasks", {"tool_trace": list(messages)})
            for call in response.tool_calls:
                if attempts >= self.settings.max_tool_calls:
                    yield emit("execute_tools", {"loop_stop_reason": "tool_limit"})
                    return
                attempts += 1
                risk = ToolRisk.READ
                try:
                    if call.name not in allowed:
                        raise ValueError("tool is not available for this skill")
                    tool = self.registry.get(call.name)
                    risk = tool.risk
                    arguments = json.loads(call.arguments)
                    if not isinstance(arguments, dict):
                        raise ValueError("arguments must be a JSON object")
                    fingerprint = json.dumps(
                        [call.name, arguments], sort_keys=True, ensure_ascii=False
                    )
                    if "order_id" in arguments and orders_in(query) != [arguments["order_id"]]:
                        raise ValueError("请先核对本轮订单号")
                    if fingerprint in seen:
                        duplicates += 1
                        if duplicates >= 2:
                            yield emit(
                                "execute_tools",
                                {"loop_stop_reason": "no_progress", "step_count": attempts},
                            )
                            return
                        raise ValueError(
                            "duplicate tool and arguments; use the previous observation"
                        )
                    duplicates = 0
                    seen.add(fingerprint)
                    step = PlanStep(
                        step_id=round_index + 1,
                        goal="next action",
                        tool_name=call.name,
                        arguments=arguments,
                    )
                    plan = AgentPlan(steps=[step], rationale="native_tool_call")
                    prepared = prepare_plan(state, plan, self.registry)
                    if (prepared.get("extra") or {}).get("missing_order_id"):
                        yield emit("plan_tasks", prepared)
                        return
                    if not prepared["plan"].steps:
                        raise ValueError("the current request does not authorize this action")
                    tool.parse(arguments)
                    yield emit("plan_tasks", prepared)
                    if prepared.get("pending_action"):
                        yield emit("execute_tools", {"loop_stop_reason": "awaiting_confirmation"})
                        return
                    if risk in WRITE_RISKS:
                        raise ValueError("writes must use the persisted confirmation executor")
                    update = await self._execute(state, allowed)
                    attempts = max(attempts, update.get("step_count", 0))
                    current = update.get("tool_results") or []
                    result = (
                        current[-1]
                        if current
                        else ToolResult(name=call.name, success=False, error="no result")
                    )
                    results.extend(current)
                    update["tool_results"] = list(results)
                    update["retrieved_chunks"] = knowledge_chunks(state, current)
                    yield emit("execute_tools", update)
                except (ValueError, AppError) as exc:
                    result = ToolResult(name=call.name, success=False, error=str(exc), risk=risk)
                    results.append(result)
                    yield emit(
                        "execute_tools", {"tool_results": list(results), "step_count": attempts}
                    )
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": call.id,
                        "content": json.dumps(
                            observation_for_model(result.model_dump(mode="json")),
                            ensure_ascii=False,
                            separators=(",", ":"),
                        ),
                    }
                )
                yield emit("execute_tools", {"tool_trace": list(messages)})
        yield emit(
            "execute_tools",
            {
                "loop_stop_reason": "tool_limit"
                if attempts >= self.settings.max_tool_calls
                else "budget_exhausted"
            },
        )
