"""Intent and complexity routing nodes."""

from __future__ import annotations

import time

from app.agents.nodes.intent import IntentClassifier
from app.agents.state import AgentState
from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy
from app.retrieval.adaptive import AdaptiveRouter
from app.schemas.agent import ComplexityResult
from app.schemas.common import LatencyBreakdown


def _latency(state: AgentState) -> LatencyBreakdown:
    return state.get("latency") or LatencyBreakdown()


async def intent_node(state: AgentState, classifier: IntentClassifier) -> dict:
    started = time.perf_counter()
    intent = await classifier.classify(state.get("resolved_query") or state["user_query"])
    latency = _latency(state)
    latency.intent_ms = (time.perf_counter() - started) * 1000
    return {"intent": intent, "latency": latency}


async def router_node(state: AgentState, router: AdaptiveRouter) -> dict:
    started = time.perf_counter()
    intent = state["intent"]
    assert intent is not None
    # A verified public policy continuation cannot cross into account tools.
    task = state.get("task_context", {})
    if (
        task.get("subject_use") == "followup" or task.get("policy_only")
    ) and intent.label != IntentLabel.OUT_OF_SCOPE:
        complexity = ComplexityResult(
            strategy=RetrievalStrategy.SINGLE,
            complexity=QueryComplexity.SINGLE_HOP,
            rationale="policy_reference",
            confidence=1,
        )
    else:
        complexity = await router.route(state.get("resolved_query") or state["user_query"], intent)
    latency = _latency(state)
    latency.routing_ms = (time.perf_counter() - started) * 1000
    return {
        "complexity": complexity,
        "strategy": complexity.strategy,
        "query_complexity": complexity.complexity,
        "latency": latency,
    }
