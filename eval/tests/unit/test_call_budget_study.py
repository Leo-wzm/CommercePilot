"""Black-box assertions against the sandboxed provider/turn budget comparison."""

import asyncio
import json
from unittest.mock import patch

import httpx
import pytest
import pytest_asyncio

from app.core.exceptions import ContextOverflow
from app.memory.context import ContextualLLM, TurnContext, turn_context
from eval.session import call_budget_study as study

MODES = study.MODES


@pytest_asyncio.fixture(scope="module", loop_scope="module")
async def rows(tmp_path_factory):
    # Fail on any accidental real HTTP, including a misconfigured seed provider.
    with patch.object(
        httpx.AsyncHTTPTransport,
        "handle_async_request",
        side_effect=AssertionError("Real HTTP is forbidden"),
    ):
        report = await study.run(tmp_path_factory.mktemp("budget-study"))
    text = json.dumps(report, ensure_ascii=False)
    for sensitive in (study.DUMMY, "Bearer ", "Authorization", study.ORDER, study.FAQ, "ORD10001"):
        assert sensitive not in text
    values = report["measurements"] + report["isolation"]
    index = {(row["case"], row["mode"]): row for row in values}
    assert len(index) == len(values)
    return index


def metric(rows, case, key="posts"):
    return tuple(rows[case, m][key] for m in MODES)


def test_final_stage_admission_preserves_answers(rows):
    assert metric(rows, "normal") == (5, 5, 5)
    assert metric(rows, "stage_pressure") == (8, 5, 5)
    for mode in MODES:
        assert rows["normal", mode]["completed_stages"] == [
            "intent",
            "route",
            "retrieval",
            "answer",
            "verify",
        ]
    assert "answer" not in rows["stage_pressure", "calls"]["completed_stages"]
    assert rows["stage_pressure", "reserved"]["completed_stages"] == [
        "intent",
        "route",
        "retrieval",
        "answer",
        "verify",
    ]
    assert "final_reserve" in rows["stage_pressure", "reserved"]["skipped"]
    assert metric(rows, "http_reserve") == (5, 5, 4)
    assert rows["http_reserve", "reserved"]["completed_stages"] == ["intent", "answer", "verify"]


@pytest.mark.parametrize("mode", MODES)
def test_real_provider_and_retry_contract(rows, mode):
    for name, initial in (("transient_503", "503"), ("transport_retry", "read_timeout")):
        row = rows[name, mode]
        assert row["http_trace"] == [initial, "200"]
        assert row["logical_entries"] == 1 and row["synthetic_usage_tokens"] == 14
        assert row["request_body_bytes"] > row["projected_bytes"] * 2
    assert rows["invalid_400", mode]["http_trace"] == ["400"]
    assert rows["invalid_400", mode]["logical_results"] == ["nonretryable_error"]


def test_logical_threshold_alone_does_not_bound_retry_volume(rows):
    assert metric(rows, "continuous_429") == (12, 9, 4)
    assert metric(rows, "continuous_429", "synthetic_usage_tokens") == (0, 0, 0)
    limited = rows["continuous_429", "reserved"]
    assert "attempt_limit" in limited["skipped"]
    assert limited["logical_entries"] == limited["budget"]["logical"]
    assert limited["projected_bytes"] == limited["logical_entries"] * study.UNIT


def test_utf8_schema_bytes_exact_boundary_and_rejection(rows):
    assert metric(rows, "byte_exact") == (3, 3, 2)
    assert metric(rows, "byte_short") == (1, 1, 0)
    assert rows["byte_exact", "reserved"]["projected_bytes"] == 2 * study.UNIT
    assert rows["byte_short", "reserved"]["budget"]["input_bytes"] == 0
    assert "byte_limit" in rows["byte_short", "reserved"]["skipped"]


def test_expiration_interrupts_transport_and_retry_backoff(rows):
    assert metric(rows, "slow_first") == (2, 2, 1)
    assert rows["slow_first", "reserved"]["http_trace"] == ["interrupted"]
    assert rows["backoff", "reserved"]["http_trace"] == ["503"]
    assert metric(rows, "backoff") == (2, 2, 1)
    for case in ("slow_first", "backoff"):
        assert "timeout" in rows[case, "reserved"]["skipped"]
        assert "ok" not in rows[case, "reserved"]["logical_results"]


@pytest.mark.parametrize("mode", MODES)
def test_cancellation_propagates_and_debits_started_attempt(rows, mode):
    row = rows["cancel", mode]
    assert row["logical_results"][0] == "cancelled"
    assert row["interrupted_posts"] == 1
    assert row["posts"] == row["logical_entries"] == (2 if mode == "legacy" else 1)
    assert row["http_trace"][0] == "interrupted"


def test_siblings_share_one_turn_but_parallel_contexts_are_independent(rows):
    assert metric(rows, "shared_calls") == (9, 3, 3)
    assert metric(rows, "shared_attempts") == (9, 9, 3)
    assert metric(rows, "isolated_turns") == (6, 4, 4)
    assert metric(rows, "fake", "logical_entries") == (3, 2, 2)
    assert metric(rows, "fake") == (0, 0, 0)
    assert metric(rows, "contextual_stream") == (2, 1, 1)


@pytest.mark.parametrize("mode", MODES)
async def test_context_overflow_rejected_before_http(mode):
    case = study.Case("oversized")
    cfg = study.settings(mode, case)
    ctx = TurnContext()
    async with study.intercepted(cfg, case) as (provider, wire):
        with turn_context(ctx), pytest.raises(ContextOverflow):
            await ContextualLLM(provider, cfg).generate([{"role": "user", "content": "问" * 7000}])
    assert not wire.requests and not provider.sizes


@pytest.mark.parametrize("mode", MODES)
def test_real_chat_policy_and_local_order(rows, mode):
    for name in ("faq", "faq_transient"):
        row = rows[name, mode]
        assert row["policy_answer"] and not row["side_effect"]
        assert row["completed_stages"][-2:] == ["answer", "verify"]
    local = rows["local_only", mode]
    assert local["posts"] == local["logical_entries"] == 0
    assert local["verified_order"] and local["tool_attempts"] == 2
    assert sorted(local["tool_runs"]) == ["mcp_store_hours", "track_shipment"]
    assert not local["side_effect"]


@pytest.mark.parametrize("mode", MODES)
def test_recursive_tool_budget_counts_attempts_and_fallback(rows, mode):
    normal = rows["tools_ok", mode]
    assert normal["observations_returned"] == [0, 1]
    assert normal["tool_runs"] == ["track_shipment", "get_order"]
    assert normal["tool_attempts"] == 2 and normal["verified_order"]
    fallback = rows["tools_fallback", mode]
    assert fallback["tool_attempts"] == 2 and fallback["tool_runs"] == [
        "track_shipment",
        "get_order",
    ]
    assert not fallback["verified_order"] and not fallback["side_effect"]
    duplicate = rows["tools_repeat", mode]
    assert duplicate["stop_reason"] == "no_progress" and duplicate["tool_attempts"] == 3
    assert duplicate["tool_runs"] == ["track_shipment"]


def test_full_turn_under_pressure(rows):
    assert metric(rows, "tools_pressure", "tool_attempts") == (2, 2, 1)
    assert metric(rows, "tools_pressure", "verified_order") == (True, True, True)
    assert "verify" not in rows["tools_pressure", "calls"]["completed_stages"]
    assert rows["tools_pressure", "reserved"]["completed_stages"][-2:] == ["answer", "verify"]
    assert metric(rows, "faq_429_defaults") == (15, 15, 15)
    assert metric(rows, "faq_429") == (15, 15, 4)
    assert all(metric(rows, "faq_429", "policy_answer"))
    assert metric(rows, "faq_429", "synthetic_usage_tokens") == (0, 0, 0)
    assert metric(rows, "faq_transient") == (6, 6, 6)


def test_reserved_thresholds_do_not_create_capacity(rows):
    assert metric(rows, "tiny_limit") == (3, 1, 1)
    assert rows["tiny_limit", "reserved"]["completed_stages"] == ["intent"]
    assert metric(rows, "byte_no_reserve") == (3, 3, 1)
    assert rows["byte_no_reserve", "reserved"]["completed_stages"] == ["intent"]
    assert rows["byte_no_reserve", "reserved"]["skipped"] == ["byte_limit", "byte_limit"]
    assert metric(rows, "default_rate_storm") == (36, 36, 16)


@pytest.mark.parametrize("mode", MODES)
def test_distinct_child_stages_share_only_the_ledger(rows, mode):
    row = rows["mixed_stages", mode]
    assert sorted(row["completed_stages"]) == ["answer", "intent", "tools"]
    assert row["logical_entries"] == row["posts"] == 3
    assert rows["faq_defaults", mode]["posts"] == 5
    assert rows["faq_429_defaults", mode]["policy_answer"]


@pytest.mark.parametrize("mode", MODES)
def test_write_proposal_denied_and_fallback_must_have_capacity(rows, mode):
    denied = rows["tools_write_denied", mode]
    assert denied["tool_attempts"] == 1 and not denied["tool_runs"]
    assert not denied["verified_order"] and not denied["side_effect"]
    stopped = rows["tools_fallback_unfunded", mode]
    assert stopped["tool_attempts"] == 1 and stopped["tool_runs"] == ["track_shipment"]
    assert stopped["incomplete"] and not stopped["verified_order"]


@pytest.mark.parametrize("swallow", [False, True])
async def test_timeout_cannot_reopen_when_clock_tick_lags(monkeypatch, swallow):
    """The loop timer can fire while the ledger still observes the previous tick."""
    from app.core import model_budget
    from app.providers.base import LLMResponse
    from app.providers.fake import FakeLLMProvider

    class LaggingProvider(FakeLLMProvider):
        async def generate(self, messages, **kwargs):
            self.calls.append(messages)
            try:
                await asyncio.Event().wait()
            except asyncio.CancelledError:
                if swallow:
                    return LLMResponse("late output")
                raise

    provider = LaggingProvider()
    ctx = TurnContext()
    cfg = study.settings("reserved", study.Case("lagging", seconds=0.01))
    llm = ContextualLLM(provider, cfg)
    # Freeze only the ledger's view. asyncio.timeout uses the real event loop.
    monkeypatch.setattr(model_budget, "monotonic", lambda: 1234.0)
    with turn_context(ctx):
        for _ in range(2):
            with pytest.raises(model_budget.BudgetExceeded) as denied:
                await llm.generate(study.MESSAGE)
            assert denied.value.reason == "timeout" and not denied.value.retryable
    assert len(provider.calls) == 1
    assert ctx.budget.snapshot()["denied"] == {"timeout": 2}


async def test_chat_disconnect_cancels_http_releases_session_and_commits_no_messages(tmp_path):
    from sqlalchemy import select

    from app.repositories.models import AgentRunRow, MessageRow, SessionLease
    from app.schemas.chat import ChatRequest

    case = study.Case("cancel_chat", route="order", fault="cancel")
    cfg = study.settings("reserved", case)
    async with study.seeded(tmp_path) as app, study.intercepted(cfg, case) as (provider, wire):
        before = await study.effects(app)
        service = study.service_for(app, cfg, provider)
        request = ChatRequest(message=study.ORDER, user_id="u_demo", session_id="cancel-budget")
        turn = asyncio.create_task(service.chat(request, trace_id="cancel-chat"))
        try:
            await asyncio.wait_for(wire.started.wait(), 3)
        finally:
            turn.cancel()
            with pytest.raises(asyncio.CancelledError):
                await turn
        assert wire.requests == ["interrupted"] and len(provider.sizes) == 1
        assert await study.effects(app) == before
        async with app.session_factory() as db:
            assert await db.get(SessionLease, request.session_id) is None
            assert await db.scalar(select(MessageRow)) is None
            details = json.loads(await db.scalar(select(AgentRunRow.details_json)))
            assert details["status"] == "cancelled"


async def test_deadline_replay_retains_only_expected_attempts(tmp_path, monkeypatch):
    from functools import partial

    monkeypatch.setattr(study, "REPORT", tmp_path / "call-budget.json")
    monkeypatch.setattr(study, "timeout_replay", partial(study.timeout_replay, rounds=1))
    await study.main(replay=True)
    assert not study.REPORT.exists()
    artifact = tmp_path / "call-budget-timeout-replay.json"
    report = json.loads(artifact.read_text(encoding="utf-8"))
    assert set(report["trials"]) == {"slow_first", "backoff"}
    assert report["trials"]["slow_first"][0]["http_trace"] == ["interrupted"]
    assert report["trials"]["backoff"][0]["http_trace"] == ["503"]


@pytest.mark.parametrize(
    ("case", "mode", "reason", "posts", "has_evidence"),
    [
        ("tools_pressure", "reserved", "final_reserve", 5, True),
        ("tools_reserve_first", "reserved", "final_reserve", 4, False),
        ("tools_calls_limit", "calls", "call_limit", 2, False),
        ("tools_calls_limit", "reserved", "call_limit", 2, False),
        ("tools_attempt_limit", "reserved", "attempt_limit", 2, False),
        ("tools_byte_limit", "reserved", "byte_limit", 3, False),
        ("tools_retry_cap", "reserved", "attempt_limit", 3, False),
    ],
)
def test_tool_decision_budget_is_distinct_from_provider_outage(
    rows, case, mode, reason, posts, has_evidence
):
    row = rows[case, mode]
    assert row["stop_reason"] == "model_budget_exhausted"
    assert row["tool_stage_skips"] == [reason] and row["budget"]["denied"][reason] >= 1
    assert row["posts"] == posts
    assert row["tool_attempts"] == len(row["tool_runs"]) == int(has_evidence)
    assert row["verified_order"] is has_evidence
    assert row["incomplete"] is not has_evidence and not row["side_effect"]


@pytest.mark.parametrize("mode", MODES)
def test_provider_failure_keeps_its_own_stop_reason(rows, mode):
    row = rows["tools_provider_503", mode]
    assert row["stop_reason"] == "model_unavailable"
    assert row["http_trace"] == ["200", "200", "503", "503", "503", "200", "200"]
    assert not row["tool_stage_skips"] and not row["budget"]["denied"]
    assert row["incomplete"] and not row["verified_order"] and not row["side_effect"]


def test_stop_reason_reflects_the_tool_stage_only(rows):
    # A refusal in the final verifier cannot retroactively change the tool stop.
    row = rows["tools_pressure", "calls"]
    assert row["budget"]["denied"] == {"call_limit": 1}
    assert row["stop_reason"] == "tool_limit" and not row["tool_stage_skips"]
    assert rows["tools_retry_cap", "reserved"]["http_trace"] == ["200", "200", "503"]
    for mode in ("legacy", "calls"):
        assert rows["tools_retry_cap", mode]["stop_reason"] == "model_unavailable"


@pytest.mark.parametrize("timeout", [True, False])
async def test_model_deadline_and_provider_read_timeout_are_distinct(tmp_path, timeout):
    from app.agents.nodes.planner import Planner
    from app.agents.tool_loop import ToolLoop
    from app.core.exceptions import LLMProviderError
    from app.core.model_budget import BudgetExceeded
    from app.providers.fake import FakeLLMProvider

    class Unavailable(FakeLLMProvider):
        async def generate(self, messages, **kwargs):
            if timeout:
                raise BudgetExceeded("timeout")
            raise LLMProviderError("Read timeout", timeout=True)

    cfg = study.settings("reserved", study.Case("tool_deadline"))
    llm = Unavailable()
    async with study.seeded(tmp_path) as app:
        registry = app.chat_service.registry
        loop = ToolLoop(llm, Planner(llm, registry), registry, cfg)
        state = {"user_query": study.ORDER, "session_id": "s", "trace_id": "t", "user_id": "u_demo"}
        updates = [u async for u in loop.stream(state)]
    reason = "model_budget_exhausted" if timeout else "model_unavailable"
    assert updates == [{"plan_tasks": {"loop_stop_reason": reason}}]
