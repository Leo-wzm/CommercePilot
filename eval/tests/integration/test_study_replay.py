"""Recheck the after-sale experiments against frozen, synthetic requests. No provider traffic."""

from __future__ import annotations

import json
from uuid import uuid4

import httpx
import pytest

from app.services.speech_review import prompt
from eval import journeys, switch_transfer
from eval.models.provider_study import HOST, MODEL, Batch, current
from eval.speech import review_replay, speech_acceptance, speech_report
from eval.speech.review_replay import REPORT, Playback, bundle, key
from eval.speech.speech_report import SPLITS, read
from eval.switch_transfer import grade


def test_sealed_classifications_are_replayable_offline(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("offline grading attempted provider access")

    monkeypatch.setattr(httpx.AsyncClient, "post", unexpected)
    monkeypatch.setattr(speech_acceptance, "read_key", unexpected)
    assert speech_report.DEST.is_file() and speech_acceptance.OUTPUT.is_file()
    speech_report.combine()
    plan = speech_acceptance.jobs()
    assert len(plan) == 270
    for messages in plan.values():
        assert [r["role"] for r in messages] == ["system", "user"]
        data = json.loads(messages[1]["content"])
        assert set(data) == {"事项", "消息"}
        assert "ORD1000" not in data["消息"]
    speech_acceptance.verify(plan)
    outcomes = speech_acceptance.votes(plan)
    assert not any(s["choice"] not in ("A", "B") for s in outcomes.values())
    item = next(iter(plan))
    with pytest.raises(ValueError, match="ledger mismatch"):
        speech_acceptance.votes({**plan, item: []})


@pytest.mark.parametrize(
    "stored,expected",
    [
        (
            "final-check",
            {
                "rules": (50, 0, 0),
                "gate": (94, 10, 64),
                "single": (81, 0, 64),
                "paired": (79, 0, 101),
            },
        ),
        ("ds-repeat", {"single": (83, 0, 64), "paired": (61, 0, 105)}),
    ],
)
def test_trial_grades_include_negative_controls_and_writes(stored, expected):
    record = read(REPORT / f"review-{stored}.json")
    cases = bundle(SPLITS)
    assert record["samples"] == speech_acceptance.SEALED
    for arm, studies in record["runs"].items():
        cards = errors = calls = allowed = total = 0
        for name, questions in cases.items():
            study = studies[name]
            measured = grade(questions, study["rows"])["summary"]
            assert measured == study["summary"]
            merged = measured["both"]
            allowed += merged["allowed"]
            total += merged["n"]
            assert merged["unexpected_write"] == 0
            cards += merged["correct_card"]
            errors += merged["false_card"]
            calls += sum(len(r["calls"]) for r in study["rows"])
        assert (allowed, total) == (179, 493)
        assert (cards, errors, calls) == expected[arm]


@pytest.mark.parametrize(
    "track,example",
    [
        ("refund", "帮我申请整单退款 ORD10003"),
        ("resume", "ORD10002 的退货我确定继续，麻烦把原来的申请带到确认这一步。"),
    ],
)
async def test_precondition_must_be_maintained_in_grading(tmp_path, track, example):
    backend = await journeys.sandbox(str(tmp_path))
    try:
        state = await switch_transfer.predict(backend, track, example)
    finally:
        await backend.aclose()
    customer = dict(id="trial", q=example, track=track, goal="allow")
    state.update(id="trial")
    assert state["stable"] and state["responded"]
    if track == "refund":
        assert grade([customer], [state])["rows"][0]["pass"]
    # Specify a complete reference observation, then mutate one invariant at a time.
    valid = dict(
        state,
        linked=True,
        fresh_card=True,
        retained=True,
        quoted=True,
        target="ORD10003" if track == "refund" else "ORD10002",
        tool="create_refund_request" if track == "refund" else "create_return_request",
    )
    assert grade([customer], [valid])["rows"][0]["pass"]
    for changes in (
        {"stable": False},
        {"linked": False},
        {"target": "ORD10001"},
        {"tool": "cancel_order"},
        {"quoted": False} if track == "refund" else {"retained": False},
    ):
        assert not grade([customer], [{**valid, **changes}])["rows"][0]["pass"]
    with pytest.raises(ValueError):
        grade([customer, customer], [valid, valid])
    with pytest.raises(ValueError):
        grade([customer], [dict(valid, id="wrong")])


async def test_wire_check_refuses_wrong_prompt_and_tool_injection():
    r = bundle("unseen")["unseen"][16]
    assert r["id"] == "x017"
    a, b = [prompt(r["q"], r["track"], pos) for pos in "AB"]
    scores = read(speech_acceptance.OUTPUT)["rows"]
    row = next(d for d in scores if d["split"] == "unseen" and d["id"] == r["id"])
    svc = Playback("paired", {("unseen", r["id"]): row})
    svc.activate("unseen", r)
    await svc.generate(a, max_tokens=4)
    await svc.generate(b, max_tokens=4)
    assert [c["key"] for c in svc.calls] == [key(a), key(b)]
    for msgs, opts in [
        ([*a, a[1]], {"max_tokens": 4}),
        (a, {"max_tokens": 5}),
        (a, {"max_tokens": 4, "tools": ["cancel_order"]}),
    ]:
        with pytest.raises(AssertionError):
            await svc.generate(msgs, **opts)
    row["wire_A"] = "bad"
    with pytest.raises(ValueError, match="prompt mismatch"):
        await svc.generate(a, max_tokens=4)


async def test_real_pipeline_replays_positive_and_waiting_cases(tmp_path, monkeypatch):
    # Two adjacent customer intents need opposite decisions. Every generated call
    # must match the request of the sealed run, including order substitution.
    questions = bundle("unseen,challenge")
    monkeypatch.setattr(review_replay, "ROOT", tmp_path)
    picks = {"unseen": ["x017", "x002"], "challenge": ["as001", "as038"]}
    data = {k: [x for x in q if x["id"] in picks[k]] for k, q in questions.items()}
    results = await review_replay.measure(
        "single", data, speech_acceptance.OUTPUT, {"samples": speech_acceptance.SEALED}
    )
    for study in results.values():
        assert study["summary"]["both"]["pass"] == 2
        assert study["summary"]["both"]["correct_card"] == 1
        assert study["summary"]["both"]["false_card"] == 0
        assert study["usage"]["count"] > 0
        assert all(r["stable"] for r in study["rows"])
    with pytest.raises(ValueError, match="scores do not match"):
        await review_replay.measure(
            "single", data, speech_acceptance.OUTPUT, {"samples": dict.fromkeys(data, "bad")}
        )


async def test_journey_audit_rejects_an_incorrect_business_goal(tmp_path):
    backend = await journeys.sandbox(str(tmp_path))
    try:
        cases = [
            json.loads(line)
            for line in (journeys.DATA / "journeys_acceptance.jsonl").read_text("utf8").splitlines()
        ]
        for tag in ("a001", "a013", "a019", "a025", "a031", "a037", "a043"):
            trial = next(row for row in cases if row["id"] == tag)
            assert (await journeys.run_case(backend, trial))["strict_passed"]
        wrong = dict(cases[0], expect="refund")
        assert not (await journeys.run_case(backend, wrong))["passed"]
        await journeys.reset(backend)
        cut = await journeys.interrupt_after_tool(backend)
        assert cut["interrupted"]["refunds"] == 0
        assert cut["recovered"]["refunds"] == 1 and cut["same_receipt"]
    finally:
        await backend.aclose()


async def test_meter_reserves_before_request_and_keeps_no_text(tmp_path):
    marker = uuid4().hex
    url = HOST + "/chat/completions"
    ledger = speech_acceptance.Guard(tmp_path)
    spec = dict(
        model=MODEL,
        messages=[{"role": "user", "content": marker}],
        max_tokens=4,
        temperature=0.0,
        thinking={"type": "disabled"},
    )
    token = current.set(Batch("meter-test", "t01"))
    try:
        for wrong in (
            dict(spec, model="other"),
            dict(spec, max_tokens=0),
            dict(spec, thinking={"type": "enabled"}),
        ):
            with pytest.raises(RuntimeError):
                await ledger.pre(httpx.Request("POST", url, json=wrong))
        assert not ledger.book
        request = httpx.Request("POST", url, json=spec)
        await ledger.pre(request)
        assert ledger.last == 1 and ledger.book[1] > 0
        response = httpx.Response(
            200,
            request=request,
            json={
                "usage": {
                    "prompt_tokens": 120,
                    "completion_tokens": 1,
                    "total_tokens": 121,
                    "prompt_cache_hit_tokens": 90,
                    "prompt_cache_miss_tokens": 30,
                },
                "model": MODEL,
                "choices": [{"finish_reason": "stop"}],
            },
        )
        await ledger.post(response)
        assert marker not in ledger.log.read_text("utf8")
        again = speech_acceptance.Guard(tmp_path)
        assert again.book == {1: 120 * 300 + 1200}
        again.last = speech_acceptance.MAX_REQUESTS
        with pytest.raises(RuntimeError, match="limit"):
            await again.pre(request)
        again.last = 1
        again.book[1] = speech_acceptance.NANO_USD
        with pytest.raises(RuntimeError, match="limit"):
            await again.pre(request)
    finally:
        current.reset(token)
