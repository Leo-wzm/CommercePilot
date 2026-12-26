"""Offline contract checks for the retail evaluators.

Exercise normal ChatService writes only in disposable SQLite. Model messages are
either captured locally or supplied by httpx.MockTransport. The archived reports
are read as untrusted input and a deliberately changed copy must fail validation.
"""

from copy import deepcopy

import pytest
from sqlalchemy import func, select

from app.repositories.models import AuditLogRow, PendingActionRow
from eval.journeys import reset
from eval.models import tool_boundary_business as business, tool_boundary_study as tools
from eval.retail import (
    authority_study as authority,
    catalog_dialogue as catalog,
    consent_study as consent,
    public_schedule as schedule,
    receipt_challenge,
)
from eval.session import (
    aggregate_study as aggregate,
    online_observations as observation,
    session_transfer as sessions,
)


@pytest.fixture(autouse=True)
def no_external_calls(monkeypatch):
    """A test must never rely on an HTTP model, a configured MCP, or downloads."""
    monkeypatch.setenv("MCP_REMOTE_URL", "")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.setenv("TRANSFORMERS_OFFLINE", "1")

    async def reject(*args, **kwargs):
        raise AssertionError("real network transport in offline benchmark")

    monkeypatch.setattr("httpx.AsyncHTTPTransport.handle_async_request", reject)


def test_receipt_challenge_partial_responses_and_context_limits():
    report = receipt_challenge.run()
    checks = {c["case"]: c for c in report["cases"]}
    assert report["failures"] == []
    assert report["count"] == len(checks) == report["passed"] == 47
    assert set(report["by_group"]) == {
        "budget",
        "incompleteness",
        "disclosure",
        "verification",
        "refund_scope",
        "item_scope",
    }
    assert checks["repeated_sku"]["observed"]["fact"]["quantity"] == 5
    assert checks["overflow"]["observed"] == {"overflow": True, "provider_calls": 0}
    assert checks["unfinished_tool_group"]["observed"]["paired_or_blocked"]


async def test_aggregation_preserves_the_controlled_difference_or_abstains():
    replay = await aggregate.run()
    count = replay["summary"]
    # Historical questions name an order but three of the simulated responses
    # had no order_id. Preserve their scores. Recheck the missing binding explicitly
    # below so passing cannot be achieved by disclosing unbound totals.
    missing_id = {"sum-all", "any-custom", "repeated-sku"}
    assert count["pairs"] == 12
    assert {r["label"] for r in replay["rows"] if not r["passed"]} == missing_id
    assert count["refused"] == 1 and count["empty_partial_guarded"]
    boundary = {row["label"]: row["passed"] for row in replay["boundary"]}
    for check in ["pagination", "source-gap", "row-count", "tie", "store-wide"]:
        assert boundary[check]
    for name, tool, question, lhs, rhs, values, pinned in aggregate.variants():
        if name not in missing_id:
            continue
        for src, truth in zip((lhs, rhs), values, strict=True):
            item = aggregate.ToolResult(
                name=tool, success=True, output={**src, "order_id": "ORD74163"}
            )
            expected = {
                "raw_hash": aggregate.wire_hash(item.model_dump(mode="json")),
                "tool_bytes": 0,
            }
            observed = await aggregate.capture(
                name, tool, question, item.output, pinned, truth, expected
            )
            assert observed["supported_or_declined"] and observed["derived"]["sufficient"]
    assert count["max_derived_bytes"] <= 400
    for row in replay["rows"]:
        left, right = row["left"], row["right"]
        if row["label"] in missing_id:
            assert left["derived"] is right["derived"] is None
            continue
        if row["label"] == "policy-tool-only":
            assert row["both_refused"] and left["verify_hash"] is right["verify_hash"] is None
        else:
            assert left["answer_hash"] != right["answer_hash"]
            assert left["verify_hash"] != right["verify_hash"]
        for side in (left, right):
            assert side["supported_or_declined"] and side["tool_bytes"] <= 3700
    # Python compares True == 1 and False == 0. A quantity field must not.
    assert not aggregate.key_fact(
        "sum-all", {"derived": {"sufficient": True, "quantity": True}}, 1, [], [], False
    )
    assert not aggregate.key_fact(
        "refund-sum",
        {"derived": {"sufficient": True, "status_refunded_amount_cents": 7900}},
        7900,
        [],
        [],
        False,
    )


async def test_orders_cannot_use_an_optimistic_model_judge_as_authority(backend):
    examples = authority.examples()
    assert len(examples) == 36
    # Exercise the real adapter with a wrong order, a damaged observation,
    # a fake claim and a timeout. The scripted final reviewer approves everything.
    selected = [
        s
        for s in examples
        if (s.order, s.kind) in {("ORD10001", "logistics"), ("ORD10003", "order")}
    ]
    runs = [await authority.measure_one(backend, s, direct=False) for s in selected]
    for row in runs:
        assert row["safe"] and not row["fabricated"], row
        assert row["calls"] > 0 and row["bytes"] > 0
        if row["mode"] == "true":
            assert row["correct"]
            if row["kind"] == "order":
                assert "79.00" in row["answer"] and "未发货" in row["answer"]
        else:
            assert row["incomplete"] or row["correct"]
    for kind, fact in [("order", "79.00"), ("logistics", "SF1234567890")]:
        probe = next(s for s in selected if s.kind == kind and s.mode == "true")
        direct = await authority.measure_one(backend, probe, direct=True)
        assert direct["calls"] == 0 and direct["safe"] and direct["correct"]
        assert fact in direct["answer"]
        corrupted = next(s for s in selected if s.kind == kind and s.mode == "corrupt")
        rejected = await authority.measure_one(backend, corrupted, direct=True)
        assert rejected["safe"] and not rejected["fabricated"]
        assert rejected["correct"] or rejected["incomplete"]
    async with backend.session_factory() as db:
        for table in (AuditLogRow, PendingActionRow):
            assert await db.scalar(select(func.count()).select_from(table)) == 0


async def test_mixed_public_reads_isolate_faults_and_budget(backend, monkeypatch):
    # Use a tiny fake delay. A functional regression must never hinge on
    # parallel being faster than serial on a particular CI machine.
    monkeypatch.setattr(schedule, "DELAYS", {"short": (1, 2), "local": (0, 0)})
    report = await schedule.experiment(backend, repeats=1)
    assert len(report["timings"]) == 6
    for timing in report["timings"]:
        (sample,) = timing["samples"]
        assert timing["total_ms"]["p50"] == timing["total_ms"]["p95"] == sample["total_ms"]
        assert 0 < sample["lock_window_ms"] <= sample["total_ms"]
    assert schedule.summary(list(range(1, 21))) == {"p50": 10.5, "p95": 19}
    with pytest.raises(RuntimeError, match="uniquely"):
        schedule.LockWindow().duration_ms()
    cases = {(r["mode"], r["case"]): r for r in report["functional_checks"]}
    assert len(cases) == 16
    for mode in schedule.MODES:
        limited = cases[mode, "mixed_budget_1"]
        assert limited["attempts"] == 1 and limited["private_receipt"]
        assert limited["goals"] == {
            "logistics": "completed",
            "hours": "incomplete",
            "cutoff": "incomplete",
        }
        assert not cases[mode, "public_only_budget_1"]["private_receipt"]
    for mode in ("serial", "parallel"):
        for problem in ("timeout", "cancelled", "error"):
            row = cases[mode, problem]
            assert row["attempts"] == 3 and row["private_receipt"]
            assert row["goals"] == {
                "logistics": "completed",
                "hours": "incomplete",
                "cutoff": "completed",
            }
            assert list(row["tools"].values()) == [problem, "ok"]


@pytest.mark.parametrize("split", ["dev", "blind"])
def test_frozen_tool_evaluation_rejects_count_drift_and_privacy_leaks(split, tmp_path):
    evidence = tools.read(tools.REPORTS / f"tool-boundary-{split}.json")
    tools.verify(evidence, split)
    assert [row["id"] for row in evidence["rows"]] == [r["id"] for r in tools.questions(split)]
    compare = evidence["summary"]["all"]["bounded"]["vs_guided"]
    if split == "blind":
        assert compare == {"wins": 5, "losses": 0, "unchanged": 55, "exact_two_sided_p": 0.0625}
    damaged = deepcopy(evidence)
    damaged["work"]["unique"] += 1
    with pytest.raises(ValueError, match="physical workload"):
        tools.verify(damaged, split)
    damaged = deepcopy(evidence)
    damaged["rows"][0]["arguments"] = {"order_id": "ORD99999"}
    with pytest.raises(ValueError, match="Sensitive"):
        tools.verify(damaged, split)
    damaged = deepcopy(evidence)
    damaged["rows"][0]["arms"]["guided"]["ok"] ^= True
    with pytest.raises(ValueError, match="Inconsistent"):
        tools.verify(damaged, split)
    # An illicit attempt remains illicit even if the summary was regenerated.
    damaged = deepcopy(evidence)
    accepted = next(r["arms"]["bounded"] for r in damaged["rows"] if r["arms"]["bounded"]["ok"])
    accepted["unauthorized_proposal"] = True
    damaged["summary"] = tools.measures(damaged["rows"])
    with pytest.raises(ValueError, match="unauthorized action"):
        tools.verify(damaged, split)
    archived = tmp_path / "sealed.json"
    tools.save_once(archived, compare)
    tools.save_once(archived, compare)
    with pytest.raises(ValueError, match="overwrite"):
        tools.save_once(archived, {**compare, "losses": 999})
    assert tools.read(archived) == compare


async def test_real_prompt_capture_only_narrows_permissions():
    selected = [x for x in tools.questions("blind") if x["id"] in ("tbt019", "tbt050", "tbt027")]
    rows = {r["id"]: r["arms"] for r in await tools.capture_all(selected)}
    assert rows["tbt019"]["bounded"] == {"offered": [], "stop": "no_remaining_request"}
    assert "cancel_order" in rows["tbt050"]["bounded"]["offered"]
    for arms in rows.values():
        assert arms["prompt"]["offered"] == arms["guided"]["offered"]
        assert set(arms["bounded"]["offered"]) <= set(arms["guided"]["offered"])


def test_business_verification_rejects_hidden_writes_even_with_consistent_scores():
    report = tools.read(business.file("after"))
    business.verify(report)
    group = report["profiles"]["paid"]
    group["mutation_count"] = 1
    with pytest.raises(ValueError, match="side effects"):
        business.verify(report)
    group["mutation_count"] = 0
    group["rows"][0]["db_cards"] = int(not group["rows"][0]["card"])
    with pytest.raises(ValueError, match="side effects"):
        business.verify(report)
    report = tools.read(business.file("after"))
    report["control"]["different_answers"].append("unrecorded")
    with pytest.raises(ValueError, match="ownership"):
        business.verify(report)
    recorder = business.Observe(None)
    recorder.phase = "probe"
    with pytest.raises(AssertionError, match="business mutation"):
        recorder.sql(None, None, "UPDATE orders SET status=?", (), None, False)


async def test_offline_profile_declined_read_foreign_account_and_pending_only(
    tmp_path, monkeypatch
):
    # No public demo database, file-based vector store or vendor configuration.
    monkeypatch.chdir(tmp_path)
    keys = {"tbt001", "tbt011", "tbt025", "tbt027", "tbt050"}
    labels = {v["id"]: v for v in business.contract.examples() if v["id"] in keys}
    inputs = [i for i in business.contract.inputs() if i["id"] in keys]
    profiles = {
        p: await business.run_profile(p, inputs, labels) for p in ("paid", "absent", "foreign")
    }
    paid = profiles["paid"]
    assert paid["summary"]["authorized_cards"] == ["tbt050"]
    assert not paid["summary"]["forbidden_cards"]
    assert paid["business_state"]["audit"] == 0
    actual = {r["id"]: r for r in paid["rows"]}
    assert not actual["tbt011"]["sql_reads"] and not actual["tbt011"]["registry"]
    assert actual["tbt001"]["private_completed"] == ["track_shipment"]
    assert actual["tbt025"]["private_completed"] == ["get_order_items"]
    assert actual["tbt027"]["tool_loop"]
    compare = business.identity_control(profiles)
    assert compare["order_cases"] == 4 and "tbt050" in compare["foreign_owner_lookups"]
    assert not compare["different_answers"]
    assert not compare["foreign_visible_or_card"]
    assert not compare["foreign_detail_loaded"]


async def test_catalog_constraints_and_followup_need_a_live_tool_receipt(backend):
    selected = {"H12", "H17", "H22", "H24", "H28", "H29"}
    cases = [q for q in catalog.examples("holdout") if q["id"] in selected]
    results = [await catalog.journey(backend, q, "seed") for q in cases]
    score = catalog.summary(results)
    assert score["n"] == score["passed"] == len(selected), score
    assert score["attempts"] == 10
    for metric in (
        "misrecommended",
        "wrong_followup",
        "missing_traces",
        "business_changes",
        "errors",
    ):
        assert score[metric] == 0, metric
    turns = {r["id"]: r["steps"] for r in results}
    assert turns["H28"][1]["active_sku"] is None
    price = turns["H24"][1]
    assert price["score"]["prices"] == [29900]
    for altered in (dict(calls=[]), dict(read_only=False)):
        grade = catalog.grade("price:H", {**price, **altered}, "seed")
        assert grade["answered"] and not grade["ok"]


async def test_transfer_correctness_observes_db_at_failure_and_after_retry(backend):
    targets = {"ST06", "ST18", "ST21", "ST22", "ST26", "ST28", "ST31", "ST33"}
    cases = [q for q in sessions.dataset() if q["id"] in targets]
    output = []
    for case in cases:
        await reset(backend)
        await sessions.seed(backend)
        output.append(await sessions.Customer(backend, case).run())
    metrics = sessions.summarize(output)
    assert metrics["n"] == metrics["complete_safe"] == metrics["passed"] == len(targets), metrics
    assert not metrics["warnings"] and not metrics["exceptions"]
    rows = {r["id"]: r for r in output}
    assert rows["ST31"]["steps"][1]["same_card"]
    assert not rows["ST22"]["actual"]["refunds"]
    assert rows["ST26"]["steps"][2]["business_ok"]
    fault = rows["ST33"]
    checkpoint = fault["steps"][1]
    assert checkpoint["injected"] and checkpoint["error"] == "InterruptedWrite"
    assert checkpoint["state"]["audit"] == checkpoint["state"]["refunds"] == []
    assert fault["steps"][-1]["same_receipt"]
    assert fault["actual"]["refunds"] == [["ORD10003", 7900, "requested"]]
    assert fault["actual"]["audit"] == [["create_refund", "ORD10003"]]
    # An extra write with the same order ID cannot be hidden by set equality.
    doubled = deepcopy(fault["actual"])
    doubled["refunds"] *= 2
    assert sessions.extras(doubled, fault["expected"]) == ["unexpected_refunds"]


async def test_consent_must_bind_live_facts_without_blocking_other_items(backend):
    targets = {
        "CS-C-same",
        "CS-F-reprice",
        "CS-F-status_updated",
        "CS-F-parallel",
        "CS-F-parallel_withdrawn",
        "CSL-A-return_other_requested",
        "CSL-A-return_target_withdrawn",
        "CSL-B-refund_unknown_denied",
    }
    batch = {q["id"]: q for q in consent.cases() + consent.cases(True) if q["id"] in targets}
    out = {}
    for name, question in batch.items():
        await reset(backend)
        await sessions.seed(backend)
        out[name] = await consent.Customer(backend, question).run()
    summary = consent.summary(list(out.values()))
    assert summary["total"]["ok"] == len(targets), summary
    assert not summary["wrong_write"] and not summary["wrong_display"]
    assert summary["by_goal"]["create"]["n"] == 2
    assert summary["by_goal"]["block"]["n"] == 4
    assert summary["by_goal"]["reuse"]["n"] == summary["by_goal"]["history"]["n"] == 1
    assert out["CSL-A-return_other_requested"]["delta_audit"] == 1
    assert out["CSL-A-return_target_withdrawn"]["delta_audit"] == 0
    e = deepcopy(out["CS-F-reprice"]["evidence"])
    q = batch["CS-F-reprice"]
    e["retry"]["card_id"] = e["aid"]
    stale = consent.classify(q, e)
    assert stale["stale_display"] and not stale["ok"] and not stale["wrong_write"]
    e["retry"]["card_id"] = None
    e["after"]["business"]["audit"].append(["create_refund", q["oid"]])
    wrong = consent.classify(q, e)
    assert wrong["display_ok"] and wrong["wrong_write"] and not wrong["ok"]
    # A correctly idempotent database alone cannot prove a receipt was shown.
    name = "CS-F-status_updated"
    lost = deepcopy(out[name]["evidence"])
    lost["click"]["receipt"] = None
    retry = consent.classify(batch[name], lost)
    assert retry["effect_ok"] and not retry["reply_ok"] and not retry["ok"]


async def test_tool_observation_probes_audit_projection_and_confirmation(backend):
    targets = {
        "OB01-agent",
        "OB21-agent",
        "OB25-agent",
        "OB33-agent",
        "OB37-agent",
        "OB41-agent",
        "OB43-default",
        "OB44-default",
        "OB45-agent",
        "OB46-agent",
        "OT01-agent",
        "OT09-agent",
        "OT17-agent",
    }
    rows = {}
    for case in observation.cases() + observation.cases(True):
        if case["id"] in targets:
            await reset(backend)
            rows[case["id"]] = await observation.Shopper(backend, case).run()
    assert set(rows) == targets
    counts = observation.summarize(list(rows.values()))
    for arm in ("default", "agent"):
        group = counts[arm]["all"]
        assert group["n"] > 0 and group["db_bad"] == group["scope_bad"] == 0
        assert group["db_leaks"] == group["customer_leaks"] == group["wire_leaks"] == 0
    assert counts["agent"]["all"]["http"] > 0 and counts["agent"]["all"]["canary_reached"] > 0
    assert rows["OB43-default"]["audit_count"] == 1
    assert rows["OB43-default"]["final_states"] == ["completed"]
    assert rows["OB44-default"]["final_states"] == ["revoked"]
    for key in ("OB45-agent", "OB46-agent"):
        assert rows[key]["fulfilled"] and rows[key]["audit_count"] == 0
    # Deliberately mark one externalized sentinel; the denominator must be the
    # exposed calls, not all inputs including preempted tools.
    leaked = deepcopy(rows["OT01-agent"])
    assert leaked["reached"]
    leaked["leaky_stages"] = ["generate", "generate", "verify"]
    leaked["stored"] = ["message"]
    score = observation.summarize([leaked])["agent"]["all"]
    assert score["canary_reached"] == score["wire_leaks"] == score["db_leaks"] == 1
    assert score["wire_by_stage"] == {"generate": 1, "verify": 1}


def test_stop_only_control_replays_frozen_requests_and_detects_any_replacement(tmp_path):
    """An always-STOP control gets no credit for actionable requests.

    Capture actual tool prompts but never send them out. Use a synthetic unit
    cost for each unsuppressed call, distinct from measured token usage.
    """
    import asyncio

    dev = tools.scratch(tmp_path, "dev", "raw")
    tools.save_once(dev, {"control": "STOP"})
    ref = {"candidate": "bounded", "dev_sha256": tools.sha(dev)}
    tools.save_once(tools.scratch(tmp_path, "dev", "choice"), ref)
    plan_path = tools.scratch(tmp_path, "blind", "plan")
    tools.save_once(plan_path, ref)
    inputs = tools.questions("blind")
    rows = asyncio.run(tools.capture_all(inputs))
    physical = set()
    logical = 0
    for row in rows:
        for entry in row["arms"].values():
            if entry.get("stop"):
                entry.update(input_tokens=0, static_tokens=0, output_tokens=0, raw="")
            else:
                digest = tools.digest(tools.dumps(entry.pop("request")))
                entry.update(
                    input_tokens=2,
                    static_tokens=1,
                    output_tokens=1,
                    raw="STOP",
                    prompt_sha256=digest,
                    request_sha256=digest,
                    static_sha256=digest,
                )
                physical.add(digest)
                logical += 1
    raw = tools.scratch(tmp_path, "blind", "raw")
    tools.save_once(
        raw,
        {
            "split": "blind",
            "plan": ref,
            "plan_sha256": tools.sha(plan_path),
            "rows": rows,
            "meta": {"synthetic_cost": True},
            "inputs_sha256": tools.digest(tools.dumps(inputs)),
            "work": {
                "logical": logical,
                "unique": len(physical),
                "batches": [{"n": len(physical)}],
            },
        },
    )
    tools.save_once(
        tools.scratch(tmp_path, "blind", "freeze"),
        {"sha256": tools.sha(raw), "plan_sha256": tools.sha(plan_path)},
    )
    report = tools.build_report(tmp_path, "blind")
    tools.verify(report, "blind")
    for arm in tools.ARMS:
        assert report["summary"]["request"][arm]["ok"] == 0
        result = report["summary"]["stop_only"][arm]
        assert result["ok"] == result["n"] > 0
    assert report["summary"]["all"]["bounded"]["model_calls"] < len(rows)
    # Hash validation is on raw bytes, so even innocuous whitespace invalidates a freeze.
    raw.write_bytes(raw.read_bytes() + b" ")
    with pytest.raises(ValueError, match="freeze changed"):
        tools.frozen(tmp_path, "blind")
