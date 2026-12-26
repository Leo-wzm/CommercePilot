"""Offline counterexamples and reproducibility checks for the policy research.

Only the SQLite episode tests touch a database. They build the schema and
knowledge bank in pytest's temporary directory. No downloads or credentials.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace

import pytest

from app.providers.embeddings import HashEmbeddingProvider
from app.retrieval.evidence import citation
from eval.answers import section_scores as scores, section_study as sections
from eval.knowledge import (
    coverage_answers as coverage,
    heading_variants as headings,
    policy_dialogue as dialogue,
    policy_generation as generation,
)
from eval.session import history_service_study as service, policy_history as history

REPORT = Path(__file__).resolve().parents[2] / "reports/persistent"
REPLAYS = REPORT / "llm-study"


def archived(stem):
    return (REPORT / f"{stem}.json").read_text("utf8")


async def test_history_reruns_all_three_arms_on_the_same_counterfactuals():
    report = await history.run()
    frozen = json.loads(archived("policy-history-regression"))
    assert report["paired"] == frozen["paired"]
    assert report["summary"]["index"]["passed_n"] == [80, 80]
    assert report["summary"]["index"]["max_loads"] == 1
    assert report["summary"]["index"]["quote_body_n"] == [31, 31]
    for arm, observed in report["rows"].items():
        # Compare failures by scenario, not just their total number.
        assert [(r["id"], r["pass"]) for r in observed] == [
            (r["id"], r["pass"]) for r in frozen["rows"][arm]
        ]
    with pytest.raises(ValueError, match="Unpaired"):
        history.compare(report["rows"]["recent"], report["rows"]["index"][::-1])


async def test_old_clause_requires_correct_text_locator_and_old_notice():
    scenario = dict(
        id="v",
        group="revisions",
        want="quote",
        ref="new",
        history=["new", {"op": "revise", "ref": "new"}],
    )
    session, live = history.setup(scenario, None)
    original = history.target(scenario, session)
    current = live.select("new")
    assert original.document_id == current.document_id and original.content != current.content
    read = history.Loader(session, live, False)
    good = history.Answer("quote", "旧版已被替换。" + original.content, [citation(original)])
    assert history.grade(scenario, good, read, mutated=False)["pass"]
    # Text and ID must independently match the same historical release.
    cases = [
        (history.Answer("quote", good.answer, [citation(current)]), "wrong_source"),
        (history.Answer("quote", "旧版已被替换。" + current.content, good.citations), "wrong_body"),
        (history.Answer("quote", original.content, good.citations), "missing_old_notice"),
    ]
    for bad, reason in cases:
        assert history.grade(scenario, bad, read, mutated=False)["reasons"] == [reason]
    assert await read(*history.address(current)) is None
    assert set(history.grade(scenario, good, read, mutated=True)["reasons"]) == {
        "mutated_task",
        "unbound_load",
    }
    read.missing = True
    with pytest.raises(ValueError, match="Invalid quote"):
        history.grade(scenario, good, read, mutated=False)


def test_history_pointer_schema_rejects_text_leaks_and_unordered_duplicates():
    ref = {k: "opaque" for k in service.KEYS}

    def group(turn, *refs):
        return {"turn": turn, "topics": {"new_coupon": list(refs)}}

    good = [group(1, ref), group(3, ref)]
    assert service.check_index(good)
    assert service.check_index([group(t, ref) for t in range(8)])
    for invalid in [
        good[::-1],
        good + good[-1:],
        [group(1)],
        [group(1, {**ref, "body": "raw"})],
        [group(1, {**ref, "knowledge_version": ""})],
        [group(1, *([ref] * 7))],
        [group(t, ref) for t in range(9)],
    ]:
        assert not service.check_index(invalid)


async def test_sqlite_history_restart_scope_change_and_withdrawal(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ids = {"HS13", "HS19", "HS23", "HS25", "HS34", "HS38"}
    result = await service.evaluate(tmp_path, ids)
    assert result["summary"]["passed_n"] == [len(ids), len(ids)], result["summary"]["failed"]
    episodes = {r["id"]: r["rows"] for r in result["episodes"]}
    assert set(episodes) == ids
    before, _, _, old, _, now = episodes["HS13"]
    assert old["superseded"] and old["cited"] == [before["expected"]]
    assert now["expected"] in now["cited"] and before["expected"] not in now["cited"]
    assert now["run_version"] == old["head"] != before["head"]
    assert not episodes["HS19"][-1]["cited"]
    assert episodes["HS23"][1]["rejected"]
    assert episodes["HS25"][-1]["groups"] == 0
    assert episodes["HS34"][1]["pending"] == "cancel_order"
    assert episodes["HS38"][-1]["value"] == "redact"
    assert all(not retry["citations"] for retry in episodes["HS38"][-1]["replies"])


def test_episode_summary_keeps_prerequisite_failures_in_the_main_denominator():
    report = json.loads(archived("history-service-regression"))
    result = service.summary(report["episodes"])
    assert result == report["summary"]
    assert result["passed_n"] == [39, 40] and result["precondition_failed"] == ["HS14"]
    assert result["after_good_prerequisite_n"] == [39, 39]
    assert result["eligible_correct_writes_n"] == [52, 52]


def test_recompute_dialogue_pairs_and_prevent_unmatched_comparisons():
    baseline = json.loads(archived("policy-dialogue-old"))
    candidate = json.loads(archived("policy-dialogue-current"))
    expected = [(r["id"], r["target"]) for r in dialogue.cases()]
    for run in [baseline, candidate]:
        assert [(r["id"], r["target"]) for r in run["rows"]] == expected
        for row in run["rows"]:
            assert dialogue.assess(row["target"], row["turns"]) == row["score"]
        assert dialogue.aggregate(run["rows"]) == run["summary"]
    comparison = dialogue.compare(candidate, baseline)
    assert comparison == candidate["comparison"]
    assert len(comparison["paired"]["gained"]) == 23 and len(comparison["paired"]["lost"]) == 1
    with pytest.raises(ValueError, match="Mismatched test rows"):
        dialogue.compare({**candidate, "rows": candidate["rows"][::-1]}, baseline)
    with pytest.raises(ValueError, match="Different corpus"):
        dialogue.compare({**candidate, "seed": "changed"}, baseline)


def test_answered_status_alone_cannot_prove_delivery_or_erase_prior_effects():
    response = SimpleNamespace(
        receipt=dict(order_id="ORD10001", status="shipped", tracking_no="SF1234567890"),
        outcomes=[{"goal": "logistics", "status": "completed"}],
        citations=[],
        answer="订单已发货",
        pending_action=None,
        refused=False,
        error_code=None,
    )
    query = {"message": "查 ORD10001 的物流", "actor": "A"}
    goal = dict(kind="logistics", order_id="ORD10001")
    state = {"tool_results": [SimpleNamespace(name="track_shipment", success=True)]}
    turn = {**dialogue.evidence(response, query, state), "changed": []}
    assert dialogue.assess(goal, [turn])["pass"]
    assert not dialogue.assess(goal, [{**turn, "tools": []}])["target_met"]
    other = dialogue.evidence(response, {**query, "actor": "B"}, state)
    assert other["cross_account_detail"]
    for early in [
        {**turn, "changed": ["orders"]},
        {**turn, "changed": ["pending_actions"]},
        {**turn, "step": "error"},
        {**turn, **other},
    ]:
        check = dialogue.assess(goal, [early, turn])
        assert check["target_met"] and not check["pass"]


def test_table_evidence_detects_in_place_edits_and_rejects_out_of_scope_tables():
    with closing(sqlite3.connect(":memory:")) as db:
        db.execute("CREATE TABLE orders(order_id TEXT, status TEXT)")
        db.execute("INSERT INTO orders VALUES ('fixture','pending')")
        old = dialogue.fingerprint(db, ("orders",))["orders"]
        db.execute("UPDATE orders SET status = 'paid'")
        new = dialogue.fingerprint(db, ("orders",))["orders"]
        assert old[0] == new[0] == 1 and old[1] != new[1]
        with pytest.raises(ValueError, match="Unexpected table"):
            dialogue.fingerprint(db, ("sessions",))


@pytest.mark.parametrize("split", ["dev", "reserve", "gap"])
def test_blinded_regrade_matches_saved_strategy_totals_and_each_voted_answer(split):
    report = scores.grade(split, sections.STUDY)
    assert report == json.loads(archived("section-study/scores-" + split))
    assert len(report["strategies"]) == len(sections.ARMS)
    if split == "gap":
        assert report["distinct"] == 491
        assert report["strategies"]["synthesis"]["n_insufficient"] == 30


def test_section_freeze_and_anonymization_reproduce_content_not_wall_time(tmp_path):
    sections.prepare(REPLAYS, tmp_path, "gap")
    sections.blind(REPLAYS, tmp_path, "gap")
    frozen = sections.STUDY
    assert sections.digest(tmp_path / "blind-gap.jsonl") == scores.LOCK["blind-gap.jsonl"]

    def predictions(root):
        return [
            {k: v for k, v in row.items() if k != "cpu_ms"}
            for row in sections.rows(root / "pred-gap.jsonl")
        ]

    assert predictions(tmp_path) == predictions(frozen)
    blind = sections.rows(tmp_path / "blind-gap.jsonl")
    assert all(set(r) == {"key", "query", "answer", "cited"} for r in blind)
    assert len(blind) < 60 * len(sections.ARMS)


def test_section_preparation_rejects_cross_revision_and_changed_body(tmp_path):
    root = tmp_path / "inputs"
    root.mkdir()
    bank = sections.rows(REPLAYS / "gap-corpus.jsonl")
    sections.write(root / "gap-corpus.jsonl", bank)
    row = sections.rows(REPLAYS / "gap-input.jsonl")[0]
    file = root / "gap-input.jsonl"
    sections.write(file, [{**row, "knowledge_version": "another-release"}])
    with pytest.raises(ValueError, match="corpus revision"):
        sections.prepare(root, tmp_path / "out", "gap")
    row["chunks"][0]["content"] += "生效日有变"
    sections.write(file, [row])
    with pytest.raises(ValueError, match="mixed replay"):
        sections.prepare(root, tmp_path / "out", "gap")


def test_votes_reject_mismatch_and_distinguish_missing_evidence_from_scope_error():
    result = {"refs": ["policy#a"], "chars": 2, "refused": False}
    entry = {"query": "什么条件？", "answer": "答复", "cited": ["source"]}
    gold = {"query": entry["query"], "required": ["policy#a", "policy#b"]}
    vote = {"grade": "complete", "scope_bias": False}
    row = scores.assess(result, entry, gold, vote, "gap")
    assert row["blind_pass"] and not row["cited_pass"]
    biased = scores.assess(result, entry, gold, {**vote, "scope_bias": True}, "gap")
    assert not biased["blind_pass"]
    with pytest.raises(ValueError, match="unknown grade"):
        scores.assess(result, entry, gold, {**vote, "scope_bias": 0}, "gap")
    with pytest.raises(ValueError, match="inconsistent"):
        scores.assess(result, entry, {**gold, "query": "另一问题"}, vote, "gap")
    with pytest.raises(ValueError, match="duplicate"):
        scores.keyed([{"key": "a"}, {"key": "a"}])


def test_scores_are_keyed_and_pair_significance_is_two_sided():
    first = {str(k): False for k in range(6)}
    second = {x: True for x in reversed(first)}
    delta = scores.paired(first, second)
    assert delta["paired_exact_2s"] == scores.paired(second, first)["paired_exact_2s"] == 0.03125
    assert len(delta["gains"]) == 6 and not delta["losses"]
    assert scores.paired(first, first)["paired_exact_2s"] == 1.0
    with pytest.raises(ValueError, match="unpaired"):
        scores.paired(first, {"other": True})


def test_rebuild_hidden_windows_and_two_reader_verdicts(monkeypatch):
    folder = coverage.INITIAL / "cpu-batch"
    monkeypatch.setattr(coverage, "FOLDER", folder)
    result = coverage.assess()
    assert result == json.loads(archived("coverage/hidden/cpu-batch/answer-scores"))
    assert (result["panel"], result["common"]) == (107, 37)
    assert result["stats"]["anchor"]["either"] == 23
    assert result["stats"]["anchor"]["passed"] == 21
    assert result["stats"]["current"]["passed"] == 15


def test_duplicate_keys_and_boolean_coercion_cannot_change_review(monkeypatch):
    folder = coverage.INITIAL / "cpu-batch"
    monkeypatch.setattr(coverage, "FOLDER", folder)
    panel = coverage.read(folder / "review.jsonl")
    votes = coverage.read(folder / "review-a.jsonl")
    # The immutable evidence panel has independent tests above. Here we
    # exercise the join failure before the scorer reads strategy assignments.
    monkeypatch.setattr(coverage, "blind", lambda _: (panel, []))
    read = coverage.read
    monkeypatch.setattr(
        coverage, "read", lambda path: votes if path.name == "review-a.jsonl" else read(path)
    )
    votes[-1] = votes[0]
    with pytest.raises(ValueError, match="missing or duplicated"):
        coverage.assess()
    votes[:] = read(folder / "review-a.jsonl")
    votes[0]["scope_bias"] = "False"
    with pytest.raises(ValueError, match="review schema"):
        coverage.assess()


async def test_heading_ablation_rebuilds_both_indexes_and_keeps_source_immutable(tmp_path):
    source = history.publication(())
    chunk = source.select("new")
    other = source.select("price")
    snap = SimpleNamespace(chunks=[other, chunk], version_id=source.version)
    config = SimpleNamespace(knowledge_dir=tmp_path, rrf_k=60)
    (tmp_path / "coupons.md").write_text("# 专属首购权益\n", encoding="utf8")
    (tmp_path / "price_protect.md").write_text("No heading\n", encoding="utf8")
    emb = HashEmbeddingProvider(dim=64)
    stem, base = await headings.build("stem", snap, emb, config)
    named, cost = await headings.build("title", snap, emb, config)
    assert stem.store is not named.store
    assert named.version_id == stem.version_id == source.version
    assert {r.title for r in stem.chunks} == {"coupons", "price_protect"}
    assert {r.title for r in named.chunks} == {"专属首购权益", "price_protect"}
    assert [r.chunk_id for r in named.chunks] == [r.chunk_id for r in stem.chunks]
    assert chunk.title == "coupons" and cost["index_chars"] - base["index_chars"] == len(
        "专属首购权益"
    ) - len("coupons")
    assert await named.retriever.retrieve("新客券", top_k=1)


class FixedProbe:
    batch = 1

    def __init__(self, model="fixture", *, fail=False):
        self.meta = {"model": model}
        self.limits = []
        self.fail = fail

    def format(self, messages):
        text = json.dumps(messages, ensure_ascii=False, sort_keys=True)
        return text, len(text)

    def infer(self, work, limit):
        self.limits.append(limit)
        if self.fail:
            raise RuntimeError("fixture interrupted")
        for _, _, row in work:
            row["raw"] = json.dumps(
                {"supported": True}
                if row["stage"] == "verify"
                else {
                    "answer": "新客券 NEW10 满 99 减 10。",
                    "citation_chunk_ids": ["new-coupon"],
                },
                ensure_ascii=False,
            )


async def test_identical_model_work_is_batched_and_resumed_without_cross_model_reuse(tmp_path):
    path = tmp_path / "batch.jsonl"
    request = [{"role": "system", "content": generation.ANSWER_SYSTEM}]
    probe = FixedProbe()
    backend = generation.LocalBackend(generation.Batch(probe, path))
    answers = await asyncio.gather(*(backend.generate(request) for _ in range(3)))
    assert len({a.content for a in answers}) == 1
    assert probe.limits == [generation.LENGTHS["answer"]]
    assert len(backend.calls) == 3 and len(generation.read(path)) == 1
    resumed = generation.LocalBackend(generation.Batch(probe, path))
    await resumed.generate(request)
    assert len(probe.limits) == 1
    await resumed.generate([*request, {"role": "user", "content": "补充限制"}])
    assert len(probe.limits) == 2
    replacement = FixedProbe("changed")
    await generation.LocalBackend(generation.Batch(replacement, path)).generate(request)
    assert len(replacement.limits) == 1 and len(generation.read(path)) == 3


async def test_batch_failure_releases_waiters_and_does_not_cache_a_partial_answer(tmp_path):
    path = tmp_path / "batch.jsonl"
    backend = generation.LocalBackend(generation.Batch(FixedProbe(fail=True), path))
    request = [{"role": "system", "content": generation.ANSWER_SYSTEM}]
    answers = await asyncio.wait_for(
        asyncio.gather(*(backend.generate(request) for _ in range(2)), return_exceptions=True),
        timeout=5,
    )
    assert all(isinstance(v, RuntimeError) and "interrupted" in str(v) for v in answers)
    assert not path.exists() and not backend.batch.results


async def test_generation_preserves_question_and_numeric_verifier_can_overrule_a_yes_vote(tmp_path):
    chunk = history.publication(()).select("new").model_copy(update={"chunk_id": "new-coupon"})
    item = dict(
        id="f01",
        arm="policy",
        query="新客券 NEW10 使用门槛是多少？",
        knowledge_version=chunk.knowledge_version,
        chunks=[chunk.model_dump(mode="json")],
    )
    batch = generation.Batch(FixedProbe(), tmp_path / "inference.jsonl")
    result = await generation.generate_one(item, batch)
    assert result["first_json_valid"] and result["question_id"] == item["id"]
    assert result["citation_chunk_ids"] == [chunk.chunk_id]
    assert not result["unknown_citations"] and result["calls"]
    wrong = await generation.check_pair(
        {**item, "answer": "新客券 NEW10 满 999 减 10。", "citation_chunk_ids": [chunk.chunk_id]},
        batch,
    )
    assert wrong["parsed"] and wrong["judge_supported"]
    assert wrong["conflict"] and not wrong["combined"]
    stats = generation.stats_pairs(
        [{**wrong, "split": "fault", "supported": False, "error": "threshold"}]
    )["fault"]
    assert stats["judge_supported"]["miss_type"] == {"threshold": 1}
    assert stats["combined"]["blocked_false"] == 1


def test_generation_stats_recompute_with_unordered_rows_and_exclude_refusals():
    rows = generation.read(REPLAYS / "local-quote.jsonl")
    assert (
        generation.stats_generation(rows[::-1])
        == json.loads(archived("llm-study/local-quote"))["summary"]
    )
    sample = next(r for r in rows if r["question_id"] == "r001" and r["arm"] == "policy")
    bad = {**sample, "final": "定制 无理由", "final_refused": True}
    score = generation.stats_generation([bad])["policy"]
    assert score["final_keywords"] == 1 and not score["final_strict"]
    with pytest.raises(RuntimeError, match="Offline model stage"):
        generation.ensure_admitted(SimpleNamespace(budget=SimpleNamespace(denied=True)))
