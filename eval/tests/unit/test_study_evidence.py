"""Cross-check cost accounting, de-duplication, citations and policy evidence offline."""

from __future__ import annotations

import json
from copy import deepcopy
from pathlib import Path

import pytest
from qdrant_client import QdrantClient, models

from eval.answers import answer_audit, choice_judge, clause_selector, scope_judge, scope_scores
from eval.knowledge import (
    coverage_cost,
    coverage_study,
    editorial_study,
    index_recovery,
    source_boundary,
)
from eval.models import provider_scores, provider_tools

ROOT = Path(__file__).resolve().parents[2] / "reports/persistent"


def recorded(name):
    return json.loads((ROOT / f"{name}.json").read_text("utf8"))


def test_independent_provider_and_tool_ledgers_rebuild_to_same_totals():
    report = provider_scores.score(ROOT / "provider")
    assert report == recorded("provider/summary")
    assert report["agreement"]["pass"]["agree"] == 398
    assert report["agreement"]["pass"]["n"] == 425
    assert report["policy_calls"]["calls"] + report["tool_calls"]["calls"] == 569
    assert report["strategies"]["synthesis"]["overall"]["both"] == 53
    ranked = provider_tools.report()
    assert ranked == recorded("provider/tool-prefix/summary")
    assert sum(v["prompt"] for v in ranked["arms"].values()) == report["tool_calls"]["prompt"]


@pytest.mark.parametrize(
    "delta", [{"number": 2}, {"id": "changed"}, {"status": 429}, {"miss": 0}, {"charged_nano": 0}]
)
def test_billing_wrong_join_or_invalid_price_aborts(tmp_path, delta):
    first = dict(number=1, arm="a", id="b", prompt_hash="c", status="reserved")
    last = dict(first, status=200, prompt=170, completion=1, hit=0, miss=170, charged_nano=52200)
    events = [first, {**last, **delta}]
    (tmp_path / "usage.jsonl").write_text("".join(json.dumps(x) + "\n" for x in events), "utf8")
    with pytest.raises(
        ValueError, match="reservation missing|corrupt ledger|duplicate or failed|inconsistent"
    ):
        provider_scores.usage(tmp_path)


def test_imbalanced_rejection_is_not_counted_as_accuracy():
    score = scope_scores.score(ROOT)
    assert score == recorded("provider/scope-summary")
    data = score["comparisons"]
    assert set(data) == {"corpus", "window"}
    assert all(k["external"]["n"] == 80 and k["train"]["n"] == 175 for k in data["corpus"].values())
    assert data["window"]["votes"]["external"]["yes"] != data["corpus"]["votes"]["external"]["yes"]
    with pytest.raises(ValueError):
        scope_scores.fit([(0.01, True)])
    assert scope_scores.fit([(0, False), (1, True)]) == 0.5
    points = [dict(id=str(n), scores={"s": 1}, ok=n == 0) for n in range(4)]
    scores = scope_scores.metrics(points, "ok", "s", 0.0)
    assert scores["auc"] == 0.5 and scores["balanced_accuracy"] == 0.5
    assert scores["false_accept"] == 3


@pytest.mark.parametrize("split", ["fit", "hidden"])
def test_frozen_retrieval_reconstructs_each_selector_and_pair(split):
    source = recorded(f"coverage/{split}/ranks")
    chosen = coverage_study.replay(source)
    assert chosen == recorded(f"coverage/{split}/selected-predictions")
    scores = coverage_study.grade(chosen)
    assert scores == recorded(f"coverage/{split}/selected-scores")
    if split == "hidden":
        stats = scores["scores"]["hidden"]["stats"]
        assert len(stats) == 13 and stats["current"]["all3"] == stats["anchor"]["all3"] == 52
        assert stats["current"]["n"] == 60 and stats["current"]["total"] == 72
        timing = coverage_cost.profile(split, 1)
        assert timing["n"] == 72 and timing["rank_agreements"] == 144
        assert all(x["measurements"] == 72 for x in timing["post_bundle"].values())
    for mutated in (chosen["rows"][1:], chosen["rows"] + [chosen["rows"][0]]):
        with pytest.raises(ValueError, match="unaligned"):
            coverage_study.grade({**chosen, "rows": mutated})
    with pytest.raises(ValueError, match="inconsistent"):
        coverage_study.replay({**source, "rows": list(reversed(source["rows"]))})
    with pytest.raises(ValueError, match="foreign"):
        coverage_study.replay({**source, "bank": [*source["bank"], source["bank"][0]]})


def test_scope_judge_cannot_elevate_user_text_and_order_flags_disagreement():
    msg = scope_judge.prompt("问题A", "例外条件B", "B")
    assert msg[0]["role"] == "system" and "问题A" not in msg[0]["content"]
    assert "B 代表全部有依据" in msg[0]["content"]
    assert json.loads(msg[1]["content"]) == {"问题": "问题A", "条款": "例外条件B"}
    records = [
        dict(supported=True, scores=[3, -1], lengths=[11, 11]),
        dict(supported=False, scores=[-2, -1], lengths=[11, 11]),
    ]
    trial = choice_judge.summarize(records)
    assert trial["flips"] == 1 and trial["runs"] == 4
    assert trial["metrics"]["require_agreement"]["blocked_true"] == 1
    assert trial["metrics"]["balanced"]["pairs"] == 1
    with pytest.raises(ValueError):
        choice_judge.summarize(records[::-1])


def test_answer_triage_requires_actual_citations_and_an_exact_one_to_one_vote():
    chunk = recorded("coverage/hidden/ranks")["bank"][0]
    item = {
        "id": "purchase-1",
        "final": "按所引条款执行。",
        "query": "有什么规则？",
        "chunks": [chunk],
        "knowledge_version": chunk["knowledge_version"],
        "final_citations": [chunk["chunk_id"]],
    }
    samples = [
        item,
        dict(item, id="purchase-2", knowledge_version="stale"),
        dict(item, id="purchase-3", final_refused=True),
        dict(item, id="purchase-4", chunks=[chunk, chunk]),
        dict(item, id="purchase-5", final_citations=[]),
    ]
    rows, jobs = answer_audit.prepare(samples)
    assert len(jobs) == 1 and jobs[0]["passage"] == chunk["content"]
    assert "purchase" not in json.dumps(rows)
    with pytest.raises(ValueError):
        answer_audit.prepare([item, item])
    with pytest.raises(ValueError):
        answer_audit.finish(deepcopy(rows), [])
    scored = answer_audit.finish(rows, [dict(id=jobs[0]["id"], scores=[-1, -1], lengths=[2, 2])])
    assert scored["decisions"] == {"review": 1, "citation_review": 3, "refused": 1}


@pytest.mark.parametrize(
    "invalid",
    [
        "{}",
        "error",
        '{"ids":[true]}',
        '{"ids":[0]}',
        '{"ids":[2,2]}',
        '{"ids":[3]}',
        '{"ids":[2],"more":1}',
    ],
)
def test_model_returns_only_existing_unique_one_based_claims(invalid):
    assert clause_selector.parse(invalid, ["a", "b"]) is None
    assert clause_selector.parse('{"ids":[2,1]}', ["a", "b"]) == ["b", "a"]


async def test_publication_rejects_before_embedding_and_retains_previous_version(
    tmp_path, monkeypatch
):
    published = recorded("source-boundary-final")
    cases = list(source_boundary.examples())
    assert published["data_sha256"] == source_boundary.fingerprint(cases)
    assert published["summary"] == source_boundary.rollup(published["rows"])
    # Re-run one example from each surface, including a genuine policy.
    selected = [
        next(c for c in cases if c["group"] == g and c["location"] == s)
        for g in source_boundary.CONDITIONS
        for s in source_boundary.LOCATIONS
    ]
    monkeypatch.setattr(source_boundary, "examples", lambda: iter(selected))
    probe = await source_boundary.exercise(tmp_path)
    assert probe["published"] == published["published"]
    for r in probe["rows"]:
        permitted = r["group"] == "routine"
        assert r["embedded"] == r["citable"] == r["advanced"] == permitted


async def test_publish_approval_does_not_establish_truth(tmp_path):
    snapshot = recorded("editorial-release")
    assert editorial_study.summarize(snapshot["rows"]) == snapshot["summary"]

    async def approved(condition):
        return await editorial_study.attempt(tmp_path / condition, "reviewed", condition)

    assert not (await approved("switch"))["visible"]
    assert not (await approved("withdraw_during_embed"))["visible"]
    assert (await approved("legitimate"))["visible"]
    assert (await approved("approved_mistake"))["visible"]


@pytest.mark.parametrize("condition", index_recovery.SCENARIOS)
def test_index_oracle_detects_silent_corruption_offline(condition):
    # Exercise the evaluator itself in Qdrant local mode, never a network database.
    store = QdrantClient(":memory:")
    try:
        store.create_collection(
            "demo", vectors_config=models.VectorParams(size=2, distance=models.Distance.COSINE)
        )
        key = "98a011d2-8aff-4559-b403-15b934b6bffc"
        store.upsert(
            "demo",
            points=[
                models.PointStruct(
                    id=key,
                    payload={"content": "fee", "knowledge_version": "2026"},
                    vector=[1.0, 0.0],
                )
            ],
        )
        expected = {key: store.retrieve("demo", [key], with_payload=True, with_vectors=True)[0]}
        assert index_recovery.healthy(store, "demo", expected, "2026", 2)
        index_recovery.inject(store, "demo", condition, key, 2)
        assert index_recovery.healthy(store, "demo", expected, "2026", 2) == (condition == "normal")
    finally:
        store.close()
