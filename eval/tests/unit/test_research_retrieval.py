"""Offline checks of research metrics against sealed, synthetic retail evidence.

Only scores, alternative rankings and final labels are replayed. The small
test providers below are for known decisions and never load model weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock

import pytest

from app.config.settings import Settings
from app.memory import context
from app.retrieval.snapshots import KnowledgeSnapshot, current_snapshot
from app.schemas.retrieval import RetrievedChunk
from eval import evidence_transfer as evidence
from eval.answers import (
    answer_reserve as reserve,
    entailment,
    evidence_answers as answers,
    gap_transfer as gap,
    grounding_summary as grounding,
)
from eval.knowledge import answerability, context_study as topic
from eval.models import intent_runtime, intent_study, local_model_study as local

REPORTS = Path(__file__).resolve().parents[2] / "reports/persistent"
PROBES = REPORTS / "llm-study"


def report(stem):
    return json.loads((REPORTS / f"{stem}.json").read_bytes())


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False), encoding="utf8")


def test_reserve_has_no_labels_in_inference_and_preserves_the_numeric_contrast():
    cases = reserve.examples()
    assert reserve.inputs() == [{"id": r["id"], "query": r["query"]} for r in cases]
    summary = reserve.summary(cases)
    assert summary["rows"] == 50 and summary["answerable"] == 40
    assert summary["groups"] == dict.fromkeys(reserve.GROUPS, 10)
    assert summary["required_positions"] == sum(len(x["evidence"]) for x in cases)
    # A correct price and coupon constraint do not excuse a contradicting addition.
    first = cases[0]
    assert reserve.lexical(first, "不叠加，实际收１５元，券只免基础运费")["lexical_pass"]
    incomplete = reserve.lexical(first, "不叠加，实际收15元")
    assert incomplete["missing"] == ["券范围"]
    assert incomplete["intent_coverage"] == pytest.approx(2 / 3)
    conflict = reserve.lexical(first, first["reference"] + first["counterexample"])
    assert conflict["counterexample_pattern"] and not conflict["lexical_pass"]


def test_repeated_evidence_occupies_a_rank_and_unsupported_has_no_recall():
    cases = reserve.examples()
    first = cases[0]
    a, b = first["required"]
    ranking = [a, a, first["lure"], b]
    partial = reserve.retrieval(first, iter(ranking))
    assert partial == dict(
        document_complete=False, clause_complete=False, clause_recall=0.5, lure_present=True
    )
    assert reserve.retrieval(first, ranking, k=4)["clause_complete"]
    missing = next(x for x in cases if not x["answerable"])
    assert reserve.retrieval(missing, [])["clause_recall"] is None
    with pytest.raises(ValueError, match="positive"):
        reserve.retrieval(first, ranking, k=0)
    with pytest.raises(TypeError, match="sequence"):
        reserve.retrieval(first, a)


def test_reserve_checks_document_revision_not_only_title(tmp_path, monkeypatch):
    samples = reserve.examples()
    samples[0]["evidence"][0]["document_sha256_lf"] = "old"
    path = tmp_path / "test.jsonl"
    answers.write(path, samples)
    monkeypatch.setattr(reserve, "DATA", path)
    with pytest.raises(ValueError, match="reserve changed"):
        reserve.examples()
    # A new hash of a relabelled file is insufficient if the evidence changed.
    monkeypatch.setattr(reserve, "FROZEN", reserve.digest(path.read_text(encoding="utf8")))
    with pytest.raises(ValueError, match="Source mismatch"):
        reserve.examples()


def test_overlap_includes_question_turns_and_deduplicates_before_nearest_match():
    prior, _, _ = reserve._prior(["policy_dialogue"])
    assert len(prior) > 78
    rows = reserve.examples()[:3]
    audit = reserve.overlap(rows)
    assert audit["retrieval_313"]["reference_count"] == 313
    assert audit["within_reserve"]["unique_reference"] == 3
    assert audit["all_reference_sets"]["exact_after_normalizing"] == 0
    with pytest.raises(ValueError, match="Duplicates"):
        reserve.overlap([*rows, dict(rows[0], query=prior[0] + " ！")])


def test_gap_audit_counts_each_missing_type_without_disclosing_annotations(monkeypatch):
    # The frozen comparison manifest includes all turns and both single- and
    # multi-step corpora. Use a short slice for the quadratic overlap check.
    previous = gap._prior()
    assert len(previous) > 313
    monkeypatch.setattr(gap, "_prior", lambda: previous[:9])
    result = gap.audit()
    assert result["rows"] == 60 and result["answerable"] == 30
    assert result["groups"] == {g: {"answerable": 10, "insufficient": 10} for g in gap.GROUPS}
    assert result["within_set"]["exact"] == result["against_prior"]["exact"] == 0
    assert result["inputs_sha256_lf"] == gap.INPUT_SHA
    assert [json.loads(line) for line in gap._jsonl().splitlines()] == [
        {"id": x["id"], "query": x["query"]} for x in gap.examples()
    ]
    # A single spurious cue can perfectly separate this artificial mini-set.
    tiny = [
        dict(query=q, answerable=yes)
        for q, yes in [("可买", True), ("可退", True), ("何时", False), ("几天", False)]
    ]
    cues = gap._surface(tiny)["best_single_rule_correct_in_sample"]
    assert cues["normalized_length"] == 2 and cues["normalized_substring_1_to_3"] == 4
    with pytest.raises(ValueError, match="overlap"):
        gap._overlap([gap._norm("ＮＥＷ１０？")], [gap._norm("new10")], same=False)


@pytest.mark.parametrize(
    "mutation,error",
    [
        ("wrong_gold", "Answerability mismatch"),
        ("overlap", "Invalid near miss"),
        ("missing_reason", "Missing gap description"),
        ("extra_field", "Unexpected schema"),
    ],
)
def test_gap_gold_contract_detects_tampering(monkeypatch, mutation, error):
    data = gap.examples()
    yes = next(r for r in data if r["answerable"])
    no = next(r for r in data if not r["answerable"])
    if mutation == "wrong_gold":
        yes["answerable"] = False
    elif mutation == "overlap":
        yes["lure"] = yes["required"][0]
    elif mutation == "missing_reason":
        no["unsupported_reason"] = ""
    else:
        yes["score"] = 1
    monkeypatch.setattr(gap, "_load", lambda: data)
    with pytest.raises(ValueError, match=error):
        gap.examples()


def test_pairing_reports_improvements_losses_and_shared_pool_limits():
    baseline = report("evidence-transfer-baseline")
    current = report("evidence-transfer-current")
    result = evidence.compare_runs(baseline, current)
    archived = report("evidence-transfer-paired")
    assert result == {k: archived[k] for k in result}
    values = result["summary"]["current"]
    assert values["answerable"] == 48 and values["unanswerable"] == 16
    assert values["document_only"] == values["documents3"] - values["complete3"] == 4
    assert result["paired"]["baseline_to_current"] == {
        "gains": ["et32", "et43"],
        "losses": ["et38"],
        "ties": 45,
        "p_two_sided": 1,
    }
    ceiling = result["shared_pool"]
    assert ceiling["complete_ceiling"] == 48 - len(ceiling["missed_any"]) == 42
    current["rows"][0]["node_candidates"].reverse()
    with pytest.raises(ValueError, match="Different candidates"):
        evidence.compare_runs(baseline, current)
    current["rows"].reverse()
    with pytest.raises(ValueError, match="Mismatched cases"):
        evidence.compare_runs(baseline, current)


def test_budgeted_retrieval_reports_only_timed_paths_and_a_separate_holdout():
    archive = report("evidence-transfer-switch")
    summary = evidence.replay_summary(archive["rows"])
    assert summary == archive["summary"]
    candidate = summary["final"]["candidate"]
    assert candidate["answers"] == 48 and candidate["complete3"] == 45
    assert candidate["gains"] == ["ef20", "ef29", "ef34"] and not candidate["losses"]
    assert candidate["p_two_sided"] == 0.25
    archive["rows"][0]["actual_ms"].pop("candidate")
    checked = evidence.replay_summary(archive["rows"])
    assert "p95_ms" not in checked["transfer"]["candidate"]
    assert checked["final"] == summary["final"]


async def test_rerank_union_distinguishes_heading_cost_and_preserves_evidence_identity():
    bank = [c for c in evidence.corpus() if not evidence.VERSION.fullmatch(c.content)][:8]

    class Titles:
        def titled(self, c):
            return c.model_copy(update={"title": "heading " + c.title})

        async def retrieve(self, query, *, top_k):
            return [self.titled(c) for c in bank[-top_k:]]

    class Ordinary:
        async def retrieve(self, query, *, top_k):
            return bank[:top_k]

    class Rank:
        calls = []

        async def rerank(self, query, pool, *, top_n):
            self.calls.append([(c.chunk_id, c.title) for c in pool])
            return pool[:top_n]

    reranker = Rank()
    study = evidence.ReplayStudy(
        SimpleNamespace(chunks=bank, retriever=Ordinary()), reranker, Titles()
    )
    info, arms = await study.replay("不是问赠品，保修怎么算？多久能换？", 3, bank[:3], 2.0)
    assert info["verify"] and arms["expand"][1] == arms["siblings"][1] == 6
    assert arms["local"][1] == 3 and arms["select_heading"] == arms["heading"]
    first, shared = reranker.calls
    assert len(first) == 3 and len(shared) == len(set(shared)) == info["study_union"]["pairs"]
    assert len(set(k for k, _ in shared)) < len(shared)
    assert all(c in bank for hits, _ in arms.values() for c in hits)


def test_answerability_rebuilds_without_gold_features_or_heldout_thresholds():
    archive = report("answerability")
    rows = [
        {k: v for k, v in r.items() if k not in {"decisions", "signals"}} for r in archive["rows"]
    ]
    result = answerability.analyze(rows)
    assert result == {k: archive[k] for k in result}
    assert result["calibration"]["n_positive"] == 48
    assert result["summary"]["checks"]["n"] == 120
    for row in rows:
        if row["split"] == "final":
            row["features"] = dict.fromkeys(row["features"], -100.0)
    shifted = answerability.analyze(rows)
    assert shifted["calibration"] == result["calibration"]
    assert shifted["summary"]["final"]["auc"]["minimum"] == 0.5
    assert shifted["summary"]["confirmation"] == result["summary"]["confirmation"]
    with pytest.raises(ValueError, match="Duplicate"):
        answerability.analyze(rows + [rows[0]])
    with pytest.raises(ValueError, match="313"):
        answerability.analyze(rows[:-1])


@pytest.mark.parametrize("split,n,order_changes", [("dev", 65, 33), ("reserve", 50, 30)])
def test_reconstruct_blind_answer_panels_and_rescore_identical_windows(
    tmp_path, split, n, order_changes
):
    answers.predict(PROBES, tmp_path, split)
    panel = answers.rows(tmp_path / f"blind-{split}.jsonl")
    assert len(panel) == len({v["key"] for v in panel}) < n * 8
    for record in panel:
        assert set(record) == {"query", "answer", "cited", "key"}
        assert all(set(c) == {"title", "section", "content"} for c in record["cited"])
    answers.grade(PROBES, tmp_path, split)
    scored = json.loads((tmp_path / f"scores-{split}.json").read_bytes())
    assert scored["different_on_reverse"] == order_changes
    assert len(scored["rows"]) == 8 * n
    archived = report("policy-answers/scores-" + split)
    for output in (scored, archived):
        for r in output["rows"]:
            del r["cpu_ms"]
    assert scored == archived
    assert scored["summary"]["consensus"]["calls"] == 2 * n
    assert all(not r["strict"] or (r["refs"] and not r["refused"]) for r in scored["rows"])


def test_reverse_selection_with_wrong_mapping_is_rejected_even_with_same_scores(tmp_path):
    base = answers.rows(PROBES / "reserve-input.jsonl")[0]
    item = next(
        r for r in answers.rows(PROBES / "reserve-quote.jsonl") if r["question_id"] == base["id"]
    )
    answers.write(tmp_path / "reserve-input.jsonl", [base])
    answers.write(tmp_path / "reserve-quote.jsonl", [item])
    altered = [
        dict(id=base["id"], order=s, mapping=[c["chunk_id"] for c in base["chunks"]])
        for s in ("forward", "reverse")
    ]
    assert len(base["chunks"]) >= 2 and base["arm"] == item["arm"] == "policy"
    answers.write(tmp_path / "select-reserve.jsonl", altered)
    with pytest.raises(AssertionError):
        answers.predict(tmp_path, tmp_path / "bad", "reserve")
    assert not (tmp_path / "bad").exists()


def test_grounding_checks_all_frozen_model_choices_and_rejects_label_drift():
    summary = grounding.build(PROBES, REPORTS)
    assert summary == report("grounding-study/summary")
    assert summary["facts"]["frozen"]["aligned"]["n_pairs"] == 258
    assert summary["facts"]["json_common_subset"]["aligned"]["n_pairs"] == 108
    assert summary["answers"]["all"]["n"] == 195
    assert summary["answers"]["unique"]["n"] == 128
    frozen = report("grounding-first")["splits"]["reserve"]
    nli = report("llm-study/nli-reserve")
    choices = [r for r in report("llm-study/local-choice")["rows"] if r["split"] == "reserve"]
    nli["rows"][0]["supported"] = False
    with pytest.raises(ValueError, match="Mismatched statement"):
        grounding.check_split("reserve", frozen, nli, choices, [])


def test_textual_entailment_views_require_supported_sentence_and_deduplicate_citations(monkeypatch):
    good, bad = "保修期为两年", "可终身保修"
    passages = [
        RetrievedChunk(chunk_id=str(i), document_id="d", title="售后", content=body, score=1.0)
        for i, body in enumerate([good, "仅限首购", good])
    ]

    def examples(split):
        yield "t-good", good, passages, True
        yield "t-bad", good + "。" + bad, passages, False

    class Judge:
        meta = {"model": "literal-support"}

        def __init__(self, path):
            pass

        def score(self, pairs):
            return [
                dict(entailment=float(a in p), neutral=0.0, contradiction=float(a not in p))
                for p, a in pairs
            ]

    monkeypatch.setattr(entailment, "examples", examples)
    monkeypatch.setattr(entailment, "NLI", Judge)
    run = entailment.probe(SimpleNamespace(model=None, batch=3, split="tiny"))
    assert all(entry["delta"] == 0 for entry in run["audit"])
    for view in grounding.VIEWS:
        assert run["summary"][view]["conservative"] == dict(
            blocked_wrong=1, blocked_true=0, pairs=1
        )
    true, false = run["rows"]
    assert true["views"]["chunk"]["entailment"] == 1
    assert true["views"]["chunk"]["calls"] == 2
    assert false["views"]["sentences"]["entailment"] == 0
    assert false["views"]["sentences"]["calls"] == 2
    with pytest.raises(ValueError, match="attributable"):
        entailment.contexts(good, [])


@pytest.mark.parametrize(
    "split,n", [("dev", 44), ("transfer", 60), ("alignment", 40), ("reserve", 50)]
)
def test_only_cited_passages_are_presented_to_the_judge(split, n):
    samples = list(entailment.examples(split))
    assert len(samples) == 2 * n
    assert len({s[0] for s in samples}) == 2 * n
    for i, (uid, answer, passages, supported) in enumerate(samples):
        assert supported is (i % 2 == 0)
        assert uid and answer and passages
        views = entailment.contexts(answer, passages)
        assert views["whole"][0][0] == "\n".join(dict.fromkeys(c.content for c in passages))


@pytest.fixture
def offline(monkeypatch):
    cfg = Settings(
        _env_file=None,
        app_env="testing",
        local_embedding_enabled=False,
        cross_encoder_enabled=False,
        knowledge_auto_bootstrap=False,
        deepseek_api_key="",
        embedding_api_key="",
        redis_url="",
        qdrant_url="http://qdrant:6333",
        database_url="postgresql+asyncpg://test@pg:5432/cs",
    )
    monkeypatch.setenv("ISOLATED_BENCHMARK", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for module in (intent_runtime, intent_study, topic):
        monkeypatch.setattr(module, "get_settings", lambda: cfg)
    return cfg


def test_intent_scoring_does_not_hide_false_actions_in_overall_accuracy():
    def item(gold, overlay, candidate):
        return {
            "gold": gold,
            "labels": {**dict.fromkeys(intent_study.ARMS, overlay), "dense": candidate},
        }

    scores = intent_study.aggregate(
        [
            item("greeting", "greeting", "greeting"),
            item("greeting", "refund", "greeting"),
            item("out_of_scope", "out_of_scope", "refund"),
            item("refund", "greeting", "greeting"),
        ]
    )
    assert scores["dense"] == dict(
        n=4, correct=2, macro_f1=0.2667, win=1, loss=1, false_action=1, out_of_scope_miss=1
    )
    assert scores["overlay"]["out_of_scope_miss"] == 0
    assert intent_study.cosine({}, intent_study.sparse("退款")) == 0
    assert intent_study.sparse("查 ORD-876") == intent_study.sparse("查 ord12345")
    assert intent_runtime.quant([]) == {"n": 0}
    assert intent_runtime.quant(range(20, 0, -1)) == dict(n=20, mean_ms=10.5, p50_ms=10, p95_ms=19)


class ScriptedProbe:
    """Exercise the real inference adapters. A test never supplies gold to a prompt."""

    def __init__(self, replies):
        self.replies = replies
        self.seen = []

    def format(self, messages):
        text = json.dumps(messages, ensure_ascii=False)
        self.seen.append(text)
        return text, len(text)

    def infer(self, jobs, tokens):
        assert tokens in (90, 6)
        for (_, prompt, row), answer in zip(jobs, self.replies, strict=True):
            assert prompt in self.seen
            assert local.MARKER not in prompt and local.FAKE_CONTACT not in prompt
            row["raw"] = answer


class FixedVectors:
    """Synthetic orthogonal examples make the nearest neighbour unambiguous."""

    available = True

    def __init__(self, settings):
        self.vectors = {}
        for label, queries in intent_study.EXAMPLES.items():
            pos = intent_study.LABELS.index(label)
            vector = [float(i == pos) for i in range(len(intent_study.LABELS))]
            for text in queries:
                self.vectors[intent_study.clean(text)] = vector

    async def embed(self, texts):
        return [self.vectors.get(q, self.vectors["嗨，在不在"]) for q in texts]


async def test_actual_classifier_replays_canonical_prompts_and_catches_disagreement(
    tmp_path, offline, monkeypatch
):
    # Use the same artificial three questions in each input slot only to
    # compare independent scoring and the runtime adapter, not model quality.
    cases = [
        {"id": "stable", "query": "嗨，在不在", "intent": "greeting"},
        {"id": "fallback", "query": "夕照正好呀", "intent": "greeting"},
        {"id": "action", "query": "可以把钱还我吗", "intent": "refund"},
    ]
    replies = [
        json.dumps(dict(label=label, confidence=0.9, prompt_version="intent_v3"))
        for label in ("greeting", "refund")
    ]
    probe = ScriptedProbe([replies[0], "broken", replies[1]])
    root = tmp_path / "eval"
    (root / "dataset").mkdir(parents=True)
    anchor = tmp_path / "app/agents/nodes/intent_examples.py"
    anchor.parent.mkdir(parents=True)
    anchor.write_text("# independent test anchors", encoding="utf8")
    for mod in (local, intent_runtime, intent_study):
        monkeypatch.setattr(mod, "HERE", root)
    for mod in (intent_runtime, intent_study):
        monkeypatch.setattr(mod, "BgeM3EmbeddingProvider", FixedVectors)
    for file in [
        root / "dataset" / "intent_100.jsonl",
        root / "dataset" / "intent_final.jsonl",
        tmp_path / "intent-queries.jsonl",
    ]:
        answers.write(file, cases)
    cached = local.intent(probe)
    assert cached["summary"]["valid_json"] == 2 and cached["rows"][1]["parsed"] is None
    assert all(all(c["id"] not in prompt for c in cases) for prompt in probe.seen)
    source = tmp_path / "local-intent.json"
    write_json(source, cached)
    score = await intent_study.evaluate("100", source)
    assert set(score["summary"]) == set(intent_study.ARMS)
    assert score["rows"][1]["valid"] is False
    assert score["anchor_exact_overlap"] == 2
    assert score["rows"][2]["labels"]["dense"] == "refund" and not score["rows"][2]["skip_llm"]
    assert score["rows"][1]["labels"]["fallback_only"] == "greeting"
    for split, name in (("100", "intent"), ("final", "final"), ("public", "public")):
        write_json(tmp_path / f"local-{name}.json", cached)
        write_json(tmp_path / f"intent-{split}.json", score)
    args = SimpleNamespace(dir=tmp_path, rounds=2, suffix="", output=tmp_path / "runtime.json")
    await intent_runtime.run(args)
    replay = json.loads(args.output.read_bytes())
    for split, r in replay["splits"].items():
        assert all(not v["different_ids"] for v in r["summary"].values()), split
        assert r["time"]["replay"]["n"] == 6 and r["time"]["called"]["n"] == 4
        assert r["summary"]["no_vote"]["vote_used"] == 0
        # None of these three synthetic phrases hits a high-precision rule.
        # The model-free route asks for a vote on all three but cannot
        # turn the strong nearest-neighbour refund vote into a write intent.
        assert r["summary"]["offline"]["vote_used"] == 3
        assert r["rows"][2]["labels"]["offline"]["actual"] == "faq_policy"
        assert r["rows"][2]["labels"]["replay"]["actual"] == "refund"
    score["rows"][0]["labels"]["local_vote"] = "refund"
    write_json(tmp_path / "intent-public.json", score)
    await intent_runtime.run(args)
    detect = json.loads(args.output.read_bytes())["splits"]["public"]
    assert detect["summary"]["replay"]["different_ids"] == ["stable"]
    cached["rows"].reverse()
    write_json(source, cached)
    with pytest.raises(AssertionError):
        await intent_study.evaluate("100", source)
    with pytest.raises(AssertionError):
        await intent_runtime.run(args)


async def test_classifier_probe_rejects_prompt_drift_and_nonisolated_execution(
    monkeypatch, offline
):
    with pytest.raises(AssertionError):
        await intent_runtime.Frozen("你好", "unused").generate([], max_tokens=256)
    monkeypatch.delenv("ISOLATED_BENCHMARK")
    with pytest.raises(RuntimeError, match="isolated"):
        await intent_study.evaluate("100", None)
    with pytest.raises(RuntimeError, match="isolated"):
        await intent_runtime.run(None)
    with pytest.raises(RuntimeError, match="compose.verify"):
        await topic.run("final")


def test_policy_abstention_is_separate_from_unparsable_answer(tmp_path, monkeypatch):
    monkeypatch.setattr(local, "load_previous", lambda root: context)
    path = tmp_path / "synthetic.json"
    write_json(
        path,
        {
            "split": "probe",
            "rows": [
                dict(
                    id="unknown",
                    turns=["那个呢？"],
                    target=None,
                    decision=dict(query="那个呢？", ask="请说明商品"),
                ),
                dict(
                    id="known",
                    turns=["新客券领取条件", "每人几张？"],
                    target="coupons",
                    decision=dict(query="新客券 每人几张？", ask=None),
                ),
            ],
        },
    )
    names = sorted(p.stem for p in (local.HERE.parent / "knowledge").glob("*.md"))
    coupons = f"{1+names.index('coupons'):02d}"
    probe = ScriptedProbe(["bad"] * 4 + ["00", coupons, "bad", coupons])
    check = local.policies(probe, SimpleNamespace(baseline_root=None, input=[path]))
    scores = check["summary"]["probe"]
    assert scores["latest"]["invalid"] == 1 and scores["latest"]["correct"] == 0
    assert scores["slots_with_gate"]["correct"] == 2
    assert (
        scores["slots_with_gate"]["known_correct"]
        == scores["slots_with_gate"]["abstain_correct"]
        == 1
    )
    assert check["rows"][0]["arms"]["slots_with_gate"]["tokens"] == 0
    assert check["rows"][1]["arms"]["latest"]["prediction"] is None
    assert not check["rows"][1]["audit_slots"]["contact"]


def test_topic_denominators_count_empty_hits_and_abstentions_separately():
    def question(query, target, docs):
        return {"target": target, "arms": dict.fromkeys(topic.ARMS, dict(query=query, docs=docs))}

    summary = topic.aggregate(
        [
            question("查", "a", ["b", "b", "b", "a"]),
            question("再查", "a", []),
            question("查", "a", ["b", "a"]),
            question(None, "a", []),
            question(None, None, []),
            question("查", None, []),
        ]
    )
    assert summary["policy"] == dict(
        known=4,
        unknown=2,
        top1=0,
        top3=1,
        clarify=1,
        correct=1,
        n=6,
        searches=4,
        mean_query_chars=0.83,
    )


async def test_topic_study_uses_current_reference_not_retired_topic_or_deleted_turns(
    monkeypatch, offline
):
    rows, _ = topic.questions("final")
    selected = [x for x in rows if x["id"] in {"F37", "F50", "F55", "F60"}]
    assert len(selected) == 4 and selected[0]["target"] == "coupons"
    # Display a hit only to the dedicated follow-up retriever. The shared
    # (text, scope) memo must distinguish the same text on the generic path.
    hit = RetrievedChunk(
        chunk_id="c", document_id="coupons_1", title="优惠券", content="限一张", score=1.0
    )
    exact = SimpleNamespace(retrieve=AsyncMock(return_value=[hit]))
    general = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    snap = KnowledgeSnapshot(
        "topic-version", [hit], general, Mock(spec=topic.QdrantVectorStore), exact
    )
    snap.store.count.return_value = 1
    reranker = SimpleNamespace(
        _provider=SimpleNamespace(available=True),
        rerank=AsyncMock(side_effect=lambda q, pool, top_n: pool),
    )
    engine = SimpleNamespace(
        _reranker=reranker,
        _self_rag=None,
        _rewriter=SimpleNamespace(rewrite=AsyncMock(return_value=[])),
    )
    app = SimpleNamespace(
        snapshots=SimpleNamespace(
            embedder=Mock(spec=topic.BgeM3EmbeddingProvider), current=AsyncMock(return_value=snap)
        ),
        chat_service=SimpleNamespace(_loop=engine),
        session_factory=lambda: AsyncMock(),
        aclose=AsyncMock(),
    )
    monkeypatch.setattr(topic, "build_container", AsyncMock(return_value=app))
    monkeypatch.setattr(topic, "questions", lambda split: (selected, "fixture"))
    before = current_snapshot()
    result = await topic.run("final")
    assert current_snapshot() is before
    app.aclose.assert_awaited_once()
    assert exact.retrieve.await_count == 1
    assert exact.retrieve.await_count + general.retrieve.await_count == result["unique_searches"]
    assert (
        result["summary"]["policy"]["correct"] == 4 and result["summary"]["front"]["correct"] == 3
    )
    assert result["summary"]["policy"]["searches"] == 1
    assert result["summary"]["latest"]["searches"] == 4
    follow = result["rows"][0]["arms"]["policy"]["query"]
    assert "NEW10" in follow and "大促" not in follow
    assert all(x["arms"]["policy"]["query"] is None for x in result["rows"][1:])
    selected[0] = {**selected[0], "target": "unknown_doc"}
    with pytest.raises(ValueError, match="Unknown policy"):
        await topic.run("final")
    assert app.aclose.await_count == 2
