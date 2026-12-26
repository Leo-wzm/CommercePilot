"""Contract and scoring controls. Never start a model or contact a service."""

from collections import Counter

import pytest

from eval import evidence_transfer as study


@pytest.fixture(scope="module")
def chunks():
    return study.corpus()


def test_frozen_queries_and_clause_keys(chunks):
    items = study.load_cases(chunks)
    assert len(chunks) == 156 and len({c.document_id for c in chunks}) == 39
    assert len(items) == 64
    assert Counter(len(row["required"]) for row in items) == {0: 16, 1: 31, 2: 15, 3: 2}
    assert Counter(row["group"] for row in items) == {
        "temporal": 12,
        "negation": 12,
        "long_tail": 12,
        "multi": 12,
        "unknown_version": 8,
        "unknown_detail": 8,
    }
    assert len({clause for row in items for clause in row["required"]}) == 62
    assert all(
        not study.VERSION.fullmatch(c.content)
        for c in chunks
        if any(study.key(c) in row["required"] for row in items)
    )


def test_same_document_and_duplicate_evidence_do_not_complete_a_pair(chunks):
    row = next(r for r in study.load_cases(chunks) if len(r["required"]) == 2)
    index = {study.key(c): c for c in chunks}
    first, second = (index[tag] for tag in row["required"])
    assert first.document_id == second.document_id
    partial = study.score(row, [first, first, index[row["lure"]], second], 1.2, 4)
    assert partial["documents3"] and not partial["complete3"]
    assert partial["recall3"] == 0.5
    assert partial["complete5"] and partial["lure3"] and not partial["lure1"]
    assert partial["missing3"] == [study.key(second)]


def test_no_answer_never_gets_vacuous_credit(chunks):
    unknown = next(r for r in study.load_cases(chunks) if not r["answerable"])
    near = next(c for c in chunks if study.key(c) == unknown["lure"])
    for hits in ([], [near]):
        stats = study.score(unknown, hits, 0.0, 0)
        assert "complete3" not in stats and "documents3" not in stats
        assert stats["lure1"] is bool(hits)


def test_contrast_and_review_are_conservative(chunks):
    active, ignored = study.focus("不是问赠品，想问维修。")
    assert "赠品" in ignored and "维修" in active[0]
    assert not study.focus("没有用过，能退吗")[1]
    assert not study.focus("是不是需要收运费，怎么结算")[1]
    assert "version" not in study.review("2020年买的机器修好了吗", [])
    assert "version" in study.review("2020年当时的运费是多少", [])
    assert "missing_unit" in study.review("买延长管每米多少钱", [])
    money = next(c for c in chunks if " 59 元" in c.content)
    assert "missing_unit" not in study.review("要多少钱", [money])
    assert "missing_unit" in study.review("每米多少钱", [money])


def test_shared_pool_is_immutable(chunks):
    ranked = chunks[:8]
    original = [c.model_dump() for c in ranked]
    headings = {c.document_id: c.metadata["heading"] for c in ranked}
    vectors = {c.chunk_id: [0.0, 1.0] for c in ranked}
    order = study.mmr(ranked, vectors)
    assert order == ranked
    for cover in (True, False):
        result = study.allocate("怎么换绑手机号？还要多久？", ranked, headings, cover=cover)
        assert {c.chunk_id for c in result} == set(vectors)
    assert [c.model_dump() for c in ranked] == original


def test_change_table_includes_losses_ties_and_excludes_unanswerable():
    rows = [
        {
            "id": n,
            "answerable": True,
            "arms": {"before": {"complete3": a}, "after": {"complete3": b}},
        }
        for n, a, b in (("a", True, False), ("b", False, True), ("c", False, False))
    ]
    rows.append({"answerable": False})
    assert study.paired(rows, "before", "after") == {
        "gains": ["b"],
        "losses": ["a"],
        "ties": 1,
        "p_two_sided": 1.0,
    }
    with pytest.raises(ValueError, match="Unpaired"):
        study.compare_runs({"dataset_sha256_lf": "a"}, {"dataset_sha256_lf": "b"})


def test_never_run_on_networked_host(monkeypatch):
    monkeypatch.delenv("EVIDENCE_TRANSFER_OFFLINE", raising=False)
    with pytest.raises(RuntimeError, match="offline Docker"):
        study.assert_offline()


def test_replay_keeps_unique_document_and_exact_clause_labels_separate(chunks):
    cases = study.replay_cases(chunks)
    assert Counter(row["split"] for row in cases) == {
        "transfer": 64,
        "rag_eval": 65,
        "policy_dev": 32,
        "policy_holdout": 32,
    }
    legacy = next(r for r in cases if r["split"] == "rag_eval" and len(r["required"]) == 2)
    first, second = legacy["required"]
    left = [c for c in chunks if c.title == first][:3]
    right = next(c for c in chunks if c.title == second)
    assert len(left) == 3
    assert study.replay_score(legacy, [*left, right], 4)["complete3"]
    assert not study.replay_score(legacy, left, 3)["complete3"]


def test_budget_gates_and_version_filters(chunks):
    assert not study.needs_verification("我想知道买了礼品卡要多少钱")
    assert not study.needs_verification("是不是必须附带发票，帮忙确认下。")
    assert study.needs_verification("不是来要发票，想知道礼品卡去哪买。")
    assert study.needs_verification("怎么收款？发票怎么开？")
    policy = study.LocalPhrases(chunks)
    first, second = list(policy.bank.values())[:2]
    pure = next(c for c in chunks if study.VERSION.fullmatch(c.content))
    for depth in (3, 6, 8):
        for adjacent in (True, False):
            result = policy.candidates(
                "积分说明里写着多少分换一块钱？",
                [first, pure],
                [second, pure],
                depth,
                siblings=adjacent,
            )
            assert result[:2] == [first, second]
            assert len({c.chunk_id for c in result}) == depth
            assert pure not in result


def test_replay_does_not_charge_unchanged_arm_for_extra_candidates(chunks):
    import asyncio
    from types import SimpleNamespace

    class Stub:
        async def retrieve(self, query, *, top_k):
            return chunks[:top_k]

        async def rerank(self, query, pool, *, top_n):
            return pool[:top_n]

    stub = Stub()
    trial = study.ReplayStudy(SimpleNamespace(chunks=chunks), stub, stub)
    info, arms = asyncio.run(trial.replay("怎么退货", 3, chunks[:3], 17.5))
    assert not info["proposals"] and not info["verify"]
    for name in ("select_heading", "local", "expand", "siblings", "title_local"):
        assert arms[name] == arms["current"]


def test_confirmation_rows_are_disjoint_and_never_in_old_replay(chunks):
    old = study.replay_cases(chunks)
    fresh = study.load_cases(chunks, confirmation=True)
    assert len(fresh) == 60
    assert {r["id"] for r in old}.isdisjoint(r["id"] for r in fresh)
    assert {r["query"] for r in old}.isdisjoint(r["query"] for r in fresh)
    assert Counter(len(row["required"]) for row in fresh) == {0: 12, 1: 38, 2: 10}


def test_confirmation_uses_only_query_heading_and_depth():
    headings = {s: study.terms(s) for s in ("发票与税费", "快递时效")}
    route = study.confirmation_route
    assert route("给个快递时效说明", headings, 3) == ("heading", 3)
    assert route("快递和时效各指什么", headings, 8) == ("heading", 8)
    assert route("这张发票有用吗", headings, 3) == ("current", 3)
    assert route("这张发票有用吗？需要改吗？", headings, 3) == ("expanded", 6)
    assert route("这张发票有用吗？需要改吗？", headings, 8) == ("expanded", 8)
    assert route("快递时效，几点起算？啥时候到？", headings, 3) == ("heading", 3)
    assert not study.title_match("没有可用的标题", {"": set()})


def test_posthoc_replays_only_measured_arms_and_keeps_ungated_losses():
    with pytest.raises(ValueError, match="paired confirmation"):
        study.posthoc({"label": "current"})
    rows = []
    for split in ("transfer", "confirmation"):
        for i, q in enumerate(("请问这件衣服怎么处理", "先说明一下，不是问退款，问退货怎么办？")):
            rows.append(
                {
                    "id": f"{split}-{i}",
                    "query": q,
                    "route": "heading",
                    "split": split,
                    "answerable": True,
                    "arms": {
                        name: {
                            "complete3": passed,
                            "first": passed,
                            "pairs": 3,
                            "recall3": int(passed),
                        }
                        for name, passed in (("current", i == 0), ("candidate", i == 1))
                    },
                    "actual_ms": {"current": 10.0, "candidate": 11.0},
                }
            )
    result = study.posthoc(
        {
            "label": "confirm",
            "dataset_sha256_lf": study.DATA_SHA,
            "confirmation_sha256_lf": study.CONFIRM_SHA,
            "replay_inputs": study.REPLAY,
            "rows": rows,
        }
    )
    assert result["summary"]["confirmation"]["ungated"]["losses"] == ["confirmation-0"]
    assert result["summary"]["confirmation"]["gated"]["losses"] == []
    assert result["summary"]["confirmation"]["gated"]["gains"] == ["confirmation-1"]
    assert result["totals"]["gated"]["sampled_mean_ms"] == 10.5


def test_final_holdout_is_unique_and_covers_three_business_request_types(chunks):
    prior = study.replay_cases(chunks) + study.load_cases(chunks, confirmation=True)
    final = study.load_cases(chunks, final=True)
    assert len(final) == 60
    assert set(r["query"] for r in prior).isdisjoint(r["query"] for r in final)
    assert {r["id"] for r in prior}.isdisjoint(r["id"] for r in final)
    assert Counter(r["group"] for r in final) == {
        "single": 16,
        "confusion": 16,
        "compound": 16,
        "unknown_detail": 6,
        "unknown_version": 6,
    }
    assert all(len(r["required"]) == 2 for r in final if r["group"] == "compound")
    with pytest.raises(ValueError, match="single frozen"):
        study.load_cases(chunks, confirmation=True, final=True)


def test_application_budget_stays_within_settings():
    from app.retrieval.verification import choose_depth

    question = "我先前问的是换货，现在想问保修，是否支持？"
    assert choose_depth(question, 3, expanded=8) == (6, False)
    assert choose_depth(question, 3, expanded=4) == (4, False)
    assert choose_depth(question, 8, expanded=4) == (8, False)
    assert choose_depth(question, 3, expanded=8, headings=["保修"]) == (3, True)
    assert choose_depth("我要保修", 3, expanded=8, headings=["保修"]) == (3, False)
    assert choose_depth("不是查快递，问发票", 3, expanded=8, headings=["发票"]) == (3, True)


def test_frozen_and_production_routes_match_on_all_inputs(chunks):
    from app.retrieval.evidence import policy_depth
    from app.retrieval.verification import choose_depth

    headings = {s: study.terms(s) for s in {c.metadata["heading"] for c in chunks}}
    cases = (
        study.replay_cases(chunks)
        + study.load_cases(chunks, confirmation=True)
        + study.load_cases(chunks, final=True)
    )
    for row in cases:
        q = row["query"]
        normal = policy_depth(q, simple=3, expanded=8)
        route, budget = ("current", normal)
        if study.needs_verification(q):
            route, budget = study.confirmation_route(q, headings, normal)
        assert choose_depth(q, normal, expanded=8, headings=headings) == (
            budget,
            route == "heading",
        )


@pytest.mark.parametrize("case", ["followup", "two_queries", "multi", "disabled", "no_snapshot"])
def test_application_keeps_other_paths_intact(case, monkeypatch):
    import asyncio
    from types import SimpleNamespace
    from unittest.mock import AsyncMock, Mock, call

    from app.agents.nodes import retrieval
    from app.config.settings import Settings
    from app.core.enums import RetrievalStrategy
    from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot

    query = "不是查快递，问发票"
    alternate = "发票申请说明"
    guard = Mock(side_effect=AssertionError("unexpected verification gate"))
    monkeypatch.setattr(retrieval, "choose_depth", guard)
    ordinary = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    heading = SimpleNamespace(retrieve=AsyncMock(return_value=[]), headings={"a": "发票"})
    suggestions = [alternate] if case == "two_queries" else [query]
    rewriter = SimpleNamespace(rewrite=AsyncMock(return_value=suggestions))
    reranker = SimpleNamespace(rerank=AsyncMock(return_value=[]))
    loop = SimpleNamespace(retrieve=AsyncMock(return_value=[]))
    settings = Settings(
        _env_file=None,
        app_env="testing",
        verify_policy_depth=case != "disabled",
        retrieval_top_k_simple=3,
        retrieval_top_k_complex=8,
    )
    state = {
        "user_query": query,
        "strategy": RetrievalStrategy.MULTI if case == "multi" else RetrievalStrategy.SINGLE,
        "task_context": {"subject_use": "followup"} if case == "followup" else {},
    }
    snapshot = KnowledgeSnapshot("v1", [], ordinary, None, heading)
    with pin_snapshot(snapshot if case != "no_snapshot" else None):
        result = asyncio.run(
            retrieval.retrieval_node(
                state,
                retriever=ordinary,
                rewriter=rewriter,
                reranker=reranker,
                settings=settings,
                self_rag=loop,
            )
        )
    guard.assert_not_called()
    assert result["rewritten_queries"] == ([query, alternate] if case == "two_queries" else [query])
    assert heading.retrieve.await_args_list == (
        [call(query, top_k=3)] if case == "followup" else []
    )
    assert loop.retrieve.await_args_list == ([call(query, top_k=8)] if case == "multi" else [])
    assert rewriter.rewrite.await_count == int(case not in {"followup", "multi"})
    expected = [] if case in {"followup", "multi"} else [call(query, top_k=3)]
    if case == "two_queries":
        expected.append(call(alternate, top_k=3))
    assert ordinary.retrieve.await_args_list == expected
