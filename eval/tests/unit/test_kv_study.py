"""Offline verification of the tokenizer boundary, cache admission and routing."""

import copy
from collections import Counter

import pytest

from eval.models.kv_study import (
    LAYOUTS,
    USER_MARKER,
    Prompt,
    StaticLRU,
    Work,
    alternate,
    blocked,
    encode,
    lcp,
    pair_summary,
    replica,
    sequence,
    simulate,
    trials,
)


@pytest.mark.parametrize("layout", LAYOUTS)
def test_layout_keeps_full_authorized_schemas_and_users(layout):
    body = {
        "messages": [
            {"role": "system", "content": "协议\n规则\n本轮步骤：核实姓名"},
            {"role": "user", "content": "已验证索引"},
            {"role": "user", "content": "问题"},
        ],
        "tools": [
            {"function": {"name": name, "parameters": {"required": [name]}}}
            for name in ("policy", "inventory")
        ],
    }
    original = copy.deepcopy(body)
    variant = alternate(body, layout, {"inventory": 0, "policy": 1})
    assert original == body
    assert variant["messages"][-2:] == original["messages"][-2:]
    moved = layout in {"skill_after_tools", "after_registration"}
    assert len(variant["messages"]) == 3 + int(moved)
    if moved:
        assert variant["messages"][1] == {"role": "system", "content": "本轮步骤：核实姓名"}
    assert variant["tools"] == (
        original["tools"][::-1] if "registration" in layout else original["tools"]
    )


def test_malformed_tool_request_is_rejected():
    with pytest.raises(ValueError):
        alternate({"messages": [{"role": "user", "content": "hi"}]}, "current", {})


class SyntheticTemplate:
    """Create a BPE-like token crossing the start of the user marker."""

    def __init__(self, leak=False):
        self.leak = leak

    def apply_chat_template(self, messages, *, tools, tokenize, **kwargs):
        assert tools
        who = messages[-1]["content"]
        text = (
            "explanation <tools></tools>\n<tools>\n{}\n</tools>"
            + (who if self.leak else "")
            + USER_MARKER
            + who
        )
        return self(text)["input_ids"] if tokenize else text

    def __call__(self, text, **kwargs):
        marker = text.index(USER_MARKER)
        pieces = [(0, marker - 1), (marker - 1, marker + 1), (marker + 1, len(text))]
        return {"input_ids": [1, 2, 3], "offset_mapping": pieces}


def test_protect_user_boundary_and_reject_templates_inserting_private_state():
    req = {"tools": [{}], "messages": [{"role": "user", "content": "opaque"}]}
    prompt = encode(SyntheticTemplate(), req, "none")
    assert prompt.static == 1
    assert len(blocked([prompt], 1)[0].blocks) == 1
    with pytest.raises(AssertionError):
        encode(SyntheticTemplate(leak=True), req, "none")


def test_no_suffix_reuse_or_incomplete_block_even_if_input_matches():
    a, b, c = blocked(
        [
            Prompt("x", (1, 1, 2, 2, 3, 4), 5),
            Prompt("x", (9, 9, 2, 2, 3, 4), 5),
            Prompt("x", (1, 1, 2, 2, 3, 4), 3),
        ],
        2,
    )
    assert a.blocks[1] != b.blocks[1] and len(a.blocks) == 2
    assert c.blocks == a.blocks[:1]
    cache = StaticLRU(8)
    cache.publish(a.blocks)
    assert cache.peek(b.blocks) == 0 and cache.peek(c.blocks) == 1
    assert simulate([a, b, c], 2, 16, "single")["reused_tokens_per_request"] == 2 / 3


def test_lru_evicts_cold_leaf_first_at_equal_timestamp():
    lru = StaticLRU(3)
    assert lru.publish((1, 2, 3)) == 0
    assert lru.publish((1, 4)) == 1
    assert lru.peek((1, 2, 3)) == 2 and lru.peek((1, 4)) == 2
    lru.publish((1, 2))
    # An inspection made by the router must not warm an unchosen branch.
    assert lru.peek((1, 4)) == 2
    lru.publish((1, 5))
    assert lru.peek((1, 4)) == 1 and lru.peek((1, 2)) == 2


@pytest.mark.parametrize("capacity", [0, 1, 2, 8])
def test_allocates_only_the_longest_complete_resident_prefix(capacity):
    lru = StaticLRU(capacity)
    prefix = (1, 2, 3, 4)
    lru.publish(prefix)
    assert len(lru.recent) <= capacity
    assert lru.peek(prefix) == min(capacity, 4)


def test_one_cold_miss_per_replica_and_fixed_total_capacity():
    work = [Work("a", 5, (1, 2))] * 4
    single = simulate(work, 2, 8, "single")
    rr = simulate(work, 2, 8, "round_robin")
    assert single["reused_fraction"] == 12 / 20
    assert rr["reused_fraction"] == 8 / 20
    assert rr["busiest_replica_request_fraction"] == 0.5
    assert simulate(work, 2, 0, "single")["residual_input_per_request"] == 5
    with pytest.raises(ValueError):
        simulate(work, 2, 6, "round_robin")


def test_prefix_router_never_overrides_load_bound():
    assert replica("bounded_prefix", 0, "a", [0, 1], [0, 3]) == 1
    assert replica("bounded_prefix", 0, "a", [0, 2], [0, 3]) == 0
    assert replica("bounded_prefix", 0, "a", [2, 1], [3, 3]) == 1
    identical = [Work("a", 12, (1, 2))] * 32
    assert simulate(identical, 2, 64, "sticky_skill")["busiest_replica_request_fraction"] == 1
    assert (
        simulate(identical, 2, 64, "bounded_prefix")["busiest_replica_request_fraction"] <= 17 / 32
    )


def test_named_skill_and_unmatched_do_not_merge_in_detailed_breakdown():
    prompts = [Prompt(s, (0, 1, 2, 3, 4, 5), 3) for s in ("a", "a", "b", "none", "none")]
    result = pair_summary(prompts)
    assert result["same"]["pairs"] == 2 and result["different"]["pairs"] == 8
    assert result["named_different"]["pairs"] == 2 and result["named_same"]["pairs"] == 1
    assert result["one_unmatched"]["pairs"] == 6 and result["no_match"]["pairs"] == 1
    assert result["named_same"]["mean_full_lcp"] == 6
    assert result["named_same"]["mean_static_lcp"] == 3
    assert lcp((1, 2), (1,)) == 1 and lcp((1,), (2,)) == 0


@pytest.mark.parametrize("pattern", ["mixed", "skill_bursts"])
def test_seeds_only_permute_real_work_and_reset_cache(pattern):
    work = [Work(k, 8, (1, n + 2)) for n, k in enumerate("acbaacbd")]
    ordered = sequence(work, pattern, 3)
    assert Counter(ordered) == Counter(work)
    if pattern == "skill_bursts":
        for key in set("acbaacbd"):
            found = [i for i, x in enumerate(ordered) if x.skill == key]
            assert max(found) - min(found) + 1 == len(found)
    series = trials(work, 2, 64, "single", pattern)
    assert series == trials(work, 2, 64, "single", pattern)
    assert series["reused_tokens_per_request"] == 1.75


def test_synthetic_first_step_oracle_remains_independent_from_forbidden_script():
    from eval.models.kv_study import FIRST, rubric
    from eval.session import prefix_study

    rows = [r for r in prefix_study.cases() if r["group"] != "boundary"]
    assert {r["id"] for r in rows} == set(FIRST)
    assert Counter(rubric(r)["score"] for r in rows) == {
        "required": 7,
        "ambiguous": 16,
        "exclude": 9,
    }
    audit = {r["id"]: rubric(r) for r in rows}
    assert audit["pc05"]["script_first"]["arguments"]["order_id"] == "ORD10001"
    assert audit["pc05"]["arguments"] == {"order_id": "ORD10003"}
    assert audit["pc06"]["arguments"] == {"order_id": "ORD10001"}
    assert audit["pc13"]["eligible_first"] == ["get_refund_status"]
    assert audit["pc19"]["allow_stop"]


async def test_export_rejects_target_outside_temporary_folder(tmp_path):
    from eval.models.kv_study import export_requests

    with pytest.raises(ValueError):
        await export_requests(tmp_path / "unsafe.txt", tmp_path)
    assert not (tmp_path / "unsafe.txt").exists()


def test_baseline_must_have_the_same_tools_and_user_context(tmp_path):
    import json
    from types import SimpleNamespace

    from eval.models.kv_study import baseline_messages, replay, sha

    request = {
        "messages": [
            {"role": "system", "content": "stable\n本轮步骤：check"},
            {"role": "user", "content": "abc"},
        ],
        "tools": [{"function": {"name": "inventory"}}],
    }
    old = copy.deepcopy(request)
    sample = SimpleNamespace(
        request=json.dumps(request), key="a", skill="test", tools=["inventory"]
    )
    payload = {
        "synthetic": True,
        "source_sha256": sha(replay.DATA),
        "rows": [
            {
                "id": "a",
                "skill": "test",
                "variants": {
                    "baseline": old,
                    "current": request,
                    "skill_after_tools": alternate(request, "skill_after_tools", {}),
                },
            }
        ],
    }
    path = tmp_path / "requests.json"
    path.write_text(json.dumps(payload), encoding="utf8")
    assert baseline_messages(path, [sample]) == [old]
    old["tools"][0]["function"]["name"] = "other"
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError):
        baseline_messages(path, [sample])
    old["tools"][0]["function"]["name"] = "inventory"
    old["messages"][1]["content"] = "changed"
    path.write_text(json.dumps(payload), encoding="utf8")
    with pytest.raises(ValueError):
        baseline_messages(path, [sample])


def test_template_cannot_drop_second_system_or_modify_the_catalog():
    one = {"role": "user", "content": "opaque"}
    with pytest.raises(AssertionError, match="omitted"):
        encode(
            SyntheticTemplate(),
            {"messages": [{"role": "system", "content": "required"}, one], "tools": [{}]},
            "none",
        )
    with pytest.raises(AssertionError, match="schemas"):
        encode(
            SyntheticTemplate(),
            {"messages": [one], "tools": [{"function": {"name": "other"}}]},
            "none",
        )
