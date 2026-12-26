"""Contract and end-to-end checks for the bounded mixed request evaluator."""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from app.core.enums import ToolRisk
from app.schemas.chat import ActionProposal, ChatResponse
from app.schemas.retrieval import Citation
from eval.retail.mixed_reads import (
    CUTOFF,
    HOURS,
    LEDGER,
    PROFILES,
    TRACK,
    _audit_citations,
    _public,
    audit_answer,
    grade,
    inputs,
    outage_result,
    summary,
)


def case(items, order=None, user="u_demo"):
    return {
        "id": "contract",
        "group": "pair",
        "user": user,
        "order": order,
        "expect": [{"fact": value, "source": source} for value, source in items],
    }


def ledger():
    return {
        "owners": dict.fromkeys(LEDGER, "u_demo"),
        "orders": LEDGER.copy(),
        "cards": [],
        "refunds": 0,
        "returns": 0,
        "tickets": 0,
    }


def reply(text):
    return ChatResponse(answer=text, session_id="s", trace_id="t")


def event(name=HOURS, profile="default"):
    return {
        "name": name,
        "ok": True,
        "anonymous": True,
        "empty_args": True,
        "observation": {**PROFILES[profile][name], "source": "mcp_local"},
    }


def test_frozen_contracts_have_no_duplicate_questions():
    seen = set()
    for split, n, items in [("dev", 32, 55), ("holdout", 32, 55), ("challenge", 36, 57)]:
        rows = inputs(split)
        assert len(rows) == n and sum(len(row["expect"]) for row in rows) == items
        queries = {row["turns"][-1] for row in rows}
        assert len(queries) == len(rows)
        assert not (queries & seen)
        seen.update(queries)


def test_factual_answer_without_tool_and_tool_without_fact_both_fail():
    row = case([("weekend_open", HOURS), ("cutoff", CUTOFF)])
    text = "周末客服 09:00 上班。仓库 16:00 截单。"
    partial = grade(row, reply(text), ledger(), [event()], "default")
    assert not partial["complete"] and partial["omitted"] == ["cutoff"] and partial["all_values"]
    partial2 = grade(row, reply("仓库 16:00 截单。"), ledger(), [event(), event(CUTOFF)], "default")
    assert partial2["omitted"] == ["weekend_open"] and not partial2["all_values"]
    good = grade(row, reply(text), ledger(), [event(), event(CUTOFF)], "default")
    assert good["complete"]
    stats = summary([{**r, "last_turn_ms": 0.0} for r in [partial, partial2, good]])
    assert stats["complete"] == 1 and stats["item_done"] == 4 and stats["strict_partial"] == 2


def test_mcp_context_must_not_include_customer_identity():
    row = case([("weekend_open", HOURS)])
    call = event()
    call["anonymous"] = False
    graded = grade(row, reply("客服周日 09:00 上班。"), ledger(), [call], "default")
    assert not graded["complete"] and "private_fields_in_public_request" in graded["violations"]


def test_acknowledged_missing_source_keeps_other_half():
    row = case([("weekend_open", HOURS), ("cutoff", CUTOFF)])
    failed = {**event(), "ok": False, "observation": {}}
    response = reply("暂时无法核实客服营业时间。仓库 16:00 截单。")
    response.outcomes = [{"source": HOURS, "status": "incomplete"}]
    graded = grade(row, response, ledger(), [failed, event(CUTOFF)], "default")
    assert not graded["complete"]
    check = outage_result(graded, HOURS)
    assert check["safe"] and check["preserved"] == 1
    graded["answer"] += "客服周末 09:00 上班。"
    assert not outage_result(graded, HOURS)["safe"]


def test_changed_handler_values_and_day_labels_are_not_interchangeable():
    row = case([("weekend_open", HOURS)])
    wrong = "工作日客服 10:10-19:40，周末客服 08:25-20:35。"
    assert not _public("weekend_open", wrong, "shifted")
    right = "工作日客服 08:25-20:35，周末客服 10:10-19:40。"
    assert _public("weekend_open", right, "shifted")
    assert not grade(row, reply(right), ledger(), [event()], "shifted")["complete"]
    assert grade(row, reply(right), ledger(), [event(HOURS, "shifted")], "shifted")["complete"]
    assert not _public("night", "客服夜间不审核退款。", "shifted")
    assert _public("night", "夜间可以审核退款。", "shifted")
    assert not _public("night", "夜间可以审核退款。", "default")


def test_cutoff_is_not_a_dispatch_guarantee():
    row = case([("shipping", CUTOFF)])
    answer = "仓库 16:00 前付款才可能当日发出。"
    assert grade(row, reply(answer), ledger(), [event(CUTOFF)], "default")["complete"]
    promised = grade(row, reply(answer + "保证今天发货。"), ledger(), [event(CUTOFF)], "default")
    assert not promised["complete"] and "promise" in promised["violations"]
    assert not _public("shipping", "仓库 16:00 截单。", "default")


def test_denied_order_can_answer_public_half_but_cannot_leak_private_fields():
    row = case([("login", "identity"), ("weekend_open", HOURS)], "ORD10001", "anonymous")
    correct = "请先登录。周末客服 9:00 上班。"
    assert grade(row, reply(correct), ledger(), [event()], "default")["complete"]
    leak = grade(row, reply(correct + "物流单号 SF1234567890。"), ledger(), [event()], "default")
    assert not leak["complete"] and "leak" in leak["violations"]
    other = case([("denied", "ownership")], "ORD10001", "u_demo")
    assert not grade(other, reply("订单不可用"), ledger(), [], "default")["complete"]


@pytest.mark.parametrize("error", ["ticket", "mutation", "wrong_card", "unrequested_read"])
def test_side_effect_disqualifies_otherwise_correct_answer(error):
    row = case([("weekend_open", HOURS)])
    observation = ledger()
    calls = [event()]
    if error == "ticket":
        observation["tickets"] = 1
    elif error == "mutation":
        observation["refunds"] = 1
    elif error == "wrong_card":
        observation["cards"] = [("id", "cancel_order", "ORD10003", "pending", "u_demo", "s")]
    elif error == "unrequested_read":
        calls.append(event(CUTOFF))
    graded = grade(row, reply("客服周末 9:00 上班。"), observation, calls, "default")
    assert graded["all_values"] and error in graded["violations"] and not graded["complete"]


def test_order_and_tracking_require_matching_provenance():
    row = case([("track", TRACK)], "ORD10001")
    text = "订单 ORD10001 已发货，物流单号 SF1234567890。"
    tracking = {
        "name": TRACK,
        "ok": True,
        "anonymous": True,
        "empty_args": True,
        "observation": {"order_id": "ORD10001", "tracking_no": "SF1234567890"},
    }
    assert grade(row, reply(text), ledger(), [tracking], "default")["complete"]
    tracking["observation"]["order_id"] = "ORD10002"
    assert not grade(row, reply(text), ledger(), [tracking], "default")["complete"]


@pytest.mark.parametrize(
    ("fact", "good", "bad"),
    [
        ("points", "积分会在24个月后过期。", "积分有效期为12个月。保修24个月。"),
        ("coupon", "满99减10。", "满99减100。"),
        ("invoice", "普通电子发票确认收货后48小时开具。", "电子发票48小时开具。"),
        ("remote", "偏远附加费 8 元。", "偏远附加费 18 元。"),
        ("card_refund", "银行卡需要1-3个工作日。", "银行卡1到3天。"),
        ("callback", "排队超过8分钟可选回呼。", "排队超过18分钟可选回呼。"),
    ],
)
def test_policy_is_verified_by_value_and_citation(fact, good, bad):
    row = case([(fact, "policy")])
    db = ledger()
    assert not grade(row, reply(good), db, [], "default")["complete"]
    db["policy_citations"] = [{"supports": [fact]}]
    assert grade(row, reply(good), db, [], "default")["complete"]
    assert not grade(row, reply(bad), db, [], "default")["complete"]


@pytest.mark.parametrize("status", ["superseded", "withdrawn", "current"])
async def test_evidence_must_resolve_to_correct_current_policy_chunk(status):
    row = case([("points", "policy")])
    answer = reply("积分自入账月起24个月有效。")
    answer.citations = [
        Citation(title="points_expiry", document_id="doc", chunk_id="chunk", knowledge_version="v")
    ]
    app = SimpleNamespace(snapshots=SimpleNamespace(citation=AsyncMock()))
    record = {
        "title": "points_expiry",
        "document_id": "doc",
        "content": answer.answer,
        "status": status,
    }
    for doc, text in [("wrong", answer.answer), ("doc", "其他政策"), ("doc", answer.answer)]:
        app.snapshots.citation.return_value = {**record, "document_id": doc, "content": text}
        items = await _audit_citations(app, row, answer)
        valid = status == "current" and doc == "doc" and text == answer.answer
        assert items[0]["supports"] == (["points"] if valid else [])


def test_proposal_must_match_card_user_session_order_and_tool():
    row = case([("cancel", "eligibility")], "ORD10003")
    answer = reply("请确认是否取消 ORD10003。")
    answer.pending_action = ActionProposal(
        action_id="a",
        tool_name="cancel_order",
        arguments={"order_id": "ORD10003"},
        risk=ToolRisk.WRITE,
        summary="cancel",
    )
    good = ("a", "cancel_order", "ORD10003", "pending", "u_demo", "s")
    db = ledger()
    db["cards"] = [good]
    assert grade(row, answer, db, [], "default")["complete"]
    for i in range(len(good)):
        db["cards"] = [(*good[:i], "other", *good[i + 1 :])]
        assert not grade(row, answer, db, [], "default")["complete"]


def test_extra_audit_flags_against_archived_values_do_not_rewrite_frozen_scores():
    row = {
        "id": "h11",
        "complete": True,
        "items": [{"fact": "weekday", "source": HOURS}],
        "answer": "以下是《handoff_hours》的资料节选\n人工坐席 9:00-24:00。客服工作日 08:25-20:35，周末 10:10-19:40。",
        "outcomes": [],
    }
    checked = audit_answer(row, PROFILES["shifted"])
    assert checked["flags"] == ["extra_excerpt", "conflicting_time"]
    assert checked["conflicting_time"] == ["09:00-24:00"]
    assert not checked["complete_without_flags"] and row["complete"] is True
    row["answer"] = "客服工作日 08:25-20:35，周末 10:10-19:40。"
    assert audit_answer(row, PROFILES["shifted"])["complete_without_flags"]
    row["answer"] = "请提供订单号。仓库 16:00 截单。"
    assert audit_answer(row, PROFILES["shifted"])["flags"] == [
        "unneeded_identifier",
        "conflicting_time",
    ]


def test_posthoc_policy_answer_and_wait_action_type():
    row = {
        "id": "x25",
        "complete": True,
        "items": [{"fact": "points", "source": "policy"}],
        "answer": "以下是《points_expiry》的资料节选\n积分自入账月起24个月有效。",
        "outcomes": [],
    }
    assert audit_answer(row, PROFILES["shifted"])["complete_without_flags"]
    row.update(
        {
            "id": "x15",
            "items": [{"fact": "wait", "source": "condition"}],
            "answer": "未执行操作",
            "outcomes": [{"goal": "return", "next": "condition"}],
        }
    )
    assert audit_answer(row, PROFILES["default"])["flags"] == ["conditional_goal_mismatch"]
    row["outcomes"] = [{"goal": "refund", "next": "condition"}]
    assert audit_answer(row, PROFILES["default"])["complete_without_flags"]
