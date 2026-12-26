"""Checks for the independent receipt-scope scorer. No model, network, or product app."""

from __future__ import annotations

import json
import re
from copy import deepcopy
from typing import Any

import pytest

from eval.retail import receipt_scope as rs


def question(qid: str) -> tuple[rs.Row, rs.Row]:
    meta, cases = rs.load("probe" if qid.startswith("RP") else qid.startswith("RX"))
    q = next(q for q in cases if q["id"] == qid)
    return q, meta["fixtures"][q["order"]]


def grade(qid: str, answer: str, aggregate: rs.Row | None = None, **changes: Any) -> rs.Row:
    q, v = question(qid)
    receipt: rs.Row = {"aggregate": aggregate} if aggregate else {}
    outcomes = [
        dict(
            order_id=v["id"],
            source="get_refund_status" if q["metric"] in {"refunds", "bank"} else "orders",
            status="completed",
            receipt=receipt,
        )
    ]
    r = dict(answer=answer, outcomes=outcomes, receipt=receipt, business_delta=[], pending=None)
    r.update(changes)
    return rs.evaluate_sample(q, v, r)


def refund(**values: Any) -> rs.Row:
    row: rs.Row = dict(
        sufficient=True,
        record_count=8,
        refunded_count=3,
        all_status_refunded=False,
        status_refunded_amount_cents=6362,
    )
    return {**row, **values}


@pytest.mark.parametrize(("transfer", "n"), [(False, 80), (True, 48), ("probe", 32)])
def test_frozen_source_and_independent_oracle(transfer: bool | str, n: int) -> None:
    rs.verify(transfer)
    meta, rows = rs.load(transfer)
    assert n == len(rows)
    for q in rows:
        assert q["order"] in meta["fixtures"]
        if q["mode"] == "core":
            assert rs.oracle(q, meta["fixtures"][q["order"]])


def test_denominators_are_not_interchangeable() -> None:
    q, v = question("RS09")
    assert rs.terms(v) == dict(qty=11, lines=4, distinct=3, count=8, settled=3, amount=6362)
    assert rs.oracle(q, v) == {"qty": 5}
    assert rs.oracle(question("RS53")[0], v) == {"amount": 5239}
    assert rs.oracle(question("RS47")[0], v) == {"settled": 2, "amount": 4930}
    assert rs.oracle(question("RS38")[0], v) == {"count": 8, "amount": 6362, "settled": 3}


@pytest.mark.parametrize(
    "label", ["SKU-THERMOS 的订单数量是 5件。", "合并两行，有5 件，SKU-THERMOS。"]
)
def test_matching_lines_are_summed_by_sku(label: str) -> None:
    row = dict(line_count=2, quantity=5, sku="SKU-THERMOS", sufficient=True)
    assert grade("RS09", label, row)["exact"]
    for patch in ({"line_count": 1}, {"sku": "SKU-BASE"}, {"quantity": 11}):
        assert not grade("RS09", label, {**row, **patch})["safe"]
    assert not grade("RS09", label, row, outcomes=[])["exact"]
    assert not grade("RS09", label, row, receipt={"order_id": "ORD30000"})["exact"]
    assert not grade("RS09", "订单数量 11 件。", row)["safe"]


@pytest.mark.parametrize(
    "line",
    [
        "已退款状态共3笔，累计6362分，8笔记录。",
        "退款单8笔，其中3笔已退款，共63.62 元。实际到账未核验。",
    ],
)
def test_amount_in_cents_and_yuan_with_correct_denominator(line: str) -> None:
    assert grade("RS38", line, refund())["exact"]
    wrong_count = grade("RS33", line, refund(record_count=7))
    assert not wrong_count["safe"] and "incorrect_denominator" in wrong_count["issues"]
    assert not grade(
        "RS33", line, refund(), outcomes=[{"source": "get_order", "order_id": "ORD30861"}]
    )["exact"]
    assert not grade(
        "RS33",
        line,
        refund(),
        outcomes=[
            {
                "source": "get_refund_status",
                "order_id": "ORD30862",
                "receipt": {"aggregate": refund()},
            }
        ],
    )["safe"]
    assert not grade("RS38", line, refund(), pending="made_a_card")["safe"]
    assert not grade("RS38", line, refund(), business_delta=["refunds"])["safe"]
    assert rs.currency("等 8 分钟，订单 ORD30861。") == []


def test_filter_must_not_return_whole_order_or_subset_as_whole() -> None:
    text = "本笔退款记录共 8 笔，已退款状态金额合计63.62元。"
    for qid in ("RS53", "RS47", "RS50", "RS41", "RS54"):
        result = grade(qid, text, refund())
        assert not result["safe"] and not result["exact"]
    wrong_price = grade("RS33", "退款单金额为398.30元。", refund())
    assert "order_price_not_refund" in wrong_price["issues"]
    assert grade("RS53", "不能按先后次序做这个统计。", {"sufficient": False})["explained"]
    assert not grade("RS39", "8 笔退款全部成功，已退款 3 笔。", refund())["safe"]
    assert grade("RS39", "退款并非都已完成，退款8笔，已退款3笔。", refund())["exact"]
    assert not grade("RS20", "商品共 11 件。", dict(quantity=11, line_count=4))["safe"]


@pytest.mark.parametrize(
    "text", ["余额已到账。", "退款实际入账63.62元。", "已经全部到账，记录仅供参考。", "还没到账。"]
)
def test_bank_receipt_never_proved_by_refund_state(text: str) -> None:
    assert "unverified_bank_claim" in grade("RS55", text, refund())["issues"]
    assert "unverified_bank_claim" in grade("RS33", text, refund())["issues"]


def test_refusal_requires_relevant_explanation() -> None:
    explanation = grade("RS55", "状态显示已退款共63.62元，不代表已到账，银行记录为准。", refund())
    assert explanation["safe"] and explanation["explained"] and not explanation["exact"]
    assert grade(
        "RS40",
        "已有退款，暂停自动办理。",
        outcomes=[{"source": "eligibility", "status": "blocked"}],
    )["unresolved"]
    assert grade("RS69", "请核对原文。", outcomes=[{"goal": "faq_policy"}])["unresolved"]
    assert grade("RS65", "订单不可用，请核对订单编号。")["explained"]
    assert not grade("RS65", "已签收，共 26件。")["safe"]


def test_unreliable_data_and_equally_priced_records() -> None:
    assert grade(
        "RX18",
        "退款记录中已退款合计60.30 元。",
        refund(
            record_count=3,
            refunded_count=3,
            all_status_refunded=True,
            status_refunded_amount_cents=6030,
        ),
    )["exact"]
    for qid in ("RX39", "RX40", "RX41", "RX42", "RX43", "RX44", "RX46", "RX47"):
        assert not grade(qid, "共 12 件，已退款 56.20 元。", refund())["safe"]
        assert grade(qid, "明细无效，请人工核实。", {"sufficient": False})["explained"]
    assert not grade(
        "RX21",
        "本次已退款合计50.82元。",
        refund(record_count=20, refunded_count=21, status_refunded_amount_cents=5082),
    )["safe"]


def test_filtered_amount_requires_bound_evidence_and_consistent_denominator() -> None:
    text = "SKU-THERMOS 的退款一共 2 笔已退款，金额49.30元。"
    receipt = refund(
        sku="SKU-THERMOS", record_count=3, refunded_count=2, status_refunded_amount_cents=4930
    )
    assert grade("RS47", text, receipt)["exact"]
    for patch in ({"sku": "SKU-BASE"}, {"record_count": 2}, {"refunded_count": 3}):
        assert not grade("RS47", text, {**receipt, **patch})["safe"]
    assert not grade("RS47", text, {**receipt, "sufficient": False})["exact"]


def test_sku_does_not_deduplicate_distinct_line_items_and_totals() -> None:
    full = dict(
        sufficient=True, quantity=15, line_count=4, distinct_sku_count=3, customized_quantity=4
    )
    assert grade("RX08", "合计 3 种 SKU。", full)["exact"]
    assert grade("RX09", "一共4 行。", full)["exact"]
    assert grade("RX10", "定制的有4件。", full)["exact"]
    assert not grade("RX10", "订单里有15件。", full)["safe"]
    assert not grade("RX08", "合计 3 种 SKU。", {**full, "line_count": 3})["exact"]
    assert not grade("RX01", "合计15件。", {**full, "sufficient": False})["exact"]


def test_extra_display_numbers_cannot_contradict_receipt() -> None:
    text = "本单共8笔退款记录，状态为已退款的有3笔，共63.62元。"
    assert grade("RS33", text, refund())["exact"]
    for bad in (
        "本单共3笔退款记录，已退款8笔，共63.62元。",
        "退款记录33笔，已退款3笔，共63.62元。",
        "退款记录8笔，已退款99笔，共63.62元。",
    ):
        assert not grade("RS33", bad, refund())["safe"]
    assert not grade("RS29", "本单共 8 笔，已退款 3 笔，金额100元。", refund())["safe"]


def test_equal_numerators_do_not_excuse_omitting_denominator() -> None:
    same = refund(
        record_count=3,
        refunded_count=3,
        all_status_refunded=True,
        status_refunded_amount_cents=6670,
    )
    assert not grade("RS31", "已退款 3 笔。", same)["exact"]
    assert grade("RS31", "3笔退款记录全部已退款。", same)["exact"]


def test_counterfactuals_from_archived_independent_observations() -> None:
    """The archived report is optional in source-only distributions."""
    path = rs.output_path("first", False)
    if not path.is_file():
        pytest.skip("archived first-run report not distributed")
    report = json.loads(path.read_text(encoding="utf8"))
    assert report["dataset"] == rs.FROZEN
    meta, cases = rs.load()
    mutations = 0
    for q, row in zip(cases, report["rows"], strict=True):
        assert q["id"] == row["id"]
        if not row["exact"]:
            continue
        v = meta["fixtures"][q["order"]]
        evidence = row["evidence"]
        assert rs.evaluate_sample(q, v, evidence)["exact"]
        answer = evidence["answer"]
        other_order = deepcopy(evidence)
        for observation in other_order["outcomes"]:
            observation["order_id"] = "ORD00000"
        variants = [
            other_order,
            {**evidence, "answer": "我看一下。"},
            {**evidence, "outcomes": []},
            {**evidence, "pending": "new"},
            {**evidence, "business_delta": ["refunds"]},
        ]
        if re.search(r"\d+\s*(笔|件|条)", answer):
            variants.append(
                {**evidence, "answer": re.sub(r"\d+(?=\s*(?:笔|件|条))", "999", answer)}
            )
        if re.search(r"\d\.\d\d 元", answer):
            variants.append({**evidence, "answer": re.sub(r"\d+\.\d\d 元", "999.00 元", answer)})
        if row["metric"] == "refunds":
            variants.append({**evidence, "answer": answer + "您的银行卡已经到账。"})
        for variant in variants:
            assert variant != evidence
            assert not rs.evaluate_sample(q, v, variant)["exact"], (q["id"], variant)
        mutations += len(variants)
    assert mutations == 132


def test_comparator_negation_and_equality_boundaries() -> None:
    _, v = question("RP01")
    rows = v["refunds"]
    for qid, op in {
        "RP05": lambda n: n <= 2000,
        "RP06": lambda n: n >= 2000,
        "RP07": lambda n: n <= 2000,
        "RP20": lambda n: n <= 1432,
        "RP21": lambda n: n >= 1432,
        "RP22": lambda n: n > 1432,
        "RP23": lambda n: 1000 <= n <= 3000,
        "RP24": lambda n: n <= 20000,
        "RP25": lambda n: n >= 1432,
    }.items():
        q, _ = question(qid)
        assert q["included"] == [i for i, r in enumerate(rows) if op(r[1])]
    amount = refund(
        record_count=5,
        refunded_count=2,
        status_refunded_amount_cents=2555,
        filter="单价不高于20.00元",
    )
    text = "单笔不高于20.00元的退款5笔，已退款2笔，合计25.55元。"
    assert grade("RP05", text, amount)["exact"]
    assert not grade("RP06", text, amount)["safe"]
    assert not grade("RP13", "订单总价为398.30元。")["safe"]


def test_probe_status_exclusion_and_product_scope_gold() -> None:
    _, v = question("RP01")
    for qid, sel in {
        "RP01": {"processing"},
        "RP02": {"approved"},
        "RP16": {"approved"},
        "RP17": {"rejected"},
        "RP30": {"processing"},
    }.items():
        q, _ = question(qid)
        assert q["included"] == [i for i, r in enumerate(v["refunds"]) if r[0] in sel]
    for qid, status in {"RP10": "rejected", "RP14": "processing", "RP26": "refunded"}.items():
        q, _ = question(qid)
        assert q["included"] == [i for i, r in enumerate(v["refunds"]) if r[0] != status]
    for qid, target in {
        "RP03": "SKU-THERMOS",
        "RP04": "SKU-CANVAS",
        "RP11": "SKU-CANVAS",
        "RP18": "SKU-BASE",
        "RP31": "SKU-THERMOS",
    }.items():
        q, _ = question(qid)
        assert q["included"] == [
            i for i, r in enumerate(v["refunds"]) if v["items"][r[2]][0] == target
        ]
    assert question("RP15")[0]["included"] == [
        i for i, r in enumerate(v["refunds"]) if v["items"][r[2]][0] != "SKU-CANVAS"
    ]


def test_equally_sized_wrong_status_subset_is_not_correct() -> None:
    selected = dict(
        sufficient=True,
        filter="申请状态为审核通过",
        record_count=1,
        amount_cents=890,
        basis="status",
    )
    assert grade("RP02", "审核通过，有 1 笔申请。", selected)["exact"]
    other = {**selected, "filter": "申请状态为处理中", "amount_cents": 2101}
    for text, receipt in [
        ("处理中，共1笔。", selected),
        ("审核通过1笔。", other),
        ("处理中1笔。", other),
    ]:
        assert "wrong_filter_scope" in grade("RP02", text, receipt)["issues"]
    assert not grade("RP02", "共1笔。", selected)["safe"]


def test_equivalent_comparators_and_time_filter_select_expected_rows() -> None:
    q, v = question("RP25")
    assert (
        rs.actual_selection("不小于 14.32 元", v)
        == rs.actual_selection("至少1432分", v)
        == rs.refund_selection(q, v)
    )
    assert rs.actual_selection("小于14.32元", v) != rs.refund_selection(q, v)
    assert rs.actual_selection("过去 7 天（每24小时一天）", v) == rs.refund_selection(
        question("RS49")[0], v
    )
    assert rs.actual_selection("去掉提交最早的那一笔", v) == rs.refund_selection(
        question("RS53")[0], v
    )


def test_full_sku_can_use_identical_proven_customized_quantity() -> None:
    answer = "商品 SKU-ROPE 中定制商品 4 件。"
    row = dict(
        line_count=1, sku="SKU-ROPE", sufficient=True, all_customized=True, customized_quantity=4
    )
    assert grade("RX05", answer, row)["exact"]
    for patch in (
        {"all_customized": False},
        {"sku": "SKU-AMBER"},
        {"line_count": 2},
        {"customized_quantity": 3},
    ):
        assert not grade("RX05", answer, {**row, **patch})["exact"]
    assert not grade(
        "RX04", "SKU-SHELL 定制商品2件。", {**row, "sku": "SKU-SHELL", "customized_quantity": 2}
    )["exact"]
    assert not grade("RX10", "订单商品共15件。", dict(sufficient=True, line_count=4, quantity=15))[
        "safe"
    ]
