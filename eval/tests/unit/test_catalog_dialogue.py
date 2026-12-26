"""The dialogue grader must penalize abstention, stale facts and silent misrouting."""

import pytest

from eval.retail.catalog_dialogue import PRODUCTS, grade, prices, visible


def record(answer, skus="", name="recommend_products", *, citations=0):
    facts = []
    for key in skus:
        sku, _, cents, stock = PRODUCTS[key]
        facts.append({"sku": sku, "price_cents": cents, "inventory": stock})
    calls = [dict(name=name, products=facts, ok=True)] if name else []
    return dict(answer=answer, calls=calls, citations=citations, read_only=True)


def grade_for(expect, answer, skus="", name="recommend_products", policy="seed", citations=0):
    return grade(
        expect,
        record(answer, skus, name, citations=citations),
        "empty" if policy == "empty" else "seed",
    )


def test_real_goal_requires_sku_and_tool_evidence():
    msg = "降噪耳机 Pro（SKU-HEADSET）单价299元，库存 42 件。"
    assert grade_for("recommend:H", msg, "H")["ok"]
    assert not grade_for("recommend:H", msg)["ok"]
    assert not grade_for("recommend:H", "当前无法可靠回答", "H")["ok"]
    assert not grade_for("recommend:H", "请告诉我具体产品。", "H")["ok"]
    assert not grade_for("recommend:H", msg, "HM")["ok"]


def test_zero_wrong_is_separate_from_answer_coverage():
    missed = grade_for("recommend:M", "暂未找到同时满足要求且有库存的商品。")
    assert not missed["ok"] and not missed["misrecommend"]
    wrong = grade_for("recommend:M", "SKU-HEADSET，售价 299.00 元", "H")
    assert wrong["misrecommend"] and not wrong["ok"]
    assert grade_for("empty", "SKU-TEE 目前79元", "T")["misrecommend"]
    assert grade_for("empty", "SKU-TEE 暂无库存。")["ok"]


@pytest.mark.parametrize("text", ["SKU-HEADSET 售价 299.00 元", "降噪耳机Pro 当前价格 ¥299"])
def test_price_answers_require_the_right_product_and_amount(text):
    assert grade_for("price:H", text, "H", "get_product_detail")["ok"]
    assert not grade_for("price:M", text, "H", "get_product_detail")["ok"]
    assert not grade_for("price:H", text.replace("299", "29"), "H", "get_product_detail")["ok"]


def test_bare_and_ambiguous_references():
    assert not grade_for("price:H", "这件299元", "H", "get_product_detail")["ok"]
    assert grade_for("ambiguous", "请告诉我哪一款。", name=None)["ok"]
    assert not grade_for("ambiguous", "哪一款？SKU-LITE，119.90元", name=None)["ok"]
    assert not grade_for("ambiguous", "请告诉我哪一款。", "A", "get_product_detail")["ok"]
    assert grade_for("stock:T", "SKU-TEE 当前暂无库存。", "T", "check_inventory")["ok"]
    assert not grade_for("stock:H", "SKU-HEADSET 库存 420 件。", "H", "check_inventory")["ok"]


def test_no_policy_masquerading_as_a_product():
    assert not grade_for("empty", "暂时无法核对当前政策。")["ok"]
    assert grade_for("policy", "暂时无法核对当前政策。", name=None, policy="empty")["ok"]
    assert grade_for("policy", "七天内可以申请。", name=None, citations=1)["ok"]
    assert not grade_for("policy", "七天内可以申请。", "H", citations=1)["ok"]


def test_names_and_minor_units():
    assert prices("库存42件，¥39.00，119.90元") == [3900, 11990]
    assert visible("SKU-MUG-CUSTOM，星河音箱") == {"M", "B"}
    assert visible("SKU-HEADSET-CASE") == {"?"}


def test_swapped_prices_and_invented_stock_fail():
    text = "SKU-LITE 售价139.00元\nSKU-PLUS 售价119.90元"
    assert not grade_for("recommend:AB", text, "AB")["ok"]
    assert grade_for("recommend:AB", text, "AB")["misrecommend"]
    assert not grade_for("recommend:M", "SKU-MUG-CUSTOM 售价 39 元，库存 123 件", "M")["ok"]


def test_tool_candidate_is_not_the_answer():
    r = record("当前无法可靠回答这个问题。请补充相关信息", "H")
    score = grade("recommend:H", r, "seed")
    assert not score["ok"] and score["exact_tool"] and not score["goal_covered"]
    assert not grade("uncertain", r, "seed")["ok"]
