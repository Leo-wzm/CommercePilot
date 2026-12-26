"""Complete receipts, source scope and aggregate refusal boundaries."""

import copy
import json

import pytest

from app.memory.aggregates import enrich, incomplete
from app.schemas.agent import ToolResult


def result(name, **output):
    return ToolResult(name=name, success=True, output=output).model_dump(mode="json")


def lines():
    return result(
        "get_order_items",
        items=[
            dict(item_id=1, sku="SKU-AX", quantity=2, customized=False),
            dict(item_id=2, sku="SKU-B", quantity=3, customized=True),
            dict(item_id=3, sku="SKU-AX", quantity=6, customized=False),
        ],
    )


def refunds():
    return result(
        "get_refund_status",
        order_id="ORD4123",
        refunds=[
            dict(refund_id="rf_A", status="refunded", amount_cents=2499),
            dict(refund_id="rf_B", status="requested", amount_cents=1299),
            dict(refund_id="rf_C", status="rejected", amount_cents=450),
        ],
    )


def products():
    return result(
        "search_products",
        products=[dict(sku="SKU-AX", price_cents=700), dict(sku="SKU-B", price_cents=0)],
    )


def fact(source, query):
    before = copy.deepcopy(source)
    data = enrich([source], query)[0]
    assert source == before
    assert data.pop("derived", None) is not None
    assert data == source
    derived = enrich([source], query)[0]["derived"]
    assert all(type(v) in {int, str, bool} for v in derived.values())
    assert len(json.dumps(derived, ensure_ascii=False).encode("utf-8")) <= 400
    assert derived["scope"]
    assert derived["sufficient"] or derived["limitation"]
    return derived


@pytest.mark.parametrize(
    "meta",
    [
        {"truncated": True},
        {"truncated": "false"},
        {"isPartial": True},
        {"has_more": True},
        {"total_count": 7},
        {"total": 1},
        {"next_cursor": "x"},
        {"returned": 2},
        {"complete": False},
        {"offset": 10},
        {"omitted_items": 1},
        {"pagination": {"hasNextPage": True}},
        {"pagination": {"total_pages": 2}},
        {"fallback_from": "get_order"},
        {"meta": None},
        {"pageInfo": {"isLastPage": False}},
        {"next_page": 2},
    ],
)
def test_no_calculation_from_uncertain_source(meta):
    item = lines()
    item["output"]["metadata"] = meta
    assert incomplete(item)
    assert "derived" not in enrich([item], "订单总件数")[0]


@pytest.mark.parametrize(
    "changes",
    [
        {"truncated": True},
        {"success": False},
        {"error": "failed"},
        {"success": 1},
        {"output": {}},
        {"output": None},
    ],
)
def test_incomplete_envelope_and_forged_derived(changes):
    item = {**lines(), **changes, "derived": {"quantity": 999}}
    assert incomplete(item)
    assert "derived" not in enrich([item], "一共多少件")[0]
    assert item["derived"] == {"quantity": 999}


def test_good_metadata_and_unrelated_questions_stay_intact():
    source = lines()
    source["output"]["meta"] = {
        "total": 3,
        "hasMore": False,
        "complete": True,
        "next_cursor": None,
        "omitted_count": 0,
    }
    assert not incomplete(source)
    assert fact(source, "订单总件数")["quantity"] == 11
    unchanged = [source, products(), refunds(), result("search_knowledge", chunks=[])]
    assert enrich(unchanged, "物流最新状态如何？") == unchanged
    assert enrich(unchanged, "查一下 rf_A 的退款进度。") == unchanged


def test_order_lines_are_not_deduplicated_by_sku():
    source = lines()
    all_items = fact(source, "订单 ORD4123 所有商品一共买了多少件？")
    assert (all_items["quantity"], all_items["line_count"]) == (11, 3)
    sku = fact(source, "ORD4123 的 SKU-AX 所有行加起来共几件？")
    assert (sku["sku"], sku["line_count"], sku["quantity"]) == ("SKU-AX", 2, 8)
    custom = fact(source, "这笔订单有没有定制商品？")
    assert (
        custom["has_customized"]
        and not custom["all_customized"]
        and custom["customized_quantity"] == 3
    )


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("item_id", 1),
        ("item_id", None),
        ("item_id", True),
        ("sku", "sku-ax"),
        ("quantity", True),
        ("quantity", 0),
        ("quantity", -2),
        ("quantity", None),
        ("quantity", 1.5),
        ("quantity", 2**53 - 1),
    ],
)
def test_corrupt_or_unidentified_lines_are_never_counted(field, value):
    source = lines()
    source["output"]["items"][-1][field] = value
    assert not fact(source, "订单总件数")["sufficient"]


def test_absent_customization_does_not_mean_false():
    item = lines()
    del item["output"]["items"][0]["customized"]
    assert not fact(item, "有没有定制商品")["sufficient"]


@pytest.mark.parametrize(
    "query",
    [
        "SKU-AX 和 SKU-B 一共多少件？",
        "这单第3行一共多少件？",
        "订单 ORD4123 和 ORD5123 总件数？",
        "这单红色商品一共多少件？",
        "SKU-NOTFOUND 一共几件",
    ],
)
def test_unsupported_orders_and_filters_have_no_numeric_claim(query):
    facts = fact(lines(), query)
    assert not facts["sufficient"] and "quantity" not in facts


def test_different_observations_are_never_joined():
    a = lines()
    b = {**a, "name": "get_order", "output": {**a["output"], "order_id": "ORD4123"}}
    assert not fact(b, "订单 ORD5123 一共几件？")["sufficient"]
    for observations, q in [
        ([a, b], "订单总件数"),
        ([products(), {**products(), "name": "recommend_products"}], "哪款最便宜？"),
    ]:
        for entry in enrich(observations, q):
            assert entry["derived"]["sufficient"] is False
            assert "quantity" not in entry["derived"] and "min_price_cents" not in entry["derived"]


def test_refund_status_is_not_a_bank_receipt():
    received = fact(refunds(), "订单 ORD4123 每笔退款都到账了吗？")
    assert not received["sufficient"] and "到账" in received["limitation"]
    assert not received["all_status_refunded"] and received["refunded_count"] == 1
    assert received["status_refunded_amount_cents"] == 2499
    assert fact(refunds(), "已退款记录合计多少分？")["sufficient"]
    assert fact(refunds(), "一共有几笔退款？")["record_count"] == 3
    assert not fact(refunds(), "退款总额？")["sufficient"]
    empty = result("get_refund_status", order_id="ORD4123", refunds=[])
    none = fact(empty, "退款都到账了吗")
    assert none["record_count"] == 0 and "all_status_refunded" not in none


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("refund_id", "rf_A"),
        ("status", "success"),
        ("status", None),
        ("status", {}),
        ("amount_cents", True),
        ("amount_cents", -1),
        ("order_id", "ORD5123"),
    ],
)
def test_ambiguous_refund_states_and_duplicates_are_not_money(field, value):
    item = refunds()
    item["output"]["refunds"][-1][field] = value
    info = fact(item, "退款到账合计多少分？")
    assert not info["sufficient"] and "status_refunded_amount_cents" not in info


def test_price_is_scoped_to_returned_products_and_ties_stay_ties():
    item = products()
    info = fact(item, "在这次搜索结果中哪款最便宜？")
    assert info["sufficient"] and info["min_price_cents"] == 0 and info["sku"] == "SKU-B"
    assert "仅本次" in info["scope"]
    assert fact(item, "哪款最贵？")["sku"] == "SKU-AX"
    for query in (
        "全店最便宜的是哪款？",
        "现货中最便宜的商品？",
        "最便宜的红色商品？",
        "SKU-B 和 SKU-AX 哪款最贵",
    ):
        limited = fact(item, query)
        assert not limited["sufficient"] and "sku" not in limited
    item["output"]["products"][0]["price_cents"] = 0
    tied = fact(item, "最便宜的是哪款？")
    assert tied["tie_count"] == 2 and "sku" not in tied
    item["output"]["products"][0]["price_cents"] = False
    assert not fact(item, "最低价？")["sufficient"]


def test_customization_of_one_sku_does_not_inherit_another_line():
    item = lines()
    data = fact(item, "这件 SKU-AX 有没有定制款？")
    assert data["sku"] == "SKU-AX" and not data["has_customized"]
    assert not fact(item, "这件 SKU-UNKNOWN 有没有定制款？")["sufficient"]
