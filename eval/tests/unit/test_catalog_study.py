"""Offline constraints. These fixtures do not depend on the public catalog."""

import pytest

from app.tools.product_tools import RecommendInput
from eval.retail.catalog_study import (
    ReadFilters,
    Result,
    grade,
    load_rows,
    number,
    replay,
    summary,
    violations,
)


@pytest.fixture
def shop():
    return [r for r in load_rows("products") if r["pool"] == "shop"]


@pytest.mark.parametrize(
    "value,expected",
    [
        ("0", 0),
        ("0.01", 1),
        ("29.50", 2950),
        ("199.99", 19999),
        ("两百", 20000),
        ("一百零二", 10200),
        ("三百六十", 36000),
        ("三十五", 3500),
        ("百", 10000),
    ],
)
def test_exact_cents(value, expected):
    assert number(value) == expected


@pytest.mark.parametrize("value", ["2.555", "一百二", "-1", "一二十", "免费"])
def test_reject_imprecise_amount(value):
    with pytest.raises(ValueError):
        number(value)


@pytest.mark.parametrize(
    "text",
    [
        "预算200美元",
        "七折以后低于200元",
        "100块上下",
        "两副耳机三百",
        "手机壳保护套",
        "耳机和水杯",
        "预算￥0.001",
        "预算65元的音箱，需要24小时续航",
        "排除价格太贵的",
    ],
)
def test_unsupported_text_is_not_a_wildcard(shop, text):
    req = ReadFilters(shop).parse(RecommendInput(query=text), spoken=True)
    assert req.clarify


def test_minor_unit_and_group_rounding(shop):
    req = ReadFilters(shop).parse(RecommendInput(query="要三个鼠标，总价不超过200元"), spoken=True)
    assert not req.clarify and req.qty == 3 and req.high == 6666
    req = ReadFilters(shop).parse(RecommendInput(query="预算不超过89.99元，低于80元"), spoken=True)
    assert not req.clarify and req.high == 7999


def test_negative_unknown_fails_oracle():
    p = dict(category="日用", family="水瓶", inventory=1, price_cents=500, attrs={})
    assert violations(p, {"scope": "日用", "!material": ["玻璃"]}) == ["exclude"]
    assert violations(p, {"scope": "水瓶", "material": ["不锈钢"]}) == ["require"]


def test_clarify_not_equal_to_no_results(shop):
    rows = {r["sku"]: r for r in shop}
    assert not grade(rows, {"scope": "?"}, Result([], 0))["complete"]
    g = {"scope": "数码", "max": 1}
    assert grade(rows, g, Result([], 0))["complete"]
    assert not grade(rows, g, Result([], 0, "unsupported"))["complete"]


@pytest.mark.asyncio
async def test_true_tool_and_pre_limit_filter_in_same_database(shop):
    items = [
        dict(
            id="a",
            args={"category": "数码", "query": "蓝色无线鼠标"},
            gold={"scope": "鼠标", "color": ["蓝色"], "connectivity": ["无线"]},
        ),
        dict(
            id="b",
            args={"category": "家居", "query": "水杯不要玻璃"},
            gold={"scope": "水杯", "!material": ["玻璃"]},
        ),
        dict(id="c", args={"category": "数码", "query": "推荐不同品类"}, gold={"scope": "数码"}),
    ]
    runs = await replay(shop, items, 1)
    r = runs["a"]
    assert r["tool"]["skus"] == ["H1", "H2", "H3"]
    assert r["stock_after3"]["skus"] == ["H2", "H3"]
    assert r["facets_after5"]["skus"] == []
    assert r["facets"]["skus"] == ["M4"]
    assert "C3" not in runs["b"]["facets"]["skus"]
    assert runs["b"]["facets"]["skus"] == ["C1", "C5", "C6"]
    assert runs["c"]["diverse"]["families"] == 3
    assert runs["c"]["diverse"]["extra_cents_if_complete"] > 0
    s = summary(runs, "facets")
    assert s["pass_count"] == 3 and s["order_sensitive"] == 0
