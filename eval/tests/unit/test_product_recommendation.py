"""Verify real recommendation calls against the production repository, never test doubles."""

from __future__ import annotations

import hashlib
import json
from typing import cast

import pytest
from sqlalchemy import Table
from sqlalchemy.ext.asyncio import AsyncSession, create_async_engine

from app.repositories.models import ProductRow
from app.repositories.order_repository import OrderRepository
from app.repositories.product_recommendation import parse_request
from app.tools.base import ToolContext
from app.tools.product_tools import RecommendProductsTool, SearchProductsTool

CTX = ToolContext(user_id="fixture", session_id="fixture", trace_id="fixture")


def product(sku, price, stock, tags, category="数码", name="耳机"):
    return dict(
        sku=sku,
        price_cents=price,
        inventory=stock,
        tags=tags,
        category=category,
        name=name,
        description="",
    )


ROWS = [
    product("Z0", 100, 0, "color=黑色,connectivity=无线"),
    product("Z1", 100, 2, "color=蓝色,connectivity=有线"),
    product("Z2", 101, 3, "color=黑色,connectivity=有线"),
    product("Z3", 101, 1, "color=白色,connectivity=无线"),
    product("Z4", 102, 2, "color=蓝色,connectivity=有线"),
    product("Z5", 102, 2, "color=黑色,connectivity=无线", category="数码配件"),
    product("Z6", 104, 2, "color=黑色,connectivity=无线"),
    product("Z7", 103, 2, "color=黑色,connectivity=无线"),
    product("Z8", 103, 2, "color=黑色,connectivity=无线"),
    product("Z9", 110, 5, "color=黑色,connectivity=无线"),
]


async def call(rows, args, *, search=False):
    engine = create_async_engine("sqlite+aiosqlite:///:memory:")
    try:
        async with engine.begin() as conn:
            table = cast(Table, ProductRow.__table__)
            await conn.run_sync(table.create)
            await conn.execute(table.insert(), rows)
        async with AsyncSession(engine) as db:
            repo = OrderRepository(db)
            tool = SearchProductsTool(repo) if search else RecommendProductsTool(repo)
            answer = await tool.run(args, CTX)
            assert answer.success and answer.name == tool.name
            assert not db.new and not db.deleted and not db.dirty
            return [r["sku"] for r in answer.output["products"]], answer.output.get("clarification")
    finally:
        await engine.dispose()


def test_schema_unchanged():
    schema = json.dumps(RecommendProductsTool().openai_schema(), ensure_ascii=False, sort_keys=True)
    assert (
        hashlib.sha256(schema.encode()).hexdigest()
        == "f83bdeec266cd751ebb47695a8fe50bd4c658021b265dfd077e9fee36e839ab1"
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize(
    "query",
    [
        "黑色无线耳机",
        "耳机，预算不超过1.04元，不低于1.03元，黑色无线",
        "color=黑色 connectivity=无线",
        "connectivity=无线 color!=白色",
        "not color=白色 connectivity=无线 高于1.02元",
    ],
)
async def test_same_sku_before_limit_and_order_by_minor_price_then_sku(reverse, query):
    got, ask = await call(ROWS[::-1] if reverse else ROWS, dict(category="数码", query=query))
    assert got == ["Z7", "Z8", "Z6"] and not ask


@pytest.mark.asyncio
async def test_stock_and_attributes_from_different_variants_cannot_be_combined():
    got, _ = await call(ROWS[:6], dict(category="数码", query="无线耳机 color=黑色"))
    assert got == []


@pytest.mark.asyncio
async def test_old_search_still_shows_out_of_stock_but_recommendation_never_does():
    args = {"query": "耳机"}
    assert (await call(ROWS[:1], args, search=True))[0] == ["Z0"]
    assert (await call(ROWS[:1], args))[0] == []
    assert (await call(ROWS, dict(category="数码")))[0] == ["Z1", "Z2", "Z3"]


@pytest.mark.asyncio
async def test_exact_category_does_not_match_tags():
    rows = [
        product("BAG", 10, 1, "compartment=laptop", category="Backpack", name="Laptop backpack"),
        product("PC", 1000, 1, "color=black", category="Laptop", name="Notebook"),
    ]
    assert (await call(rows, dict(category="Laptop")))[0] == ["PC"]
    assert (await call(rows, dict(query="Laptop"), search=True))[0] == ["BAG", "PC"]


@pytest.mark.asyncio
@pytest.mark.parametrize("expr", ["not color=black", "color!=black", "!color=black"])
async def test_exclusion_requires_present_nonempty_and_unambiguous_field(expr):
    rows = [
        product("A", 99, 1, "color=black"),
        product("B", 99, 1, "black"),
        product("C", 99, 2, "color="),
        product("D", 99, 2, "color=white,color=blue"),
        product("E", 99, 2, "new_color=white"),
        product("F", 99, 2, "color=white"),
    ]
    got, ask = await call(rows, dict(category="数码", query=expr))
    assert got == ["F"] and not ask


@pytest.mark.asyncio
async def test_escaped_facet_values_and_field_names():
    rows = [
        product("A", 99, 2, "size=80%,sensor_type=laser"),
        product("B", 99, 2, "size=801,sensor_type=laser"),
        product("C", 99, 2, "size=80%,sensorXtype=laser"),
    ]
    assert (await call(rows, dict(query="size=80% sensor_type=laser")))[0] == ["A"]


@pytest.mark.asyncio
async def test_static_tags_currency_boundaries_and_old_empty_query():
    rows = [
        product("A", 4999, 1, "热销"),
        product("B", 5000, 1, "热销"),
        product("C", 5001, 1, "降噪"),
        product("D", 4500, 1, "currency=USD"),
    ]
    assert (await call(rows, {}))[0] == ["A", "B"]
    assert (await call(rows, {"query": "低于50元"}))[0] == ["A"]
    assert (await call(rows, {"query": "50元以内"}))[0] == ["A", "B"]
    assert (await call(rows, {"query": "高于50元"}))[0] == ["C"]
    assert (await call(rows, {"query": "under $51"}))[0] == ["D"]
    assert (await call(rows, {"query": "50到50元"}))[0] == ["B"]
    assert (await call(rows, {"query": "降噪"}))[0] == ["C"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "color=蓝色 not color=蓝色",
        "price=0",
        "预算0.001元",
        "预算200美元",
        "最高预算一百二",
        "50元以下 under $80",
        "送给同事的礼物",
        "耳机 30 元打八折",
        "价格超过500或者低于300",
        "三个耳机总价不超过300",
    ],
)
async def test_uncertainty_returns_non_fallback_clarification(query):
    products, ask = await call(ROWS, dict(category="数码", query=query))
    assert not products and ask


@pytest.mark.parametrize(
    "query,minimum,maximum",
    [
        ("两百以内", 0, 20000),
        ("一百零九元以上", 10900, None),
        ("低于三十元", 0, 2999),
        ("预算不超过 99.99 元", 0, 9999),
        ("100 到 200 元", 10000, 20000),
    ],
)
def test_explicit_unit_prices(query, minimum, maximum):
    req = parse_request("服饰", query)
    assert (req.minimum, req.maximum) == (minimum, maximum)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    ["预算不超过1.05元的黑色无线耳机", "排除白色，无线耳机，1.05 元内", "无线耳机，白色的不要"],
)
async def test_plain_combinations(query):
    got, ask = await call(ROWS, dict(category="数码", query=query))
    assert got == ["Z7", "Z8", "Z6"] and not ask


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query",
    [
        "不要蓝色或者白色",
        "color!=blue not color!=black",
        "color=白色 color!=白色",
        "两副耳机一共300元",
        "最贵的耳机",
    ],
)
async def test_ambiguous_alternatives_cannot_relax_filters(query):
    got, ask = await call(ROWS, dict(category="数码", query=query))
    assert not got and ask


@pytest.mark.asyncio
async def test_same_field_positive_alternatives_and_conjoined_exclusion():
    got, ask = await call(ROWS, dict(category="数码", query="蓝色或者白色的耳机"))
    assert got == ["Z1", "Z3", "Z4"] and not ask
    got, ask = await call(ROWS, dict(category="数码", query="耳机，排除蓝色和白色"))
    assert got == ["Z2", "Z7", "Z8"] and not ask


@pytest.mark.asyncio
async def test_unverified_request_handoff_does_not_claim_filter_was_run():
    got, ask = await call(ROWS, dict(category="数码", query="需要支持长续航的耳机"))
    assert not got and ask


@pytest.mark.asyncio
async def test_blocked_aliases_and_dirty_or_missing_catalog_metadata():
    rows = [
        product("A", 100, 1, "color= blue", name="水杯"),
        product("B", 101, 1, "color=black ", name="杯子"),
        product("C", 101, 1, "color=white", name="其他"),
        product("D", 103, 1, "color=white, color=black", name="水杯"),
    ]
    assert (await call(rows, dict(query="不要杯子")))[0] == ["C"]
    assert (await call(rows, dict(query="not color=black")))[0] == ["C"]


@pytest.mark.asyncio
async def test_enabled_when_only_tags_supply_requirement():
    rows = [product("A", 100, 1, "耳机,降噪"), product("B", 101, 1, "耳机,入门")]
    assert (await call(rows, dict(category="数码", query="降噪")))[0] == ["A"]


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["蓝色和白色都不要", "排除白色和蓝色", "白色、蓝色除外"])
async def test_coordinated_exclusions(query):
    got, ask = await call(ROWS, dict(category="数码", query=query))
    assert got == ["Z2", "Z7", "Z8"] and not ask


@pytest.mark.asyncio
@pytest.mark.parametrize("query", ["耳机 X200", "X200", "earbuds pro"])
async def test_single_keyword_with_a_model_number_or_spaces(query):
    rows = [
        product("R", 1234, 8, "热销", name="耳机 X200 Earbuds Pro"),
        product("X", 100, 42, "热销"),
    ]
    assert await call(rows, {"query": query}) == (["R"], None)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", ["不超1.02元", "别超1.02", "预算1.02元", "不要超过1.02元", "不高于1.02元"]
)
async def test_unit_bound_is_never_ignored(query):
    got, ask = await call(ROWS, dict(category="数码", query=query))
    assert not ask and got == ["Z1", "Z2", "Z3"]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "query", ["不要黑色和蓝色都不要", "不要蓝色或者白色", "黑色或无线", "不是红色的不要"]
)
async def test_ambiguous_or_double_negation_rejected(query):
    got, ask = await call(ROWS, dict(category="数码", query=query))
    assert ask and not got


@pytest.mark.asyncio
async def test_english_values_do_not_bypass_negative_zh_filter():
    rows = [
        product("A", 1200, 1, "color=black"),
        product("B", 1220, 1, "color=BLUE"),
        product("C", 1200, 1, "color=unknown"),
        product("D", 1390, 1, "color=未知"),
    ]
    got, ask = await call(rows, dict(query="耳机，不要黑色"))
    assert got == ["B"] and not ask
    assert (await call(rows, dict(query="蓝色耳机")))[0] == ["B"]
    assert (await call(rows, dict(query="color=black 不要黑色")))[1]


@pytest.mark.parametrize(
    "query", ["预算1万元", "20元8以内", "预算99.999元", "面议折扣低于100元", "under $二十"]
)
def test_ambiguous_currency_fails_closed(query):
    with pytest.raises(ValueError):
        parse_request(None, query)
