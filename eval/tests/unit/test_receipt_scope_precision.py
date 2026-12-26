"""Receipt scope, integer currency and source completeness on a synthetic order."""

from __future__ import annotations

import copy
import json
from datetime import UTC, datetime

import pytest
from sqlalchemy import select

from app.core.ids import new_trace_id
from app.memory.aggregates import enrich, incomplete
from app.memory.context import render_observations
from app.memory.receipt_view import project_receipt
from app.repositories.models import OrderItemRow, OrderRow, PendingActionRow, RefundRow
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatRequest
from app.schemas.order import Order, OrderItem
from app.services.order_facts import refund_summary, render, summary, valid_observation

STAMP = datetime(2026, 1, 1, tzinfo=UTC)
ORDER_ID = "ORD53114"


@pytest.fixture
def order():
    return Order(
        order_id=ORDER_ID,
        user_id="fixture",
        status="shipped",
        total_cents=2048,
        tracking_no="TEST122",
        created_at=STAMP,
        paid_at=STAMP,
        shipped_at=STAMP,
        items=[
            OrderItem(item_id=41, sku="SKU-PEAR", name="梨", quantity=2, unit_price_cents=127),
            OrderItem(item_id=42, sku="SKU-PEAR", name="梨", quantity=3, unit_price_cents=127),
            OrderItem(item_id=43, sku="SKU-LIME", name="青柠", quantity=1, unit_price_cents=1413),
        ],
    )


@pytest.fixture
def refunds():
    return [
        RefundRow(
            order_id=ORDER_ID,
            refund_id=f"rf_sample{i}",
            item_id=41 + i,
            status=status,
            amount_cents=amount,
            created_at=STAMP,
        )
        for i, (status, amount) in enumerate(
            [("refunded", 17), ("processing", 113), ("refunded", 411)]
        )
    ]


def receipt(refunds):
    return ToolResult(
        name="get_refund_status",
        success=True,
        output={
            "order_id": ORDER_ID,
            "refunds": [
                dict(refund_id=r.refund_id, amount_cents=r.amount_cents, status=r.status)
                for r in refunds
            ],
        },
    )


def refund_reply(order, refunds, query):
    return refund_summary(receipt(refunds), query, order=order, persisted=refunds)


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("订单一共多少分", "2048 分"),
        ("订单金额按分显示", "2048 分"),
        ("我的订单实付多少元", "20.48 元"),
        ("订单总共多少钱", "20.48 元"),
    ],
)
def test_locked_total_has_explicit_unit(order, query, expected):
    assert expected in summary(order, query)[0]


@pytest.mark.parametrize(
    ("query", "field", "value", "expected"),
    [
        ("SKU-PEAR 的单价多少分", "unit_price_cents", 127, "127 分"),
        ("sku-pear 单价多少钱", "unit_price_cents", 127, "1.27 元"),
        ("订单 ORD53114 的 SKU-PEAR 合计多少钱", "subtotal_cents", 635, "6.35 元"),
        ("SKU-PEAR 小计多少分", "subtotal_cents", 635, "635 分"),
        ("SKU-LIME 按分显示小计", "subtotal_cents", 1413, "1413 分"),
    ],
)
def test_line_total_and_unit_price_are_not_whole_order_amount(order, query, field, value, expected):
    answer, out = render(order, "order", query)
    assert expected in answer and "20.48" not in answer and "2048" not in answer
    assert out["aggregate"]["sufficient"] and out["aggregate"][field] == value
    assert out["aggregate"]["sku"] in query.upper()
    assert "total_cents" not in out


def test_different_prices_need_a_specific_line_but_still_have_a_subtotal(order):
    order.items[1].unit_price_cents = 128
    answer, fact = summary(order, "SKU-PEAR 单价多少分")
    assert not fact["sufficient"] and "127 分" not in answer and "128 分" not in answer
    answer, fact = summary(order, "SKU-PEAR 商品小计几元")
    assert fact["subtotal_cents"] == 638 and "6.38 元" in answer


@pytest.mark.parametrize(
    "query",
    [
        "SKU-NOTFOUND 的单价多少钱",
        "SKU-PEAR 红色的合计多少钱",
        "SKU-PEAR 实付多少元",
        "SKU-PEAR 第二行单价多少分",
        "SKU-PEAR 和 SKU-LIME 各多少钱",
        "订单 ORD53115 多少元",
        "青色的共多少钱",
    ],
)
def test_ambiguous_or_nonexistent_line_never_returns_whole_price(order, query):
    answer, fact = summary(order, query)
    assert fact.get("sufficient") is False and "20.48" not in answer and "2048" not in answer


@pytest.mark.parametrize("bad", [True, -1, 1.27, 2**53, None])
def test_invalid_price_is_not_used_in_arithmetic(order, bad):
    order.items[0].unit_price_cents = bad
    answer, fact = summary(order, "SKU-PEAR 合计多少钱")
    assert not fact["sufficient"] and "元" not in answer


def test_refund_scope_uses_all_matching_lines_and_no_other_receipt(order, refunds):
    text, view, status = refund_reply(order, refunds, "SKU-PEAR 的退款进度")
    assert status == "completed" and view["refunds"] == ["rf_sample0", "rf_sample1"]
    assert "rf_sample2" not in text and "rf_sample2" not in json.dumps(view)
    text, view, status = refund_reply(order, refunds, "SKU-PEAR 退款申请金额是多少分")
    assert status == "completed" and "130 分" in text and view["aggregate"]["record_count"] == 2
    assert view["aggregate"]["requested_amount_cents"] == 130


def test_no_bank_claim_or_wider_amount_for_subset(order, refunds):
    text, view, status = refund_reply(order, refunds, "SKU-PEAR 的退款单都到账了吗")
    assert status == "incomplete" and "未核验" in text and "4.28" not in text
    assert view["aggregate"]["record_count"] == 2
    assert view["aggregate"]["status_refunded_amount_cents"] == 17


@pytest.mark.parametrize(
    "query",
    [
        "SKU-LIME 的退款单 rf_sample0 进度",
        "SKU-NONE 的退款进度",
        "不是 SKU-PEAR 的退款进度",
        "SKU-PEAR 的蓝色款退款进度",
        "SKU-PEAR 或 SKU-LIME 的退款进度",
        "上个月的退款进度",
        "退款单 rf_unknown 的进度",
    ],
)
def test_missing_or_contradictory_filters_do_not_return_all_ids(order, refunds, query):
    text, view, status = refund_reply(order, refunds, query)
    assert status != "completed" and not view.get("refunds")
    assert "rf_sample" not in text and "4.28" not in text


def test_one_receipt_respects_scope_and_requested_money_unit(order, refunds):
    for query, expected in [
        ("退款单 rf_sample0 申请了多少分", "17 分"),
        ("SKU-PEAR 的退款单 rf_sample0 申请金额多少元", "0.17 元"),
    ]:
        text, view, status = refund_reply(order, refunds, query)
        assert status == "completed" and expected in text and view["refunds"] == ["rf_sample0"]


def test_multi_sku_explicit_union_preserves_scope(order, refunds):
    q = "SKU-PEAR 和 SKU-LIME 退款申请金额一共多少分"
    text, view, status = refund_reply(order, refunds, q)
    assert status == "completed" and all(s in text for s in ("SKU-PEAR", "SKU-LIME", "541 分"))
    assert view["aggregate"]["requested_amount_cents"] == 541


@pytest.mark.parametrize(
    "field,value",
    [
        ("amount_cents", 18),
        ("status", "approved"),
        ("refund_id", "rf_other"),
        ("order_id", "ORD53115"),
    ],
)
def test_stale_persisted_record_and_forged_line_mapping(order, refunds, field, value):
    result = receipt(refunds)
    setattr(refunds[0], field, value)
    _, view, status = refund_summary(result, "已退款合计多少分", order=order, persisted=refunds)
    assert not view and status == "incomplete"


def test_missing_order_binding_precedes_no_records_claim(order):
    wrong = receipt([])
    wrong.output["order_id"] = "ORD53115"
    text, view, status = refund_summary(wrong, "退款进度", order=order, persisted=[])
    assert "尚无" not in text and not view and status == "incomplete"


def test_untrusted_item_links_cannot_supply_sku_or_time(order, refunds):
    result = receipt(refunds)
    original = copy.deepcopy(result)
    for row in result.output["refunds"]:
        row.update(line_sku="SKU-PEAR", submitted_us=5)
    query = "SKU-PEAR 已退款合计多少分"
    no_link = refund_summary(result, query, order=order)
    assert no_link[2] != "completed" and "428 分" not in no_link[0]
    refunds[1].item_id = None
    assert (
        refund_summary(result, "SKU-PEAR 退款进度", order=order, persisted=refunds)[2]
        != "completed"
    )
    info = enrich([result.model_dump(mode="json")], query)[0].get("derived", {})
    assert not info.get("sufficient")
    assert not original.output["refunds"][0].get("line_sku")
    assert result.output["refunds"][-1]["line_sku"] == "SKU-PEAR"


@pytest.mark.parametrize(
    "flag",
    [
        {"hasMore": True},
        {"partial": True},
        {"missing_count": 1},
        {"pagination": {"missingRows": 1}},
        {"next_cursor": "another-page"},
        {"meta": {"totalCount": 99}},
        {"fallback_from": "get_order_items"},
    ],
)
@pytest.mark.parametrize("kind", ["order", "logistics"])
def test_incomplete_observations_do_not_certify_locked_order(order, kind, flag):
    if kind == "order":
        tool = ToolResult(name="get_order", success=True, output=order.model_dump(mode="json"))
    else:
        tool = ToolResult(
            name="track_shipment",
            success=True,
            output={
                "order_id": ORDER_ID,
                "tracking_no": order.tracking_no,
                "events": [
                    dict(status=s, at=STAMP.isoformat()) for s in ("warehouse", "in_transit")
                ],
            },
        )
    assert valid_observation(order, kind, tool)
    tool.output.update(flag)
    assert not valid_observation(order, kind, tool)
    assert incomplete(tool.model_dump(mode="json"))


def test_explicit_order_never_gets_unbound_model_facts(order):
    source = {
        "name": "get_order_items",
        "success": True,
        "output": {"items": order.model_dump(mode="json")["items"]},
    }
    query = "订单 ORD53114 一共多少件"
    legacy = enrich([source], query)[0]["derived"]
    assert legacy["quantity"] == 6 and legacy["sufficient"] is False
    projected = json.loads(render_observations([source], query))[0]
    assert not projected.get("derived") and projected["source_incomplete"]


@pytest.mark.parametrize(
    ("name", "payload"),
    [
        ("get_refund_status", {"refunds": [{"status": "refunded"}]}),
        (
            "get_refund_status",
            {"refunds": [{"refund_id": "rf_A", "status": "refunded", "amount_cents": True}]},
        ),
        ("track_shipment", {"tracking_no": "TEST122"}),
        ("track_shipment", {"tracking_no": "TEST122", "events": [{"status": "in_transit"}]}),
    ],
)
def test_incomplete_receipt_projection_discloses_no_opaque_fields(name, payload):
    raw = {
        "name": name,
        "success": True,
        "output": {**payload, "order_id": ORDER_ID, "internal_note": "hidden fixture"},
    }
    projected = project_receipt(raw)
    assert projected["source_incomplete"] and "hidden fixture" not in json.dumps(projected)


@pytest.mark.parametrize(
    ("question", "result"),
    [
        ("整单金额是多少元", "20.48 元"),
        ("我的订单一共付了多少钱", "20.48 元"),
        ("我想知道这单的实付金额", "20.48 元"),
        ("订单已付多少分", "2048 分"),
    ],
)
def test_explicit_order_wording(order, question, result):
    assert result in summary(order, question)[0]


@pytest.mark.parametrize(
    ("question", "field", "number"),
    [
        ("只算 SKU-PEAR 退款申请金额一共多少分", "requested_amount_cents", 130),
        ("总共几笔退款，其中已退几笔", "refunded_count", 2),
        ("订单共退了多少分", "status_refunded_amount_cents", 428),
    ],
)
def test_scopes_with_numeric_basis(order, refunds, question, field, number):
    _, view, status = refund_reply(order, refunds, question)
    assert status == "completed" and view["aggregate"][field] == number


def test_conflicting_explicit_order_is_rejected(order, refunds):
    answer, view, status = refund_reply(order, refunds, "订单 ORD53115 退款进度")
    assert status != "completed" and not view and "rf_sample" not in answer


def test_exact_privacy_marker_remains_stable_across_projections(refunds):
    source = receipt(refunds).model_dump(mode="json")
    source["output"]["private_note"] = "fixture"
    once = project_receipt(source)
    assert once["omitted"] == {"non_public_fields": True}
    assert project_receipt(once) == once
    assert incomplete({**once, "omitted": {"non_public_fields": True, "items": 1}})
    assert incomplete({**once, "omitted": {"non_public_fields": 1}})


@pytest.mark.parametrize(
    "query", ["这单商品明细一共多少种", "这单商品有多少种", "这单商品几款", "商品明细有多少款"]
)
def test_distinct_skus_do_not_count_duplicate_lines(order, query):
    text, fact = summary(order, query)
    assert fact["distinct_sku_count"] == 2 and fact["line_count"] == 3
    assert "2 种" in text and "商品明细：" not in text


@pytest.mark.parametrize("query", ["绿色商品有多少种", "这单商品明细中深色的有几款"])
def test_quantity_questions_with_unknown_qualifiers_are_not_widened(order, query):
    text, fact = summary(order, query)
    assert not fact.get("sufficient", True) and "2 种" not in text


@pytest.mark.parametrize(
    ("query", "field", "expected"),
    [
        ("订单 ORD53114 所有商品一共买了几件", "quantity", (48, 55)),
        ("这笔订单 ORD53114 里有没有定制商品", "has_customized", (False, True)),
        ("ORD53114 的 SKU-PEAR 所有行加起来共几件", "quantity", (24, 31)),
    ],
)
def test_only_order_bound_counterfactuals_reach_prompt_before_clipping(query, field, expected):
    # Separate from the archival examples. Only the non-visible row changes.
    for altered in (0, 1):
        lines = [
            dict(
                item_id=i + 1,
                sku="SKU-LIME" if i % 2 else "SKU-PEAR",
                name="合成商品",
                quantity=1,
                unit_price_cents=100,
                customized=False,
            )
            for i in range(48)
        ]
        if altered:
            if field == "quantity":
                lines[34]["quantity"] += 7
            else:
                lines[34]["customized"] = True
        for oid in (ORDER_ID, None, "ORD53115"):
            out = {"items": lines}
            if oid:
                out["order_id"] = oid
            item = {"name": "get_order_items", "success": True, "output": out}
            before = copy.deepcopy(item)
            text = render_observations([item], query, budget=980)
            view = json.loads(text)[0]
            assert item == before and len(text.encode()) <= 980
            fact = view.get("derived", {})
            if oid == ORDER_ID:
                assert view.get("truncated") and fact.get("sufficient") is True
                assert all(r["item_id"] != 35 for r in view["output"]["items"])
                assert (
                    type(fact[field]) is type(expected[altered])
                    and fact[field] == expected[altered]
                )
            else:
                assert not fact.get("sufficient") and field not in fact


def test_combined_question_keeps_header_money_order(order):
    answer, fact = summary(order, "顺便看下 ORD53114 这单多少钱")
    assert "20.48 元" in answer and not fact


@pytest.mark.parametrize(
    ("query", "expected"),
    [
        ("SKU-PEAR 已退款的进度", ["rf_sample0"]),
        ("SKU-PEAR 处理中的退款进度", ["rf_sample1"]),
        ("已退款的记录进度", ["rf_sample0", "rf_sample2"]),
    ],
)
def test_refund_listing_keeps_the_status_filter(order, refunds, query, expected):
    text, view, status = refund_reply(order, refunds, query)
    assert status == "completed" and view["refunds"] == expected
    assert all((r.refund_id in text) == (r.refund_id in expected) for r in refunds)


@pytest.mark.parametrize("kind", ["order", "logistics"])
def test_no_header_or_tracking_for_mismatched_order(order, kind):
    text, view = render(order, kind, "订单 ORD53115 的物流进度")
    assert not view.get("order_id") and not view.get("tracking_no")
    assert ORDER_ID not in text and order.tracking_no not in text


def test_unrelated_line_detail_never_confirms_price_or_suppresses_verified_header(order):
    result = ToolResult(name="get_order", success=True, output=order.model_dump(mode="json"))
    result.output["items"][0]["quantity"] = {"private": "internal"}
    assert valid_observation(order, "order", result, query="订单发货了吗")
    assert not valid_observation(order, "order", result, query="SKU-PEAR 小计")
    result.output["user_id"] = "somebody_else"
    assert not valid_observation(order, "order", result, query="订单发货了吗")


@pytest.mark.asyncio
async def test_receipt_scope_through_offline_chat_and_sqlite(backend, order, refunds):
    """The first-party read path, not the synthetic helper, supplies every response."""
    async with backend.session_factory() as db:
        db.add(
            OrderRow(
                **order.model_dump(exclude={"items", "user_id"}),
                user_id="u_demo",
                items=[
                    OrderItemRow(id=row.item_id, **row.model_dump(exclude={"item_id"}))
                    for row in order.items
                ],
            )
        )
        db.add_all(refunds)
        await db.commit()

    async def ask(query, owner="u_demo"):
        return await backend.chat_service.chat(
            ChatRequest(user_id=owner, message=f"订单 {ORDER_ID} {query}"),
            trace_id=new_trace_id(),
        )

    for query, expected in (
        ("SKU-PEAR 的单价多少钱", ["1.27 元"]),
        ("SKU-PEAR 的明细小计多少分", ["635 分"]),
        ("SKU-PEAR 退款进度", ["rf_sample0", "rf_sample1"]),
        ("退款单 rf_sample0 申请了多少分", ["17 分"]),
        ("SKU-PEAR 退款申请金额一共多少分", ["130 分"]),
    ):
        response = await ask(query)
        assert all(s in response.answer for s in expected), (query, response.answer)
        assert response.outcomes[0]["status"] == "completed" and response.receipt
        assert not response.pending_action and "total_cents" not in response.receipt
        for content in (response.answer, json.dumps(response.receipt)):
            assert "rf_sample2" not in content and "20.48" not in content
    denied = await ask("SKU-PEAR 退款进度", owner="another")
    assert not denied.receipt and not denied.pending_action and "rf_sample" not in denied.answer
    async with backend.session_factory() as db:
        assert await db.scalar(select(PendingActionRow.action_id)) is None
        rows = await db.scalars(
            select(RefundRow).where(RefundRow.order_id == ORDER_ID).order_by(RefundRow.refund_id)
        )
        assert [(r.refund_id, r.status, r.amount_cents, r.item_id) for r in rows] == [
            ("rf_sample0", "refunded", 17, 41),
            ("rf_sample1", "processing", 113, 42),
            ("rf_sample2", "refunded", 411, 43),
        ]


@pytest.mark.parametrize("row", [False, True])
@pytest.mark.parametrize("owner", ["another", None])
def test_refund_owner_extension_must_agree_with_locked_order(order, refunds, row, owner):
    result = receipt(refunds)
    # A conflict even on the SKU excluded by this query invalidates the source.
    position = result.output["refunds"][2] if row else result.output
    position["user_id"] = owner
    text, view, status = refund_summary(result, "SKU-PEAR 退款进度", order=order, persisted=refunds)
    assert status == "incomplete" and not view and "rf_sample" not in text
    position["user_id"] = order.user_id
    _, verified, status = refund_summary(
        result, "SKU-PEAR 退款进度", order=order, persisted=refunds
    )
    assert status == "completed" and verified["refunds"] == ["rf_sample0", "rf_sample1"]
    assert refund_summary(result, "退款进度")[2] == "incomplete"


def test_conflicting_refund_owner_precedes_empty_list(order):
    result = receipt([])
    result.output["user_id"] = "another"
    text, view, status = refund_summary(result, "退款进度", order=order, persisted=[])
    assert status == "incomplete" and not view and "尚无" not in text
