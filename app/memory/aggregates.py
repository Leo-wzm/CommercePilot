"""Read-only facts from one complete tool result, before model-side clipping.

An order line is identified by item_id. SKU is a filter, not a line identity.
A product list is a returned sample. A refund state is not a bank receipt.
"""

from __future__ import annotations

import copy
import re
from collections import Counter
from typing import Any

from app.core.statement import order_price, parse_refund, refund_aggregate, without_price_words
from app.core.task import ORDER, SKU, orders_in
from app.core.time import utcnow

Row = dict[str, Any]
_FAMILY = {
    "get_order": "items",
    "get_order_items": "items",
    "get_refund_status": "refunds",
    "search_products": "products",
    "recommend_products": "products",
}
_SCOPE = {
    "items": "本次单份订单明细",
    "products": "仅本次返回列表，非全店",
    "refunds": "本次订单退款记录",
}
_FLAGS = {
    "truncated",
    "istruncated",
    "sourcetruncated",
    "wastruncated",
    "sourceincomplete",
    "isincomplete",
    "partialresults",
    "partial",
    "ispartial",
    "incomplete",
    "hasmore",
    "hasnext",
    "hasnextpage",
    "more",
    "moreavailable",
    "limited",
    "fallback",
    "isfallback",
    "haspreviouspage",
    "hasmissing",
    "hasgaps",
    "missingdata",
}
_COUNTS = {
    "total",
    "totalcount",
    "totalrows",
    "totalitems",
    "totalrecords",
    "recordcount",
    "returnedcount",
    "rowcount",
    "fullcount",
    "sourcecount",
    "totalavailable",
    "resultcount",
    "returned",
    "count",
}
STATUS_NAMES = {
    "requested": "已申请",
    "approved": "审核通过",
    "refunded": "已退款",
    "processing": "处理中",
    "denied": "已拒绝",
    "rejected": "已拒绝",
    "cancelled": "已取消",
    "withdrawn": "已撤回",
}
_KNOWN_STATES = frozenset(
    {
        "requested",
        "approved",
        "processing",
        "refunded",
        "rejected",
        "cancelled",
        "denied",
        "withdrawn",
    }
)
_CODE = re.compile(r"[A-Za-z0-9][A-Za-z0-9_-]{1,31}")
_MAX = 2**53 - 1
_QUANTITY = re.compile(
    r"去重.{0,5}(?:款|种)|总件数|总数量|数量合计|件数合计|几件|多少件|几行|多少行|[多少几]种(?:不同)?\s*(?:SKU|商品)|"
    r"(?:一共|总共|合计|共计|加起来|共有|总计|总的|全部|整单|所有行).{0,9}(?:数量|件数|行数)|"
    r"(?:商品|产品|货品|SKU|明细).{0,6}(?:总件数|行数|件数|多少种|几种|多少款|几款|数量是多少)",
    re.I,
)
_CUSTOM = re.compile(
    r"定制品|定制商品|(?:有没有|有无|是否有|是否存在|含有|包含|是否含|有几件|有多少|有没|全部|都是|全是|有).{0,5}定制|定制.{0,5}(?:几件|多少件|有吗|数量)"
)
_PRICE = re.compile(
    r"最便宜|最贵|价格最低|价格最高|最低价|最高价|最划算|价钱最低|最低价格|售价最低"
)
_ALL_SHOPS = re.compile(
    r"全(?:部商品|店|站|网|平台|市场|商城)|所有商品|整个(?:商城|店铺|平台)|全场"
)
_RESTRICT = re.compile(
    r"第[零一二三四五六七八九十\d]+|最后|前\d|后\d|上周|上月|本月|最近|今天|昨天|今年|本周|本季度|上季度|去年|过去|截至|\d{1,4}(?:年|月|日|天)|指定时间|不含|排除|除了|只算|其中|仅限|折后|包邮|到手|含税|优惠|有货|现货|库存|按.{1,6}筛选"
)


def _integer(value: Any, *, minimum: int = 0) -> bool:
    return type(value) is int and minimum <= value <= _MAX


def _gap(data: Any, n: int | None, depth: int = 0) -> bool:
    """Fail closed on ambiguous source and pagination metadata."""
    if depth > 16:
        return True
    if isinstance(data, list):
        return any(_gap(v, None, depth + 1) for v in data)
    if not isinstance(data, dict):
        return isinstance(data, str) and ("[truncated]" in data or "[已截断]" in data)
    for k, v in data.items():
        key = str(k).replace("_", "").replace("-", "").lower()
        if key in _FLAGS and v is not False:
            return True
        if key in {"complete", "iscomplete", "exhaustive", "islastpage"} and v is not True:
            return True
        if (
            depth == 0
            and key == "omitted"
            and isinstance(v, dict)
            and len(v) == 1
            and v.get("non_public_fields") is True
        ):
            # Re-projecting a privacy-only marker does not imply missing rows.
            continue
        if key in {
            "missing",
            "missingcount",
            "missingitems",
            "missingrows",
            "missingrecords",
            "omitted",
            "omittedcount",
            "omitteditems",
            "omittedrows",
            "droppeditems",
            "dropped",
            "droppedcount",
            "skipped",
            "offset",
            "startindex",
        } and not (v is False or (_integer(v) and v == 0)):
            return True
        if key in {
            "next",
            "nextcursor",
            "nextpage",
            "nexttoken",
            "nextpagetoken",
            "cursor",
            "fallbackfrom",
            "fallbackerror",
            "error",
        } and v not in (None, ""):
            return True
        if key in {"page", "pageindex", "pagenumber", "totalpages", "pagecount"} and not (
            _integer(v) and v == 1
        ):
            return True
        if key in _COUNTS and n is not None and not (_integer(v) and v == n):
            return True
        if key in {"meta", "metadata", "pagination", "pageinfo"} and not isinstance(v, dict):
            return True
        if isinstance(v, dict | list | str) and _gap(v, n, depth + 1):
            return True
    return False


def incomplete(item: dict) -> bool:
    """Reject failed, fallback, paginated or previously shortened source observations."""
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("name"), str)
        or item.get("success") is not True
        or not isinstance(item.get("output"), dict)
    ):
        return True
    field = "events" if item["name"] == "track_shipment" else _FAMILY.get(item["name"])
    values = item["output"].get(field) if field else None
    if field and not isinstance(values, list):
        return True
    return _gap(item, len(values) if isinstance(values, list) else None)


def _fail(message: str) -> Row:
    return {"sufficient": False, "limitation": message}


def _distinct(rows: list[Row], field: str) -> bool:
    values = [r.get(field) for r in rows]
    return all(isinstance(v, str) and _CODE.fullmatch(v) for v in values) and len(
        {str(v).casefold() for v in values}
    ) == len(rows)


def _order(rows: list[Row], query: str) -> Row:
    tokens = {code.upper() for code in SKU.findall(query)}
    if len(tokens) > 1 or re.search(
        r"非定制|不定制|不是定制|未定制|(?<!有)没(?:有)?定制|不含定制|不算定制|排除定制|行号|明细号|item_id|指定行",
        query,
        re.I,
    ):
        return _fail("明细范围不明确")
    price = order_price(query)
    if price == "unknown":
        return _fail("无法核对金额范围")
    if price and price != "total":
        query = without_price_words(query)
    # Do not silently answer a filtered question with an order-wide count.
    by_sku = bool(tokens)
    lines_query = bool(re.search(r"多少行|几行|明细行数|总行数|有几行", query))
    distinct_query = bool(re.search(r"几种|多少种|几款|多少款|去重", query))
    residue = ORDER.sub("", SKU.sub("", query))
    if tokens:
        names = {
            r.get("name")
            for r in rows
            if str(r.get("sku", "")).upper() in tokens and isinstance(r.get("name"), str)
        }
        if len(names) == 1:
            n = str(next(iter(names)))
            if len(n) >= 2:
                residue = residue.replace(n, "")
    if distinct_query or lines_query:
        residue = re.sub("相同|分开记|去重后还剩|去重后|同编号算一种|SKU", "", residue, flags=re.I)
    if re.search("只(?:要|统计|算)(?:订单中)?定制", residue):
        residue = re.sub("只(?:要|统计|算)|那部分", "", residue)
    # Modifiers such as colour, date, price and ordinal must never be discarded.
    residue = re.sub(
        r"先?放下刚才的|刚查的|改查|换成|刚才那笔|我整理报销单|订单里面|算一起|合一下|下单|(?<!只)统计|发票要分行|只想|只需|从|请教|能否|可以|能|帮忙|"
        r"核实|麻烦|给我|帮我|看下|看一下|数一下|数数|对一下|对下|核对下?|查下|把|我|这一|每行|单里|里面|买的|"
        r"总数量|总数|总和|是多少(?!件)|一共有|多少行|几行|行数|多少种|几种|多少款|几款|不同|去重|同编号算一种|"
        r"所有商品|同样的|同款|这款|这件|那个|这一笔|这笔|那笔|这一|这张|这个|这单|订单里|订单|整单|有多少件|合起来|合并|算一下",
        "",
        residue,
        flags=re.I,
    )
    if by_sku:
        residue = re.sub(
            r"只看|仅看|只算|只统计|只要|拆开计价的也算上|拆开计价|也算上|该款|相同|同款|这款|跨|货号|SKU",
            "",
            residue,
            flags=re.I,
        )
    elif distinct_query:
        residue = re.sub("SKU", "", residue, flags=re.I)

    residue = re.sub(
        r"麻烦|请问|帮我|帮忙|查一下|看看|核对|查查|这笔|这一笔|这单|这个|该单|那单|这笔单|这张|那笔|一共|总共|合计|共有|共计|总计|共|数量|件数|总|商品|货品|物品|产品|东西|定制品|定制件|定制款|定制|订单|整单|全部|明细|所有|每一|行|几件|多少件|买了|购买|买|加起来|有无|有没有|是否|存在|包含|含有|含|有|没|个|和|都|是|吗|呢|的|了|请|查|里|中|内|全|[()（）。，？,?！!、：:\s]",
        "",
        residue,
    )
    if tokens:
        residue = re.sub(
            r"这款|这件|款|件|跨|相同|同一|同款|同个|同|货号|SKU", "", residue, flags=re.I
        )
    if residue:
        return _fail("无法确定筛选范围")
    if not rows:
        return _fail("没有可核对的订单明细")
    skus = [r.get("sku") for r in rows]
    if not all(isinstance(s, str) and _CODE.fullmatch(s) for s in skus):
        return _fail("商品编号缺失或无效")
    ids = [r.get("item_id") for r in rows if r.get("item_id") is not None]
    counts = Counter(r["sku"].upper() for r in rows)
    if len(counts) != len(set(skus)):
        return _fail("商品编号的大小写不一致")
    if (
        not all(_integer(i, minimum=1) for i in ids)
        or len(ids) != len(set(ids))
        or any(counts[r["sku"].upper()] > 1 and r.get("item_id") is None for r in rows)
    ):
        return _fail("重复或缺失的明细编号")
    selected = [r for r in rows if not tokens or r["sku"].upper() in tokens]
    if not selected:
        return _fail("未找到目标商品")
    if any(not _integer(r.get("quantity"), minimum=1) for r in selected):
        return _fail("件数无效")
    total = sum(r["quantity"] for r in selected)
    if not _integer(total):
        return _fail("件数超出可靠范围")
    result: Row = {"sufficient": True, "line_count": len(selected)}
    if lines_query or distinct_query:
        result["rows_requested"] = lines_query
        if distinct_query:
            result["distinct_sku_count"] = len({r["sku"].upper() for r in selected})
    if tokens:
        result["sku"] = selected[0]["sku"]
    if price and price != "total":
        if not tokens and len(counts) != 1:
            return _fail("请指定要核对单价或小计的商品编号")
        if any(not _integer(r.get("unit_price_cents")) for r in selected):
            return _fail("商品单价无效")
        result["sku"] = selected[0]["sku"]
        if price in {"unit", "both"}:
            prices = {r["unit_price_cents"] for r in selected}
            if len(prices) != 1:
                return _fail("同一商品有多种单价，请指定明细")
            result["unit_price_cents"] = prices.pop()
        if price in {"subtotal", "both"}:
            amount = sum(r["quantity"] * r["unit_price_cents"] for r in selected)
            if not _integer(amount):
                return _fail("商品小计超出可靠范围")
            result["subtotal_cents"] = amount
        if price == "unit" and not _QUANTITY.search(query):
            return result
    if "定制" in query:
        if lines_query or distinct_query:
            return _fail("请核对要统计的定制商品明细或件数")
        if any(type(r.get("customized")) is not bool for r in selected):
            return _fail("定制标记缺失或无效")
        custom = sum(r["quantity"] for r in selected if r["customized"])
        result.update(
            has_customized=custom > 0, all_customized=custom == total, customized_quantity=custom
        )
        if not re.search("只(?:统计|算|看|要)|仅(?:限|统计|算|看)", query) and re.search(
            r"(?:整单|所有商品|全部商品)(?:的)?(?:总件数|总数量)|(?:一共|共|总共)(?:多少件|几件)[，、,。？?]",
            query,
        ):
            result["quantity"] = total
    elif not (lines_query or distinct_query) or re.search("几件|多少件|总件数", query):
        result["quantity"] = total
    return result


def _refund(rows: list[Row], query: str) -> Row:
    # Every row must validate, even if an exclusion would discard it.
    if not _distinct(rows, "refund_id"):
        return _fail("退款单号缺失或重复")
    if not rows:
        return {**_fail("没有可核对的退款记录"), "record_count": 0}
    if any(not isinstance(r.get("status"), str) or r["status"] not in _KNOWN_STATES for r in rows):
        return _fail("有无法识别的退款状态")
    if any(not _integer(r.get("amount_cents"), minimum=1) for r in rows):
        return _fail("退款金额缺失或无效")
    plan = parse_refund(query)
    if not plan:
        return _fail("需区分申请金额与已退款金额，并核对统计范围")
    conditions = []
    if plan.rolling_days:
        now = round(utcnow().timestamp() * 1_000_000)
        if plan.omit_oldest or any(
            not _integer(r.get("submitted_us")) or r["submitted_us"] > now for r in rows
        ):
            return _fail("提交时间缺失或异常，无法按时间核算")
        rows = [
            r for r in rows if r["submitted_us"] >= now - plan.rolling_days * 86_400 * 1_000_000
        ]
        conditions.append(f"按申请提交时间，过去 {plan.rolling_days} 天（每 24 小时一天）")
    if plan.skus:
        if any(
            not isinstance(r.get("line_sku"), str) or not _CODE.fullmatch(r["line_sku"])
            for r in rows
        ):
            return _fail("缺少退款与订单明细的关联，无法按商品核算")
        rows = [r for r in rows if r["line_sku"].upper() in plan.skus]
        if {r["line_sku"].upper() for r in rows} != set(plan.skus):
            return _fail("未找到对应商品的退款记录")
        conditions.append("商品 " + "、".join(plan.skus))
    if plan.omit_oldest:
        if (
            plan.limit
            or plan.statuses
            or plan.sku
            or any(not _integer(r.get("submitted_us")) for r in rows)
        ):
            return _fail("无法确定提交时间或排序范围")
        earliest = min(r["submitted_us"] for r in rows)
        keep = [r for r in rows if r["submitted_us"] != earliest]
        if len(keep) != len(rows) - 1 or not keep:
            return _fail("无法确定唯一的首笔记录或剩余记录")
        rows = keep
        conditions.append("去掉提交时间最早的一笔")
    if plan.limit:
        rows = [r for r in rows if plan.accepts(r["amount_cents"])]
        op, amount = plan.limit
        conditions.append(f"单笔金额{op} {amount//100}.{amount%100:02d} 元")
    if plan.statuses:
        rows = [r for r in rows if r["status"] in plan.statuses]
        conditions.append("申请状态为" + "或".join(STATUS_NAMES[s] for s in plan.statuses))
    result: Row = {"sufficient": True, "record_count": len(rows), "basis": plan.basis}
    if len(plan.skus) == 1:
        result["sku"] = plan.sku
    if conditions:
        result["filter"] = "，".join(conditions)
    if plan.basis == "count":
        return result
    if plan.basis in {"requested_all", "status"}:
        amount = sum(r["amount_cents"] for r in rows)
        if not _integer(amount):
            return _fail("申请金额超出可靠范围")
        result["requested_amount_cents" if plan.basis == "requested_all" else "amount_cents"] = (
            amount
        )
        return result
    refunded = [r for r in rows if r["status"] == "refunded"]
    total = sum(r["amount_cents"] for r in refunded)
    if not _integer(total):
        return _fail("退款金额超出可靠范围")
    if not rows:
        return _fail("筛选范围内没有已核实的退款记录")
    result.update(
        refunded_count=len(refunded),
        all_status_refunded=len(rows) == len(refunded),
        status_refunded_amount_cents=total,
    )
    if plan.basis == "external":
        result.update(_fail("仅按退款单状态统计，实际到账未核验"))
    return result


def verified_refund_fact(rows: list[Row], query: str) -> Row:
    """Rows for scoped service answers include only store-verified joins."""
    return {"scope": _SCOPE["refunds"], **_refund(rows, query)}


def _products(rows: list[Row], query: str) -> Row:
    if _ALL_SHOPS.search(query):
        return _fail("返回列表不能证明全店价格")
    if SKU.search(query) or re.search(
        "最划算|性价比|限定|只看|其他|其它|另一个|颜色|尺码|型号|款式|[一-鿿]色|活动价|折扣|以内|以上|以下|[0-9]+元",
        query,
    ):
        return _fail("无法核对筛选条件或实际成交价")
    if not rows:
        return _fail("本次列表为空")
    if not _distinct(rows, "sku") or any(not _integer(r.get("price_cents")) for r in rows):
        return _fail("商品编号或标价不可靠")
    high = bool(re.search("最贵|价格最高|最高价", query))
    if high and re.search("最便宜|最低", query):
        return _fail("需分别查询最高与最低标价")
    value = (max if high else min)(r["price_cents"] for r in rows)
    winners = [r for r in rows if r["price_cents"] == value]
    key = "max_price_cents" if high else "min_price_cents"
    result: Row = {
        "sufficient": True,
        "returned_count": len(rows),
        key: value,
        "tie_count": len(winners),
    }
    if len(winners) == 1:
        result["sku"] = winners[0]["sku"]
    else:
        result.update(_fail("并列标价，无法唯一指定商品"))
    return result


def _fact(item: Row, family: str, query: str, ambiguous: bool) -> Row:
    out = item["output"]
    rows = out[family]
    if ambiguous:
        return _fail("有多份结果，需指定查询范围")
    if family != "refunds" and _RESTRICT.search(ORDER.sub("", SKU.sub("", query))):
        return _fail("需核对筛选范围，不能按全量推算")
    if not all(isinstance(r, dict) for r in rows):
        return _fail("记录格式无效")
    if family != "products":
        orders = orders_in(query)
        oid = out.get("order_id")
        bound = oid is not None or item["name"] != "get_order_items"
        mismatch = bound and (
            not isinstance(oid, str)
            or not ORDER.fullmatch(oid)
            or (orders and orders != [oid.upper()])
        )
        if (
            len(orders) > 1
            or mismatch
            or any("order_id" in r and r["order_id"] != oid for r in rows)
        ):
            return _fail("订单归属不明确")
    if family == "refunds":
        # An adapter is not authoritative for order-line or timestamp joins.
        plain = [{k: r.get(k) for k in ("refund_id", "status", "amount_cents")} for r in rows]
        return _refund(plain, query)
    if family == "products":
        return _products(rows, query)
    result = _order(rows, query)
    if orders_in(query) and not out.get("order_id"):
        # Preserve local arithmetic for legacy unbound callers, with no claim
        # that the figures belong to the order named by the customer.
        result.update(_fail("明细缺少订单归属"))
    return result


def enrich(items: list[dict], query: str) -> list[dict]:
    """Create bounded, flat facts only for relevant complete results; never join observations."""
    result = copy.deepcopy(items)
    relevant = {
        "items": bool(
            _QUANTITY.search(query)
            or _CUSTOM.search(query)
            or order_price(query) in {"unit", "subtotal", "both", "unknown"}
        ),
        "products": bool(_PRICE.search(query)),
        "refunds": refund_aggregate(query),
    }
    counts = Counter(_FAMILY.get(str(item.get("name"))) for item in result)
    for item in result:
        item.pop("derived", None)
        family = _FAMILY.get(str(item.get("name")))
        if not family or not relevant[family] or incomplete(item):
            continue
        info = _fact(item, family, query, counts[family] > 1)
        item["derived"] = {"scope": _SCOPE[family], **info}
    return result
