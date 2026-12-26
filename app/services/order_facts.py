"""Final projection of first-party order observations.

The customer response and its structured receipt must agree with the same
locked order. In this store the logistics tool reads the order event columns,
so it is possible to validate even a successful, stale tool response.
"""

from __future__ import annotations

import re
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.agents.state import AgentState
from app.core.enums import ToolRisk
from app.core.exceptions import InvalidRequestError
from app.core.request_intent import LINE_LIST, line_list_residue
from app.core.statement import (
    BANK,
    currency,
    order_price,
    refund_aggregate,
    refund_listing_states,
    refund_skus,
)
from app.core.task import ORDER, SKU, orders_in
from app.core.time import utcnow
from app.memory.aggregates import STATUS_NAMES, enrich, incomplete, verified_refund_fact
from app.repositories.models import RefundRow
from app.schemas.agent import ToolResult
from app.schemas.chat import ChatResponse
from app.schemas.order import Order
from app.services.eligibility import aware, lock_order

STATUS = {
    "paid": "已付款，未发货",
    "created": "待付款",
    "delivered": "已签收",
    "shipped": "已发货",
    "cancelled": "已取消",
    "refunded": "已退款",
    "refunding": "退款中",
}
READ_TOOLS = {
    "order": "get_order",
    "items": "get_order_items",
    "logistics": "track_shipment",
}
_LINE_TOPIC = re.compile(
    r"SKU|商品|货品|货号|明细|买|定制|件|种|几款|多少款|数量|单价|小计|行数|去重", re.I
)
_PAYMENT_TIME = re.compile(
    r"(?:支付|付款|付钱)(?:的)?(?:时间|日期|时刻)|(?:几点|什么时候)(?:付的款|支付|付款)"
)
_DELIVERY_EVENT = re.compile(
    r"扫描记录|轨迹|物流记录|最后一条|最近一次|最近一条|最新|时间|几点|什么时候"
)
_SHIPMENT_REQUEST = re.compile(r"物流|快递|运单|包裹(?:的)?(?:扫描|轨迹|记录|到哪|状态)")
_SPLIT_READ = re.compile(r"(?:，|,|；|;|。|以及|还有|同时|顺便|(?<!总)和)")
_HEADER_FIELDS = re.compile(r"订单状态|发货|支付时间|付款时间|物流|快递|签收|运单")


def split_reads(query: str) -> dict[str, str]:
    """Separate only two explicit, independent reads of the same order.

    Reuse the original whole query on ambiguity. Selection, ownership and the
    locked order are shared. Never transfer a quantity, SKU or money filter
    between reads, nor turn a conditional branch into an unconditional read.
    """
    if not _SHIPMENT_REQUEST.search(query) and not re.search(r"退款|退钱", query):
        return {}
    if len(orders_in(query)) > 1 or re.search(
        r"如果|或者|要是|条件|假如|否则|除非|不要|不用|别|不查|先不|不核|免运费|快递费|运费|"
        r"部分|优惠|每件|单价|小计|分摊|折扣|退货|定制|质量|取消|换货|价格|退费|不含|排除|仅算",
        query,
    ):
        return {}
    parts = [p.strip() for p in _SPLIT_READ.split(query) if p.strip()]
    if len(parts) != 2:
        return {}
    by_kind = {}
    for part in parts:
        kinds = []
        if _SHIPMENT_REQUEST.search(part):
            kinds.append("logistics")
        if re.search(r"退款(?:申请)?(?:单|记录|进度|状态)|(?:旧|已有|原有)退款申请", part):
            kinds.append("refund_status")
        if (
            _PAYMENT_TIME.search(part)
            or re.search(r"实付|支付了多少|付了多少", part)
            or LINE_LIST.search(part)
        ):
            kinds.append("order")
        if len(kinds) != 1:
            return {}
        by_kind[kinds[0]] = part
    if "order" not in by_kind or len(by_kind) != 2:
        return {}
    if SKU.search(query) and not LINE_LIST.search(by_kind["order"]):
        return {}
    return by_kind


def _price_query(query: str) -> str:
    """Remove neutral filler only. Any unparsed qualifier still blocks a total."""
    if order_price(query) != "unknown" or SKU.search(query):
        return query
    if not re.search(r"实付|支付了多少|付了多少|整单金额|订单总额", query):
        return query
    plain = re.sub(
        r"现在|这次|到底|对账|核账|只差|帮忙|请把|麻烦把|给我|核实下?|想确认|帮我把|(?:我|只)(?:想|要)?看(?:一下|下)?|只核对",
        "",
        query,
    )
    return plain if order_price(plain) == "total" else query


def line_only(query: str) -> bool:
    """A product line or its aggregate does not authorize unrelated header fields."""
    return bool(
        _LINE_TOPIC.search(query)
        and not _HEADER_FIELDS.search(query)
        and order_price(query) != "total"
    )


def _matches_order(order: Order, query: str) -> bool:
    ids = orders_in(query)
    return not ids or ids == [order.order_id.upper()]


def summary(order: Order, query: str) -> tuple[str, dict[str, Any]]:
    query = _price_query(query)
    result = f"订单 {order.order_id}。"
    if not line_only(query):
        result = f"订单 {order.order_id} {STATUS.get(order.status,'状态待核实')}。"
    price = order_price(query)
    if not _matches_order(order, query):
        return "请核对本次要查询的订单号。", {"sufficient": False, "limitation": "订单归属不明确"}
    if price == "total":
        if type(order.total_cents) is not int or not 0 <= order.total_cents < 2**53:
            return "订单金额暂时无法核对。", {"sufficient": False, "limitation": "订单金额无效"}
        result += f"订单金额 {currency(order.total_cents,query)}。"
    if _PAYMENT_TIME.search(query):
        result += (
            f"付款时间 {aware(order.paid_at).isoformat()}。"
            if order.paid_at
            else "尚未记录付款时间。"
        )
    item = {
        "name": "get_order_items",
        "success": True,
        "output": {
            "order_id": order.order_id,
            "items": [i.model_dump(warnings=False) for i in order.items],
        },
    }
    fact = enrich([item], query)[0].get("derived", {})
    if fact:
        if not fact.get("sufficient"):
            result += fact["limitation"] + "。请核对商品编号或统计范围。"
        else:
            scope = f"商品 {fact['sku']}" if "sku" in fact else "订单商品"
            if "unit_price_cents" in fact:
                result += f"{scope} 单价 {currency(fact['unit_price_cents'],query)}。"
            if "subtotal_cents" in fact:
                result += f"{scope} 明细小计 {currency(fact['subtotal_cents'],query)}。"
            if fact.get("rows_requested"):
                result += f"{scope}明细共 {fact['line_count']} 行。"
            if "distinct_sku_count" in fact:
                result += f"{scope}按 SKU 去重共 {fact['distinct_sku_count']} 种。"
            if "quantity" in fact:
                result += f"{scope}共 {fact['quantity']} 件。"
            if "customized_quantity" in fact:
                qualifier = "其中" if "quantity" in fact else f"{scope}中"
                result += f"{qualifier}定制商品 {fact['customized_quantity']} 件。"
    elif LINE_LIST.search(query):
        if line_list_residue(query):
            return "请明确要核对的商品编号或明细范围。", {
                "sufficient": False,
                "limitation": "明细范围不明确",
            }
        targets = {s.upper() for s in SKU.findall(query)}
        display = sorted(
            [i for i in order.items if not targets or i.sku.upper() in targets],
            key=lambda r: r.item_id or 0,
        )
        if targets and targets != {i.sku.upper() for i in display}:
            return "未找到对应商品，请核对商品编号。", {
                "sufficient": False,
                "limitation": "商品归属不明确",
            }
        if not display or any(
            type(i.quantity) is not int
            or not 0 < i.quantity < 2**53
            or not isinstance(i.sku, str)
            or not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", i.sku)
            for i in display
        ):
            return "商品明细暂不可核对。", {"sufficient": False, "limitation": "明细缺失或无效"}
        codes = bool(re.search("货号|商品编号", query))
        counts = not codes or bool(re.search(r"数量|件数|每行", query))
        lines = []
        labels = []
        for item_row in display[:5]:
            line: dict[str, Any] = {"sku": item_row.sku}
            label = item_row.sku if codes else f"{item_row.name[:28]}（{item_row.sku}）"
            if counts:
                line["quantity"] = item_row.quantity
                label += f"×{item_row.quantity}"
            lines.append(line)
            labels.append(label)
        fact = {
            "sufficient": True,
            "line_count": len(display),
            "lines": lines,
            "truncated": len(display) > len(lines),
        }
        result += "商品明细为" + "、".join(labels) + "。"
        if len(display) > 5:
            result += f"共 {len(display)} 行，仅列出前 5 行。可指定商品编号继续查询。"
    return result, fact


def order_summary(order: Order, query: str) -> str:
    return summary(order, query)[0]


_REF_ID = re.compile(r"(?<![A-Za-z0-9_-])rf_[a-z0-9_-]{1,29}(?![A-Za-z0-9_-])", re.I)


def _owner_matches(data: dict, order: Order | None) -> bool:
    # The standard refund protocol omits user_id. Never rely on an
    # extension to supply ownership or allow it to contradict the store.
    return "user_id" not in data or (order is not None and data["user_id"] == order.user_id)


def _refund_rows(
    rows: list,
    order_id: str,
    order: Order | None,
    persisted: list[RefundRow] | None,
) -> list[dict[str, Any]] | None:
    """Validate every reported row before narrowing, including excluded rows."""
    if order and order.order_id != order_id:
        return None
    if persisted is not None and len(rows) != len(persisted):
        return None
    mapping: dict[int, str] = {}
    if order:
        for item in order.items:
            if item.item_id is None:
                continue
            if type(item.item_id) is not int or item.item_id <= 0 or item.item_id in mapping:
                return None
            mapping[item.item_id] = item.sku
    seen: set[str] = set()
    clean: list[dict[str, Any]] = []
    for index, raw in enumerate(rows):
        if (
            not isinstance(raw, dict)
            or raw.get("order_id", order_id) != order_id
            or not _owner_matches(raw, order)
        ):
            return None
        rid, status, cents = raw.get("refund_id"), raw.get("status"), raw.get("amount_cents")
        if (
            not isinstance(rid, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{1,31}", rid)
            or rid.casefold() in seen
            or not isinstance(status, str)
            or status not in STATUS_NAMES
            or type(cents) is not int
            or not 0 < cents < 2**53
        ):
            return None
        seen.add(rid.casefold())
        # Rebuild from the declared fields. Ignore adapter-supplied joins and timestamps.
        row: dict[str, Any] = {"refund_id": rid, "status": status, "amount_cents": cents}
        if persisted is not None:
            record = persisted[index]
            if (
                record.order_id != order_id
                or record.refund_id != rid
                or record.status != status
                or type(record.amount_cents) is not int
                or record.amount_cents != cents
            ):
                return None
            if type(record.item_id) is int and record.item_id in mapping:
                row["line_sku"] = mapping[record.item_id]
            if record.created_at:
                row["submitted_us"] = round(aware(record.created_at).timestamp() * 1_000_000)
        clean.append(row)
    if (
        order
        and sum(r["amount_cents"] for r in clean if r["status"] == "refunded") > order.total_cents
    ):
        return None
    return clean


def refund_summary(
    result: ToolResult,
    query: str,
    *,
    order: Order | None = None,
    persisted: list[RefundRow] | None = None,
) -> tuple[str, dict[str, Any], str]:
    """Narrow a receipt only after checking it against the owned, locked order."""
    data = result.model_dump(mode="python")
    bank = bool(BANK.search(query))
    warning = "退款状态仅供参考，实际到账未核验。" if bank else ""
    if incomplete(data) or result.name != "get_refund_status" or result.risk != ToolRisk.READ:
        return "退款记录暂不完整，请重试。" + warning, {}, "incomplete"
    oid = result.output.get("order_id")
    ids = orders_in(query)
    if not isinstance(oid, str) or not ORDER.fullmatch(oid) or (ids and ids != [oid.upper()]):
        return "订单归属不明确，请核对订单号。" + warning, {}, "needs_information"
    if not _owner_matches(result.output, order):
        return "退款记录与订单归属不一致，需人工核对。" + warning, {}, "incomplete"
    rows = _refund_rows(result.output["refunds"], oid, order, persisted)
    if rows is None:
        return "退款记录与订单或存储记录不一致，需人工核对。" + warning, {}, "incomplete"
    codes = _REF_ID.findall(query)
    targets = refund_skus(query)
    if targets is None or len(codes) != query.lower().count("rf_") or len(codes) > 1:
        return "无法确认商品或退款单范围，请提供准确编号。" + warning, {}, "needs_information"
    if targets:
        if not rows or any(not isinstance(row.get("line_sku"), str) for row in rows):
            return "缺少退款与订单明细的关联，无法按商品核算。" + warning, {}, "needs_information"
        rows = [row for row in rows if row["line_sku"].upper() in targets]
        if {row["line_sku"].upper() for row in rows} != set(targets):
            return "未找到对应商品的退款记录，请核对商品编号。" + warning, {}, "needs_information"
    if codes:
        rows = [r for r in rows if r["refund_id"] == codes[0]]
        if len(rows) != 1 or len(targets) > 1:
            return (
                "未找到唯一对应的退款单，请核对退款单号和商品。" + warning,
                {},
                "needs_information",
            )
    if bank and not codes and not re.search(r"每(?:一)?笔|都到账|全部到账", query):
        return (
            "这里只能核对商家退款状态，实际到账未核验。请查看原支付渠道的入账流水。",
            {},
            "incomplete",
        )
    if not rows:
        return (
            "尚无退款记录。" + warning,
            {"refunds": [], "record_count": 0},
            "incomplete" if bank else "completed",
        )
    if not codes and refund_aggregate(query):
        fact = verified_refund_fact(rows, query)
        receipt = {"aggregate": fact}
        scope = (fact["filter"] + "，") if fact.get("filter") else "本单"
        if "refunded_count" in fact:
            if bank and re.search(
                r"银行|钱包|信用卡|余额|支付宝|微信|实际入账|实际收到|卡里|进账", query
            ):
                return (
                    "这里只能核对商家退款记录，实际到账未核验。请查看原支付渠道的入账流水。",
                    {},
                    "incomplete",
                )
            money = currency(fact["status_refunded_amount_cents"], query)
            complete = "全部记录均已退款。" if fact["all_status_refunded"] else "尚未全部退款。"
            detail = (
                scope
                + f"共 {fact['record_count']} 笔退款记录，状态为「已退款」的有 {fact['refunded_count']} 笔，"
                f"这部分合计 {money}。" + complete + "仅按退款单状态统计，实际到账未核验。"
            )
            return detail, receipt, "completed" if fact["sufficient"] else "incomplete"
        if fact["sufficient"]:
            detail = scope + f"共 {fact['record_count']} 笔退款记录。"
            if fact.get("basis") in {"status", "requested_all"}:
                amount = (
                    fact["requested_amount_cents"]
                    if fact["basis"] == "requested_all"
                    else fact["amount_cents"]
                )
                detail += f"申请金额合计 {currency(amount,query)}，仅代表申请记录，实际到账未核验。"
            return detail, receipt, "completed"
        return (
            fact["limitation"] + "。" + warning + "请说明希望核对的退款范围。",
            receipt,
            "needs_information",
        )
    states = refund_listing_states(_REF_ID.sub("", query))
    if states is None:
        return (
            "无法核对指定的退款筛选条件，请说明要查的商品或退款单号。" + warning,
            {},
            "needs_information",
        )
    if states:
        rows = [row for row in rows if row["status"] in states]
        if not rows:
            return (
                "未找到与指定状态一致的退款单，请核对筛选条件。" + warning,
                {},
                "needs_information",
            )
    rows = sorted(rows, key=lambda r: r["refund_id"])
    prefix = "商品 " + "、".join(targets) + "，" if targets else ""
    result_text = prefix + "、".join(
        f"退款单 {r['refund_id']}，状态 {STATUS_NAMES[r['status']]}（{r['status']}）"
        for r in rows[:5]
    )
    if (
        codes
        and re.search("金额|多少[分元钱块]|几[分元]|按[分元]|以[分元]为单位", query)
        and not bank
    ):
        result_text += f"，申请金额 {currency(rows[0]['amount_cents'],query)}。"
    if len(rows) > 5:
        result_text += f"。共 {len(rows)} 笔，按单号仅展示前 5 笔，请指定退款单号查进度。"
    if bank or any(r["status"] == "refunded" for r in rows[:5]):
        result_text += " 退款状态仅供参考，实际到账未核验。"
    return (
        result_text,
        {"refunds": [r["refund_id"] for r in rows[:5]], "record_count": len(rows)},
        "incomplete" if bank else "completed",
    )


def valid_observation(
    order: Order, kind: str, result: ToolResult, *, query: str | None = None
) -> bool:
    data = result.output
    if (
        READ_TOOLS.get(kind) != result.name
        or result.risk != ToolRisk.READ
        # A successful read may carry a private diagnostic. No diagnostic
        # enters the reply, and the facts still have to match the locked row.
        or incomplete(result.model_dump(mode="python", exclude={"error"}))
        or data.get("order_id") != order.order_id
        or not _owner_matches(data, order)
    ):
        return False
    if kind == "order":
        if (
            data.get("status") != order.status
            or type(data.get("total_cents")) is not int
            or data["total_cents"] != order.total_cents
            or data.get("tracking_no", order.tracking_no) != order.tracking_no
        ):
            return False
        # A question about header fields alone never uses line data. A malformed
        # optional line must not suppress independently confirmed status.
        if query is not None and not _LINE_TOPIC.search(query):
            return True
    if kind in {"order", "items"}:
        if kind == "items" and (not query or not line_only(query)):
            return False
        items = data["items"]
        if len(items) != len(order.items):
            return False
        for row, expected in zip(items, order.items, strict=True):
            if not isinstance(row, dict):
                return False
            for key, value in expected.model_dump().items():
                if key not in row or type(row[key]) is not type(value) or row[key] != value:
                    return False
        return True
    events = data.get("events")
    if (
        "tracking_no" not in data
        or data.get("tracking_no") != order.tracking_no
        or not isinstance(events, list)
    ):
        return False
    expected_events = [
        (name, ts.isoformat())
        for name, ts in (
            ("warehouse", order.paid_at),
            ("in_transit", order.shipped_at),
            ("delivered", order.delivered_at),
        )
        if ts
    ]
    if not all(
        isinstance(e, dict) and e.get("tracking_no", order.tracking_no) == order.tracking_no
        for e in events
    ):
        return False
    return [(e.get("status"), e.get("at")) for e in events] == expected_events


def render(order: Order, kind: str, query: str) -> tuple[str, dict[str, Any]]:
    if not _matches_order(order, query):
        return "请核对本次要查询的订单号。", {
            "aggregate": {"sufficient": False, "limitation": "订单归属不明确"}
        }
    receipt: dict[str, Any] = {"order_id": order.order_id}
    if kind == "logistics":
        receipt.update(status=order.status, tracking_no=order.tracking_no)
        detail = f"订单 {order.order_id} {STATUS.get(order.status, '状态待核实')}。"
        if order.status == "shipped" and order.shipped_at:
            detail += "运输中。"
        elif order.status == "paid" and not order.shipped_at:
            detail += "等待出库。"
        detail += f"物流单号 {order.tracking_no}。" if order.tracking_no else "暂无物流单号。"
        if _DELIVERY_EVENT.search(query):
            event_time = order.delivered_at or order.shipped_at
            if event_time:
                stamp = aware(event_time).isoformat()
                receipt["last_event_at"] = stamp
                detail += f"最近一次物流记录时间为 {stamp}。"
            else:
                detail += "暂无出库后的物流记录。"
        return detail, receipt
    scoped = _price_query(query)
    detail, fact = summary(order, scoped)
    if not line_only(scoped):
        receipt["status"] = order.status
    if fact:
        receipt["aggregate"] = fact
    if order_price(scoped) == "total" and fact.get("sufficient", True):
        receipt["total_cents"] = order.total_cents
    if _PAYMENT_TIME.search(scoped) and order.paid_at:
        receipt["paid_at"] = aware(order.paid_at).isoformat()
    return detail, receipt


async def verify_reads(db: AsyncSession, state: AgentState, response: ChatResponse) -> bool:
    """Close an online tool loop with an independent, scoped fact check.

    Ignore a free-form answer for account status, including when the planner
    ended before calling any tool. A general policy question stays in RAG.
    """
    task = state["task_context"]
    goals = task.get("goals") or []
    if (
        not task.get("verified")
        or task.get("source") not in {"explicit", "reference"}
        or len(goals) != 1
        or state.get("clarification")
        or response.refused
        or goals[0]["kind"] not in READ_TOOLS
        or state.get("workflow")
        or not task.get("active_order_id")
        or state.get("strategy") != "agent"
    ):
        return False
    kind = goals[0]["kind"]
    order_id = task["active_order_id"]
    allowed = {READ_TOOLS[kind]}
    if kind == "order" and line_only(state["user_query"]):
        allowed.add(READ_TOOLS["items"])
    evidence = next((r for r in reversed(state.get("tool_results", [])) if r.name in allowed), None)
    source = evidence.name if evidence else READ_TOOLS[kind]
    if source == READ_TOOLS["items"]:
        kind = "items"
    outcome: dict[str, Any] = {
        "goal": goals[0]["kind"],
        "status": "incomplete",
        "source": source,
        "order_id": order_id,
        "checked_at": utcnow().isoformat(),
        "next": "retry",
    }
    response.citations = []
    response.receipt = None
    response.answer = (
        "暂时没查到该订单的物流轨迹。" if kind == "logistics" else "暂时没查到订单状态。"
    )
    response.outcomes = [outcome]
    if evidence:
        try:
            order = await lock_order(db, order_id, state["user_id"])
        except InvalidRequestError:
            return True
        if valid_observation(order, kind, evidence, query=state["user_query"]):
            response.answer, response.receipt = render(order, kind, state["user_query"])
            if response.receipt.get("aggregate", {}).get("sufficient", True):
                outcome.update(status="completed", receipt=response.receipt)
                outcome.pop("next", None)
            else:
                outcome.update(status="needs_information", next="item")
    return True
