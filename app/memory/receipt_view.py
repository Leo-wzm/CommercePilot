"""Field-level views of tool receipts for the model, never used for authorization.

The service owns the unmodified receipt. Only the renderer may add facts it
computed itself. An adapter cannot send sidecar fields or exception details
to a tool, answer, rewrite or verification prompt.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

from app.core.enums import OrderStatus, ToolRisk
from app.core.task import ORDER
from app.memory.aggregates import STATUS_NAMES, incomplete

_ITEM = {
    "item_id": "n",
    "sku": "code",
    "name": "text",
    "customized": "bool",
    "quantity": "n",
    "unit_price_cents": "n",
}
_EVENT = {"status": "event", "at": "at", "tracking_no": "code"}
_REFUND = {"refund_id": "code", "status": "refund", "amount_cents": "n"}
_PRODUCT = {
    "sku": "code",
    "name": "text",
    "description": "text",
    "price_cents": "n",
    "inventory": "n",
    "tags": "tags",
    "category": "text",
}
_CHUNK = {
    "chunk_id": "code",
    "document_id": "code",
    "title": "text",
    "content": "text",
    "section": "text",
    "policy_version": "code",
    "knowledge_version": "code",
}
_COUPON = {"code": "code", "desc": "text"}
_SCHEMAS: dict[str, dict[str, Any]] = {
    "get_order": {
        "order_id": "code",
        "status": "order",
        "total_cents": "n",
        "tracking_no": "code",
        "created_at": "at",
        "paid_at": "at",
        "shipped_at": "at",
        "delivered_at": "at",
        "items": _ITEM,
    },
    "get_order_items": {"order_id": "code", "items": _ITEM},
    "track_shipment": {"order_id": "code", "tracking_no": "code", "events": _EVENT},
    "get_refund_status": {"order_id": "code", "refunds": _REFUND},
    "search_products": {"products": _PRODUCT},
    "recommend_products": {"products": _PRODUCT, "clarification": "text"},
    "get_product_detail": _PRODUCT,
    "check_inventory": {"sku": "code", "inventory": "n"},
    "search_knowledge": {"chunks": _CHUNK},
    "get_warranty": {"sku": "code", "warranty_months": "n", "note": "text"},
    "get_coupon": {"coupons": _COUPON},
    "mcp_store_hours": {"weekday": "hours", "weekend": "hours", "night_refund_review": "bool"},
    "mcp_warehouse_cutoff": {"cutoff": "hours", "same_day_if_paid_before": "hours"},
}
_CODES = re.compile(r"[\w.-]{1,192}")
_HOURS = re.compile(r"\d\d?:\d\d(?:-\d\d?:\d\d)?")
_ENUMS: dict[str, set[str]] = {
    "order": {s.value for s in OrderStatus},
    "refund": set(STATUS_NAMES),
    "event": {
        "warehouse",
        "in_transit",
        "delivered",
        "picked_up",
        "exception",
        "returned",
        "out_for_delivery",
    },
}
_PUBLIC_ERRORS = {"承运商查询超时，暂无可用轨迹。", "工具暂不可用，请稍后重试。"}
_FALLBACK = "工具暂不可用，请稍后重试。"
_LIMITATION = "原始结果不全，不可推断总量、全称或不存在"


def _ok(value: Any, kind: str) -> bool:
    if kind == "n":
        return type(value) is int and 0 <= value < 2**53
    if kind == "bool":
        return type(value) is bool
    if kind == "tags":
        return isinstance(value, list) and all(isinstance(tag, str) for tag in value)
    if not isinstance(value, str):
        return False
    if kind == "at":
        try:
            datetime.fromisoformat(value)
        except ValueError:
            return False
        return True
    if kind == "code":
        return bool(_CODES.fullmatch(value))
    if kind == "hours":
        return bool(_HOURS.fullmatch(value))
    return kind == "text" or value in _ENUMS.get(kind, set())


def _fields(data: dict, schema: dict) -> tuple[dict, bool, bool]:
    # Keep field order. Never serialize an opaque object in a known field.
    result: dict[str, Any] = {}
    missing = False
    withheld = False
    for key, value in data.items():
        kind = schema.get(key)
        if not kind:
            if key not in {
                "receiver_city",
                "user_id",
                "city",
                "receiver_name",
                "address",
                "email",
                "receiver_phone",
                "proof_ref",
                "fallback_from",
                "fallback_error",
            }:
                withheld = True
            continue
        if isinstance(kind, dict):
            if not isinstance(value, list):
                missing = True
                continue
            records = []
            for member in value:
                if isinstance(member, dict):
                    safe, dropped, filtered = _fields(member, kind)
                    withheld |= filtered
                    missing |= dropped
                    records.append(safe)
                else:
                    missing = True
            result[key] = records
        elif value is None or _ok(value, kind):
            result[key] = value
        else:
            missing = True
    return result, missing, withheld


def _missing_required(name: str, output: dict) -> bool:
    """A valid field type alone does not make an observation complete."""
    if name not in {"get_order", "get_order_items", "track_shipment", "get_refund_status"}:
        return False
    oid = output.get("order_id")
    if not isinstance(oid, str) or not ORDER.fullmatch(oid):
        return True
    if name == "track_shipment":
        events = output.get("events")
        return (
            "tracking_no" not in output
            or not isinstance(events, list)
            or any(
                not e.get("status")
                or not e.get("at")
                or e.get("tracking_no", output["tracking_no"]) != output["tracking_no"]
                for e in events
            )
        )
    if name == "get_refund_status":
        rows = output.get("refunds")
        if not isinstance(rows, list) or any(
            not r.get("refund_id") or not r.get("status") or not r.get("amount_cents") for r in rows
        ):
            return True
        return len({r["refund_id"].casefold() for r in rows}) != len(rows)
    if name == "get_order" and (not output.get("status") or output.get("total_cents") is None):
        return True
    rows = output.get("items")
    return not isinstance(rows, list) or any(
        not r.get("sku") or not r.get("quantity") for r in rows
    )


def project_receipt(item: dict) -> dict:
    """Unrecognized tools and failures disclose neither payload nor exception."""
    name = item.get("name")
    if not isinstance(name, str) or name not in _SCHEMAS:
        name = "unavailable"
    ok = name in _SCHEMAS and item.get("success") is True and isinstance(item.get("output"), dict)
    error = item.get("error")
    data, dropped, withheld = _fields(item["output"], _SCHEMAS[name]) if ok else ({}, False, False)
    if (
        ok
        and isinstance(item["output"].get("fallback_from"), str)
        and item["output"]["fallback_from"] in _SCHEMAS
    ):
        data["fallback_from"] = item["output"]["fallback_from"]
    risk = item.get("risk")
    result: dict[str, Any] = {
        "name": name,
        "success": ok,
        "output": data,
        "error": None
        if ok
        else error
        if isinstance(error, str) and error in _PUBLIC_ERRORS
        else _FALLBACK,
    }
    if isinstance(risk, str) and risk in set(ToolRisk):
        result["risk"] = risk
    if "truncated" in item:
        result["truncated"] = item["truncated"] is not False
    if withheld or item.get("omitted") == {"non_public_fields": True}:
        # A complete receipt can still have non-public sidecar fields withheld.
        # Never include their names, counts or values.
        result["omitted"] = {"non_public_fields": True}
    if ok and (dropped or incomplete(item) or _missing_required(name, data)):
        result.update(source_incomplete=True, limitation=_LIMITATION)
    return result
