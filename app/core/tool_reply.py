"""Names and object identities shared by executors and model-bound receipt views."""

from __future__ import annotations

from typing import Any

READ_FALLBACKS: dict[str, list[str]] = {
    "get_order": ["search_knowledge"],
    "get_order_items": ["get_order", "search_knowledge"],
    "track_shipment": ["get_order", "search_knowledge"],
    "get_product_detail": ["search_products", "search_knowledge"],
    "search_products": ["search_knowledge"],
    "recommend_products": ["search_products", "search_knowledge"],
    "get_coupon": ["search_knowledge"],
    "get_warranty": ["search_knowledge"],
    "get_refund_status": ["search_knowledge"],
    "check_inventory": ["search_products", "search_knowledge"],
    "mcp_store_hours": ["search_knowledge"],
    "mcp_warehouse_cutoff": ["search_knowledge"],
}


def matches_call(
    name: str,
    arguments: dict[str, Any],
    result: str,
    output: dict[str, Any],
    *,
    allow_fallback: bool = False,
) -> bool:
    """This only checks binding. Orders still need an authoritative owner check in the service."""
    if "fallback_from" in output or name != result:
        if not (
            allow_fallback
            and output.get("fallback_from") == name
            and result in READ_FALLBACKS.get(name, ())
        ):
            return False
    for key in ("order_id", "sku"):
        expected = arguments.get(key)
        # Some providers omit the ID; the closed receipt projection flags missing
        # order IDs as incomplete. A contradictory ID must disclose no data.
        if key in output and expected is not None and expected != output[key]:
            return False
    return True
