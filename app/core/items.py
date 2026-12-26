"""Small vocabulary of product families for the demo catalogue.

Only used to detect an inconsistency, never to authorize substitution.
The order lines and the live catalogue remain authoritative.
"""

import re

from app.core.task import ORDER, SKU
from app.schemas.order import Order

FAMILIES = {
    "audio": ("耳机", "耳麦", "耳塞式", "蓝牙耳机"),
    "cup": ("杯子", "马克杯", "定制杯", "水杯", "茶杯"),
    "apparel": ("T恤", "短袖", "衣服", "上衣", "衬衫", "衣物", "服装"),
    "phone": ("手机", "电话机"),
    "laptop": ("电脑", "笔记本"),
    "shoes": ("鞋子", "跑鞋"),
    "appliance": ("冰箱", "空调", "洗衣机"),
    "watch": ("手表", "腕表"),
    "tablet": ("平板",),
    "food": ("食品", "生鲜", "冷链", "水果", "酸奶", "牛奶", "饼干", "零食"),
}


def families(text: str) -> set[str]:
    normalized = re.sub("手机配件", "数码配件", text).lower()
    return {k for k, names in FAMILIES.items() if any(n.lower() in normalized for n in names)}


PARTIAL_CANCEL = re.compile(
    r"部分|其中|一半|剩下|其[他余它]|别的|另[一外]|留[着下]|保留|不要全|别全|不全|别整|不要整|不整"
    r"|(?:第|只|仅|单独|单个)[^，,。！!？?]{0,24}?(?:件|个产品|项|双|份|套|款(?!项)|条|箱|商品|产品|SKU|某|货品)"
    r"|(?:\d+|[一两二三四五六七八九十几这那某])(?:件|个商品|个产品|项|双|份|套|款|条|箱)"
    r"|[￥¥]|元|块钱|数量|明细|运费|赠品|配件|附加|只要|保住",
    re.I,
)
WHOLE = re.compile(
    r"整单|整个订单|全单|所有(?:商品|物品|货品)|全部(?:商品|订单|物品)|全都取消|全部取消|都不要了"
)


def needs_cancel_scope(query: str, order: Order, active_sku: str | None = None) -> bool:
    """The only supported cancellation effect is an entire order.

    A matching SKU proves membership, never authorization to cancel sibling lines.
    Explicit quantity/retention language takes precedence over 'whole order'.
    """
    text = re.sub(r"\s+", "", ORDER.sub("", query))
    if PARTIAL_CANCEL.search(text):
        return True
    multiple = len(order.items) > 1 or any(line.quantity > 1 for line in order.items)
    if not multiple or WHOLE.search(text):
        return False
    return bool(
        active_sku
        or SKU.search(query)
        or families(text)
        or re.search(
            "只取消(?!订单|这单|该单)|仅取消(?!订单|这单|该单)|商品|货品|订单中|订单里", text
        )
        or any(item.name and item.name.lower() in text.lower() for item in order.items)
    )


def conflicting_item(query: str, order: Order, active_sku: str | None) -> bool:
    explicit = {s.upper() for s in SKU.findall(query)}
    if active_sku:
        explicit.add(active_sku.upper())
    if len(explicit) > 1 or not explicit.issubset({i.sku.upper() for i in order.items}):
        return True
    mentions = families(query)
    purchased = families(" ".join(i.name for i in order.items))
    return bool(mentions and (len(mentions) > 1 or not mentions.issubset(purchased)))
