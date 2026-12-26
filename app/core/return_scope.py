"""A physical merchandise return is scoped to exactly one immutable order line.

A model never supplies a line id or calculates an amount. Selection comes from
the current request or a verified, still-open case in the same session. A single
active return occupies that line until staff finish the review.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.items import families
from app.core.task import ORDER, SKU, orders_in
from app.schemas.order import Order, OrderItem

MEASURE = re.compile(
    r"(?<![0-9.十百千万零一二两三四五六七八九])(\d{1,4}|[一二两三四五六七八九十])\s*(?:件|个|只|双|份|套|条)(?!月|工作日)"
)
COUNTS = {v: i for i, v in enumerate("零一二三四五六七八九十")} | {"两": 2}
REVIEW = re.compile(
    r"差价|运费|邮费|补差|补偿|折扣|百分之|一半|零头|价差|实付|金额|[￥¥元块%]|单价|退点|现金|"
    r"剩下|其[余他它].{0,5}(?:退|换)|[或还]是|或者|第[零一二两三四五六七八九十\d]+|都退|"
    r"不退|别退|不要退|不用退|先别|并非|不要动|不是这个|不要处理|保留这|除.{0,22}外|"
    r"少退|几件|多退|少一|多一|错了[，, ]*不|别的|改退|另外也|其它也|多件|几样|一部分"
)
SCOPE = "请明确要退的一个商品编号（SKU）和件数。涉及金额、多个商品或无法核对的明细请转人工。"


# A verified attachment can only be disputed by a direct statement. Keep
# other orders, quoted examples, upload instructions and hypotheticals out.
_PROOF = r"(?:材料|凭证|证明材料|照片|故障视频)"
_PROOF_PREFIX = (
    r"(?>我|这单|这个订单|这笔订单|订单号?|单号|刚才|刚刚|之前|上次|原来|先前|已经|已|那份|这份|"
    r"那张|这张|这次|这笔|退货|售后|申请|上传|提交|补交|交|发|传|的|请|把|更正一下|更正){0,10}"
)
_DISPUTED_PROOF = re.compile(
    rf"{_PROOF_PREFIX}(?:{_PROOF}(?:我)?(?:已|已经|刚才)?"
    r"(?:(?:上传|提交|发|交|传|选|用)?错(?:了|误)?|不对|有误|无效|作废|失效|"
    r"(?:先)?(?:别|不要|不能|不用)(?:再|继续)?(?:用|使用))"
    rf"|(?:作废|撤回|撤销|别再用|不要再用){_PROOF_PREFIX}{_PROOF})(?:了|吧)?"
)


def disputed_proof(text: str) -> bool:
    """Identify the claim only. Validate order, case and line under lock."""
    if re.search(r"假如|假设|如果|万一|要是|举例|比如|例如|引用|[“「『]", text):
        return False
    clean = re.sub(r"\s+", "", ORDER.sub("", SKU.sub("", text)))
    return any(_DISPUTED_PROOF.fullmatch(part) for part in re.split("[，,。；;！!]", clean))


@dataclass(frozen=True)
class ReturnSlice:
    item_id: int
    sku: str
    quantity: int


def validated_line(order: Order, selected: ReturnSlice) -> OrderItem | None:
    hits = [i for i in order.items if i.sku.upper() == selected.sku.upper()]
    if (
        len(hits) != 1
        or hits[0].item_id != selected.item_id
        or not 1 <= selected.quantity <= hits[0].quantity
    ):
        return None
    return hits[0]


def from_case(
    order: Order, item_id: int | None = None, quantity: int | None = None
) -> ReturnSlice | None:
    if (
        item_id is None
        and quantity is None
        and len(order.items) == 1
        and order.items[0].quantity == 1
    ):
        item_id, quantity = order.items[0].item_id, 1
    if item_id is None or quantity is None:
        return None
    line = next((i for i in order.items if i.item_id == item_id), None)
    if not line:
        return None
    selected = ReturnSlice(item_id, line.sku, quantity)
    return selected if validated_line(order, selected) else None


def parse_return(
    text: str, order: Order, *, resume: ReturnSlice | None = None
) -> ReturnSlice | None:
    """Ambiguous or compound scopes can never silently broaden to the full order."""
    skus = {s.upper() for s in SKU.findall(text)}
    if len(skus) > 1:
        return None
    clean = SKU.sub(" ", text)
    # A malformed SKU next to a valid order must not silently select the only line.
    if re.search(
        r"(?i)(?:\bSKU|SKU[\s_-]|ＳＫＵ|(?:商品|货品)(?:编号|号|ID)\s*[:：]?\s*[a-z\d])", clean
    ):
        return None
    for oid in orders_in(text):
        clean = re.sub(re.escape(oid), " ", clean, count=1, flags=re.I)
    if ORDER.search(clean) or REVIEW.search(clean):
        return None
    if skus:
        hits = [i for i in order.items if i.sku.upper() in skus]
    elif resume:
        hits = [i for i in order.items if i.item_id == resume.item_id]
    else:
        hits = list(order.items)
    if len(hits) != 1:
        return None
    item = hits[0]
    if item.item_id is None:
        return None
    if families(clean) - families(item.name):
        return None
    if len(order.items) > 1 and re.search("整单|全单|全部|全退|全都|所有|都要退", clean):
        return None
    counts = MEASURE.findall(clean)
    if len(counts) == 2:
        # A single line with an explicit partition. Both counts must add up.
        partition = re.search(
            r"(?:只|仅)?退\s*"
            + MEASURE.pattern
            + r"\s*[,，。]?\s*(?:另(?:外)?|其余|剩下)(?:的)?\s*"
            + MEASURE.pattern
            + r"\s*(?:我)?(?:留着|留用|保留|留下)(?=$|[,，。！! ])",
            clean,
        )
        if (
            not partition
            or not skus
            or re.search(
                "不退|不要|未退|没退|否认|已经|之前|已退|曾经|再退|不是|想留|(?<!多)买了|另外也",
                clean,
            )
            or sum(int(w) if w.isdigit() else COUNTS[w] for w in counts) != item.quantity
        ):
            return None
        clean = clean[: partition.start()] + "退" + counts[0] + "件" + clean[partition.end() :]
        counts = counts[:1]
    if len(counts) > 1 or re.search(
        r"\d|[零一二两三四五六七八九十百千万]+[成折元块件个份]", MEASURE.sub("", clean)
    ):
        return None
    if counts:
        word = counts[0]
        if re.search(
            "没退|不退|第|保留|想留|留下|留着|(?<!多)买了|用了|已经退|不要的|已退|再退|分开|分别",
            clean,
        ):
            return None
        quantity = int(word) if word.isdigit() else COUNTS[word]
    elif resume and item.item_id == resume.item_id:
        quantity = resume.quantity
    elif item.quantity == 1:
        quantity = 1
    else:
        return None
    if not skus and not resume and re.search("部分|其中|只退(?!货)|仅退(?!货)", clean):
        return None
    result = ReturnSlice(item.item_id, item.sku, quantity)
    return result if validated_line(order, result) else None
