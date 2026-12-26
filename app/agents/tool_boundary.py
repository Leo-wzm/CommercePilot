"""Narrow the disclosed surface once, before the first model decision.

An explicit opt-out can remove capabilities. An independent request may keep
an existing read. Neither a keyword nor a previous object can grant a tool.
A stopped turn never synthesizes a successful tool result.
"""

from __future__ import annotations

import re
from collections.abc import Set
from dataclasses import dataclass

from app.core.request_intent import line_read_order
from app.core.task import STOP_ACTION, WRITES, goals_for, orders_in

STOP_GUIDANCE = (
    "先判断本轮是否还有需要查证的请求。仅撤回、暂停、明确不查、缺少必要对象或无需外查时，"
    "只输出 STOP，不调用工具，也不查知识库。若仍问其他事项，只查该项。"
)

# Scope negative read instructions to their local clause. A negated write
# is detected separately by the same speech-act rules as the task planner.
_DECLINE = re.compile(
    r"(?:别|不要|不用|不必|不想|不需要|不准|无需|请勿|禁止|停止|暂停|取消|暂不|先不)"
    r"(?:再|去|继续|麻烦|帮我|替我|给我|为我|任何|做|进行|一切|调用|打开|访问|\s){0,6}"
    r"(?:查询?|查阅|核对|查看|调取|读取|搜索|检索|跟踪|动|处理|执行|操作|提交|办理|调用|工具)"
    r"|(?:查(?:询)?|办理|操作|核对|处理|提交)(?:也|都|就)?(?:不用了?|不必了?|取消|先停|暂停)"
)
_PAUSE = re.compile(
    r"到此为止|先?到这[里吧就]|先停|停一下|停下|先缓|暂缓|不办了|作罢|作废|当我没说|"
    r"不必回复|不需要回复|无需回复|不用回复|无需处理|不用管|不需要了|不弄了|我自己[来查处]|"
    r"等我.{0,12}(?:再|找|确认)|(?:忘了|不记得|搞不清|记不清|找不到|没找到|不确定).{0,6}(?:单号|订单|哪笔)"
)
_READ = re.compile(
    r"查|核对|核实|看[一下看]|确认一下|告诉|了解|解释|介绍|咨询|请问|只问|想问|想知道|"
    r"如何|怎么|什么|哪些|多少|几[天件点时个]|多久|能否|能不能|是否|有没有|"
    r"到哪|签收|进度|状态|实付|金额|明细|发货了|付[了款]|库存|规则|政策|限制|条件|[吗呢？?]"
)
_TOPICS = (
    (r"物流|运单|轨迹|快递|包裹|签收|到哪", {"track_shipment"}),
    (r"退款|到账|退的钱", {"get_refund_status"}),
    (r"清单|明细|买了|几件", {"get_order_items", "get_order"}),
    (r"订单|发货|支付|付款|实付|金额|付了|付过|单号|多少钱|状态", {"get_order"}),
    (r"营业|客服|上班|几点|夜间", {"mcp_store_hours"}),
    (r"截单|当天发货", {"mcp_warehouse_cutoff"}),
    (r"优惠券|券码", {"get_coupon"}),
    (r"保修|质保", {"get_warranty"}),
    (r"库存|现货|有货", {"check_inventory"}),
    (r"价格|单价|商品|详情|规格", {"get_product_detail", "search_products"}),
    (r"推荐|挑选", {"recommend_products", "search_products"}),
    (
        r"政策|规则|怎么|如何|条件|限制|要求|流程|一般|通常|影响|运费|手续费|发票",
        {"search_knowledge"},
    ),
)
_PARTS = re.compile(r"[,，。;；！!\n]|(?=但|只想|只问|只查|另外|顺便|改为|而是)")


@dataclass(frozen=True)
class Boundary:
    names: frozenset[str]
    reason: str


def narrow(query: str, allowed: Set[str], *, clarification: bool = False) -> Boundary:
    """Use the *original* utterance, never generated text, to remove tools.

    Ordinary queries keep the entire skill, including follow-up discovery and
    fallbacks. Apply a small positive read mask only on a withdrawal. No
    matching read is a first-class stop, not a call to the knowledge base.
    """
    if clarification:
        return Boundary(frozenset(), "clarification")
    offered = frozenset(allowed)
    if "get_order_items" in offered and line_read_order(query):
        return Boundary(frozenset({"get_order_items"}), "requested_subset")
    goals = goals_for(query)
    denied = any(g.mode == "excluded" for g in goals)
    declined = _DECLINE.search(query) or _PAUSE.search(query) or STOP_ACTION.search(query)
    unbound = not orders_in(query) and not offered.intersection({"get_order", "get_refund_status"})
    missing = unbound and any(g.mode == "apply" for g in goals)
    if not (denied or declined or missing):
        return Boundary(offered, "unchanged")

    keep: set[str] = set()
    for clause in _PARTS.split(query):
        if not clause or _DECLINE.search(clause) or _PAUSE.search(clause):
            continue
        if not _READ.search(clause):
            continue
        for topic, names in _TOPICS:
            if re.search(topic, clause):
                keep.update(names)
    # A denied operation cannot silently turn into an unrelated proposal.
    # Allow a separately authorized *different* operation only if there is
    # no overall pause and it survived the original permission checks.
    if denied and not declined:
        keep.update(WRITES[g.kind] for g in goals if g.kind in WRITES and g.mode == "apply")
    subset = frozenset(offered.intersection(keep))
    return Boundary(subset, "requested_subset" if subset else "no_remaining_request")
