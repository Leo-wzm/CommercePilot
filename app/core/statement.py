"""Compile a narrow read-only reporting request before reducing order records.

Application, approval and settlement are different concepts. If a restriction is not
represented by the fields the store controls, asking for a narrower question
is preferable to silently discarding that restriction.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

BANK = re.compile(
    r"银行|信用卡|储蓄卡|借记卡|支付宝|微信|支付账户|钱包|实际(?:收到|收回|到账|到手)|真正(?:收到|到账|入账)|已入帐|入帐|到账|入账|"
    r"进账|收到了?多少|收到钱|原路(?:返回|退到)|卡里|退到卡|卡上|收款|进了?我.{0,4}账户"
)
_REFUND_HISTORY = re.compile(
    r"(?:处理[中完]|已通过|驳回|申请中|已申请|审批通过|审核通过).{0,6}退款申请|退款(?:进度|申请单|详单|明细|列表|流水|总数|记录|都|全|成功|完成)|"
    r"退款.{0,42}(?:总共|一共|共计|合计|总计|几笔|多少笔|几条|多少条|完成|已退|都退|成功了|总额|总金额|银行卡|到账|入账)|"
    r"(?:笔|条|成功|合计|共计|总共|已完成|已退|都已).{0,6}退款|已退款|退款单.{0,9}(?:其中|标记|里面|申请过)"
)
_FILTERS = re.compile(
    r"rf_|运费|邮费|手续费|服务费|税|优惠|折扣|差价|补贴|定金|押金|净额|实收|实退净|"
    r"积分|渠道|余额|支付|分期|卡种|按.{0,5}(?:类型|时间|先后|排序|商品名|分类)|"
    r"单笔|中位|均值|平均|最大|最小|最高|最低|比例|成功率|占比|指定|"
    r"没到账|未到账|失败|待退|部分退|退了部分|全店|每个订单|多笔订单|所有订单|全部订单|"
    r"每笔.{0,4}多少(?:分|元|钱)|每个|第[一二三四五六七八九十0-9]|首笔|最后|次序|"
    r"再扣|不算|去除|除去|除了|不含|不包括|减去|扣掉|不计|忽略|排除|剔除|剩余|剩下|"
    r"上周|本周|本月|今年|去年|昨天|今天|前天|至今|截至|以前|以后|之后|上个月|"
    r"最近|过去|近[一七两0-9]|按天|限定|指定|范围内|一周|[0-9一二三四五六七八九十两]+[天年月日周时]|"
    r"门店|平台|卖家|商家|非定制|定制商品|分组|分类|颜色|尺码|仅退|账期",
    re.I,
)
# Filter comparison is in integer cents and is independent of status.
_LIMIT = re.compile(
    r"(?P<op>大于等于|小于等于|不大于|不高于|不少于|不小于|不多于|不低于|不超过|至少|至多|高于|超过|大于|低于|少于|小于|不到|多于|[<>]=?)\s*(?P<n>\d{1,8})(?:\.(?P<f>\d{1,2}))?\s*(?P<u>元|块|分)"
)
_MONEY = re.compile(
    r"总额|金额|总金额|多少钱|多少[元分块]|合计多少|加起来多少|共多少(?![笔条件行种])|退了多少(?![笔条])"
)
_STATUS = {
    "requested": r"requested|待审核|待审|尚未审核|还未审核|刚提交|刚申请|状态(?:为|是)?已申请",
    "processing": r"processing|处理中|正在处理|处理中的",
    "approved": r"approved|审核通过|审批通过|已批准|已通过",
    "rejected": r"rejected|被拒绝|被拒|拒绝|驳回|拒批|未通过",
    "denied": r"denied",
    "cancelled": r"cancelled|已取消|取消的",
    "withdrawn": r"withdrawn|撤回|撤销",
}
_PAID = re.compile(
    r"已退款|已退回|已退金额|已退完|退款成功|成功退款|实际退了|完成退款|已完成|已退[出还]|全都|都退|退款都|都已退完|全退完|几笔完成|已退(?=几笔|多少笔|几条|多少条)|退了|已成功|退款完成|成功了|已返还"
)
_EXPLICIT_FILTER = re.compile(r"只看|仅看|只算|只统计|仅统计|只计|只查|仅查|单独|只要|仅限|只计算")
_REFUND_COUNT = re.compile(r"几[笔条]|多少[笔条]|总数|笔数|记录数|条数|次数")
_ALL_REQUEST = re.compile(
    r"(?:申请过|提交过|全部申请|所有申请|申请的退款|退款申请|申请退款|申请金额|含撤|含拒|(?:撤回|撤销|驳回|被拒).{0,4}也算)"
)
_AGGREGATE = re.compile(
    r"每(?:一)?笔|全部|都(?:已|退|有|到|是|完成|成功)|是否都|累计|合计|总共|一共|共计|总额|总计|加起来|合起来|总金额|共退|多少[条笔元分]|几[条笔]|金额|总数|笔数|条数|次数|多少钱|退款成功了"
)


# Strip only typed conditions and a bounded vocabulary of neutral syntax.
# Unknown tokens may be an unrepresented product, date or method. Never
# interpret "the blue one" as evidence for an order-wide sum.
_NEUTRAL = re.compile(
    r"^(?:对应|对一下|核对下?|一下|一遍|对账|对|请教|请问|下单|帮忙|帮我|能帮|我想知道|我需要|我想|我说的是|"
    r"麻烦|确认一下|帮查|查查|查一下|查一查|查下|查看|查询|查|我指的是|我问的是|"
    r"我的|我在看|这张|本单|本次|那单|这单|本笔|那笔|这笔|刚才|刚刚|历史|最近这笔|"
    r"退款明细|退款记录|退款进度|退款申请|退款单|退款|申请退款|申请金额|申请过|申请|"
    r"状态|列表|明细|详细|订单|清单|流水|记录|单子上|系统|标记成|标记|显示|"
    r"有多少|多少|几|多少条|几条|多少笔|几笔|笔数|总数|总计|金额|钱|合计|"
    r"一共|总共|共计|累计|总额|总金额|总的|全都|全部|加起来|合起来|"
    r"所有|包括|各种|都算|全算|也算|也算上|不筛选|筛选|有无|核实|"
    r"处理完|退完|完成|成功|都已|都退|已退|当中|其中|里面|目前|是不是|处于|"
    r"占|提交|对应|还是|还在|还没全部完成|已经|已经全部|已经都|"
    r"按单号分笔算|有一样的|改成|换成|改查|按照|按|只算|只统计|统计|看看|看一下|"
    r"看下|只看|只查|只要|只限|只计算|仅看|仅查|仅限|仅统计|仅算|只有|仅|看|"
    r"审核|要看的是|后来|主动|被|标成|两种|提交过|但没退款|还没退|很想|换|里面|的|里|中|什么|现在|这|是|有|"
    r"把|在|总|算|给|吗|呢|吧|了|我|这|那|为|一|共|过|全|和|及|以及|或|到|与|加上|跟|"
    r"块|分|元|条|笔|上|都|成|还|之|也|单|数|[，。、；;：:,?？!！()（）\s])"
)


def unbound(text: str) -> str:
    """Return the first unconsumed span; matching always advances."""
    consumed = text
    while consumed:
        part = _NEUTRAL.match(consumed)
        if part is None:
            break
        consumed = consumed[part.end() :]
    return consumed


def remainder(text: str) -> str:
    txt = re.sub(
        r"还没全部完成|还没全部退完|已经全部完成|是否都|全部已退款|是不是都|都已经|全都已", "", text
    )
    txt = re.sub(
        r"(?:[一二三四五六七八九十两0-9]+个|[一二三四五六七八九十两0-9]+笔)(?=退款记录(?:是不是|都|全部|已|退款))",
        "",
        txt,
    )
    txt = re.sub(r"(?:审核|审批)通过(?:但|了)?还?没退(?:款|的)?", "", txt)
    for p in _STATUS.values():
        txt = re.sub(p, "", txt, flags=re.I)
    txt = _PAID.sub("", txt)
    return unbound(txt)


# Monetary outputs stay in integer cents until the final display. A comparison
# such as "至少 1.27 元" does not select the requested output unit.
_CENTS = re.compile(
    r"(?:多少|几|按|用|以|换算成|折合|转换成|显示为|单位(?:用|为|是)?)\s*分(?!钟|期|数|量|红|类)|(?<!积)分为单位"
)
_YUAN = re.compile(
    r"(?:多少|几|按|用|以|换算成|折合|转换成|显示为|单位(?:用|为|是)?)\s*(?:元|块)|元为单位"
)
_UNIT_PRICE = re.compile(r"单价|每(?:一)?件|每(?:一)?个|一件(?:多少|几元|几分)")
_SUBTOTAL = re.compile(r"小计|合计|合起来|总计|一共|总共|总价|加起来|共计")
_AMOUNT = re.compile(
    r"单价|小计|价钱|价格|多少钱|金额|总价|实付|付了多少|花了多少|费用|总额|多少块"
)
_PRICE_SYNTAX = re.compile(
    r"多少(?:元|分|钱|块钱?)|几(?:分|元|块钱?)|按分|以分为单位|以元为单位|用分|按元|用元|"
    r"换算成(?:分|元)|单位(?:是|为)?(?:元|分)|单价|小计|总价|金额|价格|价钱|总额|每一?[件个]|"
    r"显示|回答|表示|折合|一件|一共|总共|共计|合计|合起来|总计|加起来|是?多少(?:分|元|钱|块钱?)?|几块"
)


def currency(cents: int, query: str) -> str:
    yuan = f"{cents//100}.{cents%100:02d} 元"
    if not _CENTS.search(query):
        return yuan
    return f"{cents} 分（{yuan}）" if _YUAN.search(query) else f"{cents} 分"


def order_price(query: str) -> str | None:
    """Identify the requested amount before deciding which rows may support it."""
    from app.core.task import ORDER, SKU

    if re.search("退款|退款单|退货|退钱|到账|申请|退了|入账", query):
        return None
    if not (_CENTS.search(query) or _YUAN.search(query) or _AMOUNT.search(query)):
        return None
    code = bool(SKU.search(query))
    if code or _UNIT_PRICE.search(query) or "小计" in query:
        if re.search(
            "实付|实际支付|支付了|优惠|折扣|折后|分摊|运费|邮费|差价|含税|定制|积分", query
        ):
            return "unknown"
        if _UNIT_PRICE.search(query):
            return "both" if _SUBTOTAL.search(query) else "unit"
        return "subtotal" if _SUBTOTAL.search(query) else "both"
    # Only explicit, unfiltered order language can select the header total.
    text = ORDER.sub("", query)
    # An explicit return to the order total can follow an unrelated remark.
    clauses = re.split(r"[，,。！？!?]", text)
    for clause in clauses[1:]:
        if re.match(r"\s*(?:我)?(?:只想|现在只|改为|这次只)(?:核对|查|看)", clause) and re.search(
            "整单|订单实付|订单总额", clause
        ):
            text = text[text.index(clause) :]
            break
    # "当前状态和金额" requests two independent fields of the same order.
    # Do not strip bare temporal qualifiers from price or discount questions.
    text = re.sub(r"(?:当前|现在|目前)(?:的)?(?:订单)?状态", "状态", text)
    text = _PRICE_SYNTAX.sub("", text)
    text = re.sub(
        r"这笔|那笔|这张|这单|那单|本单|整单|这份|合共|刚才|订单|我的|实付|实际支付|已付|支付了?|付了|花了?|"
        r"是多少|一共|总共|请问|请|麻烦|帮我|帮忙|顺带|顺便|另外|只想|我?想知道|我想|查询|查一下|查下|查|看一下|看看|看下|核对下?|"
        r"订单状态|状态|多少|费用|总|共|我|有|是|的|了|呢|吗|啊|钱|和|及|[，。？！、,:：?！!\s]",
        "",
        text,
    )
    return "unknown" if text else "total"


def without_price_words(text: str) -> str:
    return _PRICE_SYNTAX.sub("", text)


def refund_skus(query: str) -> tuple[str, ...] | None:
    """Accept one SKU or an explicit union. No implicit exclusions or alternatives."""
    from app.core.task import SKU

    matches = list(SKU.finditer(query))
    tokens = tuple(dict.fromkeys(m[0].upper() for m in matches))
    if re.search(r"(?i)sku[-_]|(?i:\bsku\b)", SKU.sub("", query)):
        return None
    if not matches:
        return ()
    if re.search(
        r"排除|不算|不是|以外|除外|除了|去掉|不含|不包括|不要|非\s*SKU|各自|分别|每款|任一|其中一个|或者|或",
        query,
        re.I,
    ):
        return None
    if len(tokens) > 1 and (
        len(tokens) > 5
        or any(
            not re.fullmatch(r"\s*(?:和|与|以及|及|跟|、|加上)\s*", query[a.end() : b.start()])
            for a, b in pairwise(matches)
        )
    ):
        return None
    return tokens


def refund_listing_states(text: str) -> tuple[str, ...] | None:
    """Reject unknown qualifiers before listing refund identifiers."""
    from app.core.task import ORDER, SKU

    neutral = ORDER.sub("", SKU.sub("", text))
    states = []
    for status, pattern in {**_STATUS, "refunded": r"已退款|已退回|退款成功|refunded"}.items():
        if re.search(pattern, neutral, re.I):
            states.append(status)
            neutral = re.sub(pattern, "", neutral, flags=re.I)
    if len(states) > 1 and not re.search("和|及|、|或", neutral):
        return None
    neutral = re.sub(
        r"到哪里|到哪(?:一?步)?|怎么样|进展|进度|目前|结果|如何|情况|状态|帮我看|跟|与|加上|能否|是否|现在|当前|查下|到了|已|号",
        "",
        neutral,
    )
    return None if unbound(BANK.sub("", neutral)) else tuple(states)


def refund_question(query: str) -> bool:
    return bool(
        _REFUND_HISTORY.search(query)
        or re.search(
            r"真正到账|实际到账|入账金额|(?:共|总共|一共)?退了多少(?:分|元|钱)|退款(?:申请|单).{0,28}(?:金额|多少分|多少元|多少钱)",
            query,
        )
        or (BANK.search(query) and re.search(r"退[到回了]|退款|退钱|退的|退到", query))
    )


def item_count_question(text: str) -> bool:
    return bool(
        re.search("件数|多少件|几件|多少行|几行|数量合计|多少种|几种|多少款|几款|去重", text)
        and not re.search("退钱|退款|退货|取消|提交|申请|补偿|差价|只退|少退|找人工", text)
    )


def refund_aggregate(query: str) -> bool:
    return bool(
        ("退款" in query or refund_question(query))
        and (_AGGREGATE.search(query) or BANK.search(query))
    )


@dataclass(frozen=True)
class RefundQuery:
    basis: str
    statuses: tuple[str, ...] = ()
    sku: str = ""
    limit: tuple[str, int] | None = None
    omit_oldest: bool = False
    rolling_days: int = 0
    other_skus: tuple[str, ...] = ()

    @property
    def skus(self) -> tuple[str, ...]:
        return (self.sku, *self.other_skus) if self.sku else ()

    def accepts(self, amount: int) -> bool:
        if not self.limit:
            return True
        op, n = self.limit
        if op in ("大于等于", "不少于", "不小于", "不低于", "至少", ">="):
            return amount >= n
        if op in ("小于等于", "不大于", "不多于", "不高于", "不超过", "至多", "<="):
            return amount <= n
        if op in ("高于", "超过", "大于", "多于", ">"):
            return amount > n
        return amount < n


def parse_refund(query: str) -> RefundQuery | None:
    """Successful settlement references only the store's refunded status."""
    from app.core.task import ORDER, SKU

    skus = refund_skus(query)
    if skus is None:
        return None
    text = SKU.sub("", ORDER.sub("", query))
    text = re.sub(r"\s+", "", text)
    if re.search(r"(?i)sku[-_]|[^种]编号|明细号|退[款货]单号|[a-zA-Z]+_[a-zA-Z0-9]+", text):
        return None
    # Explicit actual receipts are never monetary evidence available from us.
    external = bool(BANK.search(text))
    if external:
        text = re.sub(r"每(?:一)?笔", "", BANK.sub("", text))
    if re.search(
        r"(?:不|没|未|非)(?:是|有|要|算|得|再|含|包括|计入|算上|为|了)?(?:已退|成功|被拒|审核|审批|处理|通过|待审|申请|撤回|取消|驳回)|(?:不|未|没|非)(?:是|含)?的(?:退款|明细)|(?i:not|排除|除外)",
        text,
    ):
        return None
    text = re.sub(r"(?:我看|看到|发现)有退款失败的?[，,](?=.*几笔申请.*已退款)", "", text)
    rolling_days = 0
    windows = list(
        re.finditer(r"(?:最近|过去|近)([1-9]\d?|[一两二三四五六七八九十])([天周])", text)
    )
    if windows:
        if len(windows) != 1:
            return None
        w = windows[0]
        days = {
            "一": 1,
            "二": 2,
            "两": 2,
            "三": 3,
            "四": 4,
            "五": 5,
            "六": 6,
            "七": 7,
            "八": 8,
            "九": 9,
            "十": 10,
        }
        rolling_days = (int(w[1]) if w[1].isdigit() else days[w[1]]) * (7 if w[2] == "周" else 1)
        if (
            rolling_days > 90
            or not re.search("申请|提交", text)
            or re.search(
                "到账时间|退款时间|完成时间|工作日|自然日|发起后|之前|今天|本周|这周", text
            )
        ):
            return None
        text = (text[: w.start()] + text[w.end() :]).replace("按申请时间看", "")
    limits = list(_LIMIT.finditer(text))
    if len(limits) > 1:
        return None
    limit = None
    if limits:
        found = limits[0]
        if re.search(r"不|没|并非|未|无", text[max(0, found.start() - 3) : found.start()]):
            return None
        if found["u"] == "分" and found["f"]:
            return None
        cents = (
            int(found["n"])
            if found["u"] == "分"
            else int(found["n"]) * 100 + int((found["f"] or "0").ljust(2, "0"))
        )
        limit = (found["op"], cents)
        text = _LIMIT.sub("", text)
    earliest = bool(re.search(r"(?:去掉|扣除|不计算)最早的?一笔", text))
    text = re.sub(r"(?:去掉|扣除|不计算)最早的?一笔", "", text)
    if len(text) > 320 or remainder(text):
        return None
    if _FILTERS.search(text) or re.search(
        r"不到|大于|小于|以上|以下|[<>]|超过|至少|至多|去掉|扣除|最早|[0-9]+(?:元|块|分)|不计算|不统计|最晚|(?<!全)前[一二两三\d]|后[一二两三\d]",
        text,
    ):
        return None
    if re.search(
        "按商品|按款|按行|每件|不同|各自|分别|每款|分别列|不算|退给|不计入|未完成|未成功|尚未退|未退款|非已|不是已|不含已|还没退完",
        text,
    ):
        return None
    if re.search(r"只|仅", text) and not (
        skus or limit or _EXPLICIT_FILTER.search(text) or "只是" in text
    ):
        return None
    groups = tuple(s for s, p in _STATUS.items() if re.search(p, text, re.I))
    paid = bool(_PAID.search(text))
    count = bool(_REFUND_COUNT.search(text))
    money = bool(_MONEY.search(text))
    all_applications = bool(_ALL_REQUEST.search(text))
    if all_applications and re.search(r"(?:包括|不管|也算|全算|各种状态都算)", text):
        groups = ()
    if re.search(r"也算|包括", text) and paid and all_applications:
        return None
    if groups and paid or (len(groups) > 1 and not re.search("和|以及|、|或", text)):
        return None
    if (
        re.search(r"审核|驳回|申请中|待处理|没退|未退|撤回|取消的", text)
        and not groups
        and not all_applications
    ):
        return None
    if _EXPLICIT_FILTER.search(text) and not (
        groups or skus or limit or paid or earliest or rolling_days
    ):
        return None

    def selection(basis: str, statuses: tuple[str, ...] = ()) -> RefundQuery:
        return RefundQuery(
            basis,
            statuses,
            skus[0] if skus else "",
            limit,
            earliest,
            rolling_days,
            skus[1:] if skus else (),
        )

    if external:
        if groups:
            return None
        return selection("external")
    if groups:
        return selection("status", groups)
    if paid:
        return selection("refunded")
    if all_applications and money:
        return selection("requested_all")
    if count and not money:
        return selection("count")
    return None
