"""Conservative request narrowing before entity lookup or public fact selection.

Only explicit instructions in the current turn can discard work. A surviving
read is routed and verified as usual. A shortened sentence never grants an
application, handoff, withdrawal or use of an ambiguous account identifier.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.policy_only import public_question
from app.core.return_scope import disputed_proof
from app.core.statement import item_count_question, order_price
from app.core.task import (
    CONDITIONAL,
    ORDER,
    ORDER_REF,
    SKU,
    WRITES,
    card_help,
    goals_for,
    orders_in,
    uncertain_order,
)

_STOP = "好的，本轮不再查询或发起操作。"
_UNCLEAR = "请单独说明还需要核对的事项和对象。本轮未查询或发起操作。"
_CLAUSE = re.compile(
    r"[，,。；;！!\n]|(?<=[？?])|(?<!不)(?=只(?:想|要|需要)?(?:查|看|问|核对|核实|咨询|了解)|改查|而是|另外请)"
)
_NEGATIVE = re.compile(
    r"(?:先不|暂时不|暂不|不再|不想|不需要|不用|无需|不必|不要|别|请勿|禁止|没(?:有)?(?:说要?|打算|让你)|"
    r"不是(?:要|让你)|不麻烦你|不(?=查|调取|核对|核实|核金额|办理|办退|看进度))"
    r"(?>再|真的|继续|麻烦你|帮我|替我|给我|为我|帮忙|去|先|直接|现在|新|发起|办理|做|一份|整单|全额|\s){0,8}"
    r"(?:查|核|看|搜|找|调(?:取|订单|资料)|读|跟踪|追踪|推荐|办理|办|动|操作|提交|处理|执行|"
    r"发起|申请|开|建|退(?:货|款|钱|了|$|(?=[，,。；;！!]))|取消|售后申请|下单|帮忙)"
    r"|(?:不看|不要|不用|不需要|无需)(?:实付(?:金额)?|金额|物流|运单|快递)(?=了|和|及|[，,。；;！!]|\s*$)"
)
_POSTPONE = re.compile(
    r"(?:先|暂时|暂且|还是)?(?:搁置|暂缓|暂停|先停|放一放|放放|放着|放一边|放到一边|缓一缓)"
    r"|(?:等(?:我|他|她|家人)|(?:找|补|确认|核对)(?:好|到|完|清)|稍后|明天|改天|回头|到时)"
    r"[^，,。；;]{0,14}再(?:帮我|给我|来|去|继续)?(?:查|看|核|搜|办|处理|申请|提交|说|继续)"
)
_CLOSED = re.compile(
    r"当我没说|(?:到此为止|到这(?:儿|里)?(?:吧|了|就|为止|$)|就结束吧)|(?:结束|打住)吧"
    r"|作罢|算了(?!吗)|不办了|不弄了|划掉|(?:还是|决定|我会)(?:把.{0,8})?留下"
    r"|(?:这|那|上)(?:个问题|句|条|段|个请求).{0,6}(?:收回|撤回|作废)|(?:我|请)?收回(?:这|那|上|刚才|前面)"
)
_LOCAL_ONLY = re.compile(
    r"只(?:按|用|根据|依据)(?:以上|这些|这(?:些|几|份|张|段|里|两)|我(?:给|提供|写|列)|下列|下面|题内|原文)"
    r"|(?:只|仅)(?:做|改|算|算下)(?:文字|文本|润色|翻译|排版|计算|换算|加法|时间差|两个时间)"
    r"|按(?:这|上)(?:份|张|段|条)(?:记录|文字|材料|小票|数据|清单).{0,12}(?:换算|计算|统计|有几|合计)"
)
_CALC = re.compile(r"换算|折算|转(?:换|成)?元|合计|加法|相加|合起来|时间差|相差|间隔|差几分钟")
_CLOCK = re.compile(r"(?<![\d:])([01]?\d|2[0-3]):([0-5]\d)(?![:\d])")
_CENTS = re.compile(r"(?<![\d.+\-负])(\d{1,12})\s*分(?!钟|之)")
LINE_LIST = re.compile(
    r"什么商品|买了什么|买的什么|商品明细|订单明细|商品清单|有哪些商品|哪些商品|买了啥|包含什么"
    r"|(?:只|仅)(?:看|查|列|要|核对)明细"
    r"|(?:列|查|看|核|买|给我).{0,15}(?:货号|商品编号)|(?:货号|商品编号).{0,10}(?:数量|多少件|清单|列)"
)
_ASK = re.compile(
    r"查|核一下|核下|核对|核实|对一下|看下|看一下|看看|要看|只看|告诉|列一下|列出|问(?!题)|解释|了解|想知道|关心|"
    r"帮我挑|推荐|预算|选购|搜索|找下|找一下|查找|最新|服务时间|营业时间|截单时间|"
    r"实付|付了|状态|进度|物流轨迹|签收|多少钱|多少[件元分]|几[时点件天笔]|"
    r"多久|怎么|如何|哪些|什么|有没有|是否|[吗呢？?]"
)
_PAST = re.compile(r"本来|原本|以前|之前|上条|刚(?:才)?说|举例|例子|复制错|发错了|已经看过")
_POLICY = re.compile(r"政策|规则|规定|条款|条件|流程|手续费|通常|一般|限制|要求|标准|门槛")
_ONLY_POLICY = re.compile(
    r"(?:只|仅)(?:是|想|想要|需要)?(?:问|想问|咨询|了解|知道|查|看).{0,14}(?:政策|规则|规定|条款|流程|条件)"
)
_HISTORICAL = re.compile(r"之前|原本|上次|先前|刚才|本来|上条|原来|前面|上一轮|上回")
_CURRENT_READ = re.compile(
    r"(?:现在|这次|这回|本次|目前|今天|改为|改成)(?:我)?(?:只|仅)(?:想|要|需要)?(?:看|查|问|核对|确认|了解)"
)
_CANCEL_STATUS = re.compile(
    r"(?:(?:请|麻烦|替我|帮我|给我|我想|这单|该订单|订单|那单|ORD[-_]?\d{3,28}|的|\s)){0,8}"
    r"(?:查(?:询|看)?|核对|核实|看看)(?:下|一下)?"
    r"(?:(?:这单|该订单|订单|那单|ORD[-_]?\d{3,28}|的|\s)){0,5}"
    r"取消(?:订单)?(?:的)?(?:进度|状态|结果)"
    r"(?:\s*(?:订单)?\s*ORD[-_]?\d{3,28})?[？?。！!\s]*",
    re.I,
)
_ACCOUNT = re.compile(
    r"实付|付了|支付|付款|到账|金额|订单|这单|发货|商品明细|买过|货号和|买了|签收|物流|包裹|"
    r"运单|快递|配送|轨迹|退货进度|退款进度|退款状态|退款记录|退款单|进度|状态"
)
_BARE_PAUSE = re.compile(
    r"^(?:那就|我|请|先|所以|现在|都|也|暂时)*(?:不用|不要|别|暂不|不必|不再|无需)"
    r"(?:再|继续|帮我|替我)?(?:查|看|问|核对|办理|操作|处理)(?:询|了|下去|吧|啦|任何东西)*$"
)
_PROPOSAL = re.compile(r"申请|新开|办理|提交|发起|操作|确认卡")
_READ_VERB = re.compile(r"查|看|核|调|搜|进度|状态|记录")
_TOPIC = (
    ("logistics", re.compile(r"物流|快递|包裹|运单|轨迹|配送")),
    ("refund", re.compile(r"退款|退钱|到账")),
    ("return", re.compile(r"退货|退掉|退$")),
    ("cancel", re.compile("取消")),
    ("price", re.compile(r"价格|单价|售价|价钱")),
    ("payment", re.compile(r"实付|支付|付了|金额|付款")),
    ("stock", re.compile(r"库存|余量|还剩|现货")),
    ("hours", re.compile(r"客服|营业|上班|下班")),
    ("cutoff", re.compile(r"截单|仓库")),
)


@dataclass(frozen=True)
class TurnIntent:
    text: str
    reply: str | None = None
    policy_only: bool = False
    excluded_writes: tuple[str, ...] = ()


def local_calculation(text: str) -> str | None:
    """Exact arithmetic on user-supplied literals only, without a business assertion."""
    if not _CALC.search(text) or orders_in(text) or SKU.search(text):
        return None
    if re.search(
        r"负|[+-]\s*\d|\d\s*[.．]\s*\d|打折|手续费|利息|百分|折扣|乘以|减去|明天|昨天|跨天|次日",
        text,
    ):
        return None
    if not re.search(
        r"只算|小票|给出|列出|抄|按这|就这|按上|仅算|算术|换算|转成元|时间差|相差|间隔", text
    ):
        return None
    times = [int(h) * 60 + int(m) for h, m in _CLOCK.findall(text)]
    values = [int(x) for x in _CENTS.findall(text)]
    if re.search(r"\d", _CENTS.sub("", _CLOCK.sub("", text))):
        return None
    if len(times) == 2 and not values and re.search(r"时间差|相差|间隔|差几分钟", text):
        return f"按给出的两个时刻在同一天计算，相差 {abs(times[1]-times[0])} 分钟。"
    if times or not values:
        return None
    if len(values) == 1 and "元" in text and re.search(r"换算|折算|转(?:换|成)?元", text):
        value = values[0]
        return f"按给出的数值换算，{value} 分等于 {value//100}.{value%100:02d} 元。"
    if 2 <= len(values) <= 12 and re.search(r"合计|加法|相加|合起来", text):
        return f"按给出的数值相加，合计 {sum(values)} 分。"
    return None


def _topics(clause: str) -> set[str]:
    return {name for name, rule in _TOPIC if rule.search(clause)}


def _narrow_read(source: str, clauses: list[str]) -> TurnIntent:
    text = "，".join(clauses)
    if not text:
        return TurnIntent("", _STOP)
    # Recover a single explicitly named service, never an order from another
    # turn, for a reference such as "不新开退款，只看旧申请的进度".
    if set(re.findall(r"退款|退货|换货|取消", source)) == {"退款"} and not re.search("退款", text):
        text = re.sub(
            r"(?:旧|原先的|已有的|之前的)申请(?:现在|目前|的)?(?:到哪一步|在哪一步|进度|状态)",
            "退款申请进度",
            text,
        )
    # Never restore example IDs to a policy, product or public-only question.
    if (
        _POLICY.search(text)
        and not orders_in(text)
        and not SKU.search(text)
        and not re.search("这单|那单|我这|我的|我付|我买|核对.*状态|查.*进度|有没有签收|几件", text)
    ):
        return TurnIntent(text, policy_only=True)
    ids = orders_in(source)
    if len(ids) > 1 or uncertain_order(source):
        return TurnIntent("", _UNCLEAR)
    if (
        (_ACCOUNT.search(text) or _line_request(text))
        and not orders_in(text)
        and not _POLICY.search(text)
    ):
        if ids:
            text = ids[0] + " " + text
        elif ORDER_REF.search(source) and not ORDER_REF.search(text):
            text = "这单" + text
    if not SKU.search(text) and re.search("库存|现货|价格|售价|价钱|单价|保修|质保|产品详情", text):
        skus = set(SKU.findall(source))
        if len(skus) > 1:
            return TurnIntent("", _UNCLEAR)
        if skus:
            text = next(iter(skus)) + " " + text
    # Never turn deletion of context, conditions or a negation into an action.
    if any(
        g.mode == "apply" or g.kind in {"handoff", "revoke", "withdraw_after_sale"}
        for g in goals_for(text)
    ):
        return TurnIntent("", _UNCLEAR)
    return TurnIntent(text)


_RETURN_PREFACE = re.compile(
    r"(?:订单\s*)?§|我?(?:刚(?:才)?说|本来|原本|之前)(?:想要|想|要)?退(?:货)?"
    r"(?:\s*(?:订单)?\s*§)?(?:\s*[这那][个件条双款台本只套][\u4e00-\u9fff]{1,6})?"
)
_END_TOPIC = re.compile(r"(?:售后(?:这边)?|这个问题)?(?:就|先)?到这(?:里|儿)")
_KEEP_GOODS = re.compile(
    r"(?:想了下|想了一下|考虑了下)?我?(?:现在|决定|还是|就)?(?:不退了|留着吧|留下吧?)"
)


def _finished_return(query: str, pending: bool) -> bool:
    """A complete opt-out can mention a past order without requesting a read."""
    if (
        len(query) > 160
        or len(ORDER.findall(query)) > 1
        or _ASK.search(query)
        or re.search(CONDITIONAL, query)
        or re.search("申请|撤|取消|提交|办理|换货|拒绝|没说|不是|不要|§", query)
    ):
        return False
    parts = [s.strip() for s in _CLAUSE.split(ORDER.sub("§", query)) if s.strip()]
    if parts and _RETURN_PREFACE.fullmatch(parts[0]):
        parts.pop(0)
    if parts and re.fullmatch(r"(?:谢谢|多谢|辛苦)(?:你|您)?了?", parts[-1]):
        parts.pop()
    if parts and _END_TOPIC.fullmatch(parts[-1]):
        parts.pop()
        if not parts:
            return True
    # A live proposal has its own transactional cancellation and audit path.
    return not pending and len(parts) == 1 and bool(_KEEP_GOODS.fullmatch(parts[0]))


def scope_turn(query: str, *, pending: bool = False) -> TurnIntent:
    """Decide whether an explicit, independent query survives this turn."""
    if card_help(query):
        return TurnIntent("", "在待确认的卡片上点取消。若已经确认，请先查进度。")
    public = public_question(query)
    if public is not None:
        return TurnIntent(public.text, public.reply, policy_only=True)
    original = TurnIntent(query)
    # A separate "先别提交" cannot erase a correction to the attachment.
    if disputed_proof(query) and all(g.kind in {"order", "return"} for g in goals_for(query)):
        return original
    # A cancellation status check is a read of the order status. The complete
    # grammar excludes other requests, how-to questions and application IDs.
    if _CANCEL_STATUS.fullmatch(query) and not uncertain_order(query):
        return TurnIntent(re.sub(r"取消(?:订单)?(?:的)?(?:进度|状态|结果)", "订单状态", query))
    if not query or re.search(
        r"盗用|被盗|盗刷|非本人|转人工|找人工|投诉|撤回确认|撤销确认|撤销申请|撤回卡片", query
    ):
        return original
    if not any(
        pattern.search(query)
        for pattern in (
            _NEGATIVE,
            _POSTPONE,
            _CLOSED,
            _LOCAL_ONLY,
            _ONLY_POLICY,
            _CALC,
            _CURRENT_READ,
        )
    ):
        if _finished_return(query, pending):
            return TurnIntent("", _STOP)
        return original
    goals = goals_for(query)
    if any(g.kind in {"revoke", "withdraw_after_sale", "handoff"} for g in goals):
        return original
    if pending and goals and all(g.mode == "excluded" for g in goals) and not _ASK.search(query):
        # Existing card revocation must still reach the transactional handler.
        return original
    if re.search(
        r"(?:如何|怎么|能否|是否|可不可以).{0,10}(?:暂停|暂缓|撤回|撤销|取消)", query
    ) and not _NEGATIVE.search(query):
        return original
    if re.search(CONDITIONAL, query) and re.search(
        r"如果|要是|假如|除非|否则|没发货就|未发货就|(?:再|才)(?:给我|帮我|请)?(?:申请|办理|退款|取消|提交)",
        query,
    ):
        return original
    if not re.search(r"另(?:外)?(?:请|帮|查|问)|顺便|同时|再查|以及|实时|申请办理", query):
        result = local_calculation(query)
        if result and not any(g.mode == "apply" for g in goals):
            return TurnIntent("", result)
    if (
        _LOCAL_ONLY.search(query)
        and re.search(
            r"文字|文本|润色|翻译|换算|计算|统计|去重|几笔|合计|加法|相差|时间差|有几个", query
        )
        and not re.search(r"另(?:外)?(?:请|帮|查|问)|顺便|同时|再查", query)
    ):
        return TurnIntent(
            "", "未查询账户或发起操作。目前只能直接换算分和元、相加金额或计算同日时差。"
        )
    if (
        _ONLY_POLICY.search(query)
        and not orders_in(query)
        and not SKU.search(query)
        and not re.search("只问.*(?:之后|然后|现在|这次)|另外|还要|顺便|同时|提交|帮我办", query)
    ):
        return TurnIntent(query, policy_only=True)
    current = _CURRENT_READ.search(query)
    if current and _HISTORICAL.search(query[: current.start()]) and not _NEGATIVE.search(query):
        remaining = query[current.start() :]
        if not _POSTPONE.search(remaining) and not _CLOSED.search(remaining):
            return _narrow_read(query, [remaining])
    selected: list[str] = []
    denied: set[str] = set()
    revised = False
    closed = False
    for raw in _CLAUSE.split(query):
        clause = raw.strip()
        if not clause:
            continue
        stopped = bool(_CLOSED.search(clause))
        if stopped or _POSTPONE.search(clause) or _NEGATIVE.search(clause):
            revised = True
            topics = _topics(clause)
            denied.update(topics)
            if not topics and (
                stopped or _POSTPONE.search(clause) or _BARE_PAUSE.fullmatch(clause)
            ):
                selected.clear()
                closed = True
            elif topics and not (_PROPOSAL.search(clause) and not _READ_VERB.search(clause)):
                selected = [part for part in selected if not (_topics(part) & topics)]
            continue
        if (_ASK.search(clause) or _line_request(clause)) and not _PAST.search(clause):
            selected.append(clause)

    if not revised:
        return original
    # Leave positive applications and all their qualifiers intact. Only an
    # explicit withdrawal of that operation or the whole turn may remove it.
    if not closed and any(
        g.mode == "apply" and g.kind in WRITES and g.kind not in denied for g in goals
    ):
        return original
    narrowed = _narrow_read(query, selected)
    if narrowed.reply or narrowed.policy_only:
        return narrowed
    # Carry only closed, non-executable goal names to the audit sink. Never
    # re-insert a denied clause, its identifiers or its arguments into a plan.
    excluded = tuple(
        dict.fromkeys(g.kind for g in goals if g.mode == "excluded" and g.kind in WRITES)
    )
    return TurnIntent(narrowed.text, excluded_writes=excluded)


def line_list_residue(query: str) -> str:
    # A neutral remark about receiving several packages is not a
    # product filter. Preserve all other wording, especially line selectors.
    listed = SKU.sub("", ORDER.sub("", query))
    listed = re.sub(
        r"^\s*(?:订单|这单|我|的|收到|发来|寄来|了|有|好几个|好几箱|\s){0,12}"
        r"(?:包裹|快递|箱子|包装箱)(?:有|好|很|太|比较|挺|特别|点|几|个|多|了){0,8}[，,。；;]",
        "",
        listed,
    )
    return re.sub(
        r"商品编号|商品明细|订单明细|商品清单|明细|各自|每行|逐项|各行|数量|货号|件数|都|"
        r"列出来|列一下|列出|列下|列|一一|清单|有哪些|哪些|包含|什么|买了|买的|买过|买|啥|"
        r"这笔|这单|这个|订单|商品|里面|分别|麻烦|顺便|帮忙|帮我|给我|请问|请|一下|"
        r"整单|全部|所有|只要|只需|仅需|仅要|仅|想看|查询|查下|查|看下|看看|看|核对|核下|核实|只|就|把|我|的|里|和|及|与|吧|呢|吗|"
        r"[\s，,。！？!?、：:]",
        "",
        listed,
    )


def _line_request(text: str) -> bool:
    """A mention of an SKU after a stop is not permission to look up a past order."""
    if (
        not (LINE_LIST.search(text) or item_count_question(text))
        or SKU.search(text)
        or order_price(text)
    ):
        return False
    rest = line_list_residue(text)
    if LINE_LIST.search(text) and not rest:
        return True
    return bool(
        item_count_question(text)
        and re.fullmatch(r"(?:一共|总共|合计|共|总)?有?(?:多少件|几件|几行|多少行)?", rest)
    )


def line_read_order(query: str) -> str | None:
    """Match only an explicit order and a complete, independent line-list or count request."""
    if not (LINE_LIST.search(query) or item_count_question(query)):
        return None
    ids = orders_in(query)
    if len(ids) != 1 or uncertain_order(query) or SKU.search(query):
        return None
    scoped = scope_turn(query)
    if scoped.reply or scoped.policy_only or orders_in(scoped.text) != ids:
        return None
    return ids[0] if _line_request(scoped.text) else None
