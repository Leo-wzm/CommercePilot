"""Turn-local interpretation. Prior focus can resolve a reference, never authorize a write."""

import re
from dataclasses import asdict, dataclass
from typing import Any

from app.core.refund_scope import conflicting_effect, whole_refund
from app.core.speech import denied, explicit_request, replacement
from app.core.statement import refund_question

ORDER = re.compile(r"(?<![a-zA-Z0-9_-])(?:ORD[-_]?\d{3,28}|\d{12,32})(?![a-zA-Z0-9_-])", re.I)
SKU = re.compile(r"(?<![a-zA-Z0-9])SKU-[A-Z0-9_-]+", re.I)
WRITES = {
    "cancel": "cancel_order",
    "refund": "create_refund_request",
    "return": "create_return_request",
}
TERMS = {
    "cancel": "取消",
    "refund": "退款|退钱|原路全退|全退(?=给我|到原|回原)",
    "return": "退货|帮我退(?!款|钱)|申请退(?!款)|退回|能退吗|能不能退(?!款|钱)|可以退吗",
}
NEG = r"(?:不是要|不是让你|不是想|没有要求|没要求|不需要|不想|先别|不要|不用|不必|禁止|别|不准|暂不|不再|不许|拒绝|无需再|不打算|没(?:有)?(?:要|想|说要|打算|准备|计划|要求|让你)|不准备|无意|不考虑|没必要|不能|请勿|无需|不)(?:让我|让你|叫你|请你|麻烦您|麻烦|帮忙|给我|替我|为我|帮我)?(?:再|继续|接着|替我|帮我|给我|直接|办理|申请|做|提交|整单|全额|去|\s)*"
QUESTION = r"能否|能不能|可以|能退吗|能取消|怎么|如何|是否|可否|想问|咨询|什么|[吗么？?]|政策|规则|条件|后果|只查|只问|仅查|先查|何时|什么时候|退货地址|退款流程|退货流程|退货运费|退货期限|几天|多久|多长时间|要多长|费用多少|多少钱能|问一下|问问|只是问|打听|了解一下|仅了解|只是了解|别真的|只咨询|假设|只是提前了解|提前咨询|先了解"
PROGRESS = (
    r"退款(?:申请|单)?.{0,10}(?:提交|申请|办理)(?:上|成功|完|好)?了?没|"
    r"退款.{0,8}(?:进度|状态|到哪|到账|多久|记录|结果|总额|总计|合计|共计|一共|累计|多少笔|几笔)"
    r"|退款(?:申请)?单(?:号|\s*(?i:rf_))|查.{0,5}退款|(?:几笔|多少笔|合计|共计|累计|每笔|总共).{0,5}退款"
    r"|(?:到账|已退).{0,5}退款|已退款.{0,12}(?:多少钱|多少元|多少分|总额|合计|记录)"
)
HANDOFF = r"转人工|找人工|人工客服|人工处理|盗用|接人工|转接人工|人工审核|值班经理|盗刷|被盗|非本人|投诉.{0,8}(?:未解决|没解决|未闭环)"
CONDITIONAL = r"如果|要是|假如|若|否则|的话|前提|除非|才(?:考虑|想|准备|需要|帮我|申请|提交|办理|退款|退货|取消)|还(?:没|未|不).{0,12}(?:才|再)|没发货就|未发货就|等.{0,18}再|达到.{0,10}再|超过.{0,12}(?:才|再)|届时|以后再|到时再|周[日一二三四五六天末].{0,12}(?:就|再)|(?:收不到|送不到|没收到|延迟|延误|未到|没到|到不了).{0,12}(?:再|才|就)|(?:到|满|超过|过了|等到).{0,6}(?:天|日|时|点|分钟|周).{0,5}(?:再|才|就)"
STOP_ACTION = re.compile(
    r"(?:还|那|就|先|暂时)?算了|(?:先|暂时|暂)?(?:别|不要|不必|不用|不要再|不能|不准|请勿)(?:再|帮我|替我|给我)?(?:动|提交|办(?:理)?|操作|执行|处理|确认)|暂停(?:提交|办理|操作)|等一等|先等下|先等一下|"
    r"(?:还是|接着|继续)(?:接着|继续)?发货|别再处理|先别处理|不办了|退错了|先放一放|我反悔了|留着吧|作废|到此为止|留下了|不弄了|打住|不用再弄|照常(?:发货|寄|配送)|保留(?:原)?订单|我改主意了|当我没说"
)
REDUCE_SCOPE = re.compile(
    r"零头|抹零|只收|少收|少退|一小笔|一小块|差额|差款|价差|补差|补贴|补偿|折扣款|只退|仅退|不(?:要|用|想)?(?:再)?(?:全退|退全|全额|整单)|别(?:再)?(?:全退|全额|整单)|"
    r"(?:改成|换成|改为|改一下|只要|只是|仅要|仅需).{0,12}(?:退[点些]|运费|邮费|差价|部分|一半|元|件)"
)
AFTER_SALE_QUESTION = re.compile(
    r"怎么|如何|是否|能否|能不能|可以|假如|如果|要是|[?？吗]|后果|怎么办|会怎样|不想撤|别撤|(?:不|不要|别)(?:再)?取消"
)


@dataclass(frozen=True)
class Goal:
    kind: str
    mode: str = "read"
    when: str = "always"


# A number is ambiguous across marketplace URLs, products, carriers and orders.
# Interpret the explicit field before falling back to the legacy long-order format.
FIELD = re.compile(
    r"(?P<key>商品|货物|产品|货品|宝贝|款式|型号|货号|SKU|SPU|物品|链接|改购|选购|加购|看上了|换购|改买|物流单?|快递单?|运单|配送单|包裹|发票|售后单|退货单|退款单|申请单|工单|手机号?|电话|身份证|银行卡|交易流水|订单)"
    r"\s*(?:的)?\s*(?:号码|编号|编码|代码|单号|ID|号)?\s*(?:分别)?\s*(?:如下|为|是|有)?[\s:：#《【（\[(]*$",
    re.I,
)
NUMBER = re.compile(r"\d{10,32}(?![A-Za-z0-9_-])")
LIST_GAP = re.compile(r"[\s、,，和与及或/；;]+")
URL = re.compile(r"(?:https?://|www\.|item\.)[a-z0-9./_?=%&#-]+", re.I)


def orders_in(text: str) -> list[str]:
    """Conservative typed parsing. A parsed ID still requires an owner check."""
    clean = URL.sub(" ", text)
    found = [
        (m.start(), m.group().upper())
        for m in ORDER.finditer(clean)
        if m.group().upper().startswith("ORD")
    ]
    previous_end, last_type = -1, None
    for m in NUMBER.finditer(clean):
        before = clean[max(0, m.start() - 40) : m.start()]
        value = m.group()
        field = FIELD.search(before)
        if field:
            kind = field["key"]
        elif previous_end >= 0 and LIST_GAP.fullmatch(clean[previous_end : m.start()]):
            kind = last_type
        else:
            kind = None
        previous_end, last_type = m.end(), kind
        if kind and kind != "订单":
            continue
        if kind == "订单":
            if len(value) == 11 and re.fullmatch(r"1[3-9]\d{9}", value):
                continue
        elif len(value) < 12 or re.search(r"[a-zA-Z0-9_-]$", before):
            continue
        found.append((m.start(), value))
    return list(dict.fromkeys(value for _, value in sorted(found)))


_UNDECIDED = re.compile(
    r"(?:尚未|还没|还未|没有|没|不|未)(?:想好|选好|确定|决定|搞清|弄清|分清|记清|记得|知道)(?:了|是|要|该|选|哪|办|处理|退|买|取消)*"
    r"|(?:不清楚|分不清|拿不准|有点犹豫|再想想|还在考虑|再考虑)"
)
_DISPUTED = re.compile(
    r"(?:说|填|讲|搞|找|选|给|弄|看|指|记|报|发|打)(?:反|错|混)了?|搞不清|搞混|说岔|弄反了"
)
_AMBIGUOUS_OBJECT = re.compile(
    r"哪(?:个|笔|一|单|件|张|只|款)|哪.{0,2}订单|二选一|还是|或者|两(?:笔|单|件|张|个)|找回|找一下"
)
_LOOKUP_ONLY = re.compile(
    r"(?:找回|找出|找下|找一下|查找|翻出|搜一下).{0,15}(?:之前|前面|上次|上回|那|退货|售后)|(?:退货|售后).{0,24}(?:找回|找出|找下|找一下|查找|翻出|搜一下)"
)


def unresolved_reference(text: str) -> bool:
    """Do not let an undecided reference become a transaction via a prior order."""
    if request_handoff(text) or orders_in(text):
        return False
    action = re.search(r"退货|售后|申请|退款|取消|订单号|哪单|那单|这单|找回", text)
    if not action:
        return False
    return bool(
        _UNDECIDED.search(text)
        and (_AMBIGUOUS_OBJECT.search(text) or _DISPUTED.search(text))
        or _DISPUTED.search(text)
        and re.search(r"订单号|单号|找回|哪(?:笔|单|个|件)|还是|或者", text)
    )


def uncertain_order(text: str) -> bool:
    """An unparsed new identifier vetoes use of a prior or negated identifier."""
    import unicodedata

    # A negative reference never authorizes the named order. Without a new
    # identifier, "上一笔" or "另一笔" must not fall back to the active one.
    if re.search("退款|退钱|退货|全退|取消|撤单", text):
        if re.search(
            r"(?:并非|不是|不要用|别用|排除)(?:刚才查的|最后查的|最后|当前|上|这|那)一?(?:笔|单|个订单)",
            text,
        ):
            return True
        for order in ORDER.finditer(text):
            if re.match(
                r"[\s，,]*(?:这笔|这单|这个订单|订单)?\s*(?:先|暂时)?(?:除外|排除|别动|不要动|不用动|不动|不处理|不算)",
                text[order.end() :],
            ):
                return True
        if not orders_in(text) and re.search(
            r"(?:另(?:外)?一?|上(?:一)?|前一)(?:笔|单|个订单)(?=[\s，,。！!]|$|的?(?:订单|帮我|请|要|就|申请|办理|全额|退款|取消))",
            text,
        ):
            return True

    if re.search(
        r"(?:没|未|还在|还没)(?:想好|决定|确定|考虑好|挑好|选好)(?:要|该|选|处理|操作|取消|退)?哪|挑一笔|二选一|两(?:笔|单)(?:里|中)|(?:这单|那单|上(?:一单|次那单)|这笔订单|那笔订单)\s*(?:和|跟|或|以及|同|、)\s*(?:订单)?\s*(?:ORD[-_]?\d+|\d{10,32})",
        text,
        re.I,
    ):
        return True
    if re.search(
        r"不是(?:刚才|之前|前面|上次|那个|这笔|这单)|不对.{0,4}换一|别用(?:刚才|之前)|与.{0,5}(?:订单|这单)无关",
        text,
    ):
        return True
    if re.search(
        r"(?i)(?:并非|不是|别用|排除|不要用|不要动)\s*(?:订单)?\s*(?:ORD[-_ ]?\d+|\d{5,})", text
    ):
        return True
    clean = unicodedata.normalize("NFKC", SKU.sub(" ", text))
    if clean != SKU.sub(" ", text) and re.search(r"(?i)ORD[-_ ]?\d", clean) and not orders_in(text):
        return True
    # Keep each suspect fragment visible even when a second well-formed ID is present.
    clean = ORDER.sub(" ", text)
    return bool(
        re.search(
            r"(?i)(?<![A-Z])(?:ORD|ODR|OR0|0RD)[\s_-]*[a-z0-9]{2,}|(?:订单|单号)(?:ID|编号|号)?\s*[:：#为是]?\s*\d{3,9}(?!\d)",
            clean,
        )
    )


def subordinate_cancel(text: str) -> str | None:
    if "取消" not in text:
        return None
    compact = re.sub(r"\s+", "", text)
    compact = re.sub(r"(?i)ORD[-_]?\d{3,28}|\d{10,32}", "", compact)
    if re.search(
        "取消(?:我的|这笔|这单|刚才的|该|那个|这个|订单|的|上次|之前|原来)*(?:退款|退货|售后)",
        compact,
    ):
        return "withdraw_after_sale"
    if re.search(
        "取消[^，。！？,!?]{0,14}(?:免密|开票|发票|备注|提醒|取件|预约|上门|服务|物流|地址|订阅|分期|扣款|优惠券|会员|改派|支付|配送|保价|价保|安装|换货|补发|投诉|保修|工单|申请|请求|自动续费)",
        compact,
    ):
        return "subrequest"
    return None


ORDER_REF = re.compile(
    r"这单|那单|该订单|[这那](?:个|一?笔)(?:的)?订单|(?:刚才|刚说|刚刚)(?:的)?那[笔张]|(?:这|那)一?笔(?=.{0,8}(?:付过钱|付款|付了|状态|进度|多少钱|多少元|发货|啥状态|买了|实付|支付|金额|下单|查))"
)
ORDER_READ = re.compile(
    r"(?:订单|这单|那单|这[一]?笔|那[一]?笔).{0,10}(?:现在|什么|啥|的|目前)?(?:状态|进度|到哪一步|多少钱|买了|商品明细|付过钱|实付|花了|付了多少|付了钱|金额|支付成功|几件|多少件|总件数|定制商品|定制品)"
)

_HANDOFF_DENIED = re.compile(
    NEG
    + r"(?:转到?|找|转接|转给|接|联系|安排|请求|叫|叫个|呼叫)?(?:一下|到|个|一位)?(?:人工|坐席|客服|值班经理)"
    r"|(?:人工|坐席|客服|值班经理).{0,5}(?:算了|不用|别转|不要|暂时不|先不|不必)"
)
_HANDOFF_INFO = re.compile(
    r"(?:人工|客服|坐席|值班经理).{0,12}(?:几[点时]|时间|上班|下班|营业|在线|费用|流程|电话|热线|等多久|多久|入口|[吗？?么])"
    r"|(?:几点|怎么|如何|能否|能|可以|只问|只是问|咨询|了解|是否|什么时候|哪里).{0,6}(?:转接?|找|接|联系)?(?:人工|值班经理)"
    r"|(?:如果|要是|假如|假设|除非|否则|才转|再转).{0,20}(?:人工|值班经理)"
)


def request_handoff(text: str) -> bool:
    """A service-hours mention or a hypothetical is not a ticket request."""
    if _HANDOFF_DENIED.search(text) or _HANDOFF_INFO.search(text):
        return False
    return bool(re.search(HANDOFF, text))


def goals_for(text: str) -> list[Goal]:
    text = replacement(re.sub(r"\s+", " ", text.strip()))
    # A prefatory reference to policy is not itself a question. Only accept a
    # complete imperative with one explicit order; never drop arbitrary prose.
    directive = re.fullmatch(
        r"(?:请)?(?:按|按照|根据)(?:你)?(?:(?:前面|上面|之前|刚才)(?:说|讲|提)(?:过)?的)?(?:规定|规则|政策|条款)"
        r"[，, ]*((?:请)?(?:帮我|替我|给我|为我)取消(?:订单)?\s*(?:ORD[-_]?\d{3,28}|\d{12,32}))[。！! ]*",
        text,
        re.I,
    )
    if directive and len(orders_in(text)) == 1:
        text = directive[1]
    goals = []
    if re.search(
        "撤回确认|撤销确认|撤销申请|撤回卡片|取消操作|撤回操作|取消刚才", text
    ) and not re.search(QUESTION + "|" + NEG + "(?:撤回|撤销|取消)", text):
        return [Goal("revoke")]
    if request_handoff(text):
        goals.append(Goal("handoff"))
    if unresolved_reference(text) or _LOOKUP_ONLY.search(text):
        return goals
    sub = subordinate_cancel(text)
    if sub == "subrequest":
        return [*goals, Goal("cancel", "excluded")]
    if sub:
        return [*goals, Goal(sub)]
    # Withdrawing an after-sale request must never cancel the underlying order.
    # Ignore the identifier only for intent recognition, never for authorization.
    if len(ORDER.findall(text)) == 1 and re.fullmatch(
        r"(?:麻烦|请|劳烦)?(?:帮我|给我|替我)?撤[回销](?:一下)?§的?(?:退款|退货|售后)申请[。！!]?",
        re.sub(r"\s+", "", ORDER.sub("§", text)),
    ):
        return [*goals, Goal("withdraw_after_sale")]
    if re.search(
        r"(?:取消|撤回|撤销|终止)(?:我的|该|这笔|刚才的)?(?:退款|退货|售后)|(?:退款|退货|售后)(?:申请|单).{0,6}(?:取消|撤销|撤回)",
        text,
    ):
        return [*goals, Goal("withdraw_after_sale")]
    if re.search(
        r"退货(?:申请|单)?.{0,6}(?:进度|状态|到哪一步|审核到哪|记录|结果)|退货(?:申请)?单号|查.{0,4}退货单",
        text,
    ):
        return [*goals, Goal("return_status")]
    if whole_refund(text, ORDER) is not None:
        return [*goals, Goal("refund", "apply")]
    # "申请退 ORD... 这笔钱" names money, not physical inventory.
    # Keep the original order/token boundary for authorization in workflow.
    money_return = re.search(
        r"(?:申请退|帮我退|退回)\s*(?:(?:ORD[-_]?\d+|\d{12,32})\s*)?(?:这|那|该)?(?:一?笔)?钱",
        text,
        re.I,
    )
    if money_return:
        text = (
            text[: money_return.start()]
            + money_return[0].replace("退回", "退").replace("退", "退款")
            + text[money_return.end() :]
        )
    if (
        refund_question(text)
        and not re.search(TERMS["refund"], text)
        and not re.search("取消|退货|申请|提交|帮我退", text)
    ):
        return [*goals, Goal("refund_status")]
    for kind, term in TERMS.items():
        if not re.search(term, text):
            continue
        shared_denial = (
            NEG
            + r"(?:退款|退货|取消(?:订单)?)(?:和|或|、|跟|以及|或者)(?:申请|办理)?(?:"
            + term
            + ")"
        )
        if (
            denied(re.sub("能不能|可不可以", "能否", text), term)
            or re.search(shared_denial, text)
            or re.search(NEG + f"(?:{term})", re.sub("能不能|可不可以", "能否", text))
            or re.search(
                f"(?:{term})" + r"(?:先)?(?:算了|不要了|不办了|先停|暂停|暂缓|先放放|先别)", text
            )
        ):
            goals.append(Goal(kind, "excluded"))
            continue
        if STOP_ACTION.search(text) and not AFTER_SALE_QUESTION.search(text):
            goals.append(Goal(kind, "excluded"))
            continue
        # “这笔帮我申请退款” is an instruction about this named order.
        # Keep bare “这笔退款呢”, past-tense and multi-order requests read-only.
        named_instruction = (
            kind == "refund"
            and len(orders_in(text)) == 1
            and re.fullmatch(
                r"(?:还有|另外)?\s*§\s*这(?:一)?笔\s*(?:请)?(?:帮我|替我|给我|为我)(?:申请|办理|发起|提交)退款[。!！]?",
                ORDER.sub("§", text),
            )
        )
        if kind == "refund" and (
            re.search(PROGRESS, text) or (not named_instruction and refund_question(text))
        ):
            goals.append(Goal("refund_status"))
            continue
        mode = "consult"
        if not re.search(
            QUESTION + "|取消后|取消了|退货后|退款后|已取消|不确定|想了解|能否|想知道|假设", text
        ) and explicit_request(text, term):
            mode = "apply"
        elif (
            kind == "return"
            and not re.search(
                QUESTION
                + r"|退货后|已经|不确定|想知道|想了解|退货了|暂缓|因为|以为|不打算|不能|不用|假设|是不是|原本|可能|再说|以前|本来|之前|准备",
                text,
            )
            and re.search(
                r"(?:^|[。！ ,，]|请)(?:麻烦|帮忙|请帮忙|麻烦您|劳烦)(?:您|你|替我|帮我|给我)?(?:申请|办理)?退货|是我(?:这次|现在|此次)?(?:想|要)退货的",
                text,
            )
        ):
            mode = "apply"
        goals.append(
            Goal(
                kind,
                mode,
                "unshipped"
                if kind == "cancel" and re.search(r"(?:没|未|还没)发货.{0,8}取消", text)
                else "always",
            )
        )
    if (
        re.search("物流|到哪(?!一步)|快递|运单", text)
        and not re.search("退款到哪", text)
        and not re.search(NEG + r"查物流", text)
    ):
        goals.append(
            Goal(
                "logistics",
                when="shipped"
                if re.search(
                    r"(?<!没)(?<!未)(?:已经|已)?发货(?:了|后|就|，).{0,10}物流|否则.{0,5}查物流",
                    text,
                )
                else "always",
            )
        )
    if any(g.mode == "excluded" for g in goals) and (
        ORDER_READ.search(text)
        or re.search(
            r"查.{0,5}(?:发货|订单)|(?:ORD[-_]?\d+|\d{12,32})\s*(?:的|目前|当前)?(?:状态|进度|金额|实付)|发货状态|有没有发货|何时发货|是否发货|什么时候发货",
            text,
        )
    ):
        goals.append(Goal("order"))
    if not goals and (
        orders_in(text) or re.search("这单|查订单|发货", text) or ORDER_READ.search(text)
    ):
        goals.append(Goal("order"))
    return goals


_CARD_HELP = re.compile(
    r"(?:请问|想问一下|请告诉我|我想知道)?(?:我)?(?:该|应该)?"
    r"(?:(?:怎么|如何|怎样)(?:才能|可以)?(?:撤销|撤回|取消)"
    r"(?:这张|那张|这个|当前的|刚才的)?(?:待确认的)?确认卡"
    r"|(?:这张|那张|当前的|刚才的)?确认卡(?:该|应该)?(?:怎么|如何|怎样)(?:撤销|撤回|取消))"
    r"(?:呢|呀)?[。？?]?"
)


def card_help(text: str) -> bool:
    """Only a standalone how-to about the confirmation UI keeps a quote active."""
    return bool(_CARD_HELP.fullmatch(re.sub(r"[ \t　]", "", text.strip())))


# Retaining a quote is never confirmation. Only an explicit reference to
# the card plus a narrow, ID-free status read may override the general "stop".
_KEEP_CARD_AND_READ = re.compile(
    r"(?:请|帮我)?(?:先)?(?:别动|不要动|保留|留着)(?:这张|这个|当前的|刚才的)(?:待确认的)?(?:确认)?卡(?:片)?"
    r"(?:[，,。]|然后|再)(?:我想|我要|麻烦|帮我|请)?(?:先)?(?:查|看|查查|看看)(?:一下|下)?"
    r"(?:这单的?|订单的?)?(?:快递|物流|发货|订单)?(?:状态|进度|单号|物流|快递)?[。？！!?]?"
)
_SHELVE = re.compile(
    r"暂缓|搁置|先搁|先放一边|先放下|(?:这句|那句|申请|请求|操作|刚才的话)(?:我)?收回|"
    r"收回(?:申请|请求|操作|刚才的话)|以后再(?:说|决定|办)|(?:先|暂时)缓一缓"
)


def keeps_quote(text: str) -> bool:
    """Only an unambiguous informational interruption can keep a prior quote live."""
    compact = re.sub(r"[ \t　]", "", text.strip())
    if card_help(text) or (
        _KEEP_CARD_AND_READ.fullmatch(compact)
        and re.search("快递|物流|发货|状态|进度|单号", compact)
    ):
        return True
    if _SHELVE.search(compact):
        return False
    if STOP_ACTION.search(text) or REDUCE_SCOPE.search(text):
        return False
    if re.search(
        r"放弃|先不|改主意|换一个|取消申请|撤回|撤销|不用|不要|别办|不想|反悔|改成|更正|暂停|保留订单|作罢|不退|先等|先缓|重来|不取消|照常",
        text,
    ):
        return False
    if any(
        g.mode in {"apply", "excluded"} or g.kind in {"handoff", "revoke", "withdraw_after_sale"}
        for g in goals_for(text)
    ):
        return False
    return bool(
        re.search(
            "查|怎么看|多少|多久|几天|什么时候|怎么|政策|规则|条款|进度|能否|是否|哪里|咨询|状态|费用|[?？吗]",
            text,
        )
    )


def permits(text: str, tool: str) -> bool:
    return (
        not uncertain_order(text)
        and not conflicting_effect(text)
        and not re.search(CONDITIONAL, text)
        and any(g.mode == "apply" and WRITES.get(g.kind) == tool for g in goals_for(text))
    )


def resolve_task(query: str, previous: dict[str, Any]) -> tuple[dict[str, Any], str, str | None]:
    ids = orders_in(query)
    sku = list(dict.fromkeys(x.upper() for x in SKU.findall(query)))
    goals = goals_for(query)
    task: dict[str, Any] = {
        k: previous[k]
        for k in (
            "active_order_id",
            "order_candidates",
            "active_sku",
            "case_id",
            "case_version",
            "case_line",
            "verified",
            "stage",
            "missing",
        )
        if k in previous
    }
    if (
        uncertain_order(query)
        or unresolved_reference(query)
        or (not ids and _LOOKUP_ONLY.search(query) and not request_handoff(query))
    ):
        return {"source": "none", "goals": []}, query, "请核对并提供本次要处理的完整订单号。"
    if not ids and (
        re.search(r"(?i)(?<![A-Z])ORD[-_]?\d+", query)
        or re.search(r"订单(?:的)?(?:编号|号码|ID|号)\s*[:：#为是]?\s*\d", query, re.I)
        or (NUMBER.search(query) and any(g.mode == "apply" for g in goals))
    ):
        return {"source": "none"}, query, "请核对完整订单号。"
    if not ids and re.search(r"(?:我|^|[，, 。])(?:还)?有一(?:笔订单|单|个订单)", query):
        task.clear()
    if ids:
        if len(ids) != 1 or ids[0] != task.get("active_order_id"):
            task.clear()
        task.update(active_order_id=ids[0] if len(ids) == 1 else None, order_candidates=ids)
    if sku:
        task["active_sku"] = sku[0] if len(sku) == 1 else None
    task.update(goals=[asdict(g) for g in goals], source="explicit" if ids else "none")
    ref = bool(ORDER_REF.search(query))
    generic = not ref and bool(re.search("政策|规则|条件|普通商品|所有商品|一般|怎么|多久", query))
    if (
        len(ids) > 1
        or not ids
        and (
            re.search("另一单|另一个订单|换一单", query)
            or len(task.get("order_candidates", [])) > 1
            and (goals or ref)
            and not generic
        )
    ):
        task.pop("active_order_id", None)
        task.pop("case_id", None)
        task.pop("case_version", None)
        task.pop("case_line", None)
        return task, query, "请明确要处理的一个订单号，避免操作错误的订单。"
    hints = []
    if (
        not ids
        and task.get("active_order_id")
        and not generic
        and (
            ref
            or goals
            or re.search(
                "运费|帮我提交|材料|确认稿|未激活|未使用|不喜欢|不想要|同意|继续办理", query
            )
            or task.get("missing")
        )
    ):
        hints.append(f"订单 {task['active_order_id']}")
        task["source"] = "reference"
    if (
        not sku
        and task.get("active_sku")
        and not generic
        and re.search("商品|这个|那个|运费|保修|退货|尺码|库存", query)
    ):
        hints.append(f"商品 {task['active_sku']}")
    return task, query + ("（上下文对象：" + "、".join(hints) + "）" if hints else ""), None
