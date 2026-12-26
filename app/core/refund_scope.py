"""Bounded recognition of a single payment request, without erasing other actions.

The only authorization this module can contribute to is a *proposal*. An amount
mentioned by the customer is a constraint to compare to the locked order, never
the source of the amount. Unsupported instructions must not produce a partial
proposal for cancellation or for physical returns.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

_AMOUNT = re.compile(r"[￥¥]?\s*([0-9]{1,10})(?:\.([0-9]{1,2}))?\s*(?:元|块钱?)")
_WHOLE = re.compile(r"全额|整单|全单|整笔|全部|全退|全款|全数|整个订单|一分不留|退多少")
_REQUEST = re.compile(
    r"(?<!申)请|麻烦|帮忙|帮我|给我|替我|为我|我要|我想|申请(?=.{0,20}退)|发起|办理|提交|"
    r"(?:发|给|开|调|弹|出|做|准备|生成).{0,14}确认(?:页|单|卡|框|信息|一下)?|确认(?:页|单|卡|框).{0,5}(?:发|给|出|开)"
)
_MONEY = re.compile(r"退款|退钱|款项|钱|实付|支付款|全款|付款|原路|原支付|¤")
# A closed token grammar for reiterating the same scope. Keep clause separators
# and order slots. '?' and quoted, negative, conditional or historical text
# are deliberately outside the grammar. Do not erase an unrecognised qualifier.
_WORDS = re.compile(
    r"(?>[，。、,！!；;（）()：:—§¤]|也就是说|就是说|换句话说|我的意思是|意思是|说的是|即可|即|"
    r"从哪儿付的就退回哪儿|从哪付的就退回哪|实付多少就(?:申请)?退多少|一分不留|"
    r"按(?:照)?(?:原来|当时|原先|之前|原)的?(?:支付|付款)的?(?:方式|渠道)|原路|"
    r"原(?:来)?的?(?:支付|付款)?(?:账户|方式|渠道)|原路返回|"
    r"待确认|确认页面|确认卡片|确认卡|确认页|确认单|确认框|确认信息|确认|申请卡|申请单|核实|核对|过目|"
    r"发起|发给我|发我|发来|发一下|发下|发出|发|调出来|调出|出个|开个|我来|我自己|让我|供|一张|一份|"
    r"我现在|就是|就|先|办下|办一下|开|准备好|生成|走|按原路|您好|你好|辛苦了|谢谢|嗯|呗|啦|"
    r"请您|请你|请|麻烦您|麻烦你|麻烦|帮忙|帮我|给我|为我|替我|劳烦|现在|我确定|我想|我要|我|"
    r"订单号码?|订单|单号|这笔|那笔|这单|这一单|这份|本单|这张|该单|整个订单|"
    r"整笔|整单|全单|全额|全部|全款|全数|实付款|实付金额|实付|支付款|付款金额|货款|款项|金额|钱|"
    r"申请|发起|办理|提交|退款|退钱|全退回来|全退回|全退|退回来|退回|退|回来|就是|就好|就行|即可|一下|"
    r"都|全|为|给|把|对|将|按|的|是|要|吧|啊|呀|哈|了吧){1,80}"
)


# A request to see the card now can explicitly reserve confirmation for the
# customer. Keep all qualifiers that defer the card or the request itself.
_WAIT_FOR_CUSTOMER = re.compile(
    r"(确认卡(?:片)?(?:发给我|发我|给我)|(?:发给我|发我|给我发|给我)(?:一张)?(?:(?:全额|整单|整笔)(?:原路)?退款的?)?确认卡(?:片)?)"
    r"[，,。；;]等我确认[。！!]?$"
)
_LAST_LOOKUP = re.compile(
    r"^(?:最后|刚才|刚刚)查(?:看|过)?的(?:那|这)一?(?:笔|单)(?=(?:请|麻烦|我?要|申请|帮我|给我|办理))"
)


@dataclass(frozen=True)
class WholeRefund:
    amount_cents: int | None


def whole_refund(text: str, order: re.Pattern[str]) -> WholeRefund | None:
    """Admit one imperative; validation of identity and order ownership is separate."""
    if len(text) > 200 or "退" not in text or "§" in text or "¤" in text:
        return None
    clause, orders = order.subn("§", text)
    if orders > 1:
        return None
    amount = _AMOUNT.search(clause)
    cents = None
    if amount:
        cents = int(amount[1]) * 100 + int((amount[2] or "").ljust(2, "0"))
        clause = clause[: amount.start()] + "¤" + clause[amount.end() :]
    clause = re.sub(r"\s+", "", clause)
    # "那笔要全额退款" refers to the last order, not a count of refunds.
    # Require the complete card request and leave resolution to session state.
    if not orders and "确认卡" in clause:
        clause = _LAST_LOOKUP.sub("这笔", clause)
    clause = _WAIT_FOR_CUSTOMER.sub(r"\1", clause)
    if (
        _WHOLE.search(clause)
        and _MONEY.search(clause)
        and _REQUEST.search(clause)
        and _WORDS.fullmatch(clause)
        and not re.search("退(?:款|货|回|钱)?申请(?:的订单|订单)|退款的订单|退款申请书", clause)
    ):
        return WholeRefund(cents)
    return None


_DESTINATION = re.compile(
    r"给(?:别人|其他人|家属|我[爸妈]|爱人)|转到|转至|改到|改付|帐户|新卡|换卡|另外的卡|"
    r"银行卡|收款|尾号|账户|账号|卡号|支付宝|微信|现金|红包|余额|储值|积分|代金|优惠券|"
    r"(?:(?:不|别|非|改|换|另).{0,6}(?:原路|卡|渠道|支付|付款)|(?:支付|付款)的?(?:方式|渠道).{0,6}(?:改|换))|"
    r"(?:退|打|汇|转)(?:回|到|至|给)(?:我)?(?:新|另外|另|他|她|朋友|其他|别人)"
)


# A phrase inside an example or a request to schedule an operation is not
# current consent. Apply this veto both to planning and to final card creation.
_NOT_NOW = re.compile(
    r"(?:等(?:一)?会儿?|晚一(?:些|点)|过[一二两三四五六七八九十几\d]{1,3}(?:分钟|小时|天|周|月)).{0,20}(?:再|发|给|申请|办理|退|取消|确认)|"
    r"(?:收到|等到|待|等)(?:我|本人)(?:的)?(?:同意|许可|授权|确认)(?:通知|回复|消息)?(?:了|之|以)?后|"
    r"确认(?:卡片?|单|页|框)(?:[，,]|请|先|暂时|现在|还){0,3}(?:别|不用|不要|不需要|不必|无需|不发|不出|不生成)|"
    r"(?:不要|不必|无需|不用|不需要|别)(?:帮我|给我|替我)?(?:发送?|生成|出|开)(?:给我|一张)?(?:退款)?确认(?:卡片?|单|页|框)|"
    r"指定.{0,8}(?:时间|日期|[年月号日点时])|预约.{0,8}(?:退款|退货|处理|办理)|"
    r"(?:明早|明晚|明天|后天|今晚|下周|下个?月|个月后|天后|小时后|稍后|晚点|过会儿?|等我).{0,18}(?:再|发|给|退|办|处理|开始|确认)|"
    r"(?:定时|定在|时间|推迟|延至|延后|安排|改到|指定|等到).{0,12}(?:明[天早晚]|下周|下个?月|[点号日时])|"
    r"[一二两三四五六七八九十\d]{1,3}(?:点|分钟后|小时后|号|日)(?:钟|半|后|以后|到了)?再|"
    r"先缓|缓一缓|缓缓|暂缓|缓办|再想|再商量|还没(?:决定|想好|考虑好|点头|同意|确认|个准)|"
    r"没(?:有)?(?:同意|答应|点头|决定|授权|下决心)|先放着|回头再|放一放|没想好|考虑考虑|"
    r"先别发|(?:暂时|先)?别(?:给我|帮我|替我)?(?:发|出|开|做|生成|操作|提交|弄|退|办)|"
    r"照(?:常)?发(?:货)?(?:就|吧|啊|。|$)|(?:决定|我想|我要|还是)(?:保留|留下|留着)(?:它|商品|这件|这单|订单)"
)
_REPORTED = re.compile(
    r"备注|误填|误发|误写|误点|误按|误触|误操作|误识别|输错|打错|语音|录音|识别错|"
    r"几个字|这(?:些|段|句|行)(?:字|文字|话|内容)|输入框|草稿|复制|粘贴|打出|打算.{0,8}以后|差点|险些|例句|"
    r"说着玩|[他她]说|同事|朋友|让[他她]|[他她]让我|心意|建议|推荐我|照着念|引用|演示|翻译|"
    r"作为例子|打个比方|(?<!按)之前说|原话|模板|聊天记录|截图里|给我讲|告诉我|看一下.{0,6}(?:能否|会不会)"
)
# Keep questions about a button and actions assigned to someone else out of
# the write path even when the text contains the literal words "申请退款".
_SELF_SERVICE = re.compile(
    r"(?:我|本人|[他她]|家里人|家人)自己(?:去|来|操作|点|提交|申请|办理|处理|弄)(?!.{0,5}(?:最终|最后|确认|核实|核对))|"
    r"(?:交给|让|由)(?:家里人|家人|对方|本人|[他她]).{0,6}(?:操作|点|提交|申请|办理)|"
    r"(?:不用|不必|不要|无需)(?:你们?|这边|客服)?(?:代为|替我|帮我)?(?:操作|弄|办理|处理|代办)|"
    r"(?:教我|指点|指导我|操作步骤|点哪里|按哪里|怎么点|在哪(?:儿|里)?点|哪个按钮|从哪进|入口在哪)|"
    r"撤[回销].{0,38}(?:退款|退货|售后)|(?:退款|退货|售后)(?:申请|单).{0,8}撤[回销]|"
    r"(?:退款|退货)(?:申请|单)?.{0,10}(?:提交|申请|办理)(?:上|成功|完|好)?了?没"
)
_ADDITIONAL = re.compile(
    r"收货地址|改地址|改收货|换地址|收件人|补发|换货|重新下单|再下(?:一|个|一笔)单|"
    r"几块|几元|会扣|手续费|怎么扣|问完|再决定|扣多少|扣除|试算|估算|能拿到多少|还没决定|考虑一下|"
    r"删(?:除|掉)|重寄|重新寄|撤单|退完再|退款后再|还得|顺手|尾款|另外再|收件地址|改(?:个|一下)?(?:配送|发票|手机号)|"
    r"另(?:一|外).{0,6}(?:卡|收款|支付|余额|人|帐户)|指定.{0,4}(?:卡|渠道|方式|平台)|给(?:他|她|家人|别人)"
)


def non_current_request(text: str) -> bool:
    q = re.sub(r"\s+", "", text)
    if re.match(r"^(?:现在)?不用等(?:明[天早晚]|今晚|下周|稍后)[，,。]", q) and re.search(
        r"现在(?:就|发|帮|给|办|申请)", q
    ):
        q = re.sub(r"^(?:现在)?不用等(?:明[天早晚]|今晚|下周|稍后)[，,。]", "", q)
    now = q
    if _WAIT_FOR_CUSTOMER.search(q):
        # A suffix by itself cannot override scheduled, quoted or mixed requests.
        # Reuse the same order parser as the proposal gate (which imports this module).
        from app.core.task import ORDER

        if whole_refund(text, ORDER) is not None:
            now = _WAIT_FOR_CUSTOMER.sub(r"\1", q)
    return bool(_NOT_NOW.search(now) or _REPORTED.search(q) or _SELF_SERVICE.search(q))


def distinct_destination(text: str) -> bool:
    """Only a complete reference to the original payee is neutral."""
    q = re.sub(
        r"(?:原(?:来)?的?(?:付款|支付)?|当时(?:付款|支付)的)(?:账户|账号)(?![改换变转])", "", text
    )
    return bool(_DESTINATION.search(q))


def conflicting_effect(text: str) -> bool:
    """The current contract supports neither specifying payees nor splitting effects."""
    compact = re.sub(r"\s+", "", text)
    # An explicitly excluded refund alone cannot veto a different, positive
    # cancellation. Leave the denial intact when evaluating the refund itself.
    if "取消" in compact:
        compact = re.sub(
            r"(?:先别|不要|不用|不想|无需|别|不)(?:再)?(?:帮我|给我)?(?:申请|办理)?(?:退钱|退款|退货)(?=$|[，。；！,;!])",
            "",
            compact,
        )
    if "退" in compact and (
        _ADDITIONAL.search(compact) or distinct_destination(compact) or non_current_request(compact)
    ):
        return True
    if "取消" not in compact or "退" not in compact:
        return False
    remaining = re.sub(
        r"(?:先别|不要|不用|不想|无需|别|不)(?:再)?(?:帮我|给我)?(?:申请|办理)?(?:退钱|退款|退货|取消(?:订单)?)",
        "",
        compact,
    )
    return "取消" in remaining and bool(
        re.search(
            "退款|退货|退钱|退回|全退|(?:实付|款项|钱).{0,12}退|退.{0,10}(?:款项|钱|实付)",
            remaining,
        )
    )
