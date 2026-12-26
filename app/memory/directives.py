"""Distinguish an instruction about working memory from lost information.

This switch only affects the current session. It cannot delete a transaction,
withdraw an application, cancel an order or erase a stored conversation.
"""

from __future__ import annotations

import re
from typing import Literal

Directive = Literal["reset", "keep", "explain", "missing", "attribute"]
_SPLIT = re.compile(r"[，,。；;！!\n]|(?<=[?？])")
_TARGET = re.compile(
    r"订单|单号|[这那上]一?(?:笔|个|张)?单|(?:老|旧|原来那|刚才那)单|"
    r"售后(?:单|记录|信息)|退货(?:单号|信息)|上下文|记录|历史|对话|会话|聊天|记忆|"
    r"(?:刚才|之前|上面|前面|刚刚|先前|此前|上次)(?:聊过|讲过|提过|说过|说|提|讲|聊)?(?:的|内容|信息)|"
    r"个人信息|联系信息|刚说的|前文"
)
_DROP = re.compile(
    r"清空|清掉|清除|重置|遗忘|忘掉|忘一下|忘记(?!了?(?:付|交|领|用|还|填|签|取|退|寄|密码|提交|发货|下单))|忘了(?:吧|它)|删除(?:之前|刚才|以前)?(?:的)?(?:记忆|聊天记录|会话记录|上下文)"
)
_NO_USE = re.compile(
    r"(?:别|勿|不用|不要|不必|无需|禁止|不(?=再))(?:再|继续|去|接着)?(?:记得|记住|保留|沿用|使用|再用|关联|参考|参照|提起|提及|提(?!交|供|醒|取)|记|用(?!再|于))"
)
_KEEP = re.compile(
    r"(?:别|勿|不用|不要|不许|不想|不必|无需|不会|不需要|禁止|不准)(?:再|把|将|帮我|给我|替我)?[^，。！？；]{0,14}?(?:清空|清掉|清除|重置|遗忘|忘掉|忘记|忘了|删除)"
)
_ASK = re.compile(
    r"如果|假如|假设|万一|要是|假定|比如|假使|例如|能不能|怎么|如何|是否|会不|会有|影响|能否|[吗么？?]|[“「『]"
)
_LOST = re.compile(
    r"(?:我|自己)(?:刚才|刚|已经|不小心|好像|可能|给|又|确实|也|还|把|真的|有点|一时|记不住){0,4}(?:忘记|忘了|忘掉|记不得|记不清|不记得|想不起)|(?:订单号|单号).{0,6}(?:忘记了|忘了|不记得了|记不清)|(?:我|自己)把.{0,14}(?:订单号|单号).{0,3}忘"
)
_POLITE = re.compile(r"请|劳烦|劳驾|麻烦|帮我|替我|给我|你把|请你|请将|忘了吧")


_ATTRIBUTE = re.compile(
    r"地址|支付方式|付款方式|优惠券|折扣券|运费券|银行卡|备注|收件人|手机号|取件码|收货人"
)
_FRAGMENT = re.compile(
    r"^(?:(?:请|请你|你|帮我|麻烦|劳烦|劳驾|给我|先|直接|现在|全部|统统|一下|把它|就|也)\s*){0,7}(?:遗忘|忘记|忘掉|清空|清除|清掉|别再用|不要再用|先别忘|重置)(?:一下|吧|它|了|哦|哈|啦)*$"
)


# A chat message can end local references. It cannot authenticate another account.
_ACCOUNT_CHANGE = re.compile(
    r"^(?>你好|您好|请你|请|劳烦|麻烦|帮我|给我|我要|我想|我|已经|刚才|刚刚|刚|现在|已|直接|先){0,8}"
    r"(?:登出|退出(?:了)?(?:登录|登陆|账号|账户)|注销(?:了)?(?:账号|账户)|"
    r"(?:切换|更换|换)(?:了|到|成|个|了个|一个|另一个|到另一个|了另一个)?(?:新)?(?:用户|账号|账户))"
    r"(?:了|吧|一下|啦|哦|哈)*"
    r"(?=$|[。！!；;，,\n]|(?:再|然后|帮我|请|查|看看|看下|别再))"
)
_ORDER_OBJECT = r"(?:订单号?|单号|(?:之前|刚才|上次|先前|[这那上旧])的?一?(?:笔|个|张)?单)"
_DIRECT_REFERENCE = re.compile(
    r"(?:参考|参照|沿用|关联|提起|提及|记住|记得|保留|再用|使用)"
    r"(?:刚才|之前|前面|上次|先前|此前|我|的|那|这|一|笔|旧|原来|这个|那个){0,10}" + _ORDER_OBJECT
)
_BOTH = re.compile(
    _ORDER_OBJECT + r"(?:和|与|及|以及|还有|连同|、)(?:我的)?(?:" + _ATTRIBUTE.pattern + r")"
    r"|(?:" + _ATTRIBUTE.pattern + r")(?:和|与|及|以及|还有|连同|、)(?:我的)?" + _ORDER_OBJECT
)
_RETRACT_RESET = re.compile(
    r"^(?:我)?(?:还是|先|暂时)?(?:算了|不用了|不清了|别清了|先不清了|当我没说)[吧啦了]*$"
)


def account_transition(text: str) -> bool:
    """Require a direct request or a reported change, never an account how-to."""
    normalized = re.sub(r"[ \t　]+", "", text.strip())
    match = _ACCOUNT_CHANGE.match(normalized)
    if not match:
        return False
    tail = normalized[match.end() :].lstrip("，,；;。！!\n")
    return not re.match(
        r"(?:会|能否|有(?:什么|哪些)|是否|怎么|如何|需不需要|需要|要不要|要什么|可以吗|怎么办|有什么|"
        r"是(?:什么|否)|还是算了|先别|不要(?:再)?(?:换|切换|退出))",
        tail,
    )


def memory_directive(text: str) -> Directive | None:
    """One explicit request suffices. A question or negated command never resets."""
    if account_transition(text):
        return "reset"
    fallback: Directive | None = None
    parts = _SPLIT.split(re.sub(r"[ \t　]+", "", text))
    for i, part in enumerate(parts):
        # An elliptic command can follow a topicalized object separated by
        # a comma. Never import arbitrary nouns or actions from another turn.
        if i and _FRAGMENT.fullmatch(part) and len(parts[i - 1]) <= 32:
            part = parts[i - 1] + part
        target = _TARGET.search(part)
        if not target and not _ATTRIBUTE.search(part):
            continue
        if _KEEP.search(part):
            fallback = "keep"
            continue
        if _LOST.search(part) and not _POLITE.search(part) and re.search("订单号|单号|编号", part):
            fallback = "missing"
            continue
        action = _DROP.search(part) or _NO_USE.search(part)
        if not action:
            continue
        if (
            (
                _ATTRIBUTE.search(part)
                or (
                    i
                    and _ATTRIBUTE.search(parts[i - 1])
                    and not re.search("订单|单号|[这那]单|售后", part)
                )
            )
            and not _BOTH.search(part)
            and not re.search(r"上下文|会话|聊天|全部历史|对话记录|指代", part)
        ):
            fallback = "attribute"
            continue
        if (
            _NO_USE.search(part)
            and not _DIRECT_REFERENCE.search(part)
            and re.search(
                r"付[款钱]|支付|券|积分|退款|退货(?!单号|信息)|取消|转人工|提醒|改地址|代码|密码|库存|会员|优惠",
                part,
            )
        ):
            continue
        if (
            len(part) > 140
            or _ASK.search(part)
            or (i and re.search(r"假如|假设|如果|比如|举例", parts[i - 1]))
            or re.search(r"原话|收到.{0,4}(?:消息|通知)|有人说|看到.{0,4}提示", part)
        ):
            fallback = "explain"
            continue
        if re.search("清除订单记录|删除订单|无法|不能", part):
            fallback = "explain"
            continue
        # A correction later in this message can withdraw an earlier command.
        if any(_RETRACT_RESET.fullmatch(p) or _KEEP.search(p) for p in parts[i + 1 :]):
            return "keep"
        return "reset"
    return fallback
