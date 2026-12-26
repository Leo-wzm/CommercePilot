"""A narrow grammar for explicitly public questions with incidental order references.

An unmatched clause leaves the entire turn to the usual account, clarification
and transaction rules. This parser cannot grant an order lookup or an action.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.core.task import orders_in

_SLOT = "¤"
_NUMBER = re.compile(r"(?<![A-Za-z0-9_-])(?:ORD[-_]?\d{3,28}|\d{10,32})(?![A-Za-z0-9_-])", re.I)
_LABEL = r"(?:订单(?:号码|编号|号)?|单号)(?:为|是)?[:：#]?"
_ONE = rf"(?:{_LABEL})?{_SLOT}"
_ID = rf"{_ONE}(?:(?:和|与|、|及){_ONE})*"
_OBJECT = rf"(?:(?:我的|这笔|那个|那笔|这张|这个|该|本)?(?:{_ID}|订单)|(?:这|那|该|本)单(?:{_ID})?)(?:的?(?:状态|详情|信息|记录|进度|物流))?"
_DENY = (
    r"(?:请|先)?(?:先别|别|请勿|不需要|不需|不用|不必|不要|无需|不)"
    r"(?:再|替我|帮我|给我)?(?:查询|查看|查|核对|核实|调取|读取|看)"
)
_NO_LOOKUP = re.compile(rf"{_DENY}{_OBJECT}")
_NO_LOOKUP_AFTER = re.compile(rf"{_OBJECT}{_DENY}")
_EXAMPLE = re.compile(r"(?:只|仅)?(?:是|作为|作|当作|做)?(?:示例|例子|举例|参考)")
_ORDER_NOTE = re.compile(rf"(?:这是|这里是)?(?:[（(【])?{_ID}(?:[）)】])?的?")
_ONLY = re.compile(
    r"(?:我)?(?:只|仅|就)(?:是|想|想要|需要)?(?:问|咨询|了解|知道|看看|看)(?:一下|下)?"
)
_GENERAL = re.compile("一般|通用|通常|常规|公共|普遍")
_POLICY = re.compile(
    "规则|政策|条款|规定|标准|条件|要求|门槛|流程|限制|期限|时限|多久|几天|什么时候|怎么|如何"
)
_TOPIC = (
    r"无理由退货|退货|退款|退换货|换货|售后|发票|保修|质保|维修|运费险|运费|邮费|手续费|"
    r"配送|发货|签收|优惠券|促销|积分|会员|价保|保价|支付方式|分期"
)
_HAS_TOPIC = re.compile(_TOPIC)
# A standalone category question is not a statement about a customer's open return.
# Full matching excludes order references, corrections and additional instructions.
_RETURN_CATEGORY = re.compile(
    r"(?:(?:请问|我?想(?:问|咨询|了解|知道)(?:一下)?)[,，]?)?"
    r"(?:(?:一般来说|一般情况下|通常)[，,]?)?"
    r"(?:普通|一般|定制|数码|生鲜|服装|食品|家电|电子)(?:商品|产品|品)?"
    r"(?:出现|存在|发生|有|没有|已(?:经)?|未)?(?:拆封|开封|使用|用过|破损|损坏|坏了|印错|质量问题)"
    r"(?:过)?(?:了|后|之后)?(?:的话)?[，,]?(?:还)?"
    r"(?:能不能|能否|能|可不可以|可以|是否可以|(?:应该|该)?怎么|如何)"
    r"(?:申请)?(?:七天|7天)?(?:无理由)?退货?(?:吗|呢)?[？?。]?"
)
# Only the named public noun phrases and question words may survive. A
# positive lookup, a correction, a personal predicate or another request
# cannot be made public by deleting a denial or an order number.
_PUBLIC = re.compile(
    rf"(?>(?:{_TOPIC}|{_GENERAL.pattern}|{_POLICY.pattern}|"
    r"服装|服饰|衣服|鞋服|食品|生鲜|家电|电子产品|数码|普通|定制|商品|产品|跨境|预售|纸质|电子|"
    r"七天|7天|七日|7日|无理由|店铺|店里|平台|商城|商家|全店|"
    r"到账|申请流程|申请条件|办理流程|需要|哪些|什么|谁|承担|多少|时间|"
    r"关于|可以|能|请问|的|为|是否允许|是|吗|呢|呀|啊|和|以及|及|与|或者|"
    r"[，,。？?；;！!、]))+"
)


@dataclass(frozen=True)
class PublicQuestion:
    text: str
    reply: str | None = None


def public_question(query: str) -> PublicQuestion | None:
    """Ignore recognized examples only when the whole request is public."""
    if len(query) > 512 or _SLOT in query:
        return None
    if _RETURN_CATEGORY.fullmatch(re.sub(r"\s+", "", query)):
        return PublicQuestion(query.strip())
    if not _POLICY.search(query):
        return None
    ids = set(orders_in(query))
    text = _NUMBER.sub(lambda m: _SLOT if m[0].upper() in ids else m[0], query)
    text = re.sub(r"\s+", "", text)
    text, denials = _NO_LOOKUP.subn("，", text)
    text, trailing = _NO_LOOKUP_AFTER.subn("，", text)
    denials += trailing
    if not ids and not denials:
        return None
    text, examples = _EXAMPLE.subn("", text)
    # An order-bound predicate or a second, independent order may still
    # require owner verification, even when a general policy is also asked.
    if not examples and (
        len(ids) > 1 or re.search(rf"{_SLOT}(?:能|可以|怎么|如何|退(?:货|款)吗)", text)
    ):
        return None
    text = _ORDER_NOTE.sub("", text)
    text, only = _ONLY.subn("", text)
    if not (only or examples or denials) or not (denials or examples or _GENERAL.search(text)):
        return None
    if not _PUBLIC.fullmatch(text):
        return None
    # Do not absorb a second standalone command as a policy noun.
    if re.search(r"(?:[，,。；;！!？?]|^)(?:退货|退款|换货|发货|维修)(?:[，,。；;！!？?]|$)", text):
        return None
    question = re.sub(r"[，,。；;！!、]+", "，", text).strip("，").removeprefix("关于").lstrip("，")
    if not _HAS_TOPIC.search(question):
        return PublicQuestion(
            question, "您想了解哪方面的一般规则？例如退货、退款或发票。无需提供订单号。"
        )
    return PublicQuestion(question)
