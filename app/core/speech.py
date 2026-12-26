"""Map the speech act to a *proposal*, never to a financial instruction.

Identifying a new operation and withdrawing an earlier, unsubmitted card are
separate intents. Replacing a card requires an explicit new action; dates,
amounts, conditions and IDs stay intact for the authoritative business rules.
"""

from __future__ import annotations

import re

_REF = r"(?:这[笔个]?订单|这单|这笔|那一?单|这笔单|订单号?|本单|该单|这张单|ORD[-_]?\d{3,28}|\d{10,32})"
_OBJECT = re.compile(rf"(?:{_REF})", re.I)
_RESET = re.compile(
    r"^(?:请|先)?(?:让|把|将)?(?:刚才|刚刚|旧|原来|前面|先前|上个|原|上一)(?:的)?"
    r"(?:那|这)?(?:份|个|一份|一项|张|条)?(?:申请|确认卡|操作|申请单|请求|卡片)(?:先|请|就|都)?(?:作废|撤回|撤销|取消|不要了|别办)$"
)
_REPLACE = re.compile(r"改成|改为|换成|重新|改办|改申请|另行|这次只|现在只")
_BLOCK = re.compile(
    r"(?:不(?:会(?:再)?|能(?:再)?|必再?|想再?|需要再?|要再?|用再?|再|准备|打算|计划|同意|打算再|同意再|想让你|让你|希望)|别再?|切勿|无需再?|请勿|没让你|不想让你|并非要|没说要)"
    r"(?>我|帮我|给我|为我|替我|帮忙|帮|代我|再|继续|去|对|给|为|做|发|真的|一张|一份|原路|全额|整单|直接|现在|进行|将|把|这笔|订单|这单|办理|办|发起|操作|申请|提交|的|@|\s){0,12}$"
)
_DESCRIPTIVE = re.compile(
    r"听说|提前了解|只想知道|只想了解|到此为止|待会再说|举例|比如说|示例|假设|模拟|演示|我想了解|有没有|可不可以|该不该|啥条件|可取消|可申请|可退款|"
    r"(?:客服|他说|她说|朋友|页面|短信|假设|曾经|之前|上回|当时|刚才|刚刚|昨天|本来|已经|正在)[^，；,;。]{0,12}(?:帮忙|帮我|申请|办理|提交|做|发起|取消|退款|退货)"
    r"|(?:退款|退货|取消)(?:申请)?(?:了|过(?!去)|失败|成功|没成功|历史|原因是什么|以后|会不会|要不要|的流程|的条件|的规则|需要什么)"
    r"|[「『“‘\"].{0,50}(?:退款|取消|退货|退钱).{0,18}[」』”’\"]"
)
# Normalize only entity-shaped slots. Never strip other free text:
# a negative, conditional or partial qualifier must remain observable.
_APPLY = re.compile(
    r"(?:^|[，,；;。！!\s]|(?<![没不别])请|麻烦|劳驾|劳烦|我要|我需要|(?:一单|一笔@)要|(?:那笔|这笔|这单|这笔订单|那单|@)要|我想|帮我|给我|替我|为我|帮忙|请你|"
    r"直接|马上|现在|重新|再次|改办|改成|改为|换成|代我|就|只|申请|办理|发起|提交)"
    r"(?>请|您|你|帮忙|帮我|给我|替我|为我|给|对|针对|将|把|就|先|直接|做|办理|办|发起|申请|提交|"
    r"一个|一笔|一次|一张|一份|全部|全单|整单|整个|全额|原路|部分|正式|的|@|\s){0,15}$"
)


def replacement(text: str) -> str:
    """Remove only a separately scoped cancellation of an *old card*."""
    if not _REPLACE.search(text):
        return text
    parts = re.split(r"[，,；;。！!]", text)
    keep = [part for part in parts if not _RESET.fullmatch(part.strip())]
    if len(keep) == len(parts):
        return text
    fresh = "，".join(keep).strip("， ")
    return fresh if re.search("退款|取消订单|退货", fresh) else text


def denied(text: str, term: str) -> bool:
    normalized = _OBJECT.sub("@", text)
    return any(_BLOCK.search(normalized[: m.start()][-70:]) for m in re.finditer(term, normalized))


def explicit_request(text: str, term: str) -> bool:
    # Check only historical clauses that name this operation. In a two-way
    # branch "未发货就取消，已经发货就查物流" the latter describes a read.
    relevant = "，".join(
        clause for clause in re.split("[，,；;。]", text) if re.search(term, clause)
    )
    if re.search('听说|举例|比如说|示例|假设|模拟|演示|[「『“‘"]', text):
        return False
    if _DESCRIPTIVE.search(relevant) and not (
        re.search(r"(?:现在|这次|重新|改为|换成)(?:请|帮我|申请|办理|给我|做)", text)
        and not re.search(r"听说|假设|举例|模拟|演示|说|[“「]", text)
    ):
        return False
    normalized = _OBJECT.sub("@", text)
    return any(_APPLY.search(normalized[: m.start()][-80:]) for m in re.finditer(term, normalized))
