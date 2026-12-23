"""Turn-local interpretation. Prior focus can resolve a reference, never authorize a write."""

import re
from dataclasses import asdict, dataclass
from typing import Any

ORDER = re.compile(r"(?<![a-zA-Z0-9_-])(?:ORD[-_]?\d{3,28}|\d{12,32})(?![a-zA-Z0-9_-])", re.I)
SKU = re.compile(r"(?<![a-zA-Z0-9])SKU-[A-Z0-9_-]+", re.I)
WRITES = {
    "cancel": "cancel_order",
    "refund": "create_refund_request",
    "return": "create_return_request",
}
TERMS = {
    "cancel": "取消",
    "refund": "退款|退钱",
    "return": "退货|帮我退(?!款|钱)|申请退(?!款)|退回|能退吗|能不能退(?!款|钱)|可以退吗",
}
NEG = r"(?:不需要|不想|先别|不要|不用|不必|禁止|别|不准|暂不|不再|不许|拒绝|不能|请勿|无需|不)(?:再|替我|帮我|给我|直接|办理|申请|做|提交|整单|全额|去|\s)*"
QUESTION = r"能否|能不能|可以|能退吗|能取消|怎么|如何|是否|可否|想问|咨询|什么|[吗么？?]|政策|规则|条件|后果|只查|只问|仅查|先查|何时|什么时候|退货地址|退款流程|退货流程|退货运费|退货期限|几天"
PROGRESS = r"退款.{0,8}(?:进度|状态|到哪|到账|多久|记录|结果|单号)|查.{0,5}退款"
HANDOFF = r"转人工|找人工|人工客服|人工处理|盗用|接人工|转接人工|人工审核|值班经理|盗刷|被盗|非本人|投诉.{0,8}(?:未解决|没解决|未闭环)"
CONDITIONAL = r"如果|要是|假如|若|否则|的话|前提|除非|才取消|没发货就|未发货就"


@dataclass(frozen=True)
class Goal:
    kind: str
    mode: str = "read"
    when: str = "always"


def orders_in(text: str) -> list[str]:
    return list(dict.fromkeys(x.upper() for x in ORDER.findall(text)))


def goals_for(text: str) -> list[Goal]:
    text = re.sub(r"\s+", " ", text.strip())
    goals = []
    if re.search(
        "撤回确认|撤销确认|撤销申请|撤回卡片|取消操作|撤回操作|取消刚才", text
    ) and not re.search(QUESTION + "|" + NEG + "(?:撤回|撤销|取消)", text):
        return [Goal("revoke")]
    if re.search(HANDOFF, text) and not re.search(
        NEG
        + r"(?:转|找|转接|接)?人工|人工.{0,8}(?:几点|时间|上班|营业|在线吗)|(?:怎么|如何|能否|能|可以)转人工|转人工.{0,10}[吗？?]",
        text,
    ):
        goals.append(Goal("handoff"))
    # Withdrawing an after-sale request must never cancel the underlying order.
    if re.search(
        r"(?:取消|撤回|撤销|终止)(?:我的|该|这笔|刚才的)?(?:退款|退货|售后)|(?:退款|退货|售后)(?:申请|单).{0,6}(?:取消|撤销|撤回)",
        text,
    ):
        return [*goals, Goal("withdraw_after_sale")]
    if re.search(
        r"退货(?:申请|单)?.{0,6}(?:进度|状态|到哪一步|审核到哪|记录|结果|单号)|查.{0,4}退货单", text
    ):
        return [*goals, Goal("return_status")]
    for kind, term in TERMS.items():
        if not re.search(term, text):
            continue
        if re.search(NEG + f"(?:{term})", re.sub("能不能|可不可以", "能否", text)) or re.search(
            f"(?:{term})" + r"(?:先)?(?:算了|不要了|不办了)", text
        ):
            goals.append(Goal(kind, "excluded"))
            continue
        if kind == "refund" and re.search(PROGRESS, text):
            goals.append(Goal("refund_status"))
            continue
        mode = "consult"
        if not re.search(
            QUESTION + "|取消后|取消了|退货后|退款后|已取消|不确定|想了解|能否|想知道|假设", text
        ) and re.search(
            r"(帮我|给我|我要|请|我想|提交|办理|申请|替我|直接|就|^|，|,|\s)\s*(?:将|把)?(?:这[笔个]?订单|这单|订单|整单|全额|部分|ORD[-_]?\d+|\s)*(?:"
            + term
            + ")",
            text,
            re.I,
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
        re.search("物流|到哪|快递|运单", text)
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
    if any(g.mode == "excluded" for g in goals) and re.search(
        "查.{0,5}(?:发货|订单)|发货状态|何时发货|是否发货|什么时候发货", text
    ):
        goals.append(Goal("order"))
    if not goals and (orders_in(text) or re.search("这单|查订单|发货", text)):
        goals.append(Goal("order"))
    return goals


def permits(text: str, tool: str) -> bool:
    return not re.search(CONDITIONAL, text) and any(
        g.mode == "apply" and WRITES.get(g.kind) == tool for g in goals_for(text)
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
            "verified",
            "stage",
            "missing",
        )
        if k in previous
    }
    if not ids and re.search(r"(?i)(?<![A-Z])ORD[-_]?\d+", query):
        return {"source": "none"}, query, "请核对完整订单号。"
    if ids:
        if len(ids) != 1 or ids[0] != task.get("active_order_id"):
            task.clear()
        task.update(active_order_id=ids[0] if len(ids) == 1 else None, order_candidates=ids)
    if sku:
        task["active_sku"] = sku[0] if len(sku) == 1 else None
    task.update(goals=[asdict(g) for g in goals], source="explicit" if ids else "none")
    ref = bool(re.search("这单|该订单|这个订单|那个订单|那单|这笔订单", query))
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
