"""Independent, public operational facts alongside a private order workflow.

Only complete clauses about local, read-only store properties may be separated.
Credentials, order identifiers and user text never become public tool arguments.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.agents.state import AgentState
from app.core.request_intent import scope_turn
from app.core.task import CONDITIONAL, SKU, orders_in, uncertain_order
from app.memory.directives import memory_directive
from app.schemas.chat import ChatResponse
from app.services.public_schedule import SOURCES, Mode, PublicBatch, collect
from app.tools.registry import ToolRegistry

# Split only at explicit topic boundaries. Keep a question mark on the
# preceding clause: "能取消吗？" remains a question after decomposition.
_BOUNDARY = re.compile(
    r"(?<=[？?。！!；;，,\n])|(?=顺便|顺带|然后(?:再)?问|另外|再(?:问|说下|说一下|告诉我|查(?:下|一下))|同时问)"
    r"|(?<=\s)(?=(?:客服|人工客服|仓库)(?:周[日六末一二三四五]|几点|什么时候|截单|今天|工作日|在线))"
    r"|(?<=[状态额钱货流号步单递费班间吗迹])(?:和|以及|还有|跟)(?=(?:周[六日末]|平日|工作日|人工|在线|售后|客服|仓库|当天|当日|夜间|晚上))"
)
_PRIVATE = re.compile(
    r"我的|我这|这单|这笔|该单|本单|刚才那|订单号|ORD[\s\-_\d]|退款进度|退款状态|到账|退款单|"
    r"提交|申请|处理我的|取消|撤销|撤回|退货|转接|接通|找人工|盗用|盗刷|非本人|投诉|"
    r"不办|否认|暂缓|算了|不要了|停下|等一下|不办了|不要(?:动|处理|继续|办|操作)|先别(?:办|提交|处理|动)|条件|改为|更正|换单|忘掉|忘记|清空|清除|隐私|保修|维修|送达|物流|快递|运费|发票|发货了|预售|预约|假期|春节|节假|延长|换货|促销|积分|满减|免邮|优惠|规则|费用|商品|库存|推荐|电话|热线|转人工|查单|下单后多久",
    re.I,
)
_NO_ASK = re.compile(
    r"(?:不是问|不用|先别|不要|别|不想|无需|不必|不需要|不用再)(?:告诉我|提|说|看|管|查|回答|问|核对|了解|知道|再|帮我|给我|提供|理会|想知道|说下|[一上下])*.{0,2}(?:人工|客服|营业|上班|仓库|截单|夜间|晚上|周[末六日])"
)
_NO_AFTER = re.compile(
    r"(?:已经知道|我知道|不用|别|无需|不必|不需要|不要|先不|不想)(?:再|去|帮我|给我|跟我|告诉我|查|管|问|看|核实|提|考虑|说|讲|了解|知道|了|啦|吧)*[\s。?？！!，,;；]*$"
)
_HOURS = re.compile(r"人工(?:客服|坐席|座席|服务)?|客服|坐席|座席|店铺|店里|门店|营业")
_TIME = re.compile(
    r"上班|下班|营业|开门|关门|开始接待|几点|啥时候|什么时候|工作时间|服务时间|服务时段|客服时间|值班|(?:早上|晚上|下午|中午|周[一二三四五六日末])[^，,。？?]{0,12}(?:[0-9一二三四五六七八九十] *点|\d:\d{2})|在线吗|在线时间|在线时段|最晚到|工作时段|休息时间|几点钟"
)
_WARE = re.compile(
    r"截单|仓库.{0,12}(?:截止|停止接|接单|几点|最晚|截点)|"
    r"(?:今天|当天|当日|今日|同一天|几点|最晚|截止).{0,24}(?:发货|发出|出库|发走)|"
    r"(?:发货|发出|出库|发走).{0,15}(?:截止|最晚|几点|截单)|"
    r"(?:今天|今日|当天|当日).{0,4}发(?:出|走|货)?(?:得|需要|必须|要|最晚)?.{0,3}(?:几点|什么时候).{0,8}(?:付|下单)"
)
_NIGHT = re.compile(r"夜间|夜里|晚上|半夜|深夜|凌晨|晚间|夜晚|夜班")
_REVIEW = re.compile(r"审|受理|处理")
_GAP = re.compile(
    r"^(?>(?:还有|还|以及|顺便|顺带|跟|和|也|另外|另|再|同时|接着|我|有|请|想|问|下|告诉|麻烦|查|一|好|您|你|帮|看|就|了|只|还有|能|否|谢谢)|[\s，。；,;！？?!])*$"
)
_CLOCK = r"(?:[01]\d|2[0-3]):[0-5]\d"
_INTERVAL = re.compile(rf"({_CLOCK})-({_CLOCK}|24:00)")


@dataclass(frozen=True)
class Split:
    private: str
    facts: tuple[str, ...]
    # A user may explicitly exclude public queries.
    matched: bool = False
    reply: str | None = None
    policy_only: bool = False
    excluded_writes: tuple[str, ...] = ()


def for_turn(query: str, *, enabled: bool, previous: dict) -> Split:
    """Resolve explicit opt-outs before any private or public reads."""
    if memory_directive(query):
        # Memory handling keeps its own semantics. An independent opening-hours
        # question can still be separated without narrowing the private part.
        return split(query) if enabled else Split(query, ())
    intent = scope_turn(query, pending=previous.get("stage") == "pending")
    if intent.reply is not None:
        return Split(intent.text, (), True, reply=intent.reply, policy_only=intent.policy_only)
    plan = split(intent.text) if enabled else Split(intent.text, ())
    if intent.policy_only or intent.text != query:
        return Split(
            plan.private,
            plan.facts,
            True,
            policy_only=bool(plan.private and intent.policy_only),
            excluded_writes=intent.excluded_writes,
        )
    return plan


_DENY_ONLY = re.compile(
    r"(?:我|先)?(?:别|无需|不用|不要|不是要|不打算|不想|不需要|不是请你|不必|无须)"
    r"(?:(?:帮我|给我|替我|麻烦|请你)?(?:转接?|找|联系|接通|转给)?人工(?:客服|坐席|座席)?"
    r"|(?:查|看|查询)(?>我的|我|这笔|这单|这|该|订单|的)*(?:快递|物流|状态))"
    r"(?:了|啦|吧)?"
)
# A complete statement of availability is context for the hours question.
# Requests for a callback, account changes, or a conditional action cannot match.
_CUSTOMER_AVAILABILITY = re.compile(
    r"(?:要是|如果|假如)?我?(?:只有|只能|一般|通常)?(?:早上|白天|上午|中午|下午|晚上|夜里|夜间|半夜|深夜|凌晨|周末|工作日)"
    r"(?:才|才会)?(?:有空|有时间|方便)(?:来|过来)?(?:咨询|问|联系)(?:一下|下)?"
)
# Only absorb a modifier when the answer already has the matching live read.
_HOUR_MOD = re.compile(
    r"(?>(?:请|问|我|只|再|就|先|一下|说|看看|想|了解|你们|实际|知道|究竟|到底|告诉|下班|下|只想|麻烦|是|那么|那|几点|上下?班|接待|开始|结束|呢|啊)|\s)*"
)
_SHIP_MOD = re.compile(
    r"(?>请|想|先|问|说|下午|一下|下|告诉我|最晚|付款|支付|的|规则|我|准备|预计|打算|今天|明天|当天|上午|中午|晚上|早上|才|就|半|点|分|[:\d一二三四五六七八九十]|\s)*"
)


def _supplement(left: list[str], selected: list[str]) -> str:
    retained = []
    for clause in left:
        short = clause.strip(" ,，、;；。?？!！")
        if _DENY_ONLY.fullmatch(short):
            continue
        if "hours" in selected and (
            _HOUR_MOD.fullmatch(short)
            or (len(left) == 1 and _CUSTOMER_AVAILABILITY.fullmatch(short))
        ):
            continue
        if "cutoff" in selected and _SHIP_MOD.fullmatch(short) and re.search("付|点|规则", short):
            continue
        retained.append(clause)
    return "".join(retained).strip(" ,，、;；。")


def split(query: str) -> Split:
    if len(query) > 512 or not re.search(
        r"客服|人工|营业|上班|下班|坐席|座席|夜|晚|仓库|截单|发货|发出|出库|发走|发得|凌晨", query
    ):
        return Split(query, ())
    left = []
    selected = []
    matched = False
    # One warehouse question often spans two clauses (purpose, then payment).
    # Only join an adjacent, short time question with no private object.
    parts = _BOUNDARY.split(query)
    for pos, clause in enumerate(parts):
        if (
            pos + 1 < len(parts)
            and _WARE.search(clause)
            and re.fullmatch(
                r"\s*(?:今天|当天|今日|当日)?(?:付款|支付|下单)?.{0,6}(?:几点|什么时候).{0,5}(?:付(?:款)?|下单|之前|前)?[？?。！!；;，,\s]*",
                parts[pos + 1],
            )
            and not re.search("客服|人工|仓库|[a-zA-Z0-9]", parts[pos + 1])
            and not _PRIVATE.search(parts[pos + 1])
        ):
            clause += parts[pos + 1]
            parts[pos + 1] = ""
        if not clause.strip():
            continue
        hours = bool(
            _HOURS.search(clause)
            and _TIME.search(clause)
            and not re.search(
                "排队|回电|回呼|工单|规则|政策|如何转|怎么转|退货|退款进度|退款状态|发票|收费",
                clause,
            )
        )
        night = bool("退款" in clause and _NIGHT.search(clause) and _REVIEW.search(clause))
        warehouse = bool(
            _WARE.search(clause)
            and not re.search(
                "送到|多久|延迟|延误|没发货|还未发|查发货|已发|催发货|为什么|何时发货", clause
            )
        )
        check = (
            clause.replace("退款申请", "退款")
            if night and re.search("审核退款申请|审理退款申请|退款申请.{0,8}(?:审|处理)", clause)
            else clause
        )
        if re.search(
            "之前|上次|昨天|提过|说过|告诉我说|你说|客服说|承诺过|曾经", clause
        ) and not re.search("吗|几点|怎么|[？?]", clause):
            warehouse = False
        if hours:
            check = re.sub(r"(?<=几点)(?:可以|能)?(?:找|接|转接|转)人工", "", check)
        if (hours or night or warehouse) and not (
            _PRIVATE.search(check)
            or orders_in(clause)
            or uncertain_order(clause)
            or SKU.search(clause)
            or re.search(
                r"如果|只要|除非|才(?:能|可以)?取消|否则|(?:请|给我|帮我|马上|立刻|要求|要)转人工",
                clause,
            )
            or (not warehouse and "订单" in clause)
        ):
            matched = True
            if not _NO_ASK.search(clause) and not _NO_AFTER.search(clause):
                if hours:
                    selected.append("hours")
                if night:
                    selected.append("night")
                if warehouse:
                    selected.append("cutoff")
            continue
        left.append(clause)
    if not matched:
        return Split(query, ())
    residual = _supplement(left, selected) if selected else "".join(left).strip(" ,，、;；。")
    # A leading connective starts a new topic. "另外一件" still constrains scope.
    residual = re.sub(
        r"^(?:另外|顺便|顺带|还有)(?=(?:请|帮我|给我|我要|我想|查询|麻烦|取消订单|查一下))",
        "",
        residual,
    )
    if _GAP.fullmatch(residual):
        residual = ""
    if orders_in(query) != orders_in(residual) or (
        uncertain_order(query) and not uncertain_order(residual)
    ):
        return Split(query, ())
    return Split(residual, tuple(dict.fromkeys(selected)), True)


def conditional(query: str) -> bool:
    return bool(
        re.search(CONDITIONAL, query)
        or re.search(
            "还(?:不|未|没).{0,9}(?:才|再)|才(?:考虑|帮我|给我|替我|申请|退|取消)|等.{0,6}(?:营业|工作日|客服|上班|开门)|到时候|再决定|再办|没赶上|赶得上|除非|过了(?:这个点|截单)|还有机会就|能当天发就",
            query,
        )
    )


def _interval(v: object) -> str:
    match = _INTERVAL.fullmatch(v) if isinstance(v, str) else None
    if not match or match[1] >= match[2]:
        raise ValueError("unverified operating hours")
    return match[0]


def render(key: str, data: dict) -> str:
    if key == "hours":
        return f"客服工作日 {_interval(data['weekday'])}，周末 {_interval(data['weekend'])}。"
    if key == "night":
        flag = data["night_refund_review"]
        if type(flag) is not bool:
            raise ValueError("unverified review schedule")
        return "夜间可以审核退款，不代表已经审批通过。" if flag else "夜间不审核退款。"
    when = data["cutoff"]
    threshold = data["same_day_if_paid_before"]
    if (
        not isinstance(when, str)
        or not re.fullmatch(_CLOCK, when)
        or not isinstance(threshold, str)
        or not re.fullmatch(_CLOCK, threshold)
    ):
        raise ValueError("unverified warehouse cutoff")
    return f"仓库截单时间为 {when}。在 {threshold} 前付款才有机会当天发货，不保证当天发出。"


async def prepare(
    state: AgentState,
    reply: ChatResponse,
    registry: ToolRegistry,
    limit: int,
    *,
    mode: Mode,
    timeout_seconds: float,
) -> PublicBatch | None:
    """Finish public work before entering the persistence transaction."""
    if (
        mode == "legacy"
        or not state.get("operational_facts")
        or reply.refused
        or state.get("confirm_action_id")
    ):
        return None
    return await collect(state, reply, registry, limit, mode=mode, timeout_seconds=timeout_seconds)


async def append(
    state: AgentState,
    reply: ChatResponse,
    registry: ToolRegistry,
    limit: int,
    *,
    batch: PublicBatch | None = None,
) -> dict:
    """Merge only after private verification. Only the legacy path does I/O here."""
    facts = state.get("operational_facts", ())
    event: dict = {"stage": "public_reads", "facts": list(facts)}
    if not facts or reply.refused or state.get("confirm_action_id"):
        return event
    if batch is None:
        batch = await collect(state, reply, registry, limit, mode="legacy", timeout_seconds=None)
    event.update(
        mode=batch.mode,
        latency_ms=batch.latency_ms,
        private_reserve=batch.private_reserve,
        tools=[],
    )
    for name, read in batch.reads.items():
        if read.result is not None:
            state.setdefault("tool_results", []).append(read.result)
        data = read.result.output if read.result is not None and read.status == "ok" else {}
        audit = {"name": name, "status": read.status, "latency_ms": read.latency_ms}
        event["tools"].append(audit)
        for key in SOURCES[name]:
            if key not in facts:
                continue
            try:
                text = render(key, data)
                status = "completed"
            except (KeyError, ValueError, TypeError):
                label = {
                    "night": "夜间退款审核安排",
                    "hours": "客服工作时间",
                    "cutoff": "仓库截单时间",
                }[key]
                text = f"暂时无法核实{label}，请稍后重试。"
                status = "incomplete"
                if read.status == "ok":
                    audit["status"] = "unverified"
            reply.answer = (reply.answer + "\n" + text).strip()
            reply.outcomes.append(
                {
                    "goal": key,
                    "source": name,
                    "status": status,
                    "detail": text,
                    "next": None if status == "completed" else "retry",
                    "checked_at": read.checked_at,
                }
            )
    return event
