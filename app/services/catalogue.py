"""Turn-local catalogue requests. No account or purchase action is available here."""

from __future__ import annotations

import re
from decimal import Decimal

from app.agents.state import AgentState
from app.core.exceptions import AppError
from app.core.task import SKU
from app.core.time import utcnow
from app.schemas.chat import ChatResponse
from app.schemas.order import Product
from app.skills.loader import skill_by_name
from app.tools.base import ToolContext
from app.tools.permissions import assert_permitted

# Don't replace a request for policy, service, order state, or history by a sale.
_OTHER = re.compile(
    r"订单|退货|退换|退钱|退款|退单|售后|到货通知|预售|发货|物流|预订|定金|尾款|"
    r"平台|会员|积分|发票|发货|运费|包邮|地址|优惠|活动|红包|券|保价|价保|"
    r"保修|质保|保养|维修|折扣|政策|规定|规则|怎么办|能退|可以退|七天|无理由|"
    r"人工|客服|投诉|撤回|撤销|取消|不要买|下单|支付|付款|购物车|买过|上次买|之前买|按之前|刚才那单|"
    r"隐私|免密|密码|验证码|评价|差评|投诉|历史|怎么关|关闭|推荐算法|推荐机制|个性化推荐"
)
_SELECT = re.compile(
    r"推荐|帮(?:我|忙)(?:找|选|挑|搜)|我想买|想买|想选|给我(?:挑|找|选|搜)|帮我看看有|"
    r"看一?看有(?:哪些|什么|没有)|想看看|预算|有什么.{0,12}(?:款|现货|商品|在售)|"
    r"(?:找|挑|选|买)(?:一|个|件|款)|有什么类似|有什么合适|有哪些.{0,16}(?:耳机|杯|商品|款式|衣服|短袖|T恤)"
)
_DECLINE = re.compile(
    r"(?:别|不要|不必|不用|不需要|先别|停止|不想)(?:给我|再|继续|给我再|帮我|再给我)?推荐"
)
_ORDINAL = re.compile(r"第\s*([一二三四五六七八九\d])\s*(?:件|个|款|种|条|副|台)")


def select_request(query: str) -> bool:
    return bool(_SELECT.search(query)) and not _OTHER.search(query) and not SKU.search(query)


def catalogue_query(query: str) -> str | None:
    """Normalize courtesy/measure words without discarding constraints."""
    if len(query) > 80 or _DECLINE.search(query):
        return None
    q = query.strip()
    # Negative preference moved before the same noun, without changing polarity.
    q = re.sub(r"(^|[，,。])([\w-]{1,12})(?:不考虑|不要了)(?=[，,。])", r"\1不要\2", q)
    q = re.sub(
        r"^(?:请问|您好|你好|麻烦你|您能|你能|能不能|你们|你这里|店里|这里|我想要|我想|我需要|麻烦|帮忙|能否)[，, ]*",
        "",
        q,
    )
    q = re.sub(r"^(?:想|请)(?=选|买|搜|挑|找|推荐)", "", q)
    # An occasion without constraints is not a product property.
    q = re.sub(r"[，,。](?:我想|要|想|打算|准备用来)?送人[呢吗吧。？?！!]*$", "", q)
    q = re.sub(r"(?:可以|能)(?=推荐|帮我|给我)", "", q)
    q = re.sub(r"请(?=推荐)", "", q)
    q = re.sub(
        r"有(?:什么|哪些)?(?:好的|可以|值得|合适的|能)?推荐(?:的吗|吗|呢|的)?[？?!！。]?$", "", q
    )
    q = re.sub(
        r"(?:帮我|帮忙|给我|给|麻烦)?(?:找找|找一下|搜一下|搜搜|搜|挑选|挑|推荐|看看有|看看|选一下|选|找)(?:一副|一件|一款|一个|一台|一只|一下|下)?",
        "",
        q,
    )
    q = re.sub(r"(?:想买|想要|购买|买)(?:一副|一件|一款|一个|一台|一只)?", "", q)
    q = re.sub(r"有(?:什么|哪些|没有)(?!货)", "", q)
    q = re.sub(
        r"(?<![零一二三四五六七八九十百千万\d])一副(?=[^\d])|便宜的|价格实惠的|东西(?=[呢吗？?。！!]*$)",
        "",
        q,
    )
    q = re.sub(r"(?:能|可以)?(?:给|帮)我(?:推荐)?(?:下|一?个)?[吗呢？?。！!]*$", "", q)
    q = re.sub(r"^(?:请问|帮忙|购买|买|我想要|给我|我)(?:来)?", "", q)
    q = re.sub(r"(数码|家居|服饰|文具|电子|食品|美妆)类", r"\1", q)
    q = re.sub(
        r"(?:单件)?(?:价格|单价)(?=不到|不(?:低|高)于|至少|最低|最多|低于|高于|不超过)|单件(?=预算)",
        "",
        q,
    )
    q = re.sub(r"(?:就行了?|就可以了?|就好|即可)[吧啊。？?!！]*$", "", q)
    q = re.sub(
        r"^(?:随便)?[看下个款件嗯哦吗啊呀的了，,。!！?？\s]*(?:商品|产品)?[吗呢哦？?。!！]*$", "", q
    )
    q = q.strip(" ，,。?？!！")
    return q or None


def shown_sku(query: str, prior: dict) -> list[str] | None:
    """An ordinal is meaningful only within a recently displayed, bounded list."""
    if not re.search(r"第.{0,4}(?:件|个|款|种|条|副|台)", query):
        return None
    displayed = prior.get("shown_skus") or []
    matches = _ORDINAL.findall(query)
    if len(matches) != 1 or not 0 < len(displayed) <= 3:
        return []
    number = (
        "零一二三四五六七八九".find(matches[0]) if not matches[0].isascii() else int(matches[0])
    )
    if not 1 <= number <= len(displayed):
        return []
    return [displayed[number - 1]]


def price(cents: int, tags: list[str]) -> str | None:
    units = [t.partition("=")[2] for t in tags if t.lower().startswith("currency=")]
    unit = units[0] if len(units) == 1 else ("CNY" if not units else "")
    if unit not in {"CNY", "USD"} or cents < 0:
        return None
    return f"{Decimal(cents)/100:.2f} {'元' if unit=='CNY' else '美元'}"


async def recommend(state: AgentState, response: ChatResponse, registry, limit: int) -> None:
    task = state["task_context"]
    event = {"goal": "recommendation", "status": "needs_information", "source": "task"}
    response.outcomes = [event]
    response.answer = "请说明要找的商品、单件预算或必要规格，方便核对在售商品。"
    state["loop_stop_reason"] = "catalog_clarify"
    raw = state["user_query"]
    if _DECLINE.search(raw):
        event["status"] = "excluded"
        response.answer = "好的，本轮不推荐商品。"
        return
    q = catalogue_query(raw)
    if q is None:
        return
    name = "recommend_products"
    if (
        name not in (skill_by_name("product_recommend") or {}).get("tools", [])
        or state.get("step_count", 0) >= limit
    ):
        event["status"] = "incomplete"
        response.answer = "本轮未能核对商品目录，请稍后重试。"
        state["loop_stop_reason"] = "catalog_unavailable"
        return
    state["step_count"] = state.get("step_count", 0) + 1
    event["source"] = name
    try:
        tool = registry.get(name)
        assert_permitted(tool, confirmed=False)
        result = await tool.run(
            {"query": q},
            ToolContext(
                user_id=state["user_id"], session_id=state["session_id"], trace_id=state["trace_id"]
            ),
        )
        state.setdefault("tool_results", []).append(result)
        if not result.success or not isinstance(result.output.get("products"), list):
            raise ValueError("catalog unavailable")
        if result.output.get("clarification"):
            return
        products = [Product.model_validate(item) for item in result.output["products"]]
        if len(products) > 3:
            raise ValueError("catalog limit exceeded")
        texts = []
        for i, p in enumerate(products, start=1):
            amount = price(p.price_cents, p.tags)
            if amount is None or p.inventory < 1 or not re.fullmatch(r"[\w-]{1,32}", p.sku):
                raise ValueError("unverified product")
            texts.append(f"{i}. {p.name}（{p.sku}）单价 {amount}，库存 {p.inventory} 件。")
    except (AppError, ValueError):
        event["status"] = "incomplete"
        response.answer = "未能核对实时商品目录，请稍后再试。"
        state["loop_stop_reason"] = "catalog_unavailable"
        return
    if not texts:
        response.answer = "暂未找到同时满足要求且有库存的商品。可以换个关键词或调整单件预算。"
        event["status"] = "no_match"
        state["loop_stop_reason"] = "catalog_no_match"
        return
    response.answer = "当前可选的商品有\n" + "\n".join(texts)
    keys = [p.sku for p in products]
    task.update(
        source="catalog",
        shown_skus=keys,
        focus_turn=state.get("task_version", 0),
        idle_turns=0,
        focus_time=utcnow().timestamp(),
    )
    if len(keys) == 1:
        task["active_sku"] = keys[0]
    event["status"] = "completed"
    state["loop_stop_reason"] = "catalog_checked"
