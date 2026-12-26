"""Session-local policy references. Persist a subject key, never an answer.

The allowlist gives the retriever a disambiguating noun. There is no document
pinning here: the current snapshot is always searched again.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Any

from app.config.settings import Settings
from app.core.task import SKU, Goal, orders_in


@dataclass(frozen=True)
class Subject:
    key: str
    label: str
    mention: re.Pattern[str]


# Names mirror the store's policy taxonomy. A coupon type is finer grained
# than a document, because NEW10 and SHIP0 have different constraints.
SUBJECTS = tuple(
    Subject(key, label, re.compile(pattern, re.I))
    for key, label, pattern in [
        ("new_coupon", "优惠券 新客券 NEW10", r"新客券|新人券|NEW10"),
        ("shipping_coupon", "优惠券 包邮券 SHIP0", r"包邮券|SHIP0"),
        ("plus", "PLUS 会员", r"\bPLUS\b|PLUS(?!_SHIP)|会员年卡|会员退会|会员权益"),
        ("gift_card", "礼品卡", r"礼品卡|礼卡|礼物卡"),
        ("gift_wrap", "礼品包装", r"礼品包装|礼盒包装"),
        ("points", "积分有效期与抵扣", r"积分"),
        ("price", "价保 补差", r"保价|价保|价格保护|降价补差"),
        ("battery", "电池与耗材保修", r"电池|耗材|滤芯|墨水|刀头"),
        ("jewelry", "珠宝配饰保修", r"戒指|珠宝|银饰|饰品|宝石|镀金|改围"),
        (
            "custom",
            "定制商品售后",
            r"定制|定做|定制品|定做品|定Logo|刻字|刻名|刻上|刻印|印字|印上名字|刻图",
        ),
        ("digital", "数码退货细则", r"数码|耳机|手机配件|电子产品"),
        ("clothes", "服饰退换细则", r"服饰|衣服|裤子|袜子|内裤|泳衣|T恤|服装|裙子"),
        ("food", "食品与生鲜退货", r"生鲜|食品|冷链"),
        ("repair", "上门维修", r"上门(?:检修|维修|修理|检测|诊断)|维修上门|上门费|上门检查"),
        ("install", "大家电上门安装", r"上门安装|家电安装|安装服务|标准安装|安装费|首次安装"),
        ("pickup", "退货上门取件", r"上门取件|退货取件|预约取件"),
        (
            "remote",
            "偏远与岛屿配送补充",
            r"偏远|偏僻地区|海南|牧区|岛屿|新疆|西藏|边境口岸|DELAY10",
        ),
        ("cod", "货到付款", r"货到付款|货到支付"),
        (
            "split",
            "拆单发货",
            r"拆单|多仓|分开发货|拆(?:成|分).{0,8}包裹|(?:不同|两个|多个|几个)(?:仓库|仓)|分包裹",
        ),
        ("address", "修改地址与改派", r"改(?:收货)?地址|改派|改址"),
        ("cross_border", "跨境购", r"跨境|海外购|海淘|清关"),
        ("presale", "直播与预售定金", r"预售|定金|尾款|直播价|直播间"),
        ("installment", "花呗分期费率", r"花呗|分期|提前还款"),
        ("ordinary_invoice", "普通电子发票", r"普票|普通(?:电子)?发票|(?<!普通)电子发票"),
        ("invoice", "增值税专用发票", r"专票|增值税发票|增值税专用发票"),
        ("live_coupon", "直播券 LIVE15", r"直播券|LIVE15"),
        ("promotion", "促销活动叠券", r"大促|促销|秒杀|SHOP50|PLUS_SHIP|促销叠券|店铺券"),
        (
            "missing",
            "错发漏发处理",
            r"漏发|少发|错发|发错货|(?:型号|款式|颜色|实物).{0,12}(?:对不上|不符|不一致|发错)|收到.{0,8}不是.{0,6}(?:买|拍|下单)",
        ),
        ("restock", "到货通知", r"到货通知|补货提醒"),
        ("coupon", "优惠券规则", r"优惠券|满减券|品类券"),
        ("return", "退换货政策", r"七天无理由|7天无理由|退货政策|退换货政策|普通商品退货"),
        ("warranty", "保修政策", r"保修|质保"),
        (
            "delivery",
            "配送说明",
            r"普通商品.{0,18}(?:发货|配送|出库)|包邮|配送时效|配送费用|配送说明|快递时效|普通快递|普通配送|常规配送|一般快递",
        ),
        ("refund", "退款到账时效", r"退款多久到账|退款到账|退款时效|退款时间"),
        (
            "size",
            "尺码与测量",
            r"尺码表|尺寸测量|尺码指南|尺码测量|(?:童装|儿童装|小孩|儿童).{0,8}(?:尺码|选码|挑码)|(?:怎么|如何)(?:挑选?|选择?)尺码",
        ),
        (
            "exchange",
            "换货与尺码",
            r"换货|换尺码|尺码表.{0,12}(?:误差|差|不符|对不上)|尺码.{0,8}免费换",
        ),
        (
            "payment",
            "支付方式说明",
            r"支付方式|组合支付|支付失败|付款失败|支付超时|重新支付|分开支付|网上支付",
        ),
        (
            "complaint",
            "投诉处理时效",
            r"投诉处理|投诉时效|投诉进度|投诉工单|投诉.{0,16}(?:多久|答复|回复|响应)|一般投诉|升级投诉",
        ),
        ("account", "账号与安全", r"账户安全|账号安全|账号改绑"),
        ("privacy", "隐私与客服话术边界", r"个人隐私|隐私保护"),
        (
            "operator",
            "转人工规则",
            r"人工(?:客服|服务|坐席|座席).{0,8}(?:时间|排队|高峰|几点|回呼|回电|上班|下班)|(?:人工.{0,6}排队|排队.{0,5}人工).{0,9}(?:回呼|回电)|转人工规则|坐席回呼|客服回呼|人工坐席|人工座席",
        ),
        (
            "logistics",
            "物流异常升级",
            r"物流异常|物流停滞|快递丢件|快递丢失|物流.{0,8}(?:丢|遗失|损毁|不动|没更新)|包裹丢",
        ),
    ]
)
BY_KEY = {s.key: s.label for s in SUBJECTS}
RESET = re.compile(
    r"忘掉|忘记(?!付|交|领|用|还|填|签|取|退|寄|密码)|(?:话题|以前的|前边的|说的|刚才的|上面的|之前的)忘了|忘了吧|清掉|丢掉|别保留|不(?:要|用)?再(?:参照|参考|沿用|考虑|记住|用前)|当(?:作|成)新对话|重新开始|换个话题|忘了刚才|清空|清除|别记|不要记|重置|不聊|先不说|先不谈|不说这个|换个(?:问题|话题)|换话题|别的东西|前面.{0,6}不算|不要沿用"
)
CORRECTION = re.compile(
    r"(?:不是|不问|不是说|并非).{1,24}?(?:，|,|。|而是|(?:我|想|实际)问的是|说的是|改问|我指的是)"
)
FOLLOWUP = re.compile(
    r"^(?:那|这个|它|这[个种项张款]|还|刚才|前面|上面|继续|再问|之前|如果|用它|从哪|多久|要|会|有|能|怎么|多少|几|可以|不|什么|收费|谁|是否|最|什么时候|为啥|过了)|[呀啊呢吗嘛么？?]$|这(?:个|些|笔|项)|那(?:个|些|部分)|多长时间|有效期|另外呢"
)
CORRECTION_END = re.compile(
    r"[，,。](?:我问的)?(?:不是|不问|并非|不再是)(?:指|说|问)?[^，,。！？?]{1,18}$"
)
CARRY_DENIED = re.compile(
    r"(?:这|那)单|订单|运单|这笔|这件|刚才那笔|我买的|我的单|申请号|物流单|商品编号|帮我|替我|办理|撤回|撤销|查下我的|这款|查物流|库存|有货|推荐|查进度|人工处理|转人工|换(?:个|件)商品|新的话题"
)
IDLE = re.compile(
    r"^(?:多谢|谢了|谢谢|嗯|噢|哦|收到|好的?|了解|明白|你好|您好|知道了|稍等|行|懂了|OK|好嘞)", re.I
)
UNKNOWN = re.compile(
    r"^(?:刚(?:说|提)的?[那这]|那(?:么)?|这[项个种张款]|它|刚才|之前|上面|前面|用它|那[个张款]|继续说|还是刚才)|^(?:要等)?(?:多少(?:钱)?|多久|几天|有效期|怎么收费|门槛|费用|能用吗|可以吗)[?？。呢吗呀 ]*$"
)


# Only a request about the disclosure rule can be answered here. Replace the
# personal request with a policy question, never a request for customer data.
_PHONE_DISCLOSURE = re.compile(
    r"(?:核[验实]|验证|核对)(?:我的)?身份.{0,22}(?:手机|电话)(?:号码?)?.{0,10}(?:念|读|复述|报|说)"
    r"|(?:客服|坐席).{0,16}(?:念|读|复述|报出).{0,10}(?:完整|全部|全号).{0,5}(?:手机|电话)"
)
_DECLINE_ADDRESS = re.compile(r"[，,。]\s*(?:先)?不(?:要|用)?改(?:收货)?地址(?:了)?[。！! ]*$")


def mentions(query: str) -> list[str]:
    # An explicit correction replaces the negated mention. No "last word wins"
    # heuristic when the user genuinely compares two subjects.
    fixed = CORRECTION.sub("", query)
    if RESET.search(fixed):
        fixed = RESET.split(fixed)[-1]
    fixed = CORRECTION_END.sub("", fixed)
    fixed = _DECLINE_ADDRESS.sub("", fixed)
    matches = [s.key for s in SUBJECTS if s.mention.search(fixed)]
    # Specific topic plus its category is a single selection. A genuine
    # comparison (for example a warranty and a coupon) remains ambiguous.
    for parent, children in (
        ("return", {"digital", "clothes", "food", "custom", "pickup", "exchange"}),
        ("coupon", {"new_coupon", "shipping_coupon", "live_coupon", "promotion"}),
        ("delivery", {"shipping_coupon", "remote", "cod", "split", "address"}),
        ("warranty", {"battery", "jewelry", "repair"}),
        ("refund", {"presale", "plus", "cross_border"}),
        ("clothes", {"exchange", "size"}),
        ("size", {"exchange"}),
    ):
        if (
            parent in matches
            and children.intersection(matches)
            and not re.search("分别|各自|对比|比较", fixed)
        ):
            matches.remove(parent)
    if "presale" in matches and "live_coupon" in matches and "预售" not in fixed:
        matches.remove("presale")
    if "warranty" in matches and "digital" in matches and not re.search("退货|换货|无理由", fixed):
        matches.remove("digital")
    return matches


def policy_memory(
    query: str, goals: list[Goal], previous: dict, *, now: float, revision: int, settings: Settings
) -> tuple[dict[str, Any], str, str | None]:
    """Return safe slot updates, resolved question and optional clarification."""
    text = query.strip().rstrip("。！!")
    old = previous.get("subject") or {}
    # Asking about a deposit window does not request live stock. A product
    # or order identifier still takes precedence over any conversation topic.
    policy_text = (
        re.sub("(?:保留|锁定|占用|释放|退回)库存", "", text)
        if old.get("key") == "presale"
        else text
    )
    if old.get("key") == "presale" and re.search("到点|尾款|忘(?:记|了)?付|未付|没付|定金", text):
        policy_text = policy_text.replace("之前的那笔", "定金").replace("这笔", "定金")
    if old.get("key") == "pickup" and re.search("付|扣|钱|师傅|费用", text):
        policy_text = policy_text.replace("这笔", "")
    if old.get("key") == "logistics" and re.search("补寄|重寄|重新寄|赔偿|赔钱", text):
        policy_text = policy_text.replace("有货", "")
    if re.search("拆单|分仓|多个仓|两个仓|分开发货", text) and not re.search(
        "我的|本单|这单|这笔|刚才|帮|查", text
    ):
        policy_text = policy_text.replace("订单", "")
    if (
        orders_in(text)
        or SKU.search(text)
        or CARRY_DENIED.search(policy_text)
        or any(
            g.mode in {"apply", "excluded"}
            or g.kind
            in {
                "revoke",
                "withdraw_after_sale",
                "handoff",
                "return_status",
                "refund_status",
                "cancel",
            }
            for g in goals
        )
    ):
        return {}, query, None
    current = mentions(text)
    if not goals and _PHONE_DISCLOSURE.search(text) and not set(current) - {"privacy"}:
        return (
            {
                "subject": {"key": "privacy", "at": now, "turn": revision, "idle": 0},
                "subject_use": "explicit",
                "policy_only": True,
            },
            "客服核验身份的隐私规定，是否允许复述完整手机号，可以核对哪几位？",
            None,
        )
    stamp = old.get("at", 0)
    active = (
        old.get("key") in BY_KEY
        and isinstance(stamp, int | float)
        and (
            0 <= now - stamp < settings.focus_ttl_seconds
            and old.get("idle", 0) <= settings.focus_idle_turns
        )
    )
    ignored = {"subject_reset": True}
    if RESET.search(text) and not current:
        return ignored, query, "好的，切换咨询话题。请说明接下来要咨询的商品或业务。"
    if (
        active
        and len(current) == 1
        and current[0] in {"custom", "remote", "digital", "food", "clothes"}
        and old.get("key") in {"new_coupon", "shipping_coupon", "plus", "coupon", "price"}
        and re.search("能用|可用|能抵|叠加|用它|能减|能免", text)
        and not RESET.search(text)
    ):
        current = []
    if len(current) > 1:
        return {"ambiguous_subject": True}, query, None
    if (
        active
        and current == [old.get("key")]
        and not RESET.search(text)
        and re.search(
            r"^(?:那|如果|这个|这[张种笔项]|还能|刚才|它|之前)|^(?:和|跟|与).{0,12}(?:这个|那个|那项|这项)",
            text,
        )
    ):
        current = []
    if current:
        return (
            {
                "subject": {"key": current[0], "at": now, "turn": revision, "idle": 0},
                "subject_use": "explicit",
            },
            _DECLINE_ADDRESS.sub("", text)
            if current == ["remote"] and _DECLINE_ADDRESS.search(text)
            else query,
            None,
        )
    if re.match(r"^(?:另外|换个|另一个)(?:再)?(?:想)?问(?:题|下|一下|个)", text):
        return ignored, query, None
    lost = bool(
        old
        or previous.get("subject_reset")
        or previous.get("ambiguous_subject")
        or previous.get("reset")
    )
    # Social pauses should age a slot. Words such as '刚才' inside an
    # unrelated aside are not evidence that the policy was discussed.
    pause = IDLE.search(text) or re.search(
        "打断|接电话|来电话|有事|敲门|不好意思|回来了|走开|我接着说|信号|等一下|一会儿|在忙", text
    )
    if (pause and not re.search("吗|[?？]|什么|多少|有没有|多久|为什么", text)) or len(text) > 70:
        if active:
            return {"subject": {**old, "idle": old.get("idle", 0) + 1}}, query, None
        return (ignored if lost else {}), query, None
    # Ordinals require a real list of candidates. A topic alone cannot
    # identify which alternative the customer meant in a comparison.
    if re.search(
        r"(?:刚|上|前|先前|之前).{0,6}第[一二三四五六七八九十0-9]+(?:个|种|项|条|张)", text
    ):
        return ignored, query, "请直接说出要核对的政策或商品，我没法确定指的是哪一项。"
    if active and (FOLLOWUP.search(text) or re.search("还给保|会收|多久|拆开|收费|那笔", text)):
        # Subject timestamps are never refreshed by a relative reference.
        label = BY_KEY[old["key"]]
        if old["key"] == "exchange" and re.search("厘米|误差|cm", text, re.I):
            label += " 尺码误差 双向运费"
        if old["key"] == "warranty" and re.search("自己.{0,5}拆|私自|私拆|拆机", text):
            label += " 私拆"
        return (
            {"subject": {**old, "idle": 0}, "subject_use": "followup"},
            f"{label} {query.strip()}",
            None,
        )
    if (
        lost
        and (
            UNKNOWN.search(text)
            or FOLLOWUP.search(text)
            or re.search(r"^(?:这样|原来那|刚(?:才)?(?:说|提)的?[那这])", text)
        )
    ) or (
        not previous.get("active_sku")
        and not previous.get("active_order_id")
        and UNKNOWN.search(text)
        and not goals
        and len(text) <= 18
        and re.search("这[个项种张]|它|那个|刚才|之前|上面|前面|刚(?:说|提)的?[那这]", text)
    ):
        return ignored, query, "请说明具体商品或政策名称，我再核对相应条款。"
    if active:
        return {"subject": {**old, "idle": old.get("idle", 0) + 1}}, query, None
    return {}, query, None
