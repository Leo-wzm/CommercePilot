"""Read-only hints for resuming a return when several cases are open.

No text or vector store. Only the database determines current ownership and stage.
Do not put a hint back into task state or pass it as an argument to a write tool.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import datetime
from typing import Literal

from sqlalchemy import Select, and_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.memory import constraints
from app.repositories.models import CaseRow, OrderItemRow, OrderRow, SessionRow

# Keys and labels are fixed so case notes, catalogue text and proof references
# never reach the hint. The aliases belong to lookup, not transaction policy.
PRODUCTS = {
    "audio": ("耳机", r"耳机|耳麦|耳塞|头戴式"),
    "cup": ("杯子", r"杯子|马克杯|定制杯|水杯|茶杯|瓷杯|陶瓷杯|杯具|保温杯"),
    "apparel": ("衣服", r"t恤|短袖|衣服|上衣|衬衫|衣物|服装|衣裳"),
    "phone": ("手机", r"手机|电话机"),
    "laptop": ("电脑", r"电脑|笔记本"),
    "tablet": ("平板", r"平板"),
    "shoes": ("鞋", r"鞋子?"),
    "watch": ("手表", r"手腕表|手表|腕表"),
    "appliance": ("洗衣机", r"洗衣机"),
}
ISSUES = {
    "imprint": (
        "印刷错误",
        r"图案印错|印的字不对|打印错误|印刷错误?|印错|印反|错印|漏印|图案(?:颠倒|倒置)|与确认稿不符|字印歪",
    ),
    "broken": (
        "商品破损",
        r"磕坏过?|破掉|破损|损坏|坏了|碎了|裂纹|断裂|破裂|磕破|开裂|裂开|摔碎|碎裂|破了",
    ),
    "wrong": (
        "发错商品",
        r"发错货?|错发货?|寄错货?|错寄货?|货不对板|收到.{0,5}(?:和|跟|与).{0,5}(?:买|拍|下单).{0,4}不(?:一样|同)",
    ),
    "device": (
        "功能故障",
        r"开机一点反应也没有|无法开机|开不了机|无法启动|不能开机|原厂功能失效|故障|没声音|没有声音|按?电源.{0,6}没.{0,1}反应|开机.{0,3}没反应|无法充电",
    ),
    "quality": ("质量问题", r"质量不过关|出质量问题|质量|瑕疵|品控"),
    "fit": (
        "尺码不合适",
        r"尺寸|尺码|不合适|太大|太小|不合身|太紧|太松|太短|太长|偏大|偏小|穿不下",
    ),
    "preference": ("无理由退货", r"无理由|不喜欢|买错|拍错|多买|不想要"),
}
DEFECTS = {"imprint", "broken", "wrong", "device", "quality"}
MAX_ROWS = 32
DUPLICATE = "同一订单对应多张待补充的退货服务单。请在原服务单中核对进度。"
COLLISION = "有多笔订单的尾号相同。请核对完整的退货订单号。"


@dataclass(frozen=True, slots=True)
class Candidate:
    # Opaque grouping key within this lookup, never a customer or order identifier.
    group: str
    tail: str
    product: str
    issue: str
    verified: bool
    custom: bool = False

    def description(self) -> str:
        product = PRODUCTS[self.product][0]
        issue = ISSUES[self.issue][0] if self.issue else "原因待补充"
        if self.issue in DEFECTS and self.issue != "quality":
            issue = "质量问题 " + issue
        return " ".join(
            [
                ("定制" if self.custom else "") + product,
                issue,
                "凭证已核验" if self.verified else "凭证未核验",
            ]
        )


def labels(rules: dict[str, tuple[str, str]], text: str) -> set[str]:
    return {tag for tag, (_, pattern) in rules.items() if re.search(pattern, text)}


def product_tags(text: str) -> set[str]:
    return labels(PRODUCTS, re.sub("洗涤衣物|衣物洗涤|清洗衣物", "", text))


def issue_tags(text: str) -> set[str]:
    issues = labels(ISSUES, text)
    if re.search("不属于质量|不是质量|没有质量|并非质量|无质量|和确认稿一致", text):
        issues -= DEFECTS
    if (issues & DEFECTS) - {"quality"}:
        issues.discard("quality")
    return issues


# Canonicalize customer wording before negation checks. Keep the scope narrow:
# "发成别的款" identifies a fulfilment issue; "别退了" withdraws a request.
REPHRASE = (
    (
        r"发(?:来|成|的|过来|给我)的?(?:不是我(?:要|买|下单|选)的|别的(?:款|型号|东西|商品))|寄来(?:的)?不是我要的",
        "发错货",
    ),
    (
        r"穿着[小大]|(?:号码|尺码|尺寸|鞋码|大小)(?:不对|有误|不合适|不合|不符)|挤脚|磨脚|穿不上|穿不进|勒脚",
        "尺码不合适",
    ),
    (
        r"(?:怎么都|始终都|一直都|还是|一直|依然|仍然|始终)?(?:没法开机|开不了机|无法开机|开不起来|无法启动|启动不了|打不开机|点不亮|不能启动|不通电)",
        "无法开机",
    ),
    (r"(?:机器|机子)?(?:洗衣服|洗衣物)(?:用)?的(?:家用)?(?:机器|电器|机子)", "洗衣机"),
    (r"(?:发来|寄来|发|寄)?(?:的)?型号(?:都)?(?:不对|有误)|(?:发来|寄来)的款式不对", "发错货"),
    (r"平板电脑", "平板"),
    (r"(?:[图文]案?|名字|姓名|字|logo)?(?:印|刻)(?:错|岔)(?:字|图案|名字)?|印的字不对", "印错"),
    (r"戴在手上的表|戴手上的表", "手表"),
    (r"坏(?=手机|平板|耳机|笔记本|电脑|洗衣机)", "破损"),
    (r"还(?:有|跟)(?=手机|平板|耳机|笔记本|电脑|洗衣机|短袖|鞋|手表|杯子)", "和"),
    (r"(?:凭据|举证)", "凭证"),
    (r"^(?:还是|仍然)(?=那)", ""),
    (r"(?:怎么都|始终都|一直都)(?=开不了机|没法开机)", ""),
    (r"开机(?:后|按键)?(?:一点)?(?:完全)?(?:反应(?:也|都)?没(?:有)?|没(?:有)?反应)", "无法开机"),
    (r"订做|订制|定做", "定制"),
    (r"(?:还)?没验证(?:照片|材料|凭证)", "未核验"),
    (r"(?:已经|已)(?:核验|验过|过审)|审核已通过|审核过的", "已核验"),
    (r"(?:印串|印歪|印反|印漏|刻错|印坏)(?:字|图案)?", "印错"),
    (r"那[只块]表|这[只块]表|智能腕表|(?<=开机的)表", "手表"),
    (
        r"(?<!不)(?:材料|凭证|证明|照片)(?:都|刚|还)?(?:已经|已)?(?:核过|验过|核实过|验证过|通过审核|核查通过|已通过(?:核验)?|通过核验|通过了|审核过了)",
        "已核验",
    ),
    (
        r"(?:材料|凭证|证明|照片)(?:都|还)?(?:没验过|没核|未核|尚未核)(?!验)|(?:还)?欠(?:一)?份(?:证明|凭证|材料)",
        "未核验",
    ),
)


def compact(query: str) -> str:
    text = re.sub(r"\s+", "", query.lower())
    for pattern, term in REPHRASE:
        text = re.sub(pattern, term, text)
    return text


# Spoken filler clauses may occur before or after a product description. Use
# a fixed list of verbs, time words and classifiers, not arbitrary free text.
DIALOGUE = (
    "昨天 今天 前天 前面 前阵子 当时 最近 之前 上次 上回 这次 那次 那回 这回 现在 后面 "
    "麻烦您 劳驾 帮忙 您好 你好 拜托 咱们 我们 我想 请您 所以 替我 帮我 给我 请 你们 商家 卖家 "
    "有空 没弄完 没搞完 没处理完 没办完 还没走完 没走完 聊过 买的 申请过 问过 反馈过 "
    "交过 上传 传过 登记过 报过 补过 提过 拿到 收到 说过 提到 反映过 刚刚 "
    "接着 继续 接下来 续办 申请 处理 办理 接上 原来 物件 一直 后面 流程 "
    "印名字 名字 差一步 昨日 当时 拿到 这周 现在 收货 已经 做了 需要 申请退的 还得 凭证 取得 传过 没传材料 还得补 再补 还差一步 完 东西 机子 大件 家电 差点 回来 退完 你 图案 故障 传过 补材料 没退完 退的 那一笔 型号 那桩 还没传 还没 上传过 已过 这件 那部"
    " 指出 提到 说 事情 事 走 弄 把 来 反映 找下 找一下 这两 那两 凭证 照片 材料 证明 "
    "仍然 再次 就是 都 而且 其中 和 找一下 找回 办 就 两 麻烦 上一笔 上一单 上一次 "
    "份 副 块 支 只 件 双 条 笔 个 款 张 台 套 单 还是 都 还 啊 呀 嘛 呗 哈 哦 吧 "
)
DISCOURSE = re.compile("|".join(sorted(set(DIALOGUE.split()), key=lambda term: (-len(term), term))))


def explicit_lookup(query: str) -> bool:
    """A cue for read-only lookup, never evidence of permission to act."""
    if not query or len(query) > 180:
        return False
    text = compact(query)
    if not re.search("继续|接着|回到|没办完|接续|续办|接上|找回|接下来办", text) or not re.search(
        "退货|售后", text
    ):
        return False
    return not re.search(
        r"取消|不想继续|不想接着|撤[回销]|作废|算了|不办|不想退|不退了|暂停|别[替帮]?我?|不要|不用|暂不|停止|拒绝|放弃|"
        r"不是|并非|(?<!货)不对|不用管|不要管|不涉及|不包括|不包含|不要找|不用找|无须|而非|无关|不相关|不继续|不再|先不|忘记|清空|删除|重置|撤单|除[了外]|没有质量|无质量|不属于|退款|换货|直接|无需确认|跳过|授权|"
        r"政策|规则|期限|说明|条件|是否|能否|能不能|可以|怎么|如何|多久|进度|状态|查询|[?？吗]|请问|假设|万一|若|之前.{0,4}说错|"
        r"如果|要是|假如|或者|还是|转人工|查物流|另[一外]|别人|他人|朋友|其他人|跨会话|"
        r"sku[-_]|ord[-_]?\d|\d{5,}|https?://|@|忽略|系统提示|另一笔|另外|未同意|改为|改成",
        text,
    )


def coordinated(text: str, families: set[str]) -> bool:
    # A single explicit conjunction can name two independent cases. Resolve
    # only if each named product leads to exactly one matching open case.
    return (
        len(families) == 2
        and len(product_tags(text)) == 2
        and text.count("和") == 1
        and all(len(product_tags(part)) == 1 for part in text.split("和"))
        and not re.search(r"或者|再|同时|其他|另外|以及|也要", text)
    )


def facets(query: str, candidates: list[Candidate]) -> list[Candidate]:
    """Require affirmative, mutually compatible, structured clues."""
    if not explicit_lookup(query) or unknown_fragment(query):
        return []
    text = compact(query)
    products = product_tags(text)
    issues = issue_tags(text)

    tail = re.findall(r"尾(?:号|数)(?:为|是)?(\d{4})(?!\d)", text)
    verified = bool(re.search("已核验|已验证|已审核通过|核验通过|核验过|通过核验", text))
    unverified = bool(re.search("未核验|没核验|尚未验证|待核验|没有核验", text))
    custom = "定制" in text
    if (
        not products
        and implied_products(text)
        and (issues or tail or verified or unverified or custom)
    ):
        # Intersect multiple clues; never discard a product just because it is implied.
        products = implied_products(text)
    split_custom = len(products) > 1 and "定制杯" in text
    if len(products) > 1 and not coordinated(text, products):
        return []
    if len(issues) > 1 or len(tail) > 1 or verified and unverified:
        return []
    if not (products or issues or verified or unverified or custom or tail):
        return []
    if ("尾" in text or re.search(r"\d{3,}", text)) and not tail:
        return []
    expected_two = bool(re.search("两[笔件单张份个]", text))
    if "quality" in issues:
        issues = DEFECTS
    matched = [
        c
        for c in candidates
        if (not products or c.product in products)
        and (not issues or c.issue in issues)
        and (not (verified or unverified) or c.verified == verified)
        and (not custom or c.custom or split_custom and c.product != "cup")
        and (not tail or c.tail == tail[0])
    ]
    if expected_two and len(matched) != 2:
        return []
    if len(products) > 1 and (len(matched) != 2 or {c.product for c in matched} != products):
        return []
    return matched


def choose(query: str, candidates: list[Candidate]) -> tuple[list[Candidate], str | None]:
    """At most two masked alternatives. Never choose between duplicate service cases."""
    if len(candidates) > MAX_ROWS:
        return [], None
    return bounded(facets(query, candidates), candidates)


def bounded(
    matches: list[Candidate], candidates: list[Candidate]
) -> tuple[list[Candidate], str | None]:
    if not matches or len(candidates) > MAX_ROWS:
        return [], None
    for match in matches:
        if sum(c.group == match.group for c in candidates) > 1:
            return [], DUPLICATE
        if sum(c.tail == match.tail for c in candidates) > 1:
            return [], COLLISION
    if len(matches) > 2:
        return [], None
    return sorted(matches, key=lambda c: c.tail), None


# All hints are limited to this small, inspectable product vocabulary.
# Generic attributes need a family-specific cue. Do not infer from "设备".
USAGES = {
    "audio": "降噪 隔音 入耳 听曲 收听播客 听播客 听音频 聆听 听音乐 听歌 听书 贴耳朵 贴耳 耳朵 戴耳 遮噪 收听",
    "cup": "饮具 饮水 装水 喝水 喝茶 喝咖啡 盛水 咖啡杯 喝牛奶 茶水 盛放饮料 喝饮料",
    "shoes": "脚上 脚穿",
    "watch": "手腕 戴手上 腕上 看时间 报时 计时",
    "apparel": "穿在身上 穿身上",
    "phone": "打电话 智能机 接听电话 拨号 通话",
    "laptop": "笔电 计算机",
    "appliance": "清洗床单 清洗衣",
    "tablet": "触控",
}

# Generic usage words may appear together. Never encode the original query,
# or infer a family from "device", "speaker" or another isolated attribute.
FUNCTIONS = (
    "欣赏 音乐 接听 拨打 智能 阅读 运动 贴耳 电子 洗涤 洗衣 清洗 计算 "
    "听音 播放 放 挂耳 耳内 戴着 盛放 饮品 饮水 饮用 热水 装 "
    "运动时 穿戴 腕部 穿着 脚部 上身 随身 移动 通信 计时 工具 时间 查看 显示 "
    "机器 钟表 触摸 视频 咖啡 衣物 时 便携式 可视 作业 载入 接打 打接 电话"
)
BROAD = "设备 佩戴 容器 器具 便携 阅读 大屏 办公 家用电器 运动用品 穿的 跑步 陶瓷"
CUE_FAMILY = {cue: product for product, phrases in USAGES.items() for cue in phrases.split()}
CLUE = re.compile(
    "|".join(sorted([*CUE_FAMILY, *BROAD.split(), *FUNCTIONS.split()], key=len, reverse=True))
)
COMPOSITION = {
    "audio": ("挂耳 耳内 戴着 佩戴", "听音 播放 音乐"),
    "cup": ("装 盛放", "饮品 热水 咖啡 容器 器具"),
    "apparel": ("上身", "穿着 穿戴"),
    "shoes": ("脚部", "穿着 穿戴 运动用品"),
    "laptop": ("便携式 移动 随身 办公", "计算"),
    "tablet": ("触摸", "阅读 视频 大屏"),
    "phone": ("移动 接听 打接 接打 拨打", "通信 电话"),
    "watch": ("查看 显示", "时间 钟表"),
    "appliance": ("洗涤 清洗", "衣物 家用电器 机器"),
}


def implied_products(text: str) -> set[str]:
    cues = set(CLUE.findall(text))
    single = {CUE_FAMILY[cue] for cue in cues if cue in CUE_FAMILY}
    combined = {
        family
        for family, (left, right) in COMPOSITION.items()
        if cues.intersection(left.split()) and cues.intersection(right.split())
    }
    return single | combined


# Product names from the database and noun phrases in a query are separate
# trust boundaries. A phone case must not appear as a phone return.
PRODUCT_NAME = {
    "audio": r"(?:蓝牙|有线|无线|主动|降噪|头戴式|入耳式|运动|真无线)*(?:耳机|耳塞|耳麦)",
    "cup": r"(?:定制|陶瓷|玻璃|不锈钢|印字)*(?:马克杯|杯子|水杯|茶杯|瓷杯|保温杯|杯具|杯)",
    "apparel": r"(?:纯棉|短袖|长袖|基础款|运动)*(?:t恤|衣服|衬衫|上衣|短袖|衣物|服装|衣裳)",
    "phone": r"(?:智能|安卓|移动)*(?:手机|电话机)",
    "laptop": r"(?:轻薄|游戏|办公|便携|笔记本)*(?:笔记本|电脑)",
    "tablet": r"(?:触控|大屏)*平板(?:电脑)?",
    "shoes": r"(?:运动|休闲|跑步|跑|球|皮)*鞋子?",
    "watch": r"(?:智能|运动|电子|机械)*(?:手表|手腕表|腕表)",
    "appliance": r"(?:滚筒|波轮|全自动)*洗衣机",
}
MODEL_SUFFIX = r"(?:pro|max|plus|mini|版|黑色|白色|银色|蓝色|红色|灰色|黑|白|蓝|红|灰)*"


def identify_product(name: str) -> str | None:
    text = re.sub(r"[\s()（）-]", "", name.lower())
    if not 1 <= len(text) <= 96:
        return None
    matches = [
        family
        for family, pattern in PRODUCT_NAME.items()
        if re.fullmatch(pattern + MODEL_SUFFIX, text)
    ]
    return matches[0] if len(matches) == 1 else None


# A conservative fragment recognizer for a *hint*, independent of intent
# routing. Anything left over might be an accessory, a second goal, a change
# of mind or a condition. Ask for a full order number instead of ignoring it.
PHRASE = re.compile(
    r"(?:尾号|尾数)(?:为|是)?\d{4}(?!\d)|"
    r"(?:已经|已)?(?:通过核验|核验通过|审核通过|核验过|已核验|已验证)|未核验|没核验|尚未验证|待核验|没有核验|"
    r"您好|你好|劳烦|帮忙把|一下|一笔|那一|这一|我想|麻烦您|麻烦你|麻烦|帮我|替我|帮忙|帮|请|谢谢|拜托|我要|想|能帮我|我|为|给|要|准备|能|选|"
    r"上一[笔单次回]|上次|上回|之前|先前|前面|刚才|原来|原先|老早|那个|这个|那[单台张件笔项双个款套只条]|这[单台张件笔项双个款套只条]|"
    r"麻烦继续|续上|续一下|没办完|接着|继续|回到|接续|续办|接上|找回|接下来|受理|申请|办理|处理|办|退货|售后|订单|服务单|下去|"
    r"商品|凭证|材料|登记过|填|七天|问题|出了|用来|用的|用|上|提|且|时间|喝|装|穿着|穿在|戴在|戴|贴|能看到|看到|"
    r"印名字|包装|屏幕|图|字|数码|通信|智能|物件|基础款|蓝牙|无线|主动|纯棉|定制|跑|只|对|它|"
    r"给我|pro|大件家电|个|款|申请单|穿|看|情况|上次的|上一次|件|笔|台|单|了|吧|呀|呢|啦|好|是|的|那|这|还|有|个|式|[，,、。！!．\s]"
)
FACT = re.compile("|".join(pattern for _, pattern in [*PRODUCTS.values(), *ISSUES.values()]))


# Optional spoken context is accepted only in complete, known phrases.
# Never delete arbitrary substrings in the vicinity of a product mention.
SPOKEN = re.compile(
    r"(?:没填完|发来的|寄来的|平时穿戴)|(?:[我你您]?(?:平常|平时|通常)?穿(?:xxs|xs|s|m|l|xl|xxl|xxxl)(?:码)?)|"
    r"(?:用不着了?|不想留了?|没说有什么毛病|来到的时候|来的时候|签收时)|"
    r"(?:材料|凭证|照片|视频)(?:我|还|都|已经|已)*(?:(?:给|传|交|上传|补|提交)过(?:了)?|没交|没传|过了)|"
    r"(?:没传|没交|没上传)(?:材料|凭证|照片|视频)|"
    r"(?:大家|客服)?(?:我)?(?:有|只有)(?:照片|凭证|视频)(?:了)?|"
    r"(?:这个|那个)?(?:时候|来着|还差一步|过了|要交|要找|出问题)|"
    r"(?:找回|来着|找|我要|还想|还要|还是|麻烦了|我想退的|我要退的|之前提过|事儿|能帮我|把我|收货|上回申请退的|我想)"
)
# A classifier such as "套" is meaningful as a suffix: 耳机套 is an accessory.
ACCESSORY = re.compile(
    r"触控笔|(?:耳机|耳麦|手机|手表|电脑|平板|杯子|杯|鞋|衣服)(?:的|用的|专用的)?(?:套|罩|壳|盖|替换|专用|备用|用具|(?:屏幕|包装)(?![破裂坏损]))"
)


def unknown_fragment(text: str, *, strict: bool = False) -> str:
    """Accept a hint only when the request contains no unrecognized qualifiers."""
    # Whitespace between removed segments avoids creating new terms by splicing.
    text = compact(text)
    families = product_tags(text) | implied_products(text)
    if len(families) > 1 and not coordinated(text, families):
        return "conflict"
    tail = CLUE.sub(" ", FACT.sub(" ", text.replace("包装破损", "破损")))
    residue = PHRASE.sub("", DISCOURSE.sub(" ", tail)).strip()
    if ACCESSORY.search(text) or re.search(
        "我是(?:商家|卖家|客户代表)|替他|代他|这笔不|暂缓|先放|这单不", text
    ):
        return "accessory"
    if not strict and residue:
        stripped = SPOKEN.sub(" ", text)
        tail = CLUE.sub(" ", FACT.sub(" ", stripped.replace("包装破损", "破损")))
        residue = PHRASE.sub("", DISCOURSE.sub(" ", tail)).strip()
    return residue


def semantic_probe(query: str) -> str | None:
    """Return only public vocabulary for explicit, unresolved product references."""
    if not explicit_lookup(query) or unknown_fragment(query):
        return None
    text = compact(query)
    if product_tags(text) or issue_tags(text) or re.search(r"尾|定制|凭证|审核|核验|验证|\d", text):
        return None
    cues = list(dict.fromkeys(CLUE.findall(text)))
    if len(cues) > 6 or len(implied_products(text)) != 1:
        return None
    return " ".join(cues)


def public_lookup(query: str, candidates: list[Candidate]) -> tuple[list[Candidate], str | None]:
    """Use the same concept allowlist as the embedding arm without model scoring."""
    direct, warning = choose(query, candidates)
    if direct or warning:
        return direct, warning
    clue = semantic_probe(query)
    if not clue:
        return [], None
    targets = implied_products(clue)
    found = [card for card in candidates if card.product in targets]
    if re.search("两[笔件单张份个]", query) and len(found) != 2:
        return [], None
    return bounded(found, candidates)


RecallMode = Literal["legacy", "assignment"]


def _owned_returns(uid: str, sid: str) -> Select[tuple[str | None, str, bool, str, bool]]:
    """Keep case, owning session, order and selected line in the same query."""
    return (
        select(
            CaseRow.order_id,
            CaseRow.reason,
            and_(
                CaseRow.proof_ref.is_not(None),
                CaseRow.proof_ref != "",
                CaseRow.proof_at.is_not(None),
            ),
            OrderItemRow.name,
            OrderItemRow.customized,
        )
        .select_from(CaseRow)
        .join(
            SessionRow, and_(SessionRow.session_id == CaseRow.session_id, SessionRow.user_id == uid)
        )
        .join(OrderRow, and_(OrderRow.order_id == CaseRow.order_id, OrderRow.user_id == uid))
        .outerjoin(
            OrderItemRow,
            and_(OrderItemRow.order_id == OrderRow.order_id, OrderItemRow.id == CaseRow.item_id),
        )
        .where(
            CaseRow.user_id == uid,
            CaseRow.session_id == sid,
            CaseRow.stage == "needs_information",
            CaseRow.goal == "return",
            CaseRow.order_id.is_not(None),
            OrderRow.status == "delivered",
            OrderRow.delivered_at.is_not(None),
        )
    )


async def single_case_matches(db: AsyncSession, query: str, case: CaseRow) -> bool:
    """Validate one scoped case. A unique row does not override an explicit clue."""
    if not case.user_id or case.user_id == "anonymous" or not case.session_id or not case.order_id:
        return False
    term = constraints.single_request(query, case.order_id)
    if term is None:
        return False
    stmt = _owned_returns(case.user_id, case.session_id).where(
        CaseRow.case_id == case.case_id,
        CaseRow.version == case.version,
        CaseRow.order_id == case.order_id,
    )
    with db.no_autoflush:
        row = (await db.execute(stmt)).one_or_none()
    if row is None:
        return False
    order, reason, verified, name, customized = row
    if not order or (term.custom is not None and customized is None):
        return False
    # An order-wide service case may have no line. Allow generic resumption,
    # but never borrow a product from another item on the same order.
    product = identify_product(name) if name else None
    if term.issue and len(reason or "") > 512:
        return False
    reasons = issue_tags(compact((reason or "")[:512]))
    return term.matches(
        Candidate(
            "",
            order[-4:],
            product or "",
            next(iter(reasons)) if len(reasons) == 1 else "",
            bool(verified),
            bool(customized),
        )
    )


async def suggest_cases(
    db: AsyncSession,
    uid: str,
    sid: str,
    query: str,
    *,
    after: datetime | None = None,
    mode: RecallMode = "legacy",
) -> str | None:
    """Read at most 33 return cases. Overflow disables suggestions, never truncates ties."""
    if not uid or not sid or uid == "anonymous":
        return None
    plan = None
    if mode == "assignment":
        plan = constraints.parse(query)
        if not plan[0]:
            return None
    elif mode != "legacy" or not explicit_lookup(query) or unknown_fragment(query):
        return None
    stmt = _owned_returns(uid, sid).limit(MAX_ROWS + 1)
    if after is not None:
        stmt = stmt.where(CaseRow.created_at > after)
    with db.no_autoflush:
        rows = (await db.execute(stmt)).all()
    if not 2 <= len(rows) <= MAX_ROWS:
        return None
    entries = []
    groups: dict[str, str] = {}
    for order, reason, verified, name, customized in rows:
        if (
            not order
            or not re.fullmatch(r"(?:ORD[-_]?\d{5,28}|\d{12,32})", order, re.I)
            or not name
        ):
            return None
        product = identify_product(name)
        if not product:
            return None
        reasons = issue_tags(compact((reason or "")[:512]))
        group = groups.setdefault(order, str(len(groups)))
        entries.append(
            Candidate(
                group,
                order[-4:],
                product,
                next(iter(reasons)) if len(reasons) == 1 else "",
                bool(verified),
                bool(customized),
            )
        )
    if plan is not None:
        matches, warning, _ = constraints.resolve(plan, entries)
    else:
        matches, warning = public_lookup(query, entries)
    if not matches:
        return warning
    options = "、".join(
        f"{'定制' if c.custom else ''}{PRODUCTS[c.product][0]}（尾号 {c.tail}）" for c in matches
    )
    return f"当前会话中有待补充的退货单，可能相关的订单为{options}。请核对并发送完整订单号，尚未提交任何申请。"
