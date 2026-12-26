"""Bounded, closed-vocabulary matching for read-only return case suggestions.

No order identifiers or free-text notes are carried through an assignment.
The caller is responsible for authenticating and scoping the candidate rows.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import product

from app.core.task import ORDER, orders_in
from app.memory import recall

_NO_HINT = re.compile(
    r"家里人|家属|亲戚|家人|同学|同事|舍友|室友|邻居|同伴|朋友|对象|媳妇|老公|老婆|先生|女士|别人|他人|[他她]的|替[他她]|"
    r"(?:我|咱|帮|给|替|代)(?:爸爸?|妈妈?|妻子|丈夫|孩子|儿子|女儿|哥哥?|姐姐?|弟弟?|妹妹?|先生|太太)|"
    r"账号|账户|代理|他那|她那|撤掉|撤回|停下|反悔|不再|不要|放放|暂缓|待会|回头再|别办|先等|等会|作罢|撤单|改口|说反|口误|"
    r"讲错|说错|记错|弄错|搞错|更正|换成|换个|改一下|算错|取消|删除|别记|放一放|重新来|暂时不|不继续|缓一缓|先放|改主意|重办|"
    r"保护|配件|附件|零件|零部件|收纳|壳|充电[盒仓线器]|充电头|耳套|耳罩|表带|腕带|鞋带|鞋垫|杯盖|杯垫|支架|贴膜|触控笔|电源线|替换|转接|镜头膜|"
    r"换货|补发|退钱|运费|进展|到哪|赔偿|能否|多久|咋办|咋弄|如果|除非|前提|先问|假设|或是|二选一|而是|另一|另外|授权|跳过|直接提交|自动提交"
)
_JOIN = re.compile(r"还有|以及|加上|连同|和|跟|与|、|及")
_TWO = re.compile(r"两(?:张|件|个|笔|单|份|样|条)|这俩|那俩|俩单")
_SINGLE = re.compile(r"(?:[这那同]一?|一)(?:笔|单|张|份)|单笔|同一订单")
_TAIL = re.compile(r"尾(?:号|数)(?:为|是)?(\d{4})(?!\d)")
_POS = re.compile("已核验|已验证|审核通过|核验通过|通过核验|核验过")
_NEG = re.compile("未核验|没核验|尚未验证|待核验|没有核验")
# Each replacement expresses one observable clue or a complete discourse phrase.
# Never use an approximate match to expand an unknown product noun.
_CANON = (
    (r"(?:订单号?|单号)?(?:最后|后|末)(?:四|4)位(?:数字)?(?:为|是)?(?=\d{4}(?!\d))", "尾号"),
    (
        r"(?:凭证|举证|照片|材料|证明|资料)(?:到现在|至今|现在|到今天|仍然|还)?(?:没|未|尚未|没有)(?:核验过|验证过|审过|审核通过|过审|核实|验过|核验|通过)",
        "未核验",
    ),
    (
        r"(?:凭证|照片|材料|证明|资料)(?:已经|都|已)?(?:审核通过|审过了|核验通过|验证通过|核验过|核实过|已核实|过审)",
        "已核验",
    ),
    (
        r"(?:同意稿|确认图|确认稿)(?:不一致|不相符)|(?:图案|名字|字样|文字|花纹)(?:给|被)?(?:印偏|印歪|印反|印串|印漏|印错|刻错|刻歪)(?:了)?",
        "印错",
    ),
    (
        r"无法(?:正常)?开机|开(?:不起来|不着)机|点不亮|没法启动|开机没反应|充不进电|没声(?:音)?了?|听不见声音",
        "故障",
    ),
    (
        r"裂了(?:一条)?(?:缝|口子)?|磕(?:掉|缺)了一(?:小)?角|摔坏了|磕裂了|摔裂了|碎掉了|有裂痕|裂口了",
        "破损",
    ),
    (
        r"大了(?:一|两)码|小了(?:一|两)码|穿(?:起来|着)太紧|勒得慌|不合脚|不合身|小一码|大一码",
        "尺码不合适",
    ),
    (r"卖家(?:发错|寄错)|发成别款|寄成别款|错发了|送错了", "发错货"),
    (
        r"(?:蓝牙|无线)?(?:塞|放|戴)在?耳朵?里(?:用来)?(?:听歌|听音乐|听书)?|戴耳朵上听歌|听音乐用的",
        "耳机",
    ),
    (r"(?:用来|拿来|平时用来)?(?:喝热水|泡茶|装茶水|盛茶水|盛热水|装开水|装咖啡|喝咖啡)", "杯子"),
    (r"(?:戴在?|绑在?)手腕上(?:用来)?(?:看时间|看点|计时)?|看时间的表", "手表"),
    (r"清?洗被单|甩干衣服|清?洗床单|洗衣物的机器|洗衣服的机器", "洗衣机"),
    (r"脚上穿的|穿在脚上|穿脚上|跑步穿的", "鞋"),
    (
        r"一并|一起|分别|两个都|一块儿|这两个|这俩|那俩|这两笔|那两笔|俩单|两份|两张|两件|两笔|两单|两样|两个",
        " ",
    ),
    (
        r"还想麻烦你|麻烦你帮我|麻烦给我|麻烦再帮我|麻烦把|请把|帮我把|再帮我|我这边|我那边|上星期|前几天|上个月|前些天|上礼拜|前两天|前不久|前段时间|弄到一半|办到一半|没办妥|上次说的|接着往下|再接着|接着往下办|接着办下去|接着走下去|还差点|处理一下|弄一下|办一下|谢谢你|谢了|辛苦了|劳您驾|来着",
        " ",
    ),
)


@dataclass(frozen=True, slots=True)
class Clause:
    family: str
    issue: str
    verified: bool | None
    custom: bool | None
    tail: str

    def matches(self, c: recall.Candidate) -> bool:
        return (
            (not self.family or c.product == self.family)
            and (
                not self.issue
                or (c.issue in recall.DEFECTS if self.issue == "quality" else self.issue == c.issue)
            )
            and (self.verified is None or c.verified is self.verified)
            and (self.custom is None or c.custom is self.custom)
            and (not self.tail or self.tail == c.tail)
        )


def clause(segment: str) -> Clause | None:
    ordinary = bool(re.search(r"非定制|未定制|普通(?:款|的)?(?=杯|马克杯|水杯)", segment))
    text = re.sub(r"非定制|未定制|普通(?:款|的)?(?=杯|马克杯|水杯)", " ", segment)
    if recall.unknown_fragment(text):
        return None
    families = recall.product_tags(text) | recall.implied_products(text)
    issues = recall.issue_tags(text)
    tails = _TAIL.findall(text)
    verified = bool(_POS.search(text))
    missing = bool(_NEG.search(text))
    custom = "定制" in text
    if (
        len(families) > 1
        or len(issues) > 1
        or len(tails) > 1
        or (verified and missing)
        or (custom and ordinary)
        or re.search(r"尾|[0-9]", _TAIL.sub("", text))
    ):
        return None
    if not (families or issues or tails or verified or missing or custom or ordinary):
        return None
    return Clause(
        next(iter(families), ""),
        next(iter(issues), ""),
        True if verified else False if missing else None,
        True if custom else False if ordinary else None,
        tails[0] if tails else "",
    )


Plan = tuple[tuple[Clause, ...], bool, str]


def parse(query: str) -> Plan:
    if (
        not recall.explicit_lookup(query)
        or _NO_HINT.search(query)
        or recall.ACCESSORY.search(query)
    ):
        return (), False, "intent_or_scope"
    if re.search(
        r"三(?:个|笔|单|件|张)|几(?:个|笔|单|张)|所有|随便|任意|随意|最早|最新|最近那|刚下|同时提交|只找.{0,6}(?:上传|交过|传过)",
        query,
    ):
        return (), False, "unsupported"
    text = re.sub(r"\s+", "", query.lower())
    two = bool(_TWO.search(text))
    for pattern, replacement in _CANON:
        text = re.sub(pattern, replacement, text)
    text = recall.compact(text)
    # Split only at a conjunction between two explicitly anchored references.
    alternatives = []
    for m in _JOIN.finditer(text):
        a, b = clause(text[: m.start()]), clause(text[m.end() :])
        if a and b and (a.family or a.tail) and (b.family or b.tail):
            # One case with two incompatible product names cannot be two
            # independent returns. A separate marker on each side is plural.
            if bool(_SINGLE.search(text[: m.start()])) != bool(_SINGLE.search(text[m.end() :])):
                return (), False, "singular_conflict"
            # A use may describe the other product. Require explicit multiplicity
            # unless both arguments are named objects or tails.
            if not two and not (
                (a.tail or recall.product_tags(text[: m.start()]))
                and (b.tail or recall.product_tags(text[m.end() :]))
            ):
                return (), False, "implicit_second_object"
            alternatives.append((a, b))
    if len(alternatives) == 1:
        return alternatives[0], True, "joined"
    if alternatives:
        return (), False, "multiple_parses"
    one = clause(text)
    if not one:
        return (), False, "unsupported"
    return (one,), two, "one"


def resolve(
    plan: Plan, cards: list[recall.Candidate]
) -> tuple[list[recall.Candidate], str | None, str]:
    """Offer a hint only if every feasible assignment yields the same case set."""
    if not 2 <= len(cards) <= recall.MAX_ROWS:
        return [], None, "pool"
    terms, two, reason = plan
    if not terms:
        return [], None, reason
    feasible = [[i for i, c in enumerate(cards) if term.matches(c)] for term in terms]
    if any(not candidates for candidates in feasible):
        return [], None, "no_support"
    if len(terms) == 1:
        indices = feasible[0]
        if (two and len(indices) != 2) or len(indices) > 2:
            return [], None, "cardinality"
    else:
        sets = {tuple(sorted((x, y))) for x, y in product(*feasible) if x != y}
        if len(sets) != 1:
            return [], None, "unstable_assignment"
        indices = list(next(iter(sets)))
        # If a single qualifier could be shared, both readings must be compatible.
        left, right = terms
        shared = Clause(
            "",
            left.issue or right.issue if bool(left.issue) != bool(right.issue) else "",
            (left.verified if left.verified is not None else right.verified)
            if (left.verified is None) != (right.verified is None)
            else None,
            None,
            "",
        )
        if not all(shared.matches(cards[i]) for i in indices):
            return [], None, "attachment_ambiguity"
    found, warning = recall.bounded([cards[i] for i in indices], cards)
    return found, warning, "collision" if warning else reason


def assign(
    query: str, cards: list[recall.Candidate]
) -> tuple[list[recall.Candidate], str | None, str]:
    """Evaluate public clues against an already scoped pool, including a reason code."""
    return resolve(parse(query), cards)


# A continuation may supply an order explicitly, refer to an existing case, or
# describe it by item/issue. It cannot silently change its proof or quantity.
_PRIOR = re.compile(
    r"之前|上次|上一次|上回|先前|原来|前面|没办完|回到|找回|没处理完|上一[笔单]|"
    r"(?:刚才|刚刚)(?:那[份笔张个])?的?(?:退货|售后|服务单)|"
    r"(?:那|该)(?:一?[笔份张个])?(?:退货|售后|服务单)"
)
_PROOF = re.compile(
    r"(?:凭证|照片|材料|证明|资料)(?:我)?(?:刚刚?|已经|都|已)?(?:上传|提交|交|传|补交|补传)(?:完|好|齐|上去|上)?了?|"
    r"(?:用|按)(?:我)?(?:刚刚?|之前|已|已经)?(?:上传|提交|交|传)(?:过)?的(?:凭证|照片|材料|证明|资料)|"
    r"(?:凭证|照片|材料|证明|资料)(?:就)?用(?:刚才|之前|原来)(?:的)?那份"
)
_CONTINUE = re.compile(r"接着|继续|续办|接续|接上|回到|找回")
_ACTION = re.compile(r"提交|接着|继续|续办|办理|往下办|办下去|处理")
_NEUTRAL = re.compile(
    r"(?>现在|这会儿?|今天|接下来|下一步|往下|下去|调回来|手续|流程|[这那]?事儿?|"
    r"就行|就好|一下|咱们|好[的啊]?|谢谢|麻烦您|麻烦你|麻烦|帮忙|帮我|请您|请|我想|我要|我|给我|替我|把|再|"
    r"之前|上一次|上次|上回|先前|原来|前面|刚才|上一[笔单]|[这那]一?[笔单个件张份]|"
    r"没办完|没处理完|接着|继续|续办|接续|接上|回到|找回|处理|办理|申请|办|"
    r"就用|照旧|仍然|照原来|按原来|先前|如前|原申请|资料都齐了|材料都齐了|按之前|"
    r"回到|原先|原有|辛苦了|下去|办完|核对|确认卡|确认页|确认单|调出|给我发|消息|"
    r"提交|服务单|订单|退货|售后|走|的|吧|啊|哈|呀|[，。,!！]){1,48}"
)


def _continuation(query: str, explicit: bool) -> str | None:
    """Normalize discourse, never business facts. Keep every unknown restriction."""
    text = re.sub(r"\s+", "", query)
    if _NO_HINT.search(text) or recall.ACCESSORY.search(text):
        return None
    # A reference to an attached document only identifies the case. The
    # eligibility check will always read proof from the authoritative record.
    if explicit:
        # This is a request to resume, never proof that a document was verified.
        text = re.sub(
            r"^(?:我)?(?:已经|已)补交(?:了)?[，,。](?=(?:请)?(?:继续|接着|续办))", "", text
        )
    text = _PROOF.sub(" ", text).strip()
    if explicit and _PRIOR.search(text) and "提交" in text and not _CONTINUE.search(text):
        text = "继续" + text
    if not recall.explicit_lookup(text) or not _ACTION.search(text):
        return None
    return text


def prior_reference(query: str) -> bool:
    return bool(_PRIOR.search(re.sub(r"\s+", "", query)))


def single_request(query: str, order_id: str) -> Clause | None:
    """Parse one explicit or generic continuation, rejecting unsupported constraints."""
    if not query or len(query) > 180 or not order_id:
        return None
    ids = ORDER.findall(query)
    if ids:
        if len(ids) != 1 or orders_in(query) != [order_id.upper()]:
            return None
        query = ORDER.sub(" ", query)
        query = re.sub(r"(?:订单号(?:码)?|单号|订单编号)[是为：:#]*", " ", query)
    normalized = _continuation(query, bool(ids))
    if normalized is None:
        return None
    if _NEUTRAL.fullmatch(normalized.replace(" ", "")):
        return Clause("", "", None, None, "")
    # Unlike the generic grammar, the assignment parser recognizes products,
    # reasons, verification and tail digits. Neutral verbs alone carry no facts.
    normalized = re.sub(r"提交|手续|下一步|往下|那份|按之前说的", " ", normalized)
    terms, two, _ = parse(normalized)
    return terms[0] if len(terms) == 1 and not two else None
