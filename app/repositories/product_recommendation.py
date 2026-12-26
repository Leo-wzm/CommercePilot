"""One read-only SKU query. Arbitrary catalog text is never a SQL expression."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from decimal import Decimal

from sqlalchemy import func, literal, or_, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.repositories.models import ProductRow
from app.schemas.order import Product

# Canonical merchant tags are comma-delimited single-value key=value facts.
# Keep existing free tags searchable, but they cannot prove negative attributes.
_ATTRIBUTES = {
    **{v: "color" for v in "黑色 白色 蓝色 红色 藏蓝 黄色 粉色 紫色 绿色 灰色 银色 金色".split()},
    **{v: "material" for v in "塑料 玻璃 陶瓷 纯棉 棉质 涤纶 不锈钢 皮革 木质 金属".split()},
    "无线": "connectivity",
    "有线": "connectivity",
}
_TERM = r"[a-z][a-z0-9_]{0,23}"
_VALUE = r"[\w.%+-]{1,32}"
_PAIR = re.compile(rf"(?<![\w=])(?:(not\s+|!))?({_TERM})(!?=)({_VALUE})(?![\w=])", re.I)
_CLAUSE = re.compile(
    r"(不想要|别推荐|不要|排除|不考虑|不含|不能是|不是|别要)?(" + "|".join(_ATTRIBUTES) + r")"
)
_NUM = r"(?:[0-9]{1,8}(?:\.[0-9]{1,2})?|[一二两三四五六七八九十百千零]+)"
_RANGE = re.compile(rf"(?:预算|价格)?({_NUM})(?:元|块)?(?:到|至|~|–|-)({_NUM})(?:元|块)?")
_BOUND = re.compile(
    rf"(不超过|不高于|不低于|别超过|不能超过|不到|最多|至少|低于|高于|预算|at most|at least|under|over)?\s*(\$?)({_NUM})(元|块钱|块)?(以内|以下|内|以上)?",
    re.I,
)
_UNKNOWN = re.compile(
    r"不要|排除|不能|别|不想|不是|不考虑|不含|不超|便宜|以上|以下|以内|低于|高于|价格|预算|总价|合计|一共|折|优惠|券|[美日港]元|二手|或者|以及|和|最贵|左右|大概"
)
_CLARIFY = "请明确品类、单件预算和必要规格。仅按商品目录中可核实的信息筛选。"


@dataclass
class Constraints:
    term: str = ""
    negative_terms: set[str] = field(default_factory=set)
    minimum: int = 0
    maximum: int | None = None
    currency: str | None = None
    include: dict[str, set[str]] = field(default_factory=dict)
    exclude: dict[str, set[str]] = field(default_factory=dict)

    def add(self, key: str, value: str, exclude: bool, *, alternative: bool = False) -> None:
        key = key.lower()
        if key in {"currency", "sku", "inventory", "price", "price_cents", "category", "stock"}:
            raise ValueError("dedicated fields are not attributes")
        if exclude:
            self.exclude.setdefault(key, set()).add(value)
        elif key in self.include and value not in self.include[key] and not alternative:
            raise ValueError("multiple alternatives")
        else:
            self.include.setdefault(key, set()).add(value)
        if self.include.get(key, set()) & self.exclude.get(key, set()):
            raise ValueError("contradictory attribute")

    def bound(self, text: str, op: str, currency: str) -> None:
        if self.currency and self.currency != currency:
            raise ValueError("mixed currency")
        self.currency = currency
        amount = _cents(text)
        if op in ("不低于", "至少", "以上", "at least", "高于", "over"):
            self.minimum = max(self.minimum, amount + (op in ("高于", "over")))
        else:
            amount -= op in ("不到", "低于", "under")
            self.maximum = amount if self.maximum is None else min(self.maximum, amount)


def _cents(text: str) -> int:
    if text.isascii():
        return int(Decimal(text) * 100)
    units = {"千": 1000, "百": 100, "十": 10}
    digits = "零一二三四五六七八九"
    total, digit, last = 0, 0, 10000
    gap = False
    for char in text.replace("两", "二"):
        if char == "零":
            if not total or digit or gap:
                raise ValueError("invalid zero")
            gap = True
        elif char in digits:
            if digit:
                raise ValueError("ambiguous digits")
            digit = digits.index(char)
        else:
            unit = units[char]
            if unit >= last or (not digit and total):
                raise ValueError("amount")
            total += (digit or 1) * unit
            digit, last, gap = 0, unit, False
    if (gap and not digit) or (digit and last in (100, 1000) and not gap):
        raise ValueError("ambiguous amount")
    return (total + digit) * 100


# This vocabulary only disambiguates explicitly named items, never inferred preferences.
_FAMILY = r"耳机|鼠标|键盘|音箱|手表|手机|平板|笔记本电脑|充电器|水杯|杯子|马克杯|上衣|衣服|短袖|鞋子|跑鞋|外套|裤子"
_ALIASES = (("杯子", "水杯"), ("衣服", "上衣"))
_COLORS = r"[红白蓝灰紫黄黑绿粉]"
_SKIP = re.compile(
    r"麻烦|帮我|帮忙|让我|给我|我想|请问|请|你们|现在|最近|今天|目前|随便|其他|别的|"
    r"价格不限|颜色不限|材质不限|无所谓|现货|在售|推荐|选购|挑选|挑|看看|看点|看下|看|购买|想买|买|"
    r"商品|有现货|有货|有没有|还有|有么|有吗|有啥|什么|想要|必须|需要|都行|也行|就是|我喜欢|选|找|来|哦|"
    r"都|能|还|的|吗|吧|呢|啊|个|款|件|了|点|整|之间|[，,。？！?、\s]"
)


def _plain(text: str, req: Constraints) -> str:
    """Retain unknown terms as keywords. Never delete an arbitrary surrounding clause."""
    text = re.sub(r"(?:只看|仅看|仅限|只要|最好|优先|必须)(?:有现货|现货|有货)(?:的)?", "", text)
    text = re.sub(r"(?:按价格|价格)?(?:从低到高|从便宜到贵|升序|由低到高|低价优先)", "", text)
    text = re.sub(r"(" + "|".join(_ATTRIBUTES) + r")(?:材质|颜色|配色|款式)", r"\1", text)
    text = re.sub(r"别给我(?:选|推荐)|不接受|不希望|别选|不用选", "不要", text)

    text = re.sub(r"(?:通勤|日常|家里|在家|工作|办公)(?:使用|用|穿|戴)", "", text)
    text = re.sub(r"买得到|能买到", "有货", text)
    text = re.sub(r"(?:没货|缺货|无货)(?:的)?(?:也)?(?:别发|不要|别推荐|不看)", "", text)
    text = re.sub(r"(?:别给我|请勿|不要)(?:看|推荐|发)(?:缺货|没货|无货)(?:的)?", "", text)
    text = re.sub(
        r"(?:不想要|别给我选|别推荐|不考虑|排除|不要)([黑白蓝灰紫黄绿红粉])(?=的|款|[，,。？！?、\s]|$)",
        r"不要\1色",
        text,
    )
    text = re.sub(rf"({_COLORS})(?=的|款|{_FAMILY})", r"\1色", text)
    text = re.sub(rf"(?:不要|排除|不考虑|别推荐)({_FAMILY})", lambda m: _exclude_term(m, req), text)
    text = re.sub(r"不用插线|不带线", "无线", text)
    text = re.sub(r"带线", "有线", text)
    text = re.sub(r"便宜点|贵点也行|价格不限|材质不限|颜色不限", "", text)
    # Confine removal of context to ordinary leading use cases.
    text = re.sub(
        r"^(?:给|在)?(?:家里|宿舍|办公(?:室)?|公司|通勤|上课|学习|工作|平时|日常|长辈)(?:使用|用|穿|戴)?的?",
        "",
        text,
    )
    return text


def _exclude_term(match: re.Match[str], req: Constraints) -> str:
    req.negative_terms.add(match[1])
    for pair in _ALIASES:
        if match[1] in pair:
            req.negative_terms.update(pair)
    return " "


def _attribute_phrases(text: str, req: Constraints) -> str:
    """Apply negation to whole coordinated groups, and OR to one field only."""
    previous, negated, end = "", False, 0
    parts = []
    matches = list(_CLAUSE.finditer(text))
    for idx, m in enumerate(matches):
        gap = text[end : m.start()]
        key = _ATTRIBUTES[m[2]]
        previous_end = m.end()
        tail = text[
            previous_end : (matches[idx + 1].start() if idx + 1 < len(matches) else len(text))
        ]
        suffix = re.match(r"(?:的)?(?:都|全|也)?(?:不要|不考虑|除外|不行|就算了)", tail)
        alternative = previous == key and not m[1] and gap in {"或", "或者", "也行"} and not negated
        both_negative = previous == key and negated and gap in {"和", "、", "以及"}
        if not (alternative or both_negative):
            parts.append(gap)
        if suffix and m[1]:
            raise ValueError("double negation")
        negated = bool(m[1]) or both_negative or bool(suffix)
        req.add(key, m[2], negated, alternative=alternative)
        previous, end = key, previous_end + (suffix.end() if suffix else 0)
    parts.append(text[end:])
    return "".join(parts)


def _attributes(text: str, req: Constraints) -> str:
    atom = "(?:" + "|".join(_ATTRIBUTES) + ")"
    negative_group = rf"({atom}(?:(?:和|、|以及){atom})+)(?:的)?(?:都|全)?(?:不要|不考虑|除外)"
    # Move a postfix negation before a complete coordinated phrase. Reject
    # cross-field groups in _attribute_phrases unless every field is explicit.
    if re.search(r"(?:不要|排除|不考虑)" + negative_group, text):
        raise ValueError("double negation")
    text = re.sub(negative_group, r"排除\1", text)
    return _attribute_phrases(text, req)


def _standalone_keyword(text: str) -> bool:
    """Do not interpret product numbers such as 'X100' as a budget."""
    if not re.fullmatch(r"[\w][\w +.-]{0,31}", text):
        return False
    if not re.search(r"[a-zA-Z]", text) or re.search(r"\d\s*(?:到|至|-)\s*\d", text):
        return False
    if re.search(
        r"元|块|以内|以上|以下|预算|价格|至少|不低于|不高于|低于|高于|最多|最低|不超|超过|内|到|之间|不要|排除|不|别|没|有货|现货|推荐|想|要|买|送|看|两个|颜色|最好|材质|适合|优先|几款|全|最|之前|同款|新出",
        text,
    ):
        return False
    if _CLAUSE.search(text) or re.search(r"\b(?:not|or|under|over|at least|at most)\b", text, re.I):
        return False
    return True


def parse_request(category: str | None, query: str) -> Constraints:
    req = Constraints()
    text = query.strip()
    if re.search(
        r"不同品类|不同类型|不同种类|送.{0,10}礼物|送给|最新|新出|不同款|最贵|几件|各一|每件|总价|[几两0-9]+(?:副|件|个|台)|左右|出头|[十百千]多|礼物|礼品|小物件|差不多|大概|上次|之前|同款",
        text,
    ):
        raise ValueError("unsupported combination")
    if not text:
        req.term = "" if category else "热销"
        return req
    if _standalone_keyword(text):
        req.term = text
        return req

    def pair(m: re.Match[str]) -> str:
        req.add(m[2], m[4], bool(m[1]) or m[3] == "!=")
        return " "

    def between(m: re.Match[str]) -> str:
        req.bound(m[1], "以上", "CNY")
        req.bound(m[2], "以下", "CNY")
        return " "

    def money(m: re.Match[str]) -> str:
        if (m[2] and m[4]) or (not m[1] and not m[5]) or (m[1] and m[5] and m[1] != "预算"):
            raise ValueError("ambiguous comparison")
        usd = bool(m[2])
        if usd and not m[3].isascii():
            raise ValueError("ambiguous currency")
        req.bound(m[3], (m[5] or m[1]).lower(), "USD" if usd else "CNY")
        return " "

    if re.search(r"\bnot\s+\w+!=|!\w+!=", text, re.I):
        raise ValueError("ambiguous exclusion")
    text = _PAIR.sub(pair, text)
    if re.search(r"(?i)\bnot\b|[=]", text):
        raise ValueError("unsupported attribute syntax")

    if re.search(
        r"\d+\.\d{3,}|[\d零一二两三四五六七八九十百千]\s*(?:万|k\b)|\d+\s*(?:元|块)\s*\d+",
        text,
        re.I,
    ):
        raise ValueError("unsupported amount notation")
    text = _plain(text, req)
    text = re.sub(
        r"不要超(?:过)?|别超(?:过)?|不超(?:过)?|不得超(?:过)?|不能高于|不高过|控制在",
        "不超过",
        text,
    )
    text = re.sub(r"(?:不要|不想要)(?:低于|少于)|不能低于", "不低于", text)
    text = re.sub(
        r"(?:价格|预算)(?=不超过|最多|不低于|不高于|别超过|至少|低于|高于|不能超过)", "", text
    )
    text = re.sub(r"(?:[一二两三123几]款|一些|一下|一个|随便)", "", text)
    text = re.sub(r"(?<=[0-9])\s+(?=元|块|以内|以下|以上|到|至|~|-)", "", text)
    text = re.sub(r"(?<=[到至~-])\s+(?=[0-9])", "", text)
    text = _BOUND.sub(money, _RANGE.sub(between, text))
    text = _attributes(text, req)
    text = _SKIP.sub("", text)
    if re.search("给|需要|支持|帮|请|买|看|想", text):
        raise ValueError("unclear request")
    if _UNKNOWN.search(text) or (text and not re.fullmatch(r"[\w-]{1,32}", text)):
        raise ValueError("unrecognized filter")
    if re.search(r"美元|折|总计|一起", query):
        raise ValueError("unsupported price")
    if text in req.negative_terms or re.search(
        r"不|或|没|除外|只有|都要|也行|即可|怕|必须|无所谓|最好|尽量|优先",
        text.replace("不锈钢", ""),
    ):
        raise ValueError("ambiguous keyword")
    req.term = text or ""
    if any(
        _variants(k, v) & _variants(k, req.exclude.get(k, set())) for k, v in req.include.items()
    ):
        raise ValueError("contradictory constraints")
    if len(req.include) + len(req.exclude) > 8:
        raise ValueError("too many attributes")
    if not (
        category
        or text
        or req.currency
        or req.include
        or req.exclude
        or req.negative_terms
        or re.search("随便|有什么|什么|看看", query)
    ):
        raise ValueError("missing constraints")
    return req


# Only map equivalent, explicit values. "无线" never implies a Bluetooth protocol.
_FACT_ALIASES = {
    "color": {
        "红色": "red",
        "白色": "white",
        "蓝色": "blue",
        "黑色": "black",
        "绿色": "green",
        "黄色": "yellow",
        "粉色": "pink",
        "紫色": "purple",
        "金色": "gold",
        "银色": "silver",
    },
    "connectivity": {"有线": "wired", "无线": "wireless"},
    "material": {"玻璃": "glass", "塑料": "plastic", "陶瓷": "ceramic", "皮革": "leather"},
}


def _variants(key: str, values: set[str]) -> set[str]:
    equivalents = {value.lower() for value in values}
    for left, right in _FACT_ALIASES.get(key, {}).items():
        if left in equivalents or right in equivalents:
            equivalents.update((left, right))
    return equivalents


async def recommend(
    db: AsyncSession, category: str | None, query: str
) -> tuple[list[Product], str | None]:
    category = (category or "").strip()
    try:
        req = parse_request(category, query)
    except ValueError:
        return [], _CLARIFY
    stmt = select(ProductRow).where(ProductRow.inventory > 0, ProductRow.price_cents >= req.minimum)
    if req.maximum is not None:
        stmt = stmt.where(ProductRow.price_cents <= req.maximum)
    if category:
        stmt = stmt.where(ProductRow.category == category)
    tags = literal(",") + ProductRow.tags + literal(",")
    if req.currency:
        # Unmarked project prices use CNY. A foreign currency needs an explicit catalog fact.
        unit = tags.contains(f",currency={req.currency},", autoescape=True)
        if req.currency == "CNY":
            unit = or_(unit, ~tags.contains(",currency="))
        stmt = stmt.where(unit, ~tags.like("%,currency=%,currency=%"))
    for blocked_term in sorted(req.negative_terms):
        stmt = stmt.where(
            ~ProductRow.name.contains(blocked_term, autoescape=True),
            ProductRow.category != blocked_term,
            ~tags.contains(f",family={blocked_term},", autoescape=True),
            ~tags.contains(f",{blocked_term},", autoescape=True),
        )
    if req.term:
        terms = {req.term}
        for pair in _ALIASES:
            if req.term in pair:
                terms.update(pair)
        stmt = stmt.where(
            or_(
                ProductRow.category.in_(sorted(terms)),
                *(tags.contains(f",family={word},", autoescape=True) for word in sorted(terms)),
                *(
                    func.lower(ProductRow.name).contains(word.lower(), autoescape=True)
                    for word in sorted(terms)
                ),
                *(tags.contains(f",{word},", autoescape=True) for word in sorted(terms)),
            )
        )
    facets = func.lower(tags)
    for key in sorted(set(req.include) | set(req.exclude)):
        prefix = f",{key}="
        # Ambiguous or empty single-valued facts cannot establish a match.
        stmt = stmt.where(
            facets.contains(prefix, autoescape=True),
            ~facets.contains(prefix + ",", autoescape=True),
            ~facets.contains(prefix + " ", autoescape=True),
            ~facets.contains(" ,", autoescape=True),
            ~facets.contains(", ", autoescape=True),
            ~facets.contains(prefix + "unknown,", autoescape=True),
            ~facets.contains(prefix + "未知,", autoescape=True),
            ~facets.contains(prefix + "?,", autoescape=True),
            ~facets.like(
                "%" + prefix.replace("_", r"\_") + "%" + prefix.replace("_", r"\_") + "%",
                escape="\\",
            ),
        )
        if key in req.include:
            stmt = stmt.where(
                or_(
                    *(
                        facets.contains(f"{prefix}{allowed.lower()},", autoescape=True)
                        for allowed in sorted(_variants(key, req.include[key]))
                    )
                )
            )
        for blocked in sorted(_variants(key, req.exclude.get(key, set()))):
            stmt = stmt.where(~facets.contains(f"{prefix}{blocked.lower()},", autoescape=True))
    rows = await db.scalars(stmt.order_by(ProductRow.price_cents, ProductRow.sku).limit(3))
    products = [
        Product(
            sku=r.sku,
            name=r.name,
            category=r.category,
            price_cents=r.price_cents,
            inventory=r.inventory,
            tags=[t for t in r.tags.split(",") if t],
            description=r.description,
        )
        for r in rows
    ]
    if not products and req.term and category and not (req.currency or req.include or req.exclude):
        return [], _CLARIFY
    return products, None
