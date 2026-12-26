"""Small, auditable parser for Chinese retail-policy quantities.

Offsets refer to the NFKC text. This is deliberately not a general NLU parser:
IDs, prices quoted by customers, exceptions and arithmetic require other checks.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from decimal import Decimal

_DIGITS = dict(zip("零〇一二两三四五六七八九", "001223456789", strict=True))
_SCALES = {"十": 10, "百": 100, "千": 1000, "万": 10000}
_NUM = (
    r"(?:\d{1,3}(?:[, ]\d{3}){1,3}|\d{1,9})(?:\.\d{1,4})?(?:\s*[千万])?"
    r"|[零〇一二两三四五六七八九十百千万]{1,10}(?:点[零一二三四五六七八九]{1,4})?|半"
)
# Clock times and intervals are separate facts. Do not equate calendar days
# with working days, or a month with an arbitrary number of days.
_UNITS: dict[str, tuple[str, int]] = {
    "工作日": ("business_day", 1),
    "自然日": ("minute", 1440),
    "天": ("minute", 1440),
    "日": ("minute", 1440),
    "小时": ("minute", 60),
    "分钟": ("minute", 1),
    "周": ("minute", 10080),
    "月": ("month", 1),
    "年": ("month", 12),
    "元": ("CNY", 1),
    "块钱": ("CNY", 1),
    "块": ("CNY", 1),
    "%": ("percent", 1),
    "折": ("discount", 1),
    "倍": ("multiple", 1),
    "次": ("times", 1),
    "张": ("tickets", 1),
    "期": ("period", 1),
    "字": ("characters", 1),
    "积分": ("points", 1),
    "分": ("points", 1),
    "CM": ("cm", 1),
    "厘米": ("cm", 1),
}
_UNIT = "(?:" + "|".join(_UNITS) + ")"
_TO = r"\s*(?:-|~|～|到|至|–|—)\s*"
_MEASURE = re.compile(
    rf"(?:(?P<prefix>满|立减|减免|减|优惠|抵扣|抵|百分之|¥)\s*|(?<![0-9A-Z_.]))"
    rf"(?P<lo>{_NUM})"
    rf"(?:(?:\s{{0,8}}个?\s{{0,8}}(?P<first_unit>{_UNIT}))?{_TO}(?P<hi>{_NUM}))?"
    rf"(?:\s{{0,8}}个?\s{{0,8}}(?P<unit>{_UNIT}))?"
)
_CLOCK = re.compile(rf"(?<!\d)([01]?\d|2[0-4]):([0-5]\d)(?:{_TO}([01]?\d|2[0-4]):([0-5]\d))?(?!\d)")
_CODE = re.compile(
    r"(?<![A-Z0-9_])(?!(?:ORD|SKU|CP|RF|PP|LG|QM|IN|SN|IMEI|ID|HTTP|IPHONE|IPAD|USB|WIFI)[_\d])"
    r"[A-Z]{2,16}(?:[0-9]{1,6}|(?:_[A-Z0-9]{1,16}){1,2})(?![A-Z0-9_])"
)
_LIST = re.compile(r"(?<![0-9A-Z_])(\d{1,7})\s*(?=[/、]\s*\d)")
_END = re.compile(rf"(?:[/、]\s*\d{{1,7}}\s*){{1,8}}(?P<unit>{_UNIT})")
_COMPARATORS = (
    ("<=", re.compile(r"(?:不超过|不高于|至多|最多|≤|<=)\s*$")),
    (">=", re.compile(r"(?:不低于|不少于|至少|≥|>=)\s*$")),
    ("<", re.compile(r"(?:低于|小于|不足|<)\s*$")),
    (">", re.compile(r"(?:超过|高于|大于|>)\s*$")),
)


def normalize(text: str) -> str:
    return unicodedata.normalize("NFKC", text).upper()


def _number(value: str) -> Decimal:
    raw = "".join(value.split()).replace(",", "")
    if raw == "半":
        return Decimal("0.5")
    if raw[0].isdigit():
        if raw[-1] in _SCALES:
            return Decimal(raw[:-1]) * _SCALES[raw[-1]]
        return Decimal(raw)
    base, _, fraction = raw.partition("点")
    total = partial = current = 0
    for ch in base:
        if ch in _DIGITS:
            current = 10 * current + int(_DIGITS[ch])
        elif ch == "万":
            total += (partial + current) * 10000
            partial = current = 0
        else:
            partial += (current or 1) * _SCALES[ch]
            current = 0
    decimals = "".join(_DIGITS[d] for d in fraction)
    return Decimal(f"{total + partial + current}.{decimals}")


@dataclass(frozen=True)
class Value:
    unit: str
    value: str
    span: tuple[int, int]
    prefix: str = ""
    comparator: str = ""

    @property
    def family(self) -> str:
        return "duration" if self.unit in {"minute", "month", "business_day"} else self.unit


def _value(
    src: str, span: tuple[int, int], lo: str, hi: str | None, unit: str, prefix: str = ""
) -> Value:
    name, factor = _UNITS[unit]
    parts = [format((_number(x) * factor).normalize(), "f") for x in [lo, hi] if x]
    left = src[max(0, span[0] - 6) : span[0]]
    comp = next((symbol for symbol, pattern in _COMPARATORS if pattern.search(left)), "")
    return Value(name, "..".join(parts), span, prefix, comp)


def parse_values(src: str, *, coupons: bool) -> list[Value]:
    """Scan short, normalised clauses without assuming every numeral is a policy."""
    found = []
    if coupons:
        found += [Value("coupon", m[0], m.span()) for m in _CODE.finditer(src)]
    for m in _CLOCK.finditer(src):
        clock_start = f"{int(m[1]):02}:{m[2]}"
        end = f"..{int(m[3]):02}:{m[4]}" if m[3] else ""
        found.append(Value("clock", clock_start + end, m.span()))
    for m in _LIST.finditer(src):
        following = _END.match(src, m.end())
        if following:
            found.append(_value(src, m.span(), m[1], None, following["unit"]))
    occupied = {index for val in found for index in range(*val.span)}
    for m in _MEASURE.finditer(src):
        prefix = m["prefix"] or ""
        unit = m["unit"] or ("%" if prefix == "百分之" else "元" if prefix else "")
        if not unit or m["first_unit"] and m["first_unit"] != unit:
            continue
        if m.start("lo") in occupied or src[m.end() :].startswith("半"):
            continue
        # Approximate, colloquial forms such as 一百八 and 第一天 are
        # not reliable policy quantities. Leave them to the semantic judge.
        if re.search(r"[百千万][一二三四五六七八九]$", m["lo"]) or src[: m.start()].endswith("第"):
            continue
        if unit == "次" and src[m.end() :].startswith(("销售", "发货")):
            continue
        if unit == "张" and src[: m.start()].endswith("任"):
            continue
        start = m.start() if prefix else m.start("lo")
        found.append(_value(src, (start, m.end()), m["lo"], m["hi"], unit, prefix))
    return sorted(found, key=lambda val: val.span)
