"""Retail quantity alignment with clause scope and conservative abstention.

This is the final, opt-in extension of the anchored replay in policy_facts.
Keep the old arms executable. An aligned quantity is never evidence for an
entire sentence, an entitlement, or a transaction.
"""

from __future__ import annotations

import re
from collections.abc import Iterable
from dataclasses import replace

from app.guardrails.policy_facts import (
    _COUPON,
    Anchor,
    Claim,
    PolicyFactReport,
    _Fact,
    _facts,
    _roles,
    _verify,
)
from app.guardrails.policy_values import Value, _number, normalize, parse_values
from app.schemas.retrieval import RetrievedChunk

# A dimension is informative only when the clause names one alternative.
# Index and answer go through the same matcher. Local text overrides headings.
_GROUPS = {
    "invoice": {
        "special": r"专用(?:电子)?发票|增值税专票|专票",
        "standard": r"普通(?:电子)?(?:发票|票)|普票",
    },
    "time_role": {
        "audit": r"审核|核准|审批|受理",
        "deposit": r"到账|退回原卡|入账",
        "validity": r"有效期|有效时长|到期|失效",
        "hold": r"库存.{0,6}(?:锁|保留)|锁库存",
        "ship": r"出库|发出|发货",
        "delivery": r"送达|妥投|签收时效",
    },
    "point_rule": {
        "limit": r"抵(?:扣|现)?.{0,7}(?:封顶|上限|最多)|(?:每日|每天|每单|单日).{0,6}(?:可抵|最多)|封顶",
        "exchange": r"(?:积分|分).{0,4}(?:抵|兑)",
        "earn": r"元.{0,4}(?:积|获|得|赠)",
    },
    "change": {
        "address": r"收货地址|修改地址|改址|变更地址",
        "failed_delivery": r"(?:投递|派送|配送|送货)失败|联系不上|无人签收",
        "replacement": r"换货|换新",
        "invoice": r"发票|开票|抬头",
        "pick_up": r"上门取件|预约取件",
    },
    "cost": {
        "cap": r"最高|上限|封顶|最多赔|限额",
        "minimum": r"起步价|最低|至少需|门槛|起用金额",
        "added": r"加收|额外收|附加|另收",
        "fee": r"手续[费款]|服务费|工本费",
        "price": r"单价|售价|原价",
    },
    "tier": {
        "default": r"普通会员|非会员|非付费|标准会员",
        "silver": r"白银|银卡|银牌",
        "gold": r"黄金|金卡|金牌",
        "platinum": r"铂金|白金",
        "vip": r"VIP|尊享|超级会员",
    },
    "daytype": {
        "weekday": r"工作日(?!内)|周一至周五|平日",
        "weekend": r"周[末六日]|双休日",
        "holiday": r"节假日|法定假日",
    },
    "measurement": {"waist": r"腰围", "chest": r"胸围", "hip": r"臀围", "length": r"衣长|裤长"},
}
_PATTERNS = {
    key: {k: re.compile(v) for k, v in choices.items()} for key, choices in _GROUPS.items()
}
_APPLIES = {
    "CNY": ("point_rule", "cost", "tier", "daytype", "change"),
    "points": ("point_rule", "tier"),
    "percent": ("tier", "cost", "point_rule"),
    "discount": ("tier", "daytype"),
    "times": ("change", "tier", "daytype"),
    "clock": ("daytype", "time_role", "tier"),
    "duration": ("invoice", "time_role", "tier", "change"),
    "cm": ("measurement",),
}
_SIZE = re.compile(r"(?<![A-Z0-9])(?P<size>(?:[2-5]X|X{0,3})(?:S|L)|M)(?:号|码)?(?![A-Z])")
_ROW = re.compile(
    _SIZE.pattern
    + r"\s*(?:胸围|腰围|臀围|衣长|裤长)?\s*[:为]?\s*(?P<number>\d{1,3}(?:\.\d{1,2})?)(?![\d.])"
)
_NUMERAL = r"(?P<number>[0-9零〇一二两三四五六七八九十百]{1,4})"
_EXTRA = {
    "suffix_digits": re.compile(r"(?:尾号|末尾|后|末|尾)(?:的)?\s*" + _NUMERAL + r"\s*位"),
    "warehouses": re.compile(
        r"(?<![A-Z0-9])"
        + _NUMERAL
        + r"\s*(?:座|个|家)?\s*(?:及以上|以上|或更多)?\s*(?:仓库|发货仓)"
    ),
    "items": re.compile(r"(?<![A-Z0-9第])" + _NUMERAL + r"\s*件(?!事)"),
}
_STATEMENT = re.compile(r"[。！？?!;；\n]")
_COMMA = re.compile(r"[,、]")
_QUOTE = re.compile(
    r"(?:您|你)(?:(?:刚才)?提到|说|想|希望|计划|打算|已|准备|预计|要用|打算用|要求|下单|的|提供|刚才)"
)
_DENIAL = re.compile(r"并非|不是|而非|例如|假设|举例|比如|如果")
_ASSERTION = re.compile(
    r"上限|最多|至少|限额|门槛|政策|应当|允许|规则|可以|符合|要求在|根据|规定|须|必须"
)


def _unique(text: str, patterns: dict[str, re.Pattern[str]]) -> str:
    hits = [key for key, pattern in patterns.items() if pattern.search(text)]
    return hits[0] if len(hits) == 1 else ""


def _parts(text: str, span: tuple[int, int]) -> tuple[str, str, str]:
    start, end = span
    beginning = max((m.end() for m in _STATEMENT.finditer(text, 0, start)), default=0)
    stop = _STATEMENT.search(text, end)
    ending = stop.start() if stop else len(text)
    pre = text[beginning:start]
    last = next(reversed(list(_COMMA.finditer(pre))), None)
    left = beginning + (last.end() if last else 0)
    next_comma = _COMMA.search(text, end, ending)
    right = next_comma.start() if next_comma else ending
    return text[left:right], text[beginning:ending], text[left:start]


def _dimensions(src: str, item: _Fact, heading: str, question: str) -> dict[str, str]:
    value = item.data
    local, sentence, _ = _parts(src, value.span)
    scope = {}
    for group in _APPLIES.get(value.family, ()):
        possibilities = _PATTERNS[group]
        # Prefer boundaries over inheriting a second, unrelated constraint.
        parts = [local]
        if group in {"invoice", "change", "tier", "measurement"}:
            parts.extend([sentence, heading, question])
        elif group in {"daytype", "point_rule", "time_role"}:
            parts.append(heading)
        for part in parts:
            if not part:
                continue
            role = _unique(part, possibilities)
            if role:
                scope[group] = role
                break
    if value.unit == "cm":
        sizes = {m["size"] for m in _SIZE.finditer(local)}
        if len(sizes) == 1:
            scope["size"] = next(iter(sizes))
    return scope


def _extras(src: str, chunk: RetrievedChunk | None) -> Iterable[_Fact]:
    def make(unit: str, match: re.Match[str], span: tuple[int, int], comp: str = "") -> _Fact:
        anchor = (
            Anchor(
                chunk_id=chunk.chunk_id,
                span=span,
                version=chunk.knowledge_version,
                policy_version=chunk.policy_version,
            )
            if chunk
            else None
        )
        return _Fact(
            Value(unit, format(_number(match["number"]).normalize(), "f"), span, comparator=comp),
            {},
            anchor,
        )

    for unit, pattern in _EXTRA.items():
        for m in pattern.finditer(src):
            if _DENIAL.search(src[max(m.start() - 5, 0) : m.start()]) and not chunk:
                continue
            comp = ">=" if "以上" in m[0] else ""
            yield make(unit, m, m.span(), comp)
    # A row with an omitted unit inherits it only within a labelled table.
    for match in re.finditer(r"[^。!?！？;\n]+", src):
        if re.search(r"单位\s*[:为]?\s*(?:CM|厘米)", match[0]):
            for entry in _ROW.finditer(match[0]):
                start, end = entry.span("number")
                yield make("cm", entry, (start + match.start(), end + match.start()))


def _scoped(
    text: str,
    *,
    chunk: RetrievedChunk | None,
    coupons: bool,
    query: str,
    extended: bool,
) -> Iterable[_Fact]:
    src = normalize(text)
    basic = _facts(src, chunk=chunk, query="", coupons=coupons, legacy=False)
    heading = normalize(chunk.section or "") if chunk else ""
    mentioned = {(v.unit, v.value) for v in parse_values(query, coupons=False)} if query else set()
    seen = set()
    for item in [*basic, *(_extras(src, chunk) if extended else ())]:
        v = item.data
        key = (v.unit, v.span)
        if key in seen:
            continue
        seen.add(key)
        if not chunk and (v.unit, v.value) in mentioned:
            _, _, before = _parts(src, v.span)
            if _QUOTE.search(before) and not _ASSERTION.search(before):
                continue
        extra = _dimensions(src, item, heading, query if len(src) < 42 else "")
        inherited = (
            _roles(query, v, "", legacy=False)
            if query and len(src) <= 32 and not item.subjects
            else {}
        )
        yield replace(item, subjects={**inherited, **extra, **item.subjects})


def _scope_match(item: _Fact, index: list[_Fact]) -> Claim:
    # A new dimension may narrow a candidate set only when different
    # alternatives are named in the cited bundle. Unknown does not mean false.
    candidates = [x for x in index if x.data.family == item.data.family]
    dimensions = set(_GROUPS) | {"size"}
    independent = {
        k: v
        for k, v in item.subjects.items()
        if k not in dimensions or len({r.subjects.get(k) for r in candidates} - {None}) > 1
    }
    check = _verify(replace(item, subjects=independent), candidates, "anchored")
    # A match in the wrong explicit class must not be credited. An
    # unspecified class may still be a generic rule; keep this inconclusive.
    if check.decision == "matched" and item.subjects:
        selected = [f for f in index if f.anchor in check.evidence]
        if selected and all(
            any(f.subjects[k] != v for k, v in item.subjects.items() if k in f.subjects)
            for f in selected
        ):
            return check.model_copy(update={"decision": "abstain", "reason": "subject_unavailable"})
    return check


def check_scoped_facts(
    answer: str,
    chunks: list[RetrievedChunk],
    *,
    query: str = "",
    extended: bool = True,
) -> PolicyFactReport:
    """Call only with the visible, version-validated citations for this turn."""
    if not chunks:
        return PolicyFactReport(decision="abstain", reason="missing_citation")
    if (
        len(chunks) > 6
        or len(answer) > 6000
        or len(query) > 4000
        or any(len(c.index_text) > 4096 for c in chunks)
    ):
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    if len({c.knowledge_version for c in chunks}) > 1 or len({c.chunk_id for c in chunks}) != len(
        chunks
    ):
        return PolicyFactReport(decision="abstain", reason="mixed_snapshot")
    question = normalize(query)
    coupons = any(_COUPON.search(t) for t in (question, answer, *(c.index_text for c in chunks)))
    proposed = list(_scoped(answer, chunk=None, query=question, coupons=coupons, extended=extended))
    if len(proposed) > 96:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    if not proposed:
        return PolicyFactReport(decision="abstain", reason="no_scoped_claims")
    index = [
        f
        for c in chunks
        for f in _scoped(c.index_text, chunk=c, query="", coupons=coupons, extended=extended)
    ]
    if len(index) > 512:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    claims = [_scope_match(f, index) for f in proposed]
    conflicts = [i for i, c in enumerate(claims) if c.decision == "conflict"]
    return PolicyFactReport(
        decision="conflict"
        if conflicts
        else "matched"
        if all(c.decision == "matched" for c in claims)
        else "abstain",
        claims=claims,
        conflicts=conflicts,
    )
