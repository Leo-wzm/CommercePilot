"""Clause-aligned evidence checks for retail terms.

Layered ablations can run against the same citations. Matching never grants
permission to act. Only compare two clauses when there is an explicit unit
and an independent anchor (a repeated qualifier, event or unit family).
"""

from __future__ import annotations

import re
from dataclasses import replace
from decimal import Decimal

from app.guardrails.policy_facts import _COUPON, Anchor, Claim, PolicyFactReport, _Fact
from app.guardrails.policy_values import Value, _number, normalize
from app.guardrails.scoped_facts import _parts, _scope_match, _scoped
from app.schemas.retrieval import RetrievedChunk

# 限定上界/下界及其开闭性，生效时点与天数分开。
_OPERATOR = (
    ("<=", r"不超过|不高于|至多|最多|最高|封顶|上限|限额|最晚|不得多于|≤|<="),
    (">=", r"不少于|不得少于|至少|最少|起码|满|达到|不低于|最低|最早|下限|≥|>="),
    (">", r"超过|多于|大于|高于|>"),
    ("<", r"不足|低于|少于|小于|<"),
)
_COMPS = [
    (
        key,
        re.compile(
            "(?:"
            + expr
            + r")(?:只能|只|还|需|须|要|为|是|达到|支付|付|补贴|补|赔|减|等|用|可|能|可以|返还|退|收|留|再|约|\s){0,6}$"
        ),
    )
    for key, expr in _OPERATOR
]
_DIMENSIONS = {
    "start_event": {
        "placed": "下单|拍下|购买时",
        "pay": "支付成功|付款后|支付后|付清",
        "received": "签收|收货后|收到货|收货起",
        "shipped": "发货后|寄出后|揽收|发出后|发货起",
        "accepted": "受理后|获批|审核通过|申请通过|批准后",
        "delivery": "送达后|妥投后",
        "submitted": "提交后|提交起|提交之日",
        "activate": "激活后|激活起|激活日",
    },
    "chronology": {
        "before": "提前|开始前|上架前|开售前|开卖前|付款前|发出前|使用前",
        "after": "开售后|开卖后|付款后|发出后|上架后|开始后|使用后",
    },
    "fraction": {
        "reduction": "减免|减掉|减去|优惠额|立减|减价|优惠比例",
        "payment": "付款|只收|支付|要付|只付|需付",
    },
    "basis": {"gross": "折前|原价|标价|应付金额", "net": "折后|实付|净额"},
    "per": {
        "order": "整单|按单|每单|每笔|每个订单|每张订单",
        "unit": "每[件个套箱本条台双张份册页包次](?!账|用户|订单|买家)|逐[件个]|单件|每一[件个]",
        "account": "每人|每位|每户|每个?账号|每个?账户",
    },
    "refund_kind": {"refund": "退款|可退|退回|退还|返还|退给|退$", "cost": "扣除|扣取|扣款|扣$"},
    "occurrence": {"upto": "前$|最初$", "ordinal": "第$", "each": "每增加|每再"},
}
_PATTERNS = {key: {k: re.compile(v) for k, v in d.items()} for key, d in _DIMENSIONS.items()}
_COUNT = re.compile(
    r"(?<![A-Z0-9.])(?P<n>\d{1,8}(?:\.\d{1,4})?|[零一二三四五六七八九十百千万两]{1,8})"
    r"\s*(?P<unit>千克|公斤|KG|毫升|ML|公里|KM|克|G|升|米|册|台|箱|份|枚|页|本|张|次|人|双)(?![A-Z])"
)
_SCALES = {
    "千克": ("g", 1000),
    "公斤": ("g", 1000),
    "KG": ("g", 1000),
    "克": ("g", 1),
    "G": ("g", 1),
    "毫升": ("ml", 1),
    "ML": ("ml", 1),
    "升": ("ml", 1000),
    "米": ("m", 1),
    "公里": ("m", 1000),
    "KM": ("m", 1000),
    "次": ("times", 1),
    "张": ("tickets", 1),
}
_FALSE_UNIT = re.compile(r"次(?:发货|销售|配送|支付)|本(?:来|店|人|月|次)|人(?:民币|工)")
_WRONG = re.compile(
    r"^(?:是|并|的说法|说法|这[个种]说法|这个时间|的价格|\s){0,5}(?:错|不对|有误|误传|不准确|不符|[和跟与].{1,8}不符|不正确|不成立)"
)
_CORRECTIVE = re.compile(r"并非|不是|而非|误以为|误传")
_WORDS = re.compile(r"[\u4e00-\u9fffA-Z]+")
_NOISE = re.compile(
    r"十|[零一二三四五六七八九百千万两]|工作日|自然日|小时|分钟|厘米|至少|最多|最高|不少于|以前|以内|之内|不得|可以|符合|订单|商品|客服|不能|超过|需要|一般|通常|分别|每天|每次|申请|不超过"
)
_COMPOUND = {"天": 1440, "日": 1440, "小时": 60, "分钟": 1}
_COMBO = re.compile(r"(\d{1,4})\s*(天|日|小时)\s*(\d{1,2})\s*(小时|分钟)")


def _qualifiers(src: str, v: Value) -> dict[str, str]:
    local, _, before = _parts(src, v.span)
    left = before.rstrip() + v.prefix
    fields = {}
    groups = ["per"]
    if v.family == "duration":
        groups.extend(["start_event", "chronology"])
        if re.search(r"(?:发货|出库|发出)后.{0,14}(?:送[达至]|到[达货]|抵达|收到|签收)", local):
            fields["time_role"] = "delivery"
    if v.unit == "percent":
        groups.extend(["fraction", "basis", "refund_kind"])
    if v.unit in {"times", "tickets"} or v.unit.startswith("count:"):
        groups.append("occurrence")
    for key in groups:
        part = left if key in {"occurrence", "refund_kind"} else local
        hits = [k for k, p in _PATTERNS[key].items() if p.search(part)]
        if len(hits) == 1:
            fields[key] = hits[0]
    return fields


def _operator(src: str, v: Value) -> str:
    _, _, before = _parts(src, v.span)
    if v.unit == "CNY" and v.prefix == "满":
        return ">="
    if v.unit == "CNY" and re.match(
        r"^\s*,?\s*(?:则|就|均|将|将会)?(?:不可用|不能用|不支持|不予受理|不可使用)",
        src[v.span[1] :],
    ):
        # "超过 X 不支持" expresses the same upper bound as "≤ X 支持".
        for sign, pattern in _COMPS:
            if pattern.search(before[-14:]):
                return {"<=": ">", ">=": "<", ">": "<=", "<": ">="}[sign]
    if v.unit != "coupon":
        for sign, pattern in _COMPS:
            if pattern.search(before[-14:]):
                return sign
    return v.comparator


def _terms(text: str) -> set[str]:
    words = _WORDS.findall(_NOISE.sub(" ", text))
    return {word[i : i + 2] for word in words for i in range(len(word) - 1)}


def _count_values(src: str) -> list[Value]:
    result = []
    for m in _COUNT.finditer(src):
        unit = m["unit"]
        if (
            _FALSE_UNIT.match(src[m.start("unit") :])
            or src[max(0, m.start() - 1) : m.start()] == "任"
        ):
            continue
        if unit in {"次", "张"} and not src[: m.start()].rstrip().endswith(("第", "前")):
            continue
        # Classifiers like "一个人" and "一本" in ordinary prose are
        # rarely a numeric condition unless qualified by an ordinal or limit.
        if m["n"] in {"一", "两"} and not re.search(
            "第|前|限|满|每|最多|至少|超过|不得|数量", src[max(0, m.start() - 4) : m.start()]
        ):
            continue
        name, factor = _SCALES.get(unit, ("count:" + unit, 1))
        result.append(Value(name, format((_number(m["n"]) * factor).normalize(), "f"), m.span()))
    for m in _COMBO.finditer(src):
        if _COMPOUND[m[2]] <= _COMPOUND[m[4]] or not int(m[3]) < _COMPOUND[m[2]] / _COMPOUND[m[4]]:
            continue
        result.append(
            Value(
                "minute", str(_COMPOUND[m[2]] * int(m[1]) + _COMPOUND[m[4]] * int(m[3])), m.span()
            )
        )
    return result


def _extract(src: str, chunk: RetrievedChunk | None, question: str, coupons: bool) -> list[_Fact]:
    extra = _count_values(src)
    refs: list[_Fact] = []
    for item in _scoped(src, chunk=chunk, coupons=coupons, query=question, extended=True):
        v = item.data
        if any(max(new.span[0], v.span[0]) < min(new.span[1], v.span[1]) for new in extra):
            continue
        if (
            v.unit == "CNY"
            and v.prefix == "满"
            and re.match(r"\s*(?:件|款|个|人|位|名|笔)", src[v.span[1] :])
        ):
            continue
        refs.append(item)
    for v in extra:
        anchor = (
            Anchor(
                chunk_id=chunk.chunk_id,
                span=v.span,
                version=chunk.knowledge_version,
                policy_version=chunk.policy_version,
            )
            if chunk
            else None
        )
        refs.append(_Fact(v, {}, anchor))
    valid: list[_Fact] = []
    for item in sorted(refs, key=lambda r: r.data.span):
        v = item.data
        local, _, before = _parts(src, v.span)
        after = src[v.span[1] : v.span[1] + 16]
        if not chunk and (_WRONG.search(after) or _CORRECTIVE.search(before[-10:])):
            continue
        # A complementary percentage is valid only for an explicit two-way
        # decomposition of a single refund. Retain the primary stated rate.
        if (
            v.unit == "percent"
            and valid
            and "扣" in local
            and v.value.isdigit()
            and re.search("也就是|相当于|即|剩下", before)
        ):
            prior = valid[-1].data
            if (
                prior.unit == "percent"
                and prior.value.isdigit()
                and Decimal(v.value) + Decimal(prior.value) == 100
                and re.search("退", src[max(0, prior.span[0] - 5) : prior.span[0]])
            ):
                continue
        data = replace(v, comparator=_operator(src, v))
        valid.append(replace(item, data=data, subjects={**item.subjects, **_qualifiers(src, v)}))
    return valid


def _overlap(local: str, refs: list[_Fact], text: dict[str, str]) -> list[_Fact]:
    """Resolve only unique discriminative bigrams within a unit family.

    No lexicon of merchant names is required. Suppress ties: in a short
    answer the absence of a subject is not proof of contradiction.
    """
    if len({(r.data.value, r.data.unit) for r in refs}) < 2:
        return refs
    claims = _terms(local)
    candidates = []
    for ref in refs:
        if ref.anchor is None:
            return refs
        clause, sentence, _ = _parts(text[ref.anchor.chunk_id], ref.data.span)
        # Enumeration punctuation inside parentheses must not cut off the region name.
        if ")" in clause and "(" not in clause and "(" in sentence:
            clause = sentence
        candidates.append(_terms(clause))
    common = set.intersection(*candidates)
    weights = [len((c - common) & claims) for c in candidates]
    best = max(weights)
    if best == 0:
        return refs
    short = [r for r, w in zip(refs, weights, strict=True) if w == best]
    if len({(r.data.value, r.data.unit) for r in short}) != 1:
        return refs
    # Do not use a vague clause as an excuse for overriding typed matches
    # (for example a different named coupon or instalment period).
    if any(r.subjects.get("coupon") or r.subjects.get("period") for r in refs):
        return refs
    return short


def _judge(
    item: _Fact, src: str, index: list[_Fact], texts: dict[str, str], lexical: bool
) -> Claim:
    v = item.data
    pool = [r for r in index if r.data.family == v.family]
    local, _, _ = _parts(src, v.span)
    # A business time window and the start time of an audit are distinct
    # values. Match a range against other explicit ranges before using a role.
    if v.unit == "clock" and ".." in v.value:
        ranges = [r for r in pool if ".." in r.data.value]
        if ranges:
            pool = ranges
    # A named role must be compatible when both sides have one. Unknown
    # roles are kept in the pool. Prefer explicitly aligned entries.
    pool = [
        r
        for r in pool
        if not any(
            r.subjects.get(k) and r.subjects[k] != role
            for k, role in item.subjects.items()
            if k in {"time_role"} and v.family == "duration"
        )
    ] or pool
    for k, role in sorted(item.subjects.items(), key=lambda kv: kv[0] != "fraction"):
        selected = [r for r in pool if r.subjects.get(k) == role]
        if selected:
            pool = selected
    if lexical and len(pool) > 1 and v.unit not in {"period", "coupon", "clock"}:
        pool = _overlap(local, pool, texts)
    verdict = _scope_match(item, pool)
    if not verdict.evidence:
        return verdict
    paired = [r for r in pool if r.anchor in verdict.evidence]
    keys = {"occurrence", "start_event", "chronology", "basis", "per", "refund_kind", "fraction"}
    for key in sorted(keys.intersection(item.subjects)):
        if paired and all(
            r.subjects.get(key) and r.subjects[key] != item.subjects[key] for r in paired
        ):
            return verdict.model_copy(
                update={"decision": "conflict", "reason": "incompatible_" + key}
            )
    return verdict


def check_aligned_facts(
    answer: str,
    chunks: list[RetrievedChunk],
    *,
    query: str = "",
    lexical: bool = True,
) -> PolicyFactReport:
    """Compare answer spans against their actual citations, never the query."""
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
    src, question = normalize(answer), normalize(query)
    texts = {c.chunk_id: normalize(c.index_text) for c in chunks}
    coupons = any(_COUPON.search(t) for t in (src, question, *texts.values()))
    proposed = _extract(src, None, question, coupons)
    if len(proposed) > 96:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    if not proposed:
        return PolicyFactReport(decision="abstain", reason="no_scoped_claims")
    index = [f for c in chunks for f in _extract(texts[c.chunk_id], c, "", coupons)]
    if len(index) > 512:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    claims = [_judge(item, src, index, texts, lexical) for item in proposed]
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
