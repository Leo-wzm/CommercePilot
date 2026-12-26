"""Scoped quantity checks for retail answers, subordinate to the semantic judge.

This checker cannot establish entailment. In particular a value match never
decides eligibility, exception priority, causal claims or policy completeness.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from app.guardrails.policy_values import Value, normalize, parse_values
from app.schemas.retrieval import RetrievedChunk

Decision = Literal["matched", "conflict", "abstain"]
Mode = Literal["typed", "anchored", "anchored_v1"]
_COUPON = re.compile(r"券|满减|促销|优惠码")
_QUOTED = re.compile(r"(?:您|你)(?:说|提到|提供|刚才|下单|已|的)|比如|例如|假设|举例")
_DENIED = re.compile(r"(?:并非|不是|而非|并不是)(?:应?该)?\s*$")
_POLICY = re.compile(
    r"门槛|手续费|保修|发货|内驳回|退款|到账|时限|审核|费用|赔付|有效期|退货|配送|满|立减|开具"
)
_FOOTNOTE = re.compile(r"\[(?:[A-Z0-9_-]{1,80}_\d{2,4}|\d+)\]")
_DATE = re.compile(r"(?:\d{4}\s*年\s*)?\d{1,2}\s*月\s*\d{1,2}\s*[日号]|\d{4}\s*年")
_ARITHMETIC = re.compile(r"还差|还需|再付|还要|合计|算下来|减完|减后|优惠后|支付了|已付|实付了")
_SEGMENTS = re.compile(r"[^。\n;；!?！？]+")
# Within one topic, amounts/times can change across subjects. Classes are
# independent: a shipping fee can have both a region and an amount role.
_GROUPS = {
    "return": {"defect": "质量|凭证", "ordinary": "无理由"},
    "complaint": {"ordinary": "一般投诉|普通投诉|首次回复|首回", "urgent": "升级投诉|值班经理"},
    "payment": {"wallet": "支付宝|微信", "card": "银行卡|储蓄卡|信用卡"},
    "shipping": {
        "east": "江浙沪皖",
        "other": "其他省|其它省",
        "remote": "偏远",
        "island": "岛屿|海岛",
    },
    "warranty": {"digital": "数码配件", "household": "家居百货"},
    "support": {"agent": "人工坐席|人工客服", "robot": "机器人"},
    "coupon_type": {"new": "新人券|新客券", "shipping": "包邮券", "store": "店铺券"},
    "amount": {
        "threshold": "门槛|起用金额",
        "fee": "手续费",
        "annual": "年卡|年费",
        "saving": "立减|减免|少付",
    },
}
# Separate the lifecycle event from the item class. A phase has to be
# explicit at both ends (e.g. submission vs. dispatch) to constrain a match.
_PHASES = {
    "warranty_item": {"plated": "镀金|合金饰品", "precious": "银饰|银与|K金"},
    "milestone": {
        "report": "上报时限|上传.{0,5}(照片|凭证)|提交.{0,5}(照片|视频|凭证)",
        "resend": "补发|重新发出",
        "callback": "回访|普通查询",
        "escalation": "丢件|升级承运商",
    },
}
_PHASE_ROLES = {
    group: {k: re.compile(v) for k, v in entries.items()} for group, entries in _PHASES.items()
}
_ROLES = {
    group: {k: re.compile(v) for k, v in entries.items()} for group, entries in _GROUPS.items()
}


class Anchor(BaseModel):
    chunk_id: str
    span: tuple[int, int]
    version: str | None = None
    policy_version: str


class Claim(BaseModel):
    unit: str
    value: str
    span: tuple[int, int]
    decision: Decision
    reason: str
    evidence: list[Anchor] = Field(default_factory=list)


class PolicyFactReport(BaseModel):
    decision: Decision
    claims: list[Claim] = Field(default_factory=list)
    conflicts: list[int] = Field(default_factory=list)
    reason: str = ""


@dataclass(frozen=True)
class _Fact:
    data: Value
    subjects: dict[str, str]
    anchor: Anchor | None
    policy: bool = False


def _roles(local: str, val: Value, code: str, *, legacy: bool) -> dict[str, str]:
    roles = {}
    tables = _ROLES if legacy else _ROLES | _PHASE_ROLES
    for group, entries in tables.items():
        hits = [k for k, pattern in entries.items() if pattern.search(local)]
        if len(hits) == 1:
            roles[group] = hits[0]
    if val.unit == "CNY":
        if val.prefix == "满":
            roles["amount"] = "threshold"
        elif val.prefix in {"减", "立减", "减免", "优惠"}:
            roles["amount"] = "saving"
        if code:
            roles["coupon"] = code
    else:
        roles.pop("amount", None)
    return roles


def _facts(
    src: str, *, chunk: RetrievedChunk | None, query: str, coupons: bool, legacy: bool
) -> list[_Fact]:
    src = _FOOTNOTE.sub(lambda m: " " * len(m[0]), src)
    src = _DATE.sub(lambda m: " " * len(m[0]), src)
    src = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "，", src)
    result = []
    header = normalize(chunk.section or "") if chunk else ""
    header_codes = [x.value for x in parse_values(header, coupons=coupons) if x.unit == "coupon"]
    # Only an explicit user quotation may be elided. For example "12 个小时"
    # in a query and "12 小时" in a quotation share a canonical amount. A
    # policy statement never gains support merely by repeating a user value.
    mentioned = (
        {(v.unit, v.value) for v in parse_values(query, coupons=False)}
        if query and not legacy
        else set()
    )
    for match in _SEGMENTS.finditer(src):
        # Preserve units in parenthesised examples while isolating distinct
        # clauses. NFKC leaves Chinese and ASCII commas indistinguishable.
        text = match[0].replace("，", ",")
        values = parse_values(text, coupons=coupons)
        if len(values) > 64:
            continue
        for val in values:
            start, end = val.span
            local_start = match[0].rfind(",", 0, start) + 1
            local_end = match[0].find(",", end)
            if local_end < 0:
                local_end = len(text)
            local = text[local_start:local_end]
            before = text[local_start:start]
            absolute = (start + match.start(), end + match.start())
            if not chunk and (
                _DENIED.search(before)
                or (
                    val.unit == "CNY"
                    and not val.prefix
                    and _ARITHMETIC.search(before[-6:])
                    and not _POLICY.search(before[-6:])
                )
                or (val.unit == "CNY" and val.value == "0" and not val.prefix)
                or (
                    _QUOTED.search(before)
                    and (
                        (legacy and text[start:end] in query)
                        or (
                            (val.unit, val.value) in mentioned
                            and not val.prefix
                            and not _POLICY.search(before)
                        )
                    )
                )
                or (re.search("例如|假设|举例|比如|如果", before) and not _POLICY.search(before))
                or text[end:].startswith(("吗", "么", "吗？"))
            ):
                continue
            local_values = [other for other in values if local_start <= other.span[0] < local_end]
            codes = [
                other.value for other in local_values if other.unit == "coupon"
            ] or header_codes
            roles = _roles(local, val, codes[0] if len(codes) == 1 else "", legacy=legacy)
            if val.unit == "percent" and not legacy:
                terms = {other.value for other in local_values if other.unit == "period"}
                if len(terms) == 1:
                    roles["period"] = next(iter(terms))
            if header:
                for key, role in _roles(header, val, "", legacy=legacy).items():
                    roles.setdefault(key, role)
            if not chunk and query and len(src) <= 32 and not roles:
                # A terse answer often omits the only subject named in the question.
                roles = _roles(query, val, "", legacy=legacy)
            anchor = (
                Anchor(
                    chunk_id=chunk.chunk_id,
                    span=absolute,
                    version=chunk.knowledge_version,
                    policy_version=chunk.policy_version,
                )
                if chunk
                else None
            )
            result.append(
                _Fact(
                    Value(val.unit, val.value, absolute, val.prefix, val.comparator),
                    roles,
                    anchor,
                    bool(_POLICY.search(local)),
                )
            )
    return result


def _verify(item: _Fact, index: list[_Fact], mode: Mode) -> Claim:
    number = item.data

    def claim(decision: Decision, why: str, evidence: list[_Fact]) -> Claim:
        return Claim(
            unit=number.unit,
            value=number.value,
            span=number.span,
            decision=decision,
            reason=why,
            evidence=[ref.anchor for ref in evidence if ref.anchor][:4],
        )

    pool = [ref for ref in index if ref.data.family == number.family]
    if mode != "typed":
        # A named coupon is more specific than a generic use (e.g. "满").
        groups = sorted(item.subjects, key=lambda key: key != "coupon")
        for group in groups:
            matches = [x for x in pool if x.subjects.get(group) == item.subjects[group]]
            if matches:
                pool = matches
    exact = [ref for ref in pool if (ref.data.unit, ref.data.value) == (number.unit, number.value)]
    if exact:
        if mode != "typed" and number.comparator:
            aligned = [
                ref
                for ref in exact
                if not ref.data.comparator or ref.data.comparator == number.comparator
            ]
            if not aligned:
                return claim("conflict", "comparator", exact)
            exact = aligned
        return claim("matched", "value_in_clause", exact)
    # A concise quote of an interval endpoint may be valid. For example,
    # "up to 2 hours" summarises "0–2 hours". Leave semantics to the judge.
    endpoints = [
        ref
        for ref in pool
        if ref.data.unit == number.unit and number.value in ref.data.value.split("..")
    ]
    if endpoints:
        return claim("abstain", "interval_endpoint", endpoints)
    if (
        not pool
        and number.unit != "coupon"
        and (not item.policy or number.unit in {"times", "tickets", "points"})
    ):
        return claim("abstain", "no_comparable_evidence", [])
    return claim("conflict", "missing_value" if not pool else "clause_mismatch", pool)


def check_policy_facts(
    answer: str, chunks: list[RetrievedChunk], *, query: str = "", mode: Mode = "anchored"
) -> PolicyFactReport:
    """Verify against the caller's cited snapshot only. Never use query as evidence."""
    if not chunks:
        return PolicyFactReport(decision="abstain", reason="missing_citation")
    if len({x.knowledge_version for x in chunks if x.knowledge_version}) > 1:
        return PolicyFactReport(decision="abstain", reason="mixed_snapshot")
    if (
        len(answer) > 6000
        or len(query) > 4000
        or len(chunks) > 6
        or any(len(c.index_text) > 4096 for c in chunks)
    ):
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    question = normalize(query)
    coupons = any(
        _COUPON.search(text) for text in [answer, question, *(c.index_text for c in chunks)]
    )
    legacy = mode == "anchored_v1"
    proposed = _facts(normalize(answer), chunk=None, query=question, coupons=coupons, legacy=legacy)
    if not proposed:
        return PolicyFactReport(decision="abstain", reason="no_scoped_claims")
    if len(proposed) > 96:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    index = [
        claim
        for c in chunks
        for claim in _facts(
            normalize(c.index_text), chunk=c, query="", coupons=coupons, legacy=legacy
        )
    ]
    if len(index) > 512:
        return PolicyFactReport(decision="abstain", reason="out_of_bounds")
    claims = [_verify(item, index, mode) for item in proposed]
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
