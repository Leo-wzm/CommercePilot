"""Extract complete policy sections instead of paraphrasing eligibility constraints.

Only the current six retrieved chunks can contribute. A quoted passage is an
attribution guarantee, never a claim that the question is entirely answered.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Literal

from app.agents.nodes.policy_evidence import AnswerPayload, _eligible_chunks, _quote
from app.agents.state import AgentState
from app.memory.subjects import BY_KEY, mentions
from app.retrieval.evidence import _codes, policy_depth
from app.retrieval.verification import _terms, needs_verification
from app.schemas.retrieval import RetrievedChunk

Mode = Literal["top1", "same_doc", "facets"]
_ASK = re.compile(
    "能否|能不能|可不可以|可以|算不算|是否|能退|还保|能用|能开|叠加|禁止|免|"
    "哪些|几点|几次|几张|多久|多少|哪天|多长|几天|优先|截止|例外|"
    "费用|赔|钱|金额|运费|时效|退款|补差|保障|权益|隐私|账号|手机|验证码|原文|依据|[0-9%]"
)
_VERSION = re.compile(
    r"(?:过去|以前|曾经|去年|上年|前年|旧版|原先|历史版|前一个版本|上一版|20\d\d\s*年|20\d\d-\d\d)"
)
_COMBINE = re.compile(r"同时|两张|一起|组合|叠加|同用|合用|搭配|共用")
_FOREIGN = re.compile(r"政策|[版规条]本|条款|规则|规定|具体")
_NOISE = set(
    "可以 怎么 能否 是否 哪些 如何 会不 多少 多久 如果 什么 我们 订单 有没有 时候 现在 这个 那个".split()
)


def sensitive_question(text: str) -> bool:
    """When a change of one condition would mislead, prefer exact evidence."""
    return bool(
        _ASK.search(text)
        or _codes(text)
        or _VERSION.search(text)
        or needs_verification(text)
        or policy_depth(text, simple=1, expanded=2) > 1
    )


def _terms_for(text: str) -> set[str]:
    return _terms(_FOREIGN.sub(" ", text)) - _NOISE


def select_clauses(query: str, pool: list[RetrievedChunk], mode: Mode) -> list[RetrievedChunk]:
    if not pool or mode == "top1":
        return pool[:1]
    first = pool[0]
    if mode == "same_doc":
        return [c for c in pool[:3] if c.document_id == first.document_id]
    # Retain the first result. Add a sibling for related conditions and
    # prefer covering the other part of the question over redundant matches.
    multi = needs_verification(query) or policy_depth(query, simple=1, expanded=2) == 2
    combine = bool(_COMBINE.search(query))
    symbols = _codes(query)
    words = _terms_for(query)
    covered = _terms_for(first.index_text)
    ids = {first.chunk_id}
    for _ in range(2):
        best = None
        score = 0.0
        for pos, c in enumerate(pool[1:], 1):
            if c.chunk_id in ids:
                continue
            same = c.document_id == first.document_id
            tokens = _terms_for(c.index_text)
            additional = (words - covered) & tokens
            heading = _terms_for(c.section or "")
            explicit = bool(_codes(c.index_text) & symbols)
            related = bool(words & tokens)
            if not (
                same
                or explicit
                or (multi and additional and related)
                or (additional and words & heading)
                or len(additional) >= 2
            ):
                continue
            # Rank and coverage, not raw scores from unrelated retrieval engines.
            points = (
                min(3, len(additional)) * 3
                + int(same) * 2
                + 4 * int(explicit)
                + 2 * int(bool(heading & words))
                + int(related)
                + int(multi)
                + 2 * int(same and combine)
                - (pos - 1) * 0.5
            )
            if not (same and (multi or combine)) and not additional and not explicit:
                continue
            if points >= 4 and points > score:
                best = c
                score = points
        if best is None:
            break
        covered.update(_terms_for(best.index_text))
        ids.add(best.chunk_id)
    return [c for c in pool if c.chunk_id in ids]


def gap(query: str) -> AnswerPayload:
    keys = mentions(query)
    topic = BY_KEY[keys[0]] if len(keys) == 1 else "这项政策"
    return AnswerPayload(
        answer=f"现有条款未能确认你问的{topic}适用条件。请补充具体版本或商品范围，也可联系人工核实。",
        refused=True,
    )


def clause_answer(
    state: AgentState, mode: Mode = "facets", *, chosen: list[str] | None = None
) -> AnswerPayload:
    query = unicodedata.normalize("NFKC", state.get("resolved_query") or state["user_query"])
    candidates = _eligible_chunks(state)
    # Never promote a lower rank after a version or integrity check failed.
    if not candidates or candidates != (state.get("retrieved_chunks") or [])[:6]:
        return _quote([])
    if chosen is None:
        source = select_clauses(query, candidates, mode)
    else:
        source = [c for c in candidates if c.chunk_id in chosen]
        if not chosen or len(source) != len(chosen) or len(chosen) > 3:
            return gap(query)
    checked = _quote(source)
    if checked.refused:
        return checked
    if mode == "facets":
        # Do not infer a historical contract from today's terms or silently
        # substitute a lookalike coupon. A user suggesting a price may be wrong.
        codes = _codes(query)
        if _VERSION.search(query) or codes - set().union(*(_codes(c.index_text) for c in source)):
            return gap(query)
    parts = []
    for c in source:
        if not c.content.strip():
            return gap(query)
        section = (c.section or "").strip()
        heading = c.title if re.search("[一-鿿]", c.title) else ""
        label = " · ".join(dict.fromkeys(p for p in (heading, section) if p))
        if not label:
            label = "相关规定"
        parts.append(
            "【"
            + label
            + "】\n"
            + "\n".join("> " + line for line in c.content.strip().splitlines())
        )
    lead = "以下是相关条款，未列明的条件需另行核实。"
    return AnswerPayload(
        answer=lead + "\n\n" + "\n\n".join(parts), citation_chunk_ids=checked.citation_chunk_ids
    )
