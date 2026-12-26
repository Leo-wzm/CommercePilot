"""Assemble version-pinned evidence without burying a sale exception under the default."""

from __future__ import annotations

import re
import unicodedata

from app.memory.subjects import mentions
from app.retrieval.snapshots import KnowledgeSnapshot, _validated_hit, current_snapshot
from app.schemas.retrieval import Citation, RetrievedChunk

_VERSION_LINE = re.compile(r"\s*(?:政策|规则|文档)?版本\s*[:：]\s*[\w.\-]+\s*")
_CODE = re.compile(
    r"(?<![A-Z0-9_])[A-Z]{1,16}(?:[0-9]{1,12}|(?:_[A-Z0-9]{1,24}){1,3})(?![A-Z0-9_])"
)
_PROMOTION = re.compile("秒杀|直播|大促|预售")
_NEGATED = re.compile("不是|并非|排除|取消|不算|不用|没有|非秒杀|非预售")
_COMBINATION = re.compile("一起|同用|同时|叠加|同单|搭配|合用|共用")
_ASK = re.compile("如何|什么|怎么|多[久少快长]|几|何时|哪|谁|能否|是否|能不能|会不会")
_SPLIT = re.compile(r"[,，。；;！!\n]|(?<=[?？吗])")


def policy_depth(query: str, *, simple: int, expanded: int) -> int:
    """Spend the larger rerank budget on independently answerable subquestions."""
    if expanded <= simple:
        return simple
    asks = sum(bool(_ASK.search(part) or "吗" in part) for part in _SPLIT.split(query))
    if (
        asks >= 2
        or len(set(_ASK.findall(query))) >= 2
        or re.search("分别|另外还|顺便问|还有个问题", query)
    ):
        return expanded
    return simple


def _codes(text: str) -> set[str]:
    return set(_CODE.findall(unicodedata.normalize("NFKC", text).upper()))


def _literal_support(
    query: str, ranked: list[RetrievedChunk], corpus: list[RetrievedChunk]
) -> list[RetrievedChunk]:
    """Only override a score for a joint match or a literal definition.

    The symbol can be in the heading (definition) or in the body (exception).
    Do not infer combinability just because two codes occur in separate clauses.
    """
    codes = _codes(query)
    if not codes or _NEGATED.search(query):
        return ranked
    # Preserve rank among equally useful clauses. Only the version pinned to
    # this request may supply a missing definition or a linked exception.
    seen = {c.chunk_id for c in ranked}
    pool = list(ranked)
    for hit in corpus:
        if hit.chunk_id not in seen and not _VERSION_LINE.fullmatch(hit.content):
            seen.add(hit.chunk_id)
            pool.append(hit)
    definitions: list[RetrievedChunk] = []
    joint: list[RetrievedChunk] = []
    promotion = set(_PROMOTION.findall(query))
    for hit in pool:
        title = hit.section or ""
        title_codes = _codes(title)
        if title_codes & codes:
            definitions.append(hit)
        matching = codes & (title_codes | _codes(hit.content))
        # A sale-specific clause must mention a requested code. Treat a pair
        # of codes as a joint signal only if both were actually requested.
        if matching and (len(matching) > 1 or promotion.intersection(_PROMOTION.findall(title))):
            joint.append(hit)
    if not definitions:
        return [*joint, *ranked]
    # A bare code should recover its definition even when only a title has it.
    # For qualified queries retain the model's application-specific evidence.
    qualified = (
        promotion or len(codes) > 1 or re.search("会员|PLUS|定制|积分|品类券", query.upper())
    )
    if qualified:
        return [*joint, *ranked[:2], *definitions, *ranked[2:]]
    extra = []
    if _COMBINATION.search(query):
        documents = {c.document_id for c in definitions}
        extra = [
            c
            for c in pool
            if c.document_id in documents
            and c.section
            and ("叠加" in c.section or ("包邮券" in query and "包邮券" in c.section))
        ]
    return [*definitions, *extra, *ranked]


# Map the customer's description to a facet, never to a coverage decision.
# A publication can change, split or remove its terms.
_DAMAGE = (
    (
        re.compile(r"进[了过]?[水液]|泡[过了]?水|浸水|[掉落]到?进?水[里中]|被水浸|液体渗入"),
        re.compile(r"进[水液]|泡水|浸水|液体渗入"),
    ),
    (re.compile(r"摔[损坏碎落]|跌[落坏]|摔了"), re.compile(r"摔[损坏碎落]|跌落")),
    (re.compile(r"私拆|私自拆|自行拆|自己拆机"), re.compile(r"私拆|私自拆|自行拆|擅自拆")),
    (re.compile(r"自己改装|非授权改装|私自改装"), re.compile(r"非授权改装|私自改装|擅自改装")),
)


def _warranty_clause(
    query: str, candidates: list[RetrievedChunk], snap: KnowledgeSnapshot
) -> RetrievedChunk | None:
    """Recover an unambiguous scope clause from the same retrieved policy, once."""
    if not candidates or not re.search(r"保修|质保", query):
        return None
    facets = [term for trigger, term in _DAMAGE if trigger.search(query)]
    if (
        not facets
        or set(mentions(query)) != {"warranty"}
        or re.search(
            r"退货|退款|换货|赔付|上门|运费|历史|旧版|原来|以前|去年|当年|20[0-9]{2}年|不是|并非|不问",
            query,
        )
    ):
        return None
    index = snap.retail.index
    docs = index.subjects.get("warranty", set())
    if len(docs) != 1:
        return None
    doc = next(iter(docs))
    if not any(
        c.document_id == doc
        and c.knowledge_version == snap.version_id
        and _validated_hit(c, snap.retail.by_id, headings=True)
        for c in candidates
    ):
        return None
    rows = [
        s.row
        for s in index.sections.get(doc, {}).values()
        if s.row.knowledge_version == snap.version_id
        and re.search("范围|除外|保障|限制|例外|条款|不保", s.row.section or "")
        and any(term.search(s.row.content) for term in facets)
    ]
    if len(rows) != 1 or not all(term.search(rows[0].content) for term in facets):
        return None
    # Preserve a verified rerank hit (heading, score and provenance). Only
    # materialize an index entry when the selected clause was absent.
    for hit in candidates:
        if hit.chunk_id == rows[0].chunk_id:
            verified = _validated_hit(hit, snap.retail.by_id, headings=True)
            if verified:
                return verified
    return rows[0].model_copy(deep=True)


def policy_bundle(query: str, ranked: list[RetrievedChunk]) -> list[RetrievedChunk]:
    snap = current_snapshot()
    candidates = [
        c
        for c in ranked
        if ("版本" in query or not _VERSION_LINE.fullmatch(c.content))
        and (not snap or c.knowledge_version in (None, snap.version_id))
    ]
    if snap and "版本" not in query:
        scope = _warranty_clause(query, candidates, snap)
        if scope:
            candidates = [scope, *candidates]
        candidates = _literal_support(query, candidates, snap.chunks)
        # A user asking about a queue and callback needs the joint clause,
        # not an article that happens to mention a support representative.
        if (
            re.search("排队|等候", query)
            and re.search("回呼|回拨|回电", query)
            and not re.search("投诉|拒绝|取消|不是问回呼", query)
        ):
            matching = [
                c
                for c in snap.chunks
                if c.knowledge_version in (None, snap.version_id)
                and re.search("排队|等候", c.index_text)
                and re.search("回呼|回拨|回电", c.index_text)
            ]
            if len(matching) == 1:
                candidates = [*matching, *candidates]
    # Multiple clauses of one policy can be necessary. Only deduplicate IDs.
    unique: dict[str, RetrievedChunk] = {}
    for chunk in candidates:
        unique.setdefault(chunk.chunk_id, chunk)
        if len(unique) == 6:
            break
    return list(unique.values())


def citation(c: RetrievedChunk) -> Citation:
    return Citation(
        document_id=c.document_id,
        title=c.title,
        display_title=c.metadata.get("heading") or None,
        chunk_id=c.chunk_id,
        section=c.section,
        knowledge_version=c.knowledge_version,
        document_version=c.policy_version,
    )
