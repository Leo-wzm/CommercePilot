"""Select literal policy sections in the pinned version before composing an answer."""

import re

from app.retrieval.snapshots import current_snapshot
from app.schemas.retrieval import Citation, RetrievedChunk


def policy_bundle(query: str, ranked: list[RetrievedChunk]) -> list[RetrievedChunk]:
    # Keep published IDs stable, but do not present a version label as the rule itself.
    if "版本" not in query:
        ranked = [
            c
            for c in ranked
            if not re.fullmatch(r"\s*(?:政策|规则|文档)?版本\s*[:：]\s*[\w.\-]+\s*", c.content)
        ]
    snap = current_snapshot()
    if not snap:
        return ranked[:6]
    # Terms like NEW10 occur only in a heading. Do not replace a general
    # rule by an exception for a different sale or customer tier.
    codes = set(re.findall(r"(?<![a-zA-Z])[A-Z]+[0-9]+(?![a-zA-Z0-9])", query.upper()))
    sections = [c for c in snap.chunks if c.section]
    direct = [
        c
        for c in sections
        if codes.intersection(re.findall(r"[A-Z]+\d+", (c.section or "").upper()))
    ]
    if not direct:
        if (
            re.search("退货|退换货|无理由", query)
            and re.search("普通商品|一般商品|非定制|无理由", query)
            and not re.search("质量|过期|时效外|损坏|破损|开封|已拆", query)
        ):
            general = [
                c for c in sections if "无理由退货" in (c.section or "") and "签收" in c.content
            ]
            if general:
                ranked = list({c.chunk_id: c for c in [*general, *ranked]}.values())
        return ranked[:6]
    if "定制" in query:
        direct.extend(
            c for c in sections if "定制" in c.content and any(code in c.content for code in codes)
        )
    if re.search("一起|同用|同时|叠加|同单", query):
        direct.extend(
            c
            for c in sections
            if c.document_id == direct[0].document_id
            and ("叠加" in (c.section or "") or "包邮券" in query and "包邮券" in (c.section or ""))
        )
    ordered = {c.chunk_id: c for c in [*direct, *ranked]}
    return list(ordered.values())[:6]


def citation(c: RetrievedChunk) -> Citation:
    return Citation(
        document_id=c.document_id,
        title=c.title,
        chunk_id=c.chunk_id,
        section=c.section,
        knowledge_version=c.knowledge_version,
        document_version=c.policy_version,
    )
