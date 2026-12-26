"""Diversify evidence slots for compound policies in the pinned publication."""

from __future__ import annotations

from collections import Counter
from math import log, prod

from app.retrieval.sections import PolicyIndex, _features
from app.schemas.retrieval import RetrievedChunk
from eval.baselines.facets import features


def distinct(*pools: list[RetrievedChunk]) -> list[RetrievedChunk]:
    rows: dict[str, RetrievedChunk] = {}
    for hits in pools:
        for c in hits:
            rows.setdefault(c.chunk_id, c)
    return list(rows.values())


def _similarity(a: set[str], b: set[str]) -> float:
    return len(a & b) / max(len(a | b), 1)


def mmr(pool: list[RetrievedChunk], limit: int = 5) -> list[RetrievedChunk]:
    """Control: favor novel words even when the question does not mention them."""
    if not pool:
        return []
    data = {c.chunk_id: features(c.index_text) for c in pool}
    ordered = [pool[0]]
    others = list(enumerate(pool[1:], 1))
    while others and len(ordered) < limit:

        def key(pair):
            i, c = pair
            novelty = max(_similarity(data[c.chunk_id], data[d.chunk_id]) for d in ordered)
            return 0.55 / (1 + 0.22 * i) - 0.45 * novelty

        pick = max(others, key=key)
        ordered.append(pick[1])
        others.remove(pick)
    return ordered


class AspectIndex:
    """Choose each extra clause for its marginal support, keeping the initial winner."""

    def __init__(self, index: PolicyIndex):
        self.index = index
        self.rows = {
            x.row.chunk_id: x for sections in index.sections.values() for x in sections.values()
        }
        self.heading = {k: features(v) for k, v in index.headings.items()}
        self.df = Counter(token for s in self.rows.values() for token in s.terms)
        self.titles = {k: features(s.row.section or "") for k, s in self.rows.items()}

    def select(
        self,
        query: str,
        primary: list[RetrievedChunk],
        *,
        searches: tuple[list[RetrievedChunk], ...] = (),
        siblings: bool = False,
        limit: int = 5,
        weight: float = 0.55,
    ) -> list[RetrievedChunk]:
        if not primary or limit <= 0:
            return []
        tokens = features(query)
        facets = _features(query, question=True)
        extra: list[RetrievedChunk] = []
        if siblings:
            docs = dict.fromkeys(c.document_id for c in primary[:2])
            for doc in docs:
                extra.extend(
                    x.row
                    for x in list(self.index.sections.get(doc, {}).values())[:12]
                    if (x.terms & tokens or x.signals & facets)
                )
        pool = distinct(primary, *searches, extra)
        # Scores of independently reranked questions are not comparable. Use
        # rank within each list. Facets are weaker cues than explicit subqueries.
        ranks = [{c.chunk_id: i for i, c in enumerate(hits)} for hits in searches]
        preference = {c.chunk_id: 1 / (1 + 0.45 * i) for i, c in enumerate(primary)}
        all_support = {}
        weights: dict[str, float] = {}
        for c in pool:
            cid = c.chunk_id
            row = self.rows.get(cid)
            if not row:
                continue
            lex = row.terms & tokens
            support = {}
            for tok in sorted(lex):
                feature = "term:" + tok
                weights[feature] = 0.23 * min(log((len(self.rows) + 1) / (1 + self.df[tok])), 4)
                support[feature] = 1.0 if tok in self.titles[cid] else 0.78
            for tok in sorted(self.heading.get(c.document_id, set()) & tokens):
                feature = "doc:" + tok
                weights[feature] = 0.72
                support[feature] = 1.0
            for facet in sorted(facets & row.signals):
                feature = "ask:" + str(facet)
                weights[feature] = 0.9
                support[feature] = 0.8
            for j, r in enumerate(ranks):
                if cid in r:
                    feature = "sub:" + str(j)
                    weights[feature] = 2.0
                    support[feature] = 1 / (1 + 0.85 * r[cid])
            all_support[cid] = support
        selected = [primary[0]]
        remaining = [
            c for c in pool if c.chunk_id != primary[0].chunk_id and c.chunk_id in all_support
        ]
        while len(selected) < limit and remaining:
            need = {
                k: w * prod(1 - all_support.get(c.chunk_id, {}).get(k, 0) for c in selected)
                for k, w in weights.items()
            }

            def score(c: RetrievedChunk, need=need) -> float:
                cid = c.chunk_id
                marginal = sum(need[k] * p for k, p in all_support[cid].items()) / max(
                    2.0, sum(need.values())
                )
                return (1 - weight) * preference.get(cid, 0.0) + weight * marginal

            winner = max(remaining, key=score)
            if score(winner) < 0.045:
                break
            selected.append(winner)
            remaining.remove(winner)
        return selected
