"""Subqueries are for finding policy clauses, never separate action requests."""

from __future__ import annotations

import re
import unicodedata

from app.retrieval.verification import _terms

_BOUNDARY = re.compile(r"[!?,;，。！？；\n]+|(?:另外|再问|顺便问|以及|同时还|并且|还想问|除此以外)")
_PREFIX = re.compile(
    r"^(?:请问|请|想知道|我想问|想问|能否告知|那么|我想知道|还想知道|还有|请帮我|如果|另外|然后|那再|最后|那|但是|但是我|至于|也想问)+"
)
_DROP = frozenset(
    "政策 这个 那个 之前 如果 规则 具体 怎么 可以 是不 是否 一下 哪些 会不 多少 多久 什么 咨询 需要 订单 知道 想问 还有 请问 能不 时间 有没 能否".split()
)


def features(text: str) -> set[str]:
    return _terms(text) - _DROP


def partition(query: str) -> tuple[str, ...]:
    """Up to two complementary slices. Never drop the original whole query."""
    text = unicodedata.normalize("NFKC", query).strip()
    if not text or len(text) > 384:
        return ()
    raw = [piece.strip(" :") for piece in _BOUNDARY.split(text)]
    pieces = list(dict.fromkeys(_PREFIX.sub("", x) for x in raw if x))
    pieces = [p for p in pieces if len(p) >= 4 and len(features(p)) >= 2]
    if len(pieces) < 2:
        return ()
    if len(pieces) > 2:
        # Prefer a balanced split: keep modifiers close to the item they qualify.
        mid = min(
            range(1, len(pieces)),
            key=lambda i: abs(len("，".join(pieces[:i])) - len("，".join(pieces[i:]))),
        )
        pieces = ["，".join(pieces[:mid]), "，".join(pieces[mid:])]
    a, b = map(features, pieces)
    if not a - b or not b - a:
        return ()
    return tuple(pieces)
