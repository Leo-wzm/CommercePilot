"""Select a single-hop evidence budget for compound policy questions.

The caller owns the feature flag, version pin, rewriter and follow-up routing.
Only generic language signals and headings in the current snapshot are used.
"""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable

_PARTS = re.compile(r"[。？！?!；;，,]+")
_CORRECTION = re.compile(r"不是(?!不是)|并非|别再|别拿|没要求|不问")
_QUESTION = re.compile(r"[?？]|吗|么|能不能|可不可以|会不会|是否|是不是|怎么|多久")
_SPAN = re.compile(r"[一-龥]+|[a-z0-9_]+")


def needs_verification(query: str) -> bool:
    """An explicit correction, separate questions, or a question with several conditions."""
    parts = sum(bool(part.strip()) for part in _PARTS.split(query))
    if parts >= 3 and _QUESTION.search(query):
        return True
    if parts >= 2 and _CORRECTION.search(query.replace("是不是", "")):
        return True
    return query.count("？") + query.count("?") >= 2


def _terms(text: str) -> set[str]:
    words: set[str] = set()
    for span in _SPAN.findall(unicodedata.normalize("NFKC", text).lower()):
        if span.isascii():
            words.add(span)
        else:
            words.update(span[i : i + 2] for i in range(len(span) - 1))
    return words


def choose_depth(
    query: str,
    depth: int,
    *,
    expanded: int,
    headings: Iterable[str] = (),
) -> tuple[int, bool]:
    """Return (candidate count, use existing heading retriever).

    Call after the ordinary policy-depth decision. A title match changes the
    lexical view without increasing the budget. Preserve all earlier expansions
    and respect the configured ceiling for any additional work.
    """
    if not needs_verification(query):
        return depth, False
    words = _terms(query)
    for title in headings:
        if title and (title in query or len(words & _terms(title)) >= 2):
            return depth, True
    return max(depth, min(6, expanded)), False
