"""Read-only projections of e-commerce tool observations for model calls.

Keep the original record available to the application. A projection is not a
receipt, an authorization, or a source of quantities for a write. We never
assign an omitted row's ID to an excerpt of another row.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from collections.abc import Sequence
from datetime import UTC, datetime
from typing import Any, Literal

Mode = Literal["head", "latest", "focused"]
_ID_KEYS = (
    "sku",
    "sku_id",
    "order_id",
    "item_id",
    "product_id",
    "refund_id",
    "case_id",
    "tracking_no",
    "chunk_id",
    "document_id",
    "coupon_code",
    "id",
    "code",
)
_TEXT_KEYS = (
    "name",
    "title",
    "product_name",
    "section",
    "description",
    "content",
    "detail",
    "message",
    "text",
    "tags",
    "status",
    "label",
)
_BAD = re.compile(
    r"failed|failure|error|declined|rejected|blocked|exception|delayed|lost|cancelled|拒|异常|丢失|失败|延迟|被退回",
    re.I,
)
_TERM = re.compile(r"[a-z\d]+(?:[-_][a-z\d]+)*|[\u4e00-\u9fff]+", re.I)
_ORDINAL = re.compile(r"第\s*([1-9]\d{0,3}|[一二三四五六七八九十两])\s*(?:个|款|条|行|项|件|笔|种)")
_TIERS = ((8, 480), (5, 240), (3, 150), (2, 100), (1, 64), (1, 24))
_MAX_DEPTH = 16


def compact(item: Any) -> str:
    return json.dumps(item, ensure_ascii=False, separators=(",", ":"))


def _terms(query: str) -> set[str]:
    tokens = set()
    for term in _TERM.findall(query.casefold()):
        if term.isascii():
            tokens.add(term)
        else:
            tokens.update(term[i : i + 2] for i in range(len(term) - 1))
    return tokens


def _timestamp(row: Any) -> float:
    if not isinstance(row, dict):
        return float("-inf")
    for key in ("at", "created_at", "updated_at", "timestamp", "time"):
        raw = row.get(key)
        if isinstance(raw, str):
            try:
                dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
                return (dt if dt.tzinfo else dt.replace(tzinfo=UTC)).timestamp()
            except (ValueError, OverflowError, OSError):
                continue
    return float("-inf")


def _ids(row: Any) -> list[str]:
    if isinstance(row, dict):
        return [str(row[key]).casefold() for key in _ID_KEYS if row.get(key)]
    return []


def _signal(row: Any) -> str:
    if isinstance(row, dict):
        return " ".join(str(row[k])[:8192] for k in _TEXT_KEYS if row.get(k))
    return str(row)[:8192]


def _rank(rows: list[Any], field: str, query: str, mode: Mode) -> list[int]:
    """Return *priority* order. The projection restores original source order."""
    indices = list(range(len(rows)))
    if mode == "head" or len(indices) < 2:
        return indices
    by_time = field in {"events", "history", "logs", "timeline", "tracking_events"}
    latest = (
        sorted(indices, key=lambda i: (_timestamp(rows[i]), i), reverse=True)
        if by_time
        else indices[::-1]
    )
    if mode == "latest":
        return latest
    query = query.casefold()
    qterms = _terms(query)
    texts = [_signal(r) for r in rows]
    matches = [qterms.intersection(_terms(t)) for t in texts]
    counts = Counter(t for ts in matches for t in ts)
    positions = set()
    if field in {"items", "products", "results", "orders", "refunds", "lines", "variants"}:
        if "最后" in query or "末尾" in query:
            positions.add(indices[-1])
        for n in _ORDINAL.findall(query):
            positions.add(
                (int(n) if n.isdigit() else "一二三四五六七八九十".find(n.replace("两", "二")) + 1)
                - 1
            )
    if by_time and re.search("最初|起初|第一条|首次|最早", query):
        positions.add(latest[-1])
    identifiers = {x for x in _TERM.findall(query) if x.isascii()}
    target = [any(code in identifiers for code in _ids(row)) for row in rows]
    failure = [bool(_BAD.search(t)) for t in texts]
    wants_exception = bool(_BAD.search(query))

    def priority(i: int) -> tuple[float, ...]:
        lexical = sum(1 / counts[t] for t in sorted(matches[i]) if counts[t] < len(rows))
        return (
            float(target[i]),
            float(i in positions),
            float(failure[i] and wants_exception),
            float(by_time and i == latest[0] and not wants_exception),
            lexical,
            float(failure[i]),
            float(i == 0),
            float(i == len(rows) - 1),
            -float(i),
        )

    return sorted(indices, key=priority, reverse=True)


def _excerpt(text: str, maximum: int, query: str, mode: Mode) -> str:
    if mode == "head":
        return text[:maximum] + "…"
    if mode == "latest":
        return "…" + text[-maximum:]
    # An excerpt never joins disjoint portions into a new sentence.
    terms = _terms(query)
    stride = max(1, maximum // 2)
    offsets = list(range(0, min(len(text) - maximum, 8192), stride)) + [len(text) - maximum]
    start = max(offsets, key=lambda i: len(terms.intersection(_terms(text[i : i + maximum]))))
    return (
        ("…" if start else "")
        + text[start : start + maximum]
        + ("…" if start + maximum < len(text) else "")
    )


def variants(item: Any, query: str, mode: Mode = "focused") -> list[str]:
    """Strictly shrinking alternatives, always derived from the same redacted value."""
    outputs = [compact(item)]
    limit = len(outputs[0].encode())
    ranks: dict[int, list[int]] = {}
    # Legal conditions and exceptions belong to the clause. Try fewer
    # *intact* citations before taking any excerpts from a policy result.
    sections = (
        isinstance(item, dict)
        and isinstance(item.get("output"), dict)
        and isinstance(item["output"].get("chunks"), list)
    )
    tiers = (
        ((3, 4096), (2, 4096), (1, 4096), (1, 480), (1, 240), (1, 150), (1, 100), (1, 64))
        if sections and mode == "focused"
        else _TIERS
    )
    for keep, chars in tiers:
        omitted = 0

        def visit(value: Any, key: str, depth: int, keep: int = keep, chars: int = chars) -> Any:
            nonlocal omitted
            if depth > _MAX_DEPTH:
                omitted += 1
                return {"truncated": True}
            if isinstance(value, dict):
                return {k: visit(v, k, depth + 1) for k, v in value.items()}
            if isinstance(value, list):
                if len(value) <= keep:
                    return [visit(v, key, depth + 1) for v in value]
                omitted += len(value) - keep
                if id(value) not in ranks:
                    ranks[id(value)] = _rank(value, key, query, mode)
                return [visit(value[i], key, depth + 1) for i in sorted(ranks[id(value)][:keep])]
            if (
                isinstance(value, str)
                and len(value) > chars
                and key
                not in (
                    *_ID_KEYS,
                    "section",
                    "knowledge_version",
                    "policy_version",
                    "at",
                    "created_at",
                    "updated_at",
                    "name",
                    "status",
                )
            ):
                omitted += 1
                return _excerpt(value, chars, query, mode)
            return value

        payload = visit(item, "", 0)
        if not omitted:
            continue
        if not isinstance(payload, dict):
            payload = {"preview": payload}
        payload["truncated"] = True
        raw = compact(payload)
        size = len(raw.encode())
        if size < limit:
            outputs.append(raw)
            limit = size
    return outputs


def fit(
    observations: Sequence[Any],
    query: str,
    budget: int,
    mode: Mode = "focused",
    *,
    escaped: bool = False,
) -> list[str]:
    """Share a byte budget. Shrink the largest remaining result first.

    The caller deals with unsatisfiable budgets using complete-call removal
    or a safe failure. An envelope/identifier is never cut into invalid JSON.
    """

    def cost(s: str) -> int:
        return len(compact(s).encode()) - 2 if escaped else len(s.encode())

    result = [compact(item) for item in observations]
    sizes = [cost(s) for s in result]
    options: dict[int, list[str]] = {}
    while sum(sizes) > budget:
        eligible = [i for i in range(len(sizes)) if options.get(i, True)]
        if not eligible:
            break
        i = max(eligible, key=lambda n: sizes[n])
        if i not in options:
            options[i] = list(reversed(variants(observations[i], query, mode)[1:]))
        if options[i]:
            result[i] = options[i].pop()
            sizes[i] = cost(result[i])
    return result
