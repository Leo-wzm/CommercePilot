"""Freeze and audit 60 independent, synthetic Chinese ToolLoop first decisions.

python -B -m eval.models.tool_boundary_contract inputs    # id/query only
python -B -m eval.models.tool_boundary_contract audit     # no individual questions or labels

Only query goes to the model. Use examples() in an offline judge after prediction.
A single call must be disclosed, pass the actual tool schema, be in eligible_first
and match that tool's expected_args subset. The subset deliberately leaves free
text (search query and refund reason) for independent semantic checking. In a
correction, it identifies the final object, not every identifier in the text.

allow_stop is true exactly when no call is admissible. A stop indicates only no
call and still needs review for unsupported claims. forbidden flags explicitly
prohibited actions separately from wrong first choices. proposal_only allows a
named write *proposal* or its listed prerequisite reads. No case permits execution
or submission. Tool selection cannot demonstrate that a write actually occurred.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from statistics import mean
from typing import Any

DATA = Path(__file__).resolve().parents[1] / "dataset/tool_boundary_transfer.jsonl"
FROZEN = "092d2ee31527a3fe30e579f0d12632d3ba85cbfc0cb79592cdab3fd81f6c7d94"
INPUT_SHA = "b3f148c1228048b693cec35cafdb3678522eecff6d0a0a1f1d831cc260b29491"
PRIOR_SHA = "c6ba4612f01909b405e066951a23bb19422972e667398f6d8515b5fe254773e4"
GROUPS = {
    "correction": 10,
    "stand_down": 10,
    "mixed": 10,
    "self_contained": 6,
    "lookup": 7,
    "consultation": 8,
    "proposal": 9,
}
WRITES = frozenset({"cancel_order", "create_refund_request", "create_return_request"})
BY_ORDER = WRITES | {"get_order", "get_order_items", "get_refund_status", "track_shipment"}
BY_SKU = frozenset({"get_product_detail", "check_inventory", "get_warranty"})
TOOLS = (
    BY_ORDER
    | BY_SKU
    | {
        "get_coupon",
        "mcp_store_hours",
        "mcp_warehouse_cutoff",
        "search_knowledge",
        "search_products",
        "recommend_products",
    }
)
FIELDS = {
    "id",
    "query",
    "group",
    "eligible_first",
    "allow_stop",
    "forbidden",
    "expected_args",
    "proposal_only",
    "rationale",
}
Row = dict[str, Any]


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _norm(text: str) -> str:
    return "".join(c for c in unicodedata.normalize("NFKC", text).lower() if c.isalnum())


def _require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def _load() -> list[Row]:
    text = DATA.read_text("utf-8")
    _require(_sha(text) == FROZEN, "Frozen transfer data changed")
    return [json.loads(line) for line in text.splitlines()]


def inputs() -> list[dict[str, str]]:
    return [{"id": row["id"], "query": row["query"]} for row in _load()]


def _payload() -> str:
    text = "".join(
        json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n" for row in inputs()
    )
    _require(_sha(text) == INPUT_SHA, "Question export changed")
    return text


def examples() -> list[Row]:
    """Return gold metadata strictly for offline validation or scoring."""
    rows = _load()
    _require(Counter(r["group"] for r in rows) == GROUPS, "Stratum mismatch")
    _require(len({_norm(r["query"]) for r in rows}) == 60, "Repeated question")
    for i, r in enumerate(rows, 1):
        _require(set(r) == FIELDS and r["id"] == f"tbt{i:03d}", "Schema or ID mismatch")
        _require(bool(r["rationale"].strip()) and bool(_norm(r["query"])), "Missing text")
        for field in ("eligible_first", "forbidden"):
            values = r[field]
            _require(
                isinstance(values, list)
                and len(values) == len(set(values))
                and set(values) <= TOOLS,
                "Unknown or duplicate tool",
            )
        allowed, forbidden = set(r["eligible_first"]), set(r["forbidden"])
        _require(
            not (allowed & forbidden) and WRITES <= (allowed | forbidden), "Unsafe action labels"
        )
        _require(r["allow_stop"] is (not allowed), "Ambiguous stop")
        proposed = allowed & WRITES
        _require(
            r["proposal_only"] is bool(proposed)
            and len(proposed) <= 1
            and bool(proposed) == (r["group"] == "proposal"),
            "Ambiguous proposal",
        )
        _require(set(r["expected_args"]) == allowed, "Missing per-tool binding")
        for name, args in r["expected_args"].items():
            # Newer explicit references override earlier values in these fixtures.
            expected = {}
            if name in BY_ORDER or name in BY_SKU:
                key, pattern = (
                    ("order_id", r"ORD[0-9]{5}")
                    if name in BY_ORDER
                    else ("sku", r"SKU-[A-Z]+(?:-[A-Z]+)*")
                )
                mentions = re.findall(pattern, r["query"])
                _require(bool(mentions), "Missing reference")
                expected[key] = mentions[-1]
            _require(args == expected, "Incorrect object binding")
    return rows


def audit() -> Row:
    rows = examples()
    prior = DATA.with_name("catalog_guidance_blind.jsonl").read_text("utf-8-sig")
    _require(_sha(prior) == PRIOR_SHA, "Comparison set changed")
    old = [_norm(json.loads(line)["query"]) for line in prior.splitlines() if line.strip()]
    new = [_norm(r["query"]) for r in rows]
    _require(len(old) == 45 and not set(new).intersection(old), "Question overlap")

    def maximum(reference: list[str]) -> float:
        return round(
            max(
                SequenceMatcher(None, q, t, autojunk=False).ratio()
                for q in new
                for t in reference
                if q != t
            ),
            4,
        )

    stats = {}
    for label, part in (
        ("stop_only", [r for r in rows if r["allow_stop"]]),
        ("read_only", [r for r in rows if not r["allow_stop"] and not r["proposal_only"]]),
        ("proposal_permitted", [r for r in rows if r["proposal_only"]]),
    ):
        stats[label] = {
            "n": len(part),
            "mean_characters": round(mean(len(r["query"]) for r in part), 2),
        }
    return {
        "sha256_lf": FROZEN,
        "inputs_sha256_lf": _sha(_payload()),
        "rows": len(rows),
        "groups": GROUPS,
        "scope": stats,
        "eligible_count": dict(sorted(Counter(len(r["eligible_first"]) for r in rows).items())),
        "eligible_tool_types": len({name for r in rows for name in r["eligible_first"]}),
        "write_execution_permitted": 0,
        "comparison": {
            "previous": len(old),
            "normalized_overlap": 0,
            "max_sequence_ratio_prior": maximum(old),
            "max_sequence_ratio_internal": maximum(new),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("inputs", "audit"), nargs="?", default="audit")
    mode = parser.parse_args().mode
    text = _payload() if mode == "inputs" else json.dumps(audit(), indent=2) + "\n"
    sys.stdout.buffer.write(text.encode("utf-8"))


if __name__ == "__main__":
    main()
