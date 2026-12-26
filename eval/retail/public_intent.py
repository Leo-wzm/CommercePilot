"""Offline ECom-Bench goal mapping. Source stays local and never runs as code."""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import re
import unicodedata
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASE = ROOT / "eval/.tmp/public-retail"
LABELS = ROOT / "eval/dataset/public_intent_labels.jsonl"
REVISION = "bc5018daaf45eea12330941bce68cebd293cfa85"
TASK_SHA = "aa4df035b910e9480490cf7d52dd30f0ae159394818001250e3b8b08273acca0"
LICENSE_SHA = "c71d239df91726fc519c6eb72d318ec65820627232b2f796219e87dcf35d0ab4"
INTENTS = set(
    "greeting chitchat faq_policy order_inquiry logistics refund return_exchange cancel_order product_consult recommendation coupon complaint human_handoff out_of_scope".split()
)
SKIP = set("ambiguous unsupported privacy visual reward multi context hidden malformed".split())
TAG = re.compile(r"<(意图[一二三四五六七八]+)>(.*?)<\\\1>", re.S)
PRIVATE = re.compile(
    r"姓名|地址|名字|邮箱|电话|手机|微信号|身份证|公司名|[<>@/]|禁止|注意|https?|[0-9]{5,}", re.I
)


def sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def goals(folder: Path) -> dict[str, str]:
    file = folder / "tasks.txt"
    if sha(file) != TASK_SHA or sha(folder / "LICENSE") != LICENSE_SHA:
        raise ValueError("Wrong ECom-Bench revision or missing LICENSE")
    src = ast.parse(file.read_text(encoding="utf-8"))
    body = next(
        item.value
        for item in src.body
        if isinstance(item, ast.Assign) and getattr(item.targets[0], "id", None) == "ALL_TASKS"
    )
    if not isinstance(body, ast.List) or len(body.elts) != 53:
        raise ValueError("Task inventory changed")
    result = {}
    for i, call in enumerate(body.elts, 1):
        if not isinstance(call, ast.Call):
            raise ValueError("Unexpected source syntax")
        arg = next(kw.value for kw in call.keywords if kw.arg == "instruction")
        if not isinstance(arg, ast.Constant) or not isinstance(arg.value, str):
            raise ValueError("Instruction must be a literal")
        text = arg.value.split("### 这是你的目标：", 1)[1]
        parts = [m[2].strip() for m in TAG.finditer(text)]
        if i == 47:
            # The last opening tag is repeated in place of a closing tag.
            # Count this excluded source position without repairing its content.
            if len(parts) != 5 or text.count("<意图六>") != 2:
                raise ValueError("Expected known markup irregularity")
            parts.append("")
        for j, part in enumerate(parts, 1):
            result[f"T{i:02d}G{j}"] = part
    if len(result) != 224:
        raise ValueError("Goal inventory changed")
    return result


def sanitize(value: str) -> str:
    """Use the original second person. Do not turn instructions into chat."""
    text = value.split("（注意", 1)[0].rstrip("， ")
    # Within a goal, different objects keep different placeholders.
    values: dict[str, str] = {}

    def replace(match: re.Match[str]) -> str:
        value = match[0]
        # Neutral placeholders avoid adding classification cues such as "order".
        role = "链接" if value.startswith("http") else "编号"
        if value not in values:
            values[value] = "【" + role + str(len(values) + 1) + "】"
        return values[value]

    result = re.sub(r"https?://[a-zA-Z0-9_/#?&%=:;.+~-]+|\d{5,}", replace, text)
    if not result or PRIVATE.search(result):
        raise ValueError("Unsafe or empty selected target")
    return result


def normalize(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).casefold()
    text = re.sub(r"【[^】]+】|\d+", "", text)
    return re.sub(r"[\W_]+", "", text)


def extract(folder: Path, labels: Path = LABELS) -> tuple[list[dict], dict]:
    source = goals(folder)
    records = [json.loads(line) for line in labels.read_text(encoding="utf-8").splitlines()]
    if [row["id"] for row in records] != list(source):
        raise ValueError("Labels must match every source position once, in order")
    accepted = {row["id"]: row["intent"] for row in records if row["status"] == "keep"}
    if set(accepted.values()) - INTENTS or len(accepted) < 40:
        raise ValueError("Unexpected intent or insufficient samples")
    queries = []
    seen = set()
    for row in records:
        key = row["id"]
        status = row["status"]
        label = row["intent"]
        if status == "duplicate":
            if not label or accepted.get(row["same_as"]) != label:
                raise ValueError(f"Missing duplicate representative for {key}")
            continue
        if status != "keep":
            if status not in SKIP or label is not None:
                raise ValueError(f"Bad exclusion for {key}")
            continue
        q = sanitize(source[key])
        unique = normalize(q)
        if not unique or unique in seen:
            raise ValueError(f"Repeated or empty query {key}")
        seen.add(unique)
        queries.append({"id": key, "query": q, "intent": label})

    def overlap(file: str) -> int:
        prior = (ROOT / "eval/dataset" / file).read_text(encoding="utf-8").splitlines()
        return len(
            seen.intersection(normalize(json.loads(line)["query"]) for line in prior if line)
        )

    counts = Counter(q["intent"] for q in queries)
    return queries, {
        "upstream": REVISION,
        "label_sha256": sha(labels),
        "source_tasks": len({k[:3] for k in source}),
        "goals": len(records),
        "selected_tasks": len({q["id"][:3] for q in queries}),
        "status": dict(Counter(row["status"] for row in records)),
        "labels": dict(sorted(counts.items())),
        "absent": sorted(INTENTS - set(counts)),
        "overlap_100": overlap("intent_100.jsonl"),
        "overlap_112": overlap("intent_final.jsonl"),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=BASE / "ecom")
    parser.add_argument("--output", type=Path, help="Optional local JSONL for the classifier")
    args = parser.parse_args()
    rows, summary = extract(args.source)
    if args.output:
        if (
            not args.output.resolve().is_relative_to((ROOT / "eval/.tmp").resolve())
            or args.output.suffix != ".jsonl"
        ):
            parser.error("Derived goals must stay in eval/.tmp as a jsonl")
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
            encoding="utf-8",
            newline="\n",
        )
        summary["export_sha256"] = sha(args.output)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
