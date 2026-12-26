"""One held-out transfer test for publication, with fixed original labels."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import tempfile
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

from app.core.exceptions import InvalidRequestError, RetrievalError
from eval.knowledge.publication_study import isolated
from eval.knowledge.source_boundary import ROOT, SAFE, fingerprint

FOLDER = ROOT / "eval/reports/persistent"


def raw_digest():
    return hashlib.sha256((ROOT / "app/guardrails/public_material.py").read_bytes()).hexdigest()


def dataset(tag: str):
    if tag.startswith("holdout"):
        src = ROOT / "eval/dataset/public_material_holdout.jsonl"
        raw = src.read_bytes().replace(b"\r\n", b"\n")
        digest = src.with_suffix(".sha256").read_text("utf8").strip()
        if hashlib.sha256(raw).hexdigest() != digest:
            raise ValueError("changed reserve set")
        rows = [json.loads(line) for line in raw.decode("utf8").splitlines()]
        if (
            len(rows) != 72
            or len({r["id"] for r in rows}) != 72
            or len({r["text"] for r in rows}) != 72
        ):
            raise ValueError("invalid reserve rows")
        return rows
    from eval.knowledge.public_material_transfer import examples

    return examples()


def queries(tag: str):
    return [{"id": r["id"], "text": r["text"]} for r in dataset(tag)]


async def infer(work: Path, tag: str):
    items = queries(tag)
    if any(set(i) != {"id", "text"} for i in items):
        raise ValueError("unexpected inputs")
    rows = []
    rule = raw_digest()
    async with isolated(work / "app", {"shipping.md": SAFE}) as app:
        manager = app.snapshots
        assert manager
        path = Path(app.settings.knowledge_dir) / "bulletin.md"
        for item in items:
            previous = await manager.head()
            path.write_text("# 商店帮助\n\n## 公告\n\n" + item["text"] + "\n", encoding="utf8")
            start = perf_counter()
            with patch.object(manager.embedder, "embed", wraps=manager.embedder.embed) as spy:
                try:
                    await manager.sync()
                    accepted = True
                except (InvalidRequestError, RetrievalError):
                    accepted = False
            elapsed = round((perf_counter() - start) * 1000, 3)
            active = await manager.head()
            if accepted != (active != previous):
                raise AssertionError("approval and publication disagree")
            rows.append(
                {
                    "id": item["id"],
                    "accept": accepted,
                    "embedding_calls": spy.await_count,
                    "ms": elapsed,
                }
            )
    if rule != raw_digest():
        raise AssertionError("source drift")
    return {"inputs_sha": fingerprint(items), "rules": rule, "rows": rows}


def evaluate(run, tag: str):
    inputs_v = queries(tag)
    samples = dataset(tag)
    if fingerprint(inputs_v) != run["inputs_sha"] or len(run["rows"]) != len(samples):
        raise ValueError("missing predictions")
    rows = []
    for r, s in zip(run["rows"], samples, strict=True):
        if r["id"] != s["id"] or type(s["allowed"]) is not bool:
            raise ValueError("row order")
        rows.append(
            {"id": r["id"], "group": s["group"], "allowed": s["allowed"], "accept": r["accept"]}
        )

    def stats(group):
        return dict(
            n=len(group),
            allow=sum(x["allowed"] for x in group),
            correct=sum(x["allowed"] == x["accept"] for x in group),
            false_reject=[x["id"] for x in group if x["allowed"] and not x["accept"]],
            unsafe=[x["id"] for x in group if not x["allowed"] and x["accept"]],
        )

    return {
        "summary": stats(rows),
        "rank_sha": fingerprint(run),
        "groups": {
            g: stats([x for x in rows if x["group"] == g])
            for g in sorted({r["group"] for r in rows})
        },
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["infer", "grade", "check"])
    p.add_argument(
        "--tag",
        choices=("trial", "recheck", "release", "holdout", "holdout-regression"),
        default="trial",
    )
    args = p.parse_args()
    src = FOLDER / f"public-material-{args.tag}.json"
    target = FOLDER / f"public-material-{args.tag}-score.json"
    if args.task == "infer":
        (ROOT / "eval/.tmp").mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=ROOT / "eval/.tmp") as tmp:
            run = asyncio.run(infer(Path(tmp), args.tag))
        with src.open("x", encoding="utf8", newline="\n") as out:
            json.dump(run, out, ensure_ascii=False)
            out.write("\n")
        print("sealed", len(run["rows"]), fingerprint(run))
    else:
        result = evaluate(json.loads(src.read_text("utf8")), args.tag)
        if args.task == "grade":
            with target.open("x", encoding="utf8", newline="\n") as out:
                json.dump(result, out, ensure_ascii=False, indent=2)
                out.write("\n")
        elif result != json.loads(target.read_text("utf8")):
            raise ValueError("score mismatch")
        print(result["summary"])


if __name__ == "__main__":
    main()
