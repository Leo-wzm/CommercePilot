"""Optional local triage of synthetic/deidentified answers with actual citations.

Offline only. No grading labels in the input. The report stores no question,
original message, answer, body of text, intermediate model states or contact data.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from collections import Counter
from pathlib import Path
from typing import Any

from app.guardrails.aligned_facts import check_aligned_facts
from app.schemas.retrieval import RetrievedChunk
from eval.answers.choice_judge import outcomes, score_statements
from eval.models.local_model_study import ModelProbe

Row = dict[str, Any]


def prepare(samples: list[Row]) -> tuple[list[Row], list[Row]]:
    rows: list[Row] = []
    jobs: list[Row] = []
    ids = set()
    for i, r in enumerate(samples):
        key = r.get("id")
        if not isinstance(key, str) or not key.strip() or key in ids:
            raise ValueError(f"Missing or duplicate row id at {i}")
        ids.add(key)
        tag = hashlib.sha256(key.encode()).hexdigest()[:20]
        ans = r.get("final")
        if not isinstance(ans, str) or not ans.strip() or len(ans) > 2500:
            raise ValueError(f"Invalid or unbounded answer at {i}")
        row = {"record": i + 1, "tag": tag}
        rows.append(row)
        if r.get("final_refused"):
            row["decision"] = "refused"
            continue
        chunks = [RetrievedChunk.model_validate(c) for c in r["chunks"]]
        refs = r["final_citations"]
        wanted = r.get("knowledge_version")
        refs_ok = isinstance(refs, list) and all(isinstance(x, str) for x in refs)
        by_id = {c.chunk_id: c for c in chunks if c.knowledge_version == wanted}
        if (
            not wanted
            or not refs_ok
            or not refs
            or len(refs) != len(set(refs))
            or len({c.chunk_id for c in chunks}) != len(chunks)
            or not set(refs) <= set(by_id)
        ):
            row["decision"] = "citation_review"
            continue
        selected = [by_id[key] for key in refs]
        evidence = "\n".join(dict.fromkeys(c.content for c in selected))
        if not evidence.strip() or len(evidence) > 2600 or len(ans) + len(evidence) > 2600:
            row["decision"] = "scope_review"
            continue
        report = check_aligned_facts(ans, selected, query=r["query"])
        row.update(decision="unscored", conflict=bool(report.conflicts), claims=len(report.claims))
        jobs.append({"id": tag, "answer": ans, "passage": evidence})
    return rows, jobs


def finish(rows: list[Row], scores: list[Row]) -> dict:
    by_tag = {r["id"]: r for r in scores}
    if len(by_tag) != len(scores) or set(by_tag) != {
        r["tag"] for r in rows if r["decision"] == "unscored"
    }:
        raise ValueError("Incomplete scoring records")
    for row in rows:
        if row["decision"] != "unscored":
            continue
        detail = by_tag[row["tag"]]
        decision = outcomes(detail)
        flip = decision["A_first"] != decision["B_first"]
        alert = not decision["balanced"] or row["conflict"]
        row.update(
            decision="review" if alert else "check_order" if flip else "no_signal",
            flip=flip,
            rejected=not decision["balanced"],
            scores=detail["scores"],
            tokens=sum(detail["lengths"]),
        )
    return {"n": len(rows), "decisions": dict(Counter(r["decision"] for r in rows)), "rows": rows}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--model", type=Path, default=Path("/model"))
    args = p.parse_args()
    if os.getenv("HF_HUB_OFFLINE") != "1" or args.input.resolve() == args.output.resolve():
        p.error("use offline mode and a separate output")
    data = args.input.read_bytes()
    samples = [json.loads(line) for line in data.splitlines() if line.strip()]
    rows, jobs = prepare(samples)
    if jobs:
        probe = ModelProbe(args.model, args.batch)
        result = score_statements(probe, jobs, args.batch)
        del probe.meta["decode"]
    else:
        result = {"rows": [], "mean_ms": 0, "elapsed": 0}
    output = finish(rows, result["rows"])
    output.update(
        sha256=hashlib.sha256(data).hexdigest(),
        model=probe.meta if jobs else {},
        mean_ms_per_statement=result["mean_ms"],
        seconds=result["elapsed"],
        notes="Review priority only. No signal does not establish correctness.",
    )
    print(output["n"], output["decisions"])
    args.output.write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n", "utf8")


if __name__ == "__main__":
    main()
