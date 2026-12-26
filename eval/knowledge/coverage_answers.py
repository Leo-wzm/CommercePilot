"""Prepare 2 x 72 prompt windows and anonymize paired answers for independent review."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from app.retrieval.anchor import anchored_evidence
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk
from eval.answers.section_scores import paired
from eval.knowledge.coverage_prepare import ROOT, questions, stamp
from eval.knowledge.coverage_study import load
from eval.knowledge.retrieval_study import clause

FOLDER = ROOT / "coverage/hidden"
INITIAL = FOLDER
ARMS = ("current", "anchor")
WINDOW = 3


def read(path):
    return [json.loads(x) for x in path.read_text("utf8").splitlines() if x.strip()]


def write(path, rows):
    with path.open("x", encoding="utf8", newline="\n") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n")
    print(path.name, len(rows), hashlib.sha256(path.read_bytes()).hexdigest())


def windows():
    queries = questions("hidden")
    raw = load(INITIAL / "ranks.json")
    pred = load(INITIAL / "selected-predictions.json")
    if raw["inputs_sha"] != stamp(queries) or pred["source_sha"] != stamp(raw):
        raise ValueError("study source mismatch")
    bank = {c["chunk_id"]: RetrievedChunk.model_validate(c) for c in raw["bank"]}
    snap = KnowledgeSnapshot(raw["version"], list(bank.values()), None, None)  # type: ignore[arg-type]
    output = []
    with pin_snapshot(snap):
        for q, rec, locked in zip(queries, raw["rows"], pred["rows"], strict=True):
            query = q["query"]
            if (
                q["id"] != rec["id"]
                or q["id"] != locked["id"]
                or stamp(query) != rec["question_sha"]
            ):
                raise ValueError("input order")
            pool = []
            for k, s, h, source in rec["primary"]["pool"]:
                row = bank[k]
                pool.append(
                    row.model_copy(
                        update=dict(
                            title=row.metadata["heading"] if h else row.title,
                            score=s,
                            rank=len(pool) + 1,
                            source=source,
                        )
                    )
                )
            for a, items in zip(ARMS, (pool, anchored_evidence(query, pool, snap)), strict=True):
                if [clause(x) for x in items[:5]] != locked["coverage"][a]["rank"]:
                    raise ValueError("changed rank")
                output.append(
                    dict(
                        id=q["id"],
                        arm=a,
                        query=query,
                        knowledge_version=snap.version_id,
                        chunks=[d.model_dump(mode="json") for d in items[:WINDOW]],
                    )
                )
    return output


def blind(folder: Path):
    inputs = read(folder / "paired-input.jsonl")
    responses = read(folder / "paired-answers.jsonl")
    calls = read(folder / "paired-answers.calls.jsonl")
    summary = load(folder / "paired-answers.json")
    if folder != INITIAL and (
        summary.get("turn_budget", {}).get("denied") != 0
        or not any(row["stage"] == "verify" for row in calls)
    ):
        raise ValueError("missing verifier calls or budget denials")
    if (
        inputs != windows()
        or summary["verifier"] != "aligned"
        or summary["token_caps"] != {"answer": 192, "verify": 112, "rewrite": 192}
    ):
        raise ValueError("unexpected eval profile")
    if (
        summary["sources"]["paired-input.jsonl"]
        != hashlib.sha256((folder / "paired-input.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("corrupt generation source")
    if (
        summary["output"]
        != hashlib.sha256((folder / "paired-answers.jsonl").read_bytes()).hexdigest()
    ):
        raise ValueError("corrupt answers")
    if {r["key"] for r in calls} != {z for e in responses for z in e["calls"]} or len(
        calls
    ) != summary["unique_inferences"]:
        raise ValueError("call audit error")
    panel = {}
    fields = []
    for i, r in zip(inputs, responses, strict=True):
        if (
            r["question_id"] != i["id"]
            or r["arm"] != i["arm"]
            or r["chunks"] != i["chunks"]
            or r["query"] != i["query"]
        ):
            raise ValueError("nonpaired result")
        docs = {c["chunk_id"]: RetrievedChunk.model_validate(c) for c in i["chunks"]}
        parts = [docs[t] for t in r["final_citations"]]
        # A reader may inspect each claimed source, but cannot see a strategy name,
        # answer key, uncited passages or ranking order in the original publication.
        data = {
            "question": r["query"],
            "answer": r["final"],
            "sources": sorted(c.index_text for c in parts),
        }
        key = stamp(["clause-blind-1", data])[:16]
        panel[key] = {"key": key, **data}
        fields.append(
            dict(
                id=i["id"],
                arm=i["arm"],
                key=key,
                refs=[clause(c) for c in parts],
                refused=r["final_refused"],
                tokens=r["tokens"],
                calls=len(r["calls"]),
                verbatim=r["verbatim"],
            )
        )
    return [panel[k] for k in sorted(panel)], fields


def assess():
    from eval.knowledge.retail_clauses_hidden import examples

    labels = {r["id"]: r for r in examples()}
    panel, items = blind(FOLDER)
    if panel != read(FOLDER / "review.jsonl"):
        raise ValueError("change after freeze")
    keys = {r["key"] for r in panel}

    def reviewer(letter):
        votes = read(FOLDER / ("review-" + letter + ".jsonl"))
        if len(votes) != len(keys) or {r["key"] for r in votes} != keys:
            raise ValueError("missing or duplicated votes")
        if not all(
            v["grade"] in {"complete", "partial", "wrong", "off", "gap"}
            and type(v["scope_bias"]) is bool
            for v in votes
        ):
            raise ValueError("review schema")
        return {r["key"]: r for r in votes}

    a, b = reviewer("a"), reviewer("b")
    result = {}
    for r in items:
        t = labels[r["id"]]
        yes = t["answerable"]
        reviews = [a[r["key"]], b[r["key"]]]
        desired = "complete" if yes else "gap"
        scores = [v["grade"] == desired and not v["scope_bias"] for v in reviews]
        result.setdefault(r["arm"], {})[r["id"]] = {
            **r,
            "positive": yes,
            "agreement": scores[0] == scores[1],
            "passed": all(scores),
            "either": any(scores),
            "a": scores[0],
            "b": scores[1],
            "flags": any(v["scope_bias"] for v in reviews),
            "all_cited": yes and set(t["required"]) <= set(r["refs"]),
        }
    summary = {}
    for arm, d in result.items():
        group = list(d.values())
        stats = {
            k: sum(r[k] for r in group)
            for k in (
                "positive",
                "agreement",
                "passed",
                "either",
                "flags",
                "refused",
                "all_cited",
                "tokens",
                "calls",
                "a",
                "b",
                "verbatim",
            )
        }
        stats.update(
            n=len(group),
            ok_yes=sum(r["passed"] and r["positive"] for r in group),
            ok_gap=sum(r["passed"] and not r["positive"] for r in group),
            false_refusal=sum(r["refused"] and r["positive"] for r in group),
        )
        summary[arm] = stats
    compare = paired(*[{k: x["passed"] for k, x in result[arm].items()} for arm in ARMS])
    equal = sum(result[ARMS[0]][k]["key"] == v["key"] for k, v in result[ARMS[1]].items())
    return dict(
        panel=len(panel),
        common=equal,
        stats=summary,
        delta=compare,
        arms=result,
        agreements=sum(
            (a[k]["grade"], a[k]["scope_bias"]) == (b[k]["grade"], b[k]["scope_bias"]) for k in keys
        ),
    )


def main():
    global FOLDER
    p = argparse.ArgumentParser()
    p.add_argument("step", choices=("prepare", "blind", "grade", "check"))
    p.add_argument("--output", type=Path)
    p.add_argument(
        "--cpu-batch",
        action="store_true",
        help="Score isolated offline deadlines, retain initial timeout profile separately",
    )
    args = p.parse_args()
    if args.cpu_batch:
        FOLDER = INITIAL / "cpu-batch"
    if args.step == "prepare":
        write(args.output or FOLDER / "paired-input.jsonl", windows())
    elif args.step == "blind":
        write(FOLDER / "review.jsonl", blind(FOLDER)[0])
    else:
        result = assess()
        path = FOLDER / "answer-scores.json"
        if args.step == "check":
            if load(path) != result:
                raise ValueError("score drift")
        else:
            with path.open("x", encoding="utf8", newline="\n") as out:
                json.dump(result, out, ensure_ascii=False, indent=2)
                out.write("\n")
        print({k: v for k, v in result.items() if k != "arms"})


if __name__ == "__main__":
    main()
