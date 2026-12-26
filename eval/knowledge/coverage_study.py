"""Separate rank inference from reference scoring for multi-clause policy questions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean, median
from typing import Any

from app.retrieval.anchor import anchored_evidence
from app.retrieval.evidence import policy_bundle
from app.retrieval.snapshots import KnowledgeSnapshot, pin_snapshot
from app.schemas.retrieval import RetrievedChunk
from eval.answers.section_scores import paired
from eval.baselines.aspect import AspectIndex, distinct, mmr
from eval.baselines.facets import partition
from eval.knowledge.coverage_prepare import HERE, questions, stamp
from eval.knowledge.retrieval_study import clause

Row = dict[str, Any]


def load(path: Path) -> Row:
    return json.loads(path.read_text("utf8"))


def save(path: Path, data: Row) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        out.write(json.dumps(data, separators=(",", ":"), ensure_ascii=False) + "\n")


def replay(data: Row) -> Row:
    items = questions(data["split"])
    if stamp(items) != data["inputs_sha"] or [r["id"] for r in items] != [
        r["id"] for r in data["rows"]
    ]:
        raise ValueError("inconsistent questions")
    bank = {r["chunk_id"]: RetrievedChunk.model_validate(r) for r in data["bank"]}
    if len(bank) != len(data["bank"]) or {v.knowledge_version for v in bank.values()} != {
        data["version"]
    }:
        raise ValueError("duplicate/foreign evidence")

    def decode(row):
        result = []
        for k, score, headed, source in row["pool"]:
            doc = bank[k]
            result.append(
                doc.model_copy(
                    update={
                        "source": source,
                        "score": score,
                        "rank": len(result) + 1,
                        "title": doc.metadata["heading"] if headed else doc.title,
                    }
                )
            )
        return result

    snapshot = KnowledgeSnapshot(data["version"], list(bank.values()), None, None)  # type: ignore[arg-type]
    retail = snapshot.retail
    selector = AspectIndex(retail.index)
    rows = []
    with pin_snapshot(snapshot):
        for item, raw in zip(items, data["rows"], strict=True):
            q = item["query"]
            if stamp(q) != raw["question_sha"] or len(partition(q)) != raw["parts"]:
                raise ValueError("preprocessor drift")
            primary = raw["primary"]
            full = raw["full"]
            base = decode(primary)
            deep = policy_bundle(q, decode(full))
            probes = tuple(
                [
                    policy_bundle(p, decode(r))
                    for p, r in zip(partition(q), raw["slices"], strict=True)
                ]
            )
            # Controls get the same maximum evidence slots. Separate rank
            # budgets from content; report even when tools return fewer.
            outputs: Row = {}

            def arm(name, hits, services=(primary,), *, outputs=outputs):
                hs = hits[:5]
                outputs[name] = {
                    "rank": [clause(c) for c in hs],
                    "chars3": sum(len(c.index_text) for c in hs[:3]),
                    "chars5": sum(len(c.index_text) for c in hs),
                    "ms": round(sum(r["ms"] for r in services), 3),
                    "pairs": sum(r["pairs"] for r in services),
                }

            arm("current", base)
            arm("linked", retail.index.find(q, base, mode="linked"))
            arm("bounded", retail.resolve(q, base, gaps=False).clauses)
            arm("full", deep, (full,))
            arm("mmr", mmr(deep), (full,))
            arm("sibling", selector.select(q, base, siblings=True))
            arm(
                "split",
                distinct(base[:1], *[r[:1] for r in probes], base, *probes),
                (primary, *raw["slices"]),
            )
            arm(
                "aspects",
                selector.select(q, base, searches=probes, siblings=True),
                (primary, *raw["slices"]),
            )
            arm("sub_only", selector.select(q, base, searches=probes), (primary, *raw["slices"]))
            arm(
                "full_aspects",
                selector.select(q, deep, searches=probes, siblings=True),
                (full, *raw["slices"]),
            )
            arm("anchor", anchored_evidence(q, base, snapshot))
            arm("anchor_deep", anchored_evidence(q, deep, snapshot), (full,))
            arm(
                "anchor_split",
                anchored_evidence(q, selector.select(q, base, searches=probes), snapshot),
                (primary, *raw["slices"]),
            )
            rows.append(dict(id=item["id"], coverage=outputs, parts=len(probes)))
    return dict(split=data["split"], source_sha=stamp(data), rows=rows)


def labeled(split):
    if split == "hidden":
        from eval.knowledge.retail_clauses_hidden import examples

        return examples()
    return [
        json.loads(line)
        for f in ("rag_eval", "policy_answer_reserve", "policy_gap_transfer", "policy_scope_final")
        for line in (HERE / "dataset" / (f + ".jsonl")).read_text("utf8").splitlines()
        if line.strip()
    ]


def score(one, arms):
    positive = {r["id"]: r for r in one if r.get("answerable", True)}
    metrics = {}
    match = {}
    for name in arms[one[0]["id"]]:
        sample = [arms[x["id"]][name] for x in one]
        rows = {}
        for k, r in positive.items():
            entry = arms[k][name]
            evidence = entry["rank"]
            if "required" in r:
                target = set(r["required"])
            else:
                target = set(r["relevant_doc_ids"])
                evidence = [x.split("#")[0] for x in evidence]
            if not target:
                raise ValueError("unlabeled positive")
            rr = next((1 / (i + 1) for i, x in enumerate(evidence[:5]) if x in target), 0)
            rows[k] = dict(
                p1=float(rr == 1),
                mrr5=rr,
                r3=len(target.intersection(evidence[:3])) / len(target),
                all3=int(target.issubset(evidence[:3])),
                all5=int(target.issubset(evidence)),
                p3=len(target.intersection(evidence[:3])) / 3,
            )
        match[name] = {k: bool(x["all3"]) for k, x in rows.items()}
        report = {
            k: round(mean(x[k] for x in rows.values()), 6) for k in ["p1", "mrr5", "p3", "r3"]
        }
        report.update({k: sum(x[k] for x in rows.values()) for k in ["all3", "all5"]})
        report.update(
            n=len(positive),
            total=len(one),
            characters=round(mean(x["chars3"] for x in sample), 2),
            pairs=sum(x["pairs"] for x in sample),
            median_ms=round(median(x["ms"] for x in sample), 2),
        )
        metrics[name] = report
    return {"stats": metrics, "paired": {k: paired(match["current"], v) for k, v in match.items()}}


def grade(output):
    truth = labeled(output["split"])
    arms = {row["id"]: row["coverage"] for row in output["rows"]}
    if (
        len(arms) != len(output["rows"])
        or len(arms) != len(truth)
        or {r["id"] for r in truth} != set(arms)
    ):
        raise ValueError("unaligned rows")
    groups = (
        {"hidden": truth}
        if output["split"] == "hidden"
        else {
            "legacy": truth[:65],
            "fit": truth[65:],
            "reserve": truth[65:115],
            "gap": truth[115:175],
            "external": truth[175:],
        }
    )
    for label in ("single", "multiple"):
        keep = [
            r
            for r in truth
            if r.get("answerable") and (len(r["required"]) > 1) == (label == "multiple")
        ]
        if keep:
            groups[label] = keep
    return dict(
        predictions_sha=stamp(output), scores={k: score(items, arms) for k, items in groups.items()}
    )


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("step", choices=["predict", "grade", "check"])
    cli.add_argument("folder", type=Path)
    cli.add_argument("--phase", choices=["initial", "final"], default="final")
    args = cli.parse_args()
    prefix = "selected-" if args.phase == "final" else ""
    rank = args.folder / "ranks.json"
    out = args.folder / (prefix + "predictions.json")
    report = args.folder / (prefix + "scores.json")

    def regenerate():
        result = replay(load(rank))
        if args.phase == "initial":
            for r in result["rows"]:
                r["coverage"] = {
                    n: v for n, v in r["coverage"].items() if not n.startswith("anchor")
                }
        return result

    if args.step == "predict":
        batch = regenerate()
        save(out, batch)
        print("predictions_sha", stamp(batch))
    elif args.step == "grade":
        stats = grade(load(out))
        save(report, stats)
        print("scores_sha", stamp(stats))
    else:
        batch = regenerate()
        if batch != load(out) or grade(batch) != load(report):
            raise ValueError("replay mismatch")
        print("verified", len(batch["rows"]))


if __name__ == "__main__":
    main()
