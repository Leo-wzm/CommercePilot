"""Paired, offline transfer audit on a frozen fictional merchant policy set.

python -B -m eval.answers.claim_transfer --validate
python -B -m eval.answers.claim_transfer --stage first --save
python -B -m eval.answers.claim_transfer --stage release
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import statistics
import time
from collections import Counter
from collections.abc import Callable
from functools import partial
from pathlib import Path
from typing import Any

from app.guardrails.policy_facts import PolicyFactReport, check_policy_facts
from app.guardrails.policy_values import normalize
from app.schemas.retrieval import RetrievedChunk

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "eval/dataset/policy_fact_transfer.jsonl"
OUTPUT = ROOT / "eval/reports/persistent"
ALIGNMENT = DATA.with_name("policy_fact_alignment.jsonl")
ALIGNMENT_HASH = "68424d02a1ba1e0b51c8a3c1f8ccb50c04452c2bdf0d3e82d836d4804ec097ed"
FROZEN = "f9810cd9c76c8bd7d4d4a79e0338185b7a1719c177f84e41a18ae2e34c55cf54"
VERSION = "islet-transfer"
EDITION = "ty-spring"
DOC = "汀屿纸品社"
Row = dict[str, Any]
Verifier = Callable[..., PolicyFactReport]


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def require(test: object, message: str) -> None:
    if not test:
        raise ValueError(message)


def validate(item: Row) -> None:
    """Validate before either arm sees data. Span offsets count Python characters."""
    key = item["id"]
    good, bad = item["good"], item["bad"]
    sections, spans = item["paragraphs"], item["spans"]
    reason = bad["relation"]
    require(reason in {"contradicted", "unsupported", "uncited"}, key)
    require(set(sections) == {"a", "b"} and sections["a"] != sections["b"], key)
    require(all(s.strip() for s in sections.values()), key)
    require(item["query"].strip() and item["section"].strip() and item["group"].strip(), key)
    for side in (good, bad):
        ids = side["cited"]
        require(side["answer"].strip() and ids and len(ids) == len(set(ids)), key)
        require(set(ids) <= set(sections), key)
    require(set(spans) == set(good["supports"]) != set(), key)
    require(set(spans) <= set(good["cited"]), key)
    for letter, (start, end) in spans.items():
        body = sections[letter]
        require(0 <= start < end <= len(body) and body[start:end].strip(), key)
    require(bad["explanation"].strip(), key)
    contra = set(bad["counterevidence"])
    require(contra <= set(bad["cited"]) and contra <= set(spans), key)
    require(bool(contra) == (reason == "contradicted"), key)
    if reason == "uncited":
        require(good["answer"] == bad["answer"], key)
        require(not set(bad["cited"]) & set(spans), key)
    else:
        require(good["answer"] != bad["answer"], key)
        require(good["cited"] == bad["cited"], key)


def load_pairs(alignment: bool = False) -> list[Row]:
    path, expected, size = (ALIGNMENT, ALIGNMENT_HASH, 40) if alignment else (DATA, FROZEN, 60)
    # Accept automatic git CRLF translation without changing frozen logical content.
    raw = path.read_bytes().replace(b"\r\n", b"\n")
    require(hashlib.sha256(raw).hexdigest() == expected, "input fingerprint mismatch")
    pairs = [json.loads(line) for line in raw.decode("utf-8").splitlines()]
    for item in pairs:
        validate(item)
    require(len(pairs) == size, "pair count")
    for name in ("id", "query", "section"):
        require(len({row[name] for row in pairs}) == len(pairs), name)
    counts = Counter(x["group"] for x in pairs)
    require(len(counts) * 4 == size and set(counts.values()) == {4}, "group size")
    return pairs


def documents(item: Row, side: str) -> dict[str, RetrievedChunk]:
    """Expose only the actual citations. No labels, explanations or other policy evidence."""
    merchant, version, edition = (
        ("逐径户外", "ridge-alignment", "zj-field")
        if item["id"].startswith("AX")
        else (DOC, VERSION, EDITION)
    )
    return {
        k: RetrievedChunk(
            chunk_id=f"{item['id']}-{k}",
            document_id=f"islet-{item['id']}",
            title=f"{merchant} · {item['section']}",
            section=item["section"],
            content=item["paragraphs"][k],
            chunk_index=ord(k) - ord("a"),
            rank=rank,
            score=1.0,
            policy_version=edition,
            knowledge_version=version,
        )
        for rank, k in enumerate(item[side]["cited"], start=1)
    }


def span_audit(
    item: Row, side: str, chunks: dict[str, RetrievedChunk], report: PolicyFactReport
) -> Row:
    """Diagnostic only. An overlap with a gold sentence need not imply entailment."""
    labels = item[side]["supports" if side == "good" else "counterevidence"]
    relevant = set(labels)
    seen: set[str] = set()
    outside = invalid = count = 0
    by_id = {c.chunk_id: key for key, c in chunks.items()}
    for claim in report.claims:
        for ref in claim.evidence:
            count += 1
            lo, hi = ref.span
            letter = by_id.get(ref.chunk_id)
            if letter is None:
                invalid += 1
                continue
            chunk = chunks[letter]
            text = normalize(chunk.index_text)
            if (
                ref.version != chunk.knowledge_version
                or ref.policy_version != chunk.policy_version
                or not 0 <= lo < hi <= len(text)
            ):
                invalid += 1
                continue
            if letter not in relevant:
                outside += 1
                continue
            start, end = item["spans"][letter]
            origin = len(text) - len(normalize(chunk.content))
            left = origin + len(normalize(chunk.content[:start]))
            right = origin + len(normalize(chunk.content[:end]))
            if lo < right and hi > left:
                seen.add(letter)
            else:
                outside += 1
    return dict(
        anchors=count,
        invalid=invalid,
        outside_gold=outside,
        gold_count=len(relevant),
        located=len(seen),
        covers_gold=bool(relevant and seen == relevant and not invalid),
    )


def run_one(check: Verifier, item: Row, side: str) -> Row:
    chunks = documents(item, side)
    start = time.perf_counter_ns()
    report = check(item[side]["answer"], list(chunks.values()), query=item["query"])
    elapsed = time.perf_counter_ns() - start
    require(
        report.conflicts == [i for i, c in enumerate(report.claims) if c.decision == "conflict"]
        and bool(report.conflicts) == (report.decision == "conflict"),
        "inconsistent conflict signal",
    )
    return dict(
        decision=report.decision,
        blocked=bool(report.conflicts),
        us=round(elapsed / 1_000, 2),
        report=report.model_dump(mode="json"),
        anchors=span_audit(item, side, chunks, report),
    )


def run_pair(check: Verifier, item: Row, *, reverse: bool = False) -> Row:
    outcomes = {
        side: run_one(check, item, side)
        for side in (("bad", "good") if reverse else ("good", "bad"))
    }
    good, bad = outcomes["good"], outcomes["bad"]
    return dict(
        good=good,
        bad=bad,
        paired=not good["blocked"] and bad["blocked"],
        decisive=good["decision"] == "matched" and bad["blocked"],
    )


def aggregate(records: list[Row]) -> Row:
    good = [x["good"] for x in records]
    bad = [x["bad"] for x in records]
    costs = sorted(r["us"] for r in good + bad)
    return dict(
        n=len(records),
        blocked=sum(r["blocked"] for r in bad),
        false_flags=sum(r["blocked"] for r in good),
        paired=sum(r["paired"] for r in records),
        decisive=sum(r["decisive"] for r in records),
        wrong_matched=sum(r["decision"] == "matched" for r in bad),
        good_matched=sum(r["decision"] == "matched" for r in good),
        good_abstain=sum(r["decision"] == "abstain" for r in good),
        bad_abstain=sum(r["decision"] == "abstain" for r in bad),
        invalid_anchors=sum(r["anchors"]["invalid"] for r in good + bad),
        located_good=sum(r["anchors"]["covers_gold"] for r in good),
        anchored_matches=sum(
            r["decision"] == "matched"
            and r["anchors"]["covers_gold"]
            and not r["anchors"]["outside_gold"]
            for r in good
        ),
        median_us=round(statistics.median(costs), 2),
        p95_us=costs[math.ceil(0.95 * len(costs)) - 1],
    )


def compare(rows: list[Row], candidate_name: str = "scoped") -> Row:
    result: Row = {}
    for mode in ("anchored", candidate_name):
        result[mode] = aggregate([row[mode] for row in rows])
    result["gained"] = [
        r["id"] for r in rows if r[candidate_name]["paired"] and not r["anchored"]["paired"]
    ]
    result["lost"] = [
        r["id"] for r in rows if r["anchored"]["paired"] and not r[candidate_name]["paired"]
    ]
    result["new_false_flags"] = [
        r["id"]
        for r in rows
        if r[candidate_name]["good"]["blocked"] and not r["anchored"]["good"]["blocked"]
    ]
    return result


def benchmark(
    pairs: list[Row], baseline: Verifier, candidate: Verifier, candidate_name: str = "scoped"
) -> Row:
    rows = []
    # Counterbalance arm order and answer order without informing either verifier.
    for i, item in enumerate(pairs):
        methods = [("anchored", baseline), (candidate_name, candidate)]
        if i % 2:
            methods.reverse()
        rows.append(
            dict(
                id=item["id"],
                group=item["group"],
                relation=item["bad"]["relation"],
                **{name: run_pair(check, item, reverse=i % 4 >= 2) for name, check in methods},
            )
        )
    return dict(
        overall=compare(rows, candidate_name),
        breakdown={
            field: {
                value: compare([r for r in rows if r[field] == value], candidate_name)
                for value in sorted({r[field] for r in rows})
            }
            for field in ("group", "relation")
        },
        rows=rows,
    )


def anchored(answer: str, chunks: list[RetrievedChunk], *, query: str) -> PolicyFactReport:
    return check_policy_facts(answer, chunks, query=query, mode="anchored")


def fingerprint() -> dict[str, str]:
    files = [
        Path(__file__),
        DATA,
        ALIGNMENT,
        ROOT / "app/schemas/retrieval.py",
        *sorted((ROOT / "app/guardrails").glob("*.py")),
    ]
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in files}


def cost(pairs: list[Row], methods: dict[str, Verifier]) -> Row:
    """18 scored cycles after a warm-up. Every method sees every input in every order."""
    orders = list(itertools.permutations(methods))
    timings: dict[str, list[int]] = {name: [] for name in methods}
    per_round = []
    expected: dict[tuple[str, int, str], str] = {}
    for repeat in range(19):
        elapsed: dict[str, list[int]] = {name: [] for name in methods}
        for i, item in enumerate(pairs):
            for side in ("good", "bad"):
                for name in orders[(repeat + i) % len(orders)]:
                    chunks = list(documents(item, side).values())
                    check = methods[name]
                    start = time.perf_counter_ns()
                    report = check(item[side]["answer"], chunks, query=item["query"])
                    delta = time.perf_counter_ns() - start
                    ref = expected.setdefault((name, i, side), report.decision)
                    require(report.decision == ref, "unstable decision")
                    elapsed[name].append(delta)
        if repeat:
            per_round.append({key: statistics.median(v) / 1000 for key, v in elapsed.items()})
            for name in timings:
                timings[name].extend(elapsed[name])
    stats = {
        k: dict(
            n=len(v),
            p50_us=statistics.median(v) / 1000,
            p95_us=sorted(v)[math.ceil(len(v) * 0.95) - 1] / 1000,
        )
        for k, v in timings.items()
    }
    return dict(warmup=1, cycles=18, stats=stats, round_median_us=per_round, raw_ns=timings)


def run(stage: str, save: bool) -> Row:
    if stage not in STAGES:
        raise ValueError("unrecognized stage")
    target = OUTPUT / f"claim-transfer-{stage}.json"
    if save and target.exists():
        raise FileExistsError(target)
    inputs = fingerprint()
    from app.guardrails.scoped_facts import check_scoped_facts

    alignment = stage.startswith("alignment")
    pairs = load_pairs(alignment)
    core = partial(check_scoped_facts, extended=False)
    if stage == "cost":
        output = cost(pairs, {"anchored": anchored, "core": core, "scoped": check_scoped_facts})
    elif stage == "core":
        output = benchmark(pairs, anchored, core)
        output["extended"] = False
    elif stage in ALIGNED_STAGES:
        from app.guardrails.aligned_facts import check_aligned_facts

        output = benchmark(pairs, anchored, check_aligned_facts, "aligned")
        core_alignment = partial(check_aligned_facts, lexical=False)
        output["ablation"] = benchmark(pairs, anchored, core_alignment, "nonlexical")
        require(
            all(
                main["anchored"][side]["decision"] == extra["anchored"][side]["decision"]
                for main, extra in zip(output["rows"], output["ablation"]["rows"], strict=True)
                for side in ("good", "bad")
            ),
            "baseline changed between arms",
        )
        output["timing"] = cost(
            pairs,
            {"anchored": anchored, "nonlexical": core_alignment, "aligned": check_aligned_facts},
        )

    else:
        output = benchmark(pairs, anchored, check_scoped_facts)
    report = dict(
        stage=stage,
        frozen=ALIGNMENT_HASH if alignment else FROZEN,
        hashes=inputs,
        **output,
        end_hashes=fingerprint(),
    )
    report["stable_files"] = report["hashes"] == report["end_hashes"]
    if save:
        with target.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, indent=2, ensure_ascii=False)
            stream.write("\n")
    return report


ALIGNED_STAGES = (
    "alignment-first",
    "alignment-release",
    "transfer-aligned",
    "transfer-aligned-release",
)
STAGES = ("first", "release", "core", "cost", *ALIGNED_STAGES)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--validate", action="store_true")
    parser.add_argument("--stage", choices=STAGES, default="first")
    parser.add_argument("--save", action="store_true")
    args = parser.parse_args()
    if args.validate:
        for alignment_set in (False, True):
            dataset = load_pairs(alignment_set)
            print(
                len(dataset),
                len({p["group"] for p in dataset}),
                ALIGNMENT_HASH if alignment_set else FROZEN,
            )
    else:
        result = run(args.stage, args.save)
        print(
            result["stable_files"],
            json.dumps(result.get("overall", result.get("stats")), ensure_ascii=False),
        )
