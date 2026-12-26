"""Freeze candidate evidence, precommit evaluation, then grade on a held-out contrast set.

No online code imports this module. The original 65+50 runs are used for
development only. The new transfer query list is separate from its labels.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter
from typing import Any

from app.agents.nodes.policy_gaps import render_clauses
from app.agents.state import AgentState
from app.retrieval.sections import PolicyIndex
from app.schemas.retrieval import RetrievedChunk
from eval.answers.evidence_answers import (
    REPLAYS,
    evidence_key,
    key,
    replay_output,
    replay_path,
    rows,
    write,
)
from eval.baselines.clauses import clause_answer

HERE = Path(__file__).resolve().parents[1]
STUDY = HERE / "reports/persistent/section-study"
Row = dict[str, Any]
SIGNALS = ("parent", "focused", "linked", "scoped", "window")
REVIEW = (
    "synthesis",
    "same_doc",
    "facets",
    "selected",
    "parent",
    "focused",
    "linked",
    "scoped",
    "window",
    "routed",
)
ARMS = (*REVIEW, "top1", "selected_reverse", "two_votes", "scoped_votes")
SOURCE_FILES = (
    "eval/baselines/clauses.py",
    "app/agents/nodes/policy_gaps.py",
    "app/agents/nodes/policy_evidence.py",
    "app/retrieval/sections.py",
    "app/retrieval/evidence.py",
    "eval/answers/section_study.py",
    "eval/answers/scope_judge.py",
    "eval/answers/clause_selector.py",
    "eval/answers/choice_judge.py",
)


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_text("utf8").encode()).hexdigest()


def filenames(split: str) -> tuple[str, str, str]:
    inputs = {"dev": "answer", "reserve": "reserve", "gap": "gap"}[split]
    return (
        inputs + "-input.jsonl",
        ("local" if split == "dev" else split) + "-quote.jsonl",
        "select-" + split + ".jsonl",
    )


def prepare(root: Path, out: Path, split: str) -> None:
    replay_path(out).mkdir(exist_ok=True, parents=True)
    files = filenames(split)
    inputs = [x for x in rows(root / files[0]) if x["arm"] == "policy"]
    corpus = rows(root / "gap-corpus.jsonl")
    versions = {x["knowledge_version"] for x in inputs}
    if len(versions) != 1 or not all(versions):
        raise ValueError("ambiguous windows")
    version = next(iter(versions))
    present = {d["knowledge_version"] for d in corpus}
    if len(present) != 1 or (split == "gap" and present != versions):
        raise ValueError("unexpected corpus revision")
    # The same content has two publication UUIDs from isolated benchmark runs.
    # Do not mix revisions: require identical IDs, document hashes and source
    # data in every old window. Only transfer windows use the exact live UUID.
    docs = {
        d["chunk_id"]: RetrievedChunk.model_validate({**d, "knowledge_version": version})
        for d in corpus
    }
    if len(docs) != len(corpus) or len({d.document_id for d in docs.values()}) != 39:
        raise ValueError("invalid reference bank")
    index = PolicyIndex(list(docs.values()))
    results = []
    prompts = []
    for row in inputs:
        pool = [RetrievedChunk.model_validate(c) for c in row["chunks"]]
        for c in pool:
            origin = docs[c.chunk_id]
            if any(
                getattr(c, f) != getattr(origin, f)
                for f in (
                    "document_id",
                    "policy_version",
                    "section",
                    "knowledge_version",
                    "content",
                )
            ) or c.title not in {origin.title, origin.metadata.get("heading")}:
                raise ValueError("mixed replay data")
        if not pool or len(pool) > 6 or len({c.chunk_id for c in pool}) != len(pool):
            raise ValueError("empty or invalid replay")
        for arm in SIGNALS:
            tick = perf_counter()
            mode = "linked" if arm in {"scoped", "window"} else arm
            # Competing ablation: identical gap rules + no sibling expansion.
            if arm == "window":
                chosen = [c for c in pool[:3] if c.document_id == pool[0].document_id]
            else:
                chosen = index.find(row["query"], pool, mode=mode)
            payload = render_clauses(row["query"], chosen, scoped=arm in {"scoped", "window"})
            ms = round((perf_counter() - tick) * 1000, 4)
            results.append(
                {
                    "id": row["id"],
                    "arm": arm,
                    "cpu_ms": ms,
                    "window": [c.chunk_id for c in chosen],
                    **payload.model_dump(),
                }
            )
            if arm == "linked":
                prompts.append(
                    {
                        "id": row["id"],
                        "split": split,
                        "answer": row["query"],
                        "passage": "\n".join(c.index_text for c in chosen),
                    }
                )
    if len(prompts) != {"dev": 65, "reserve": 50, "gap": 60}[split] or len(
        {x["id"] for x in prompts}
    ) != len(prompts):
        raise ValueError("missing or duplicate questions")
    if split == "gap":
        fresh = [{k: x[k] for k in ("id", "query")} for x in inputs]
        compare = rows(root / "gap-queries.jsonl")
        if (
            fresh != compare
            or digest(root / "gap-queries.jsonl")
            != "ecf8dbc4ec92e366a43763529a1693d760b3159e8a251f35e46e4963e9f50721"
        ):
            raise ValueError("query list changed")
    write(replay_path(out / f"candidates-{split}.jsonl"), results)
    write(replay_path(out / f"judge-{split}.jsonl"), prompts)
    manifest = {
        "split": split,
        "windows": len(inputs),
        "window_head": version,
        "corpus_head": next(iter(present)),
        "same_head": versions == present,
        "unchanged_checked_fields": [
            "document_id",
            "policy_version",
            "section",
            "content",
            "chunk_id",
            "title",
        ],
        "bank": digest(root / "gap-corpus.jsonl"),
        "input": digest(root / files[0]),
        "code": {f: digest(HERE.parent / f) for f in SOURCE_FILES},
        "arms": ARMS,
        "criteria": {
            "primary": "scoped vs same_doc, explicit correct missing parameter / total gaps and complete & unbiased / answerable",
            "secondary": "all required clauses included for answerable questions, refusal, extra citations, paired errors, cost and flips",
            "judge": "independent AI blinded to arm, no gold at reading; review votes frozen before grade. Agreement is not expert truth.",
            "margins": "sum of counterbalanced scores>=0 or both >=0; no fit to transfer labels",
        },
    }
    replay_path(out / f"frozen-{split}.json").write_text(
        json.dumps(manifest, indent=2) + "\n", "utf8"
    )
    print(split, len(inputs), "committed")


def blind(root: Path, out: Path, split: str) -> None:
    manifest = json.loads((out / f"frozen-{split}.json").read_text("utf8"))
    files = filenames(split)
    if manifest["bank"] != digest(root / "gap-corpus.jsonl") or manifest["input"] != digest(
        root / files[0]
    ):
        raise ValueError("windows do not match frozen run")
    inputs = [x for x in rows(root / files[0]) if x["arm"] == "policy"]
    docs = {r["chunk_id"]: r for r in rows(root / "gap-corpus.jsonl")}
    generated = {x["question_id"]: x for x in rows(root / files[1]) if x["arm"] == "policy"}
    selected = {(r["id"], r["order"]): r for r in rows(root / files[2])}
    candidates = {(r["id"], r["arm"]): r for r in rows(out / f"candidates-{split}.jsonl")}
    judges = {
        r["id"]: r
        for r in json.loads((root / "scope-votes.json").read_text("utf8"))["rows"]
        if r["split"] == split
    }
    unique = {}
    pred = []
    for x in inputs:
        n = x["id"]
        pool = [RetrievedChunk.model_validate(c) for c in x["chunks"]]
        state: AgentState = {
            "user_query": x["query"],
            "knowledge_version": x["knowledge_version"],
            "retrieved_chunks": pool,
        }

        def save(
            arm: str,
            answer: str,
            refs: list[str],
            refused: bool,
            calls: int = 0,
            tokens: int = 0,
            cpu_ms: float | None = None,
            item=x,
        ) -> None:
            if len(set(refs)) != len(refs):
                raise ValueError("duplicate citation")
            current = [docs[c] for c in refs]
            value = {
                "query": item["query"],
                "answer": answer,
                "cited": [{k: c[k] for k in ("title", "section", "content")} for c in current],
            }
            uid = key(["policy-section-transfer-v1", value])
            unique[uid] = {"key": uid, **value}
            pred.append(
                {
                    "id": item["id"],
                    "arm": arm,
                    "key": uid,
                    "refused": refused,
                    "refs": [evidence_key(c) for c in current],
                    "chars": len(answer),
                    "calls": calls,
                    "input_tokens": tokens,
                    "cpu_ms": cpu_ms,
                }
            )

        base = generated[n]
        if base["chunks"] != x["chunks"] or base["query"] != x["query"]:
            raise ValueError("generation drift")
        save(
            "synthesis",
            base["final"],
            base["final_citations"],
            base["final_refused"],
            len(base["calls"]),
            base["tokens"],
        )
        for arm in ("top1", "same_doc", "facets"):
            payload = clause_answer(state, arm)
            save(arm, payload.answer, payload.citation_chunk_ids, payload.refused)
        for order in ("forward", "reverse"):
            pick = selected[n, order]
            if pick["mapping"] != [
                c.chunk_id for c in (pool if order == "forward" else pool[::-1])
            ]:
                raise ValueError("selector order mismatch")
            payload = clause_answer(state, "facets", chosen=pick["result"] or [])
            save(
                "selected" if order == "forward" else "selected_reverse",
                payload.answer,
                payload.citation_chunk_ids,
                payload.refused,
                1,
                pick["tokens"],
            )
        for option in SIGNALS:
            r = candidates[n, option]
            save(option, r["answer"], r["citation_chunk_ids"], r["refused"], cpu_ms=r["cpu_ms"])
        votes = judges[n]
        ok = sum(votes["scores"]) >= 0
        both = min(votes["scores"]) >= 0
        for arm in ("routed", "two_votes", "scoped_votes"):
            r = candidates[n, "scoped" if arm == "scoped_votes" else "linked"]
            if r["refused"]:
                save(arm, r["answer"], [], True)
            elif both if arm == "two_votes" else ok:
                save(arm, r["answer"], r["citation_chunk_ids"], False, 2, sum(votes["lengths"]))
            else:
                save(
                    arm,
                    "查到的条款不足以确认全部条件，建议提供对应活动详情或联系人工核实。",
                    [],
                    True,
                    2,
                    sum(votes["lengths"]),
                )
    if len(pred) != len(ARMS) * len(inputs) or len({(p["id"], p["arm"]) for p in pred}) != len(
        pred
    ):
        raise ValueError("invalid export")
    write(replay_path(out / f"pred-{split}.jsonl"), pred)
    write(replay_path(out / f"blind-{split}.jsonl"), [unique[k] for k in sorted(unique)])
    print(split, len(pred), "unique", len(unique), "blind", digest(out / f"blind-{split}.jsonl"))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["prepare", "blind"])
    parser.add_argument("--root", type=Path, default=REPLAYS, help="Read-only model inputs")
    parser.add_argument(
        "--out", type=Path, help="Prepare then blind in eval/.tmp/section-study by default"
    )
    args = parser.parse_args()
    out = replay_output(args.out, "section-study")
    for split in ("dev", "reserve", "gap"):
        (prepare if args.task == "prepare" else blind)(args.root, out, split)
    if args.task == "prepare":
        write(
            replay_path(out / "scope-prompts.jsonl"),
            [r for split in ("dev", "reserve", "gap") for r in rows(out / f"judge-{split}.jsonl")],
        )


if __name__ == "__main__":
    main()
