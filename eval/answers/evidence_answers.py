"""Compare answer strategies on frozen, identical retrieval windows.

The 'predict' step never reads labels. Only 'grade' consults the answer key.
Blind export removes arm names, costs, ranks and duplicate (question, answer,
citations) triples before external review. Costs are logical, not provider bills.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean
from time import perf_counter
from typing import Any

from app.agents.state import AgentState
from app.schemas.retrieval import RetrievedChunk
from eval.baselines.clauses import Mode, clause_answer, sensitive_question
from eval.fixture_store import scratch

Row = dict[str, Any]
SEED = "policy-evidence-precommit-v1"
HERE = Path(__file__).resolve().parents[1]
REPLAYS = HERE / "reports/persistent/llm-study"


def replay_path(path: Path) -> Path:
    """Keep archived evidence read-only, including linked files in a replay directory."""
    if (
        path.resolve().is_relative_to((HERE / "reports").resolve())
        or path.is_symlink()
        or (path.is_file() and path.stat().st_nlink > 1)
    ):
        raise ValueError("Choose a separate replay output outside eval/reports")
    return path


def replay_output(out: Path | None, name: str) -> Path:
    return replay_path(out if out is not None else scratch(HERE.parent) / name)


def canonical(x: Any) -> str:
    return json.dumps(x, ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def key(x: Any) -> str:
    return hashlib.sha256(canonical(x).encode()).hexdigest()[:20]


def rows(p: Path) -> list[Row]:
    return [json.loads(s) for s in p.read_text("utf8").splitlines() if s.strip()]


def write(p: Path, data: list[Row]) -> None:
    p.write_text("".join(canonical(r) + "\n" for r in data), encoding="utf8")


def evidence_key(d: Row) -> str:
    return d["document_id"].rsplit("_", 1)[0] + "#" + (d.get("section") or "")


def predict(root: Path, out: Path, split: str) -> None:
    inputs = root / ("answer-input.jsonl" if split == "dev" else "reserve-input.jsonl")
    llm = root / ("local-quote.jsonl" if split == "dev" else "reserve-quote.jsonl")
    selects = root / ("select-" + split + ".jsonl")
    model = {r["question_id"]: r for r in rows(llm) if r["arm"] == "policy"}
    picks = {(r["id"], r["order"]): r for r in rows(selects)}
    blind: dict[str, Row] = {}
    predictions = []
    for r in rows(inputs):
        if r["arm"] != "policy":
            continue
        id_ = r["id"]
        base = model[id_]
        assert base["query"] == r["query"] and base["chunks"] == r["chunks"]
        pool = [RetrievedChunk.model_validate(c) for c in r["chunks"]]
        state: AgentState = {
            "user_query": r["query"],
            "knowledge_version": r["knowledge_version"],
            "retrieved_chunks": pool,
        }
        f = picks[id_, "forward"]
        b = picks[id_, "reverse"]
        assert f["mapping"] == [c.chunk_id for c in pool] and f["mapping"][::-1] == b["mapping"]
        docs = {c["chunk_id"]: c for c in r["chunks"]}

        def save(
            arm: str,
            answer: str,
            refs: list[str],
            refused: bool,
            calls: int,
            tokens: int,
            ms: float | None = None,
            question=r,
            docmap=docs,
        ) -> None:
            evidence = [docmap[i] for i in refs]
            record = {
                "query": question["query"],
                "answer": answer,
                "cited": [{k: c[k] for k in ("title", "section", "content")} for c in evidence],
            }
            uid = key([SEED, record])
            blind[uid] = {"key": uid, **record}
            predictions.append(
                {
                    "id": question["id"],
                    "arm": arm,
                    "key": uid,
                    "calls": calls,
                    "input_tokens": tokens,
                    "answer_chars": len(answer),
                    "refs": [evidence_key(c) for c in evidence],
                    "refused": refused,
                    "cpu_ms": ms,
                }
            )

        def save_base(arm: str, source=base) -> None:
            save(
                arm,
                source["final"],
                source["final_citations"],
                source["final_refused"],
                len(source["calls"]),
                source["tokens"],
            )

        save_base("synthesis")

        def extract(
            arm: str,
            mode: Mode,
            chosen: list[str] | None = None,
            calls: int = 0,
            tokens: int = 0,
            ctx=state,
        ) -> None:
            started = perf_counter()
            payload = clause_answer(ctx, mode, chosen=chosen)
            ms = round((perf_counter() - started) * 1000, 4)
            save(
                arm, payload.answer, payload.citation_chunk_ids, payload.refused, calls, tokens, ms
            )

        extract("top1", "top1")
        extract("same_doc", "same_doc")
        extract("facets", "facets")
        if sensitive_question(r["query"]):
            extract("selective", "facets")
        else:
            save_base("selective")
        extract("selected", "facets", chosen=f["result"] or [], calls=1, tokens=f["tokens"])
        extract("reversed", "facets", chosen=b["result"] or [], calls=1, tokens=b["tokens"])
        agree = (
            b["result"] is not None
            and f["result"] is not None
            and sorted(f["result"]) == sorted(b["result"])
        )
        extract(
            "consensus",
            "facets",
            chosen=(f["result"] if agree else []),
            calls=2,
            tokens=f["tokens"] + b["tokens"],
        )
    assert len(predictions) == len(model) * 8 and len(model) > 0
    replay_path(out).mkdir(exist_ok=True, parents=True)
    write(replay_path(out / f"blind-{split}.jsonl"), [blind[k] for k in sorted(blind)])
    write(replay_path(out / f"pred-{split}.jsonl"), predictions)
    originals = (
        inputs,
        llm,
        selects,
        Path(__file__).resolve(),
        HERE.parent / "eval/baselines/clauses.py",
        out / f"blind-{split}.jsonl",
        out / f"pred-{split}.jsonl",
    )
    report = {p.name: hashlib.sha256(p.read_text("utf8").encode()).hexdigest() for p in originals}
    replay_path(out / f"manifest-{split}.json").write_text(
        json.dumps(report, indent=2) + "\n", "utf8"
    )
    print(split, len(predictions), len(blind), report["clauses.py"])


def grade(root: Path, out: Path, split: str) -> None:
    from eval.answers.answer_reserve import examples, lexical, retrieval

    blind = {r["key"]: r for r in rows(out / f"blind-{split}.jsonl")}
    preds = rows(out / f"pred-{split}.jsonl")
    gold = {
        r["id"]: r
        for r in (examples() if split == "reserve" else rows(HERE / "dataset/rag_eval.jsonl"))
    }
    variants = defaultdict(list)
    for pred in preds:
        b = blind[pred["key"]]
        label = gold[pred["id"]]
        assert label["query"] == b["query"]
        answered = not pred["refused"] and bool(pred["refs"])
        if split == "dev":
            hit = bool(set(label["relevant_doc_ids"]) & {c.partition("#")[0] for c in pred["refs"]})
            phrase = all(t in b["answer"] for t in label["gold_answer_contains"])
            pred.update(hit=hit, phrase=phrase, strict=hit and phrase and answered)
        else:
            checks = lexical(label, b["answer"])
            clauses = retrieval(label, pred["refs"], k=6)
            pred.update(
                answerable=label["answerable"],
                group=label["group"],
                clause_complete=clauses["clause_complete"],
                coverage=checks["intent_coverage"],
                lexical=checks["lexical_pass"],
                conflict=checks["counterexample_pattern"],
                strict=answered and checks["lexical_pass"] and bool(clauses["clause_complete"]),
            )
        variants[pred["arm"]].append(pred)
    result = {}
    for arm, items in variants.items():
        info = {
            "n": len(items),
            "calls": sum(p["calls"] for p in items),
            "avg_input": round(mean(p["input_tokens"] for p in items), 2),
            "avg_chars": round(mean(p["answer_chars"] for p in items), 1),
            "refused": sum(p["refused"] for p in items),
            "strict": sum(p["strict"] for p in items),
        }
        if split == "dev":
            info.update(hit=sum(p["hit"] for p in items), keywords=sum(p["phrase"] for p in items))
        else:
            yes = [p for p in items if p["answerable"]]
            no = [p for p in items if not p["answerable"]]
            info.update(
                answerable=len(yes),
                clause_complete=sum(p["clause_complete"] for p in yes),
                gap_refusal=sum(p["refused"] for p in no),
                wrong_refusal=sum(p["refused"] for p in yes),
                lexical=sum(p["lexical"] for p in yes),
                conflict=sum(p["conflict"] for p in yes),
                intent_coverage=round(mean(p["coverage"] for p in yes), 4),
            )
        result[arm] = info
    byid = {(p["id"], p["arm"]): p for p in preds}
    changed = sum(byid[k, "selected"]["key"] != byid[k, "reversed"]["key"] for k in gold)
    report = {"split": split, "different_on_reverse": changed, "summary": result, "rows": preds}
    replay_path(out / f"scores-{split}.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8"
    )
    print(split, "order changes", changed)
    for arm, info in result.items():
        print(
            arm,
            *[
                f"{k}={info[k]}"
                for k in (
                    "strict",
                    "clause_complete",
                    "gap_refusal",
                    "wrong_refusal",
                    "avg_input",
                    "avg_chars",
                )
                if k in info
            ],
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("task", choices=["predict", "grade"])
    parser.add_argument("--split", choices=["reserve", "dev"], default="reserve")
    parser.add_argument("--root", type=Path, default=REPLAYS, help="Read-only model inputs")
    parser.add_argument(
        "--out", type=Path, help="Predict then grade in eval/.tmp/policy-answers by default"
    )
    args = parser.parse_args()
    out = replay_output(args.out, "policy-answers")
    (predict if args.task == "predict" else grade)(args.root, out, args.split)


if __name__ == "__main__":
    main()
