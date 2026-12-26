"""Offline textual-entailment control on frozen policy answers, without a chat API.

The scorer sees a passage and a proposed answer only. No question keys, gold
answers, explanation fields, filenames, citation IDs or uncited paragraphs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import statistics
import time
from pathlib import Path
from typing import Any

from app.schemas.retrieval import RetrievedChunk
from eval.answers.claim_transfer import documents, load_pairs
from eval.answers.policy_facts import cases, catalog

Row = dict[str, Any]


def examples(split: str):
    if split == "reserve":
        from eval.answers.claim_reserve import examples as heldout

        yield from heldout()
    elif split in {"transfer", "alignment"}:
        for item in load_pairs(split == "alignment"):
            for side in ("good", "bad"):
                yield (
                    item["id"] + "-" + side,
                    item[side]["answer"],
                    list(documents(item, side).values()),
                    side == "good",
                )
    else:
        bank, _ = catalog()
        for replay in cases(split, bank):
            cited = [c for c in replay.chunks if c.chunk_id in replay.citation_chunk_ids]
            yield replay.id, replay.answer, cited, replay.supported


def contexts(answer: str, chunks: list[RetrievedChunk]) -> dict[str, list[tuple[str, str]]]:
    if not chunks:
        raise ValueError("no attributable passage")
    passages = list(dict.fromkeys(c.content for c in chunks))
    joined = "\n".join(passages)
    return {
        "whole": [(joined, answer)],
        "with_heading": [("\n".join(c.index_text for c in chunks), answer)],
        "sentences": [(joined, s) for s in re.split(r"[。！？;\n；]+", answer) if s.strip()],
        "chunk": [(p, answer) for p in passages],
    }


def short_hash(p: Path) -> str:
    with p.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


class NLI:
    def __init__(self, model: Path):
        import torch
        import transformers
        from transformers import AutoModelForSequenceClassification, AutoTokenizer

        self.torch = torch
        params = {"local_files_only": True, "trust_remote_code": False}
        self.tokenizer = AutoTokenizer.from_pretrained(str(model), **params)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            str(model), **params, use_safetensors=True, dtype=torch.float32
        ).eval()
        self.by_name = self.model.config.label2id
        assert set(self.by_name) == {"entailment", "neutral", "contradiction"}
        self.meta = {
            "repo": "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7",
            "revision": (model / "revision.txt").read_text().strip()
            if (model / "revision.txt").exists()
            else None,
            "files": {
                file.name: short_hash(file)
                for file in model.iterdir()
                if file.suffix in {".json", ".safetensors"}
            },
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "threads": torch.get_num_threads(),
        }

    def score(self, rows: list[tuple[str, str]]) -> list[Row]:
        tensors = self.tokenizer(
            [a for a, b in rows],
            [b for a, b in rows],
            return_tensors="pt",
            padding=True,
            truncation=False,
        )
        if tensors.input_ids.shape[1] > 512:
            raise ValueError("Need a narrower evidence window; truncation would bias results")
        with self.torch.inference_mode():
            scores = self.model(**tensors).logits.softmax(-1).tolist()
        return [
            {**{name: round(vec[j], 7) for name, j in self.by_name.items()}, "length": length}
            for vec, length in zip(scores, tensors.attention_mask.sum(-1).tolist(), strict=True)
        ]


def reduce(scores: list[Row], view: str) -> Row:
    # An answer competing across chunks may be grounded in just one.
    # A multi-sentence answer must pass for every constituent sentence.
    return (max if view == "chunk" else min)(scores, key=lambda r: r["entailment"])


def probe(args):
    model = NLI(args.model)
    jobs = {}
    cases = []
    inputs = list(examples(args.split))
    for key, answer, chunks, good in inputs:
        choices = contexts(answer, chunks)
        for pairs in choices.values():
            for pair in pairs:
                jobs.setdefault(pair, {})
        cases.append((key, choices, good))
    if not jobs or len(set(r[0] for r in cases)) != len(cases):
        raise ValueError("invalid frozen examples")
    unique = sorted(jobs, key=lambda pair: len(pair[0]) + len(pair[1]))
    model.score(unique[: args.batch])
    timings = []
    for start in range(0, len(unique), args.batch):
        batch = unique[start : start + args.batch]
        tick = time.perf_counter()
        values = model.score(batch)
        timings.append(1000 * (time.perf_counter() - tick))
        for item, score in zip(batch, values, strict=True):
            jobs[item].update(score)
    audit = []
    for pair in unique[:: max(1, len(unique) // 18)][:18]:
        tick = time.perf_counter()
        again = model.score([pair])[0]
        cost = 1000 * (time.perf_counter() - tick)
        audit.append(
            {
                "delta": round(abs(again["entailment"] - jobs[pair]["entailment"]), 7),
                "ms": round(cost, 3),
            }
        )
    rows = [
        {
            "id": key,
            "supported": good,
            "views": {
                view: {**reduce([jobs[p] for p in pairs], view), "calls": len(pairs)}
                for view, pairs in choices.items()
            },
        }
        for key, choices, good in cases
    ]
    summaries = {}
    for view in rows[0]["views"]:
        summaries[view] = {}
        for label, field, thr in [
            ("argmax", "argmax", 0),
            ("contradiction", "contradiction", 0.5),
            ("conservative", "contradiction", 0.85),
            ("require_support", "entailment", 0.5),
        ]:

            def passes(v, field=field, thr=thr):
                if field == "argmax":
                    return v["entailment"] >= max(v["neutral"], v["contradiction"])
                return v[field] < thr if field == "contradiction" else v[field] >= thr

            decisions = [passes(r["views"][view]) for r in rows]
            summaries[view][label] = {
                "blocked_wrong": sum(
                    not ok and not r["supported"] for ok, r in zip(decisions, rows, strict=True)
                ),
                "blocked_true": sum(
                    not ok and r["supported"] for ok, r in zip(decisions, rows, strict=True)
                ),
                "pairs": sum(
                    a and not b for a, b in zip(decisions[::2], decisions[1::2], strict=True)
                ),
            }
    assert all(r["supported"] == (i % 2 == 0) for i, r in enumerate(rows))
    print(args.split, len(rows), len(unique), summaries["whole"])
    return {
        "split": args.split,
        "methods": "whole, heading, sentence minimum, single chunk maximum",
        "model": model.meta,
        "cases": len(inputs),
        "unique_pairs": len(unique),
        "batch_size": args.batch,
        "wall_inference_ms": round(sum(timings), 3),
        "single_median_ms": statistics.median(x["ms"] for x in audit),
        "audit": audit,
        "summary": summaries,
        "rows": rows,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=Path, default=Path("/model"))
    parser.add_argument(
        "--split",
        choices=["dev", "holdout", "challenge", "transfer", "alignment", "reserve"],
        required=True,
    )
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if os.getenv("HF_HUB_OFFLINE") != "1" or not args.model.is_dir() or args.batch < 1:
        parser.error("Run offline from a local, pinned model directory.")
    results = probe(args)
    args.output.write_text(
        json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
    )


if __name__ == "__main__":
    main()
