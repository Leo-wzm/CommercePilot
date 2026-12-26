"""Compare evidence sufficiency with two specialist instructions and two label orders.

Run in an offline CPU container. No weights or model providers are required
for replay. Input holds one question and one context, never the answer key.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import time
from pathlib import Path
from statistics import mean
from typing import Any

from eval.answers import choice_judge, scope_judge
from eval.answers.evidence_answers import rows
from eval.models.local_model_study import ModelProbe, sha

INSTRUCTIONS = {
    "relevant": "Given a retail support question, retrieve relevant policies that can address the question.",
    "sufficient": "Do the policies explicitly support answering every part of the question, including exceptions, dates, scope and numbers? Related text alone is insufficient.",
    "coverage": "条款必须能回答网购顾客的所有问题。只涉及相似事实、没有明确规定所问例外或场次、混用不同商品规则时都不能通过。",
}


class SmallProbe(ModelProbe):
    def __init__(self, path: Path, bs: int, *, specialist: bool):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        if os.getenv("HF_HUB_OFFLINE") != "1" or not path.is_dir():
            raise RuntimeError("Run with offline assets only")
        self.batch = bs
        self.torch = torch
        self.meta = {
            "model": "Qwen3-Reranker-0.6B" if specialist else "Qwen3-4B-Instruct-2507",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": "bfloat16",
            "batch_size": bs,
            "decode": "greedy",
            "manifest": {
                f.name: sha(f)
                for f in sorted(path.glob("*.json"))
                if "config" in f.name or "index" in f.name
            },
        }
        self.tokenizer = AutoTokenizer.from_pretrained(
            str(path), local_files_only=True, trust_remote_code=False
        )
        self.tokenizer.padding_side = "left"
        self.model = AutoModelForCausalLM.from_pretrained(
            str(path),
            local_files_only=True,
            trust_remote_code=False,
            use_safetensors=True,
            dtype=torch.bfloat16,
        ).eval()
        if self.model.config.hidden_size != (1024 if specialist else 2560):
            raise ValueError("unexpected weights")
        print(self.meta["model"], "ready", flush=True)


def as_query(query: str, passage: str, instruction: str) -> str:
    return (
        "<|im_start|>system\nJudge whether the Document meets the requirements based on the Query and the Instruct provided. "
        'Note that the answer can only be "yes" or "no".<|im_end|>\n<|im_start|>user\n'
        f"<Instruct>: {instruction}\n<Query>: {query}\n<Document>: {passage}"
        "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )


def rank(probe: SmallProbe, records: list[dict], tasks: dict[str, str]) -> dict[str, Any]:
    jobs = []
    result = []
    tok = probe.tokenizer
    yn = [tok.convert_tokens_to_ids(label) for label in ("yes", "no")]
    for r in records:
        for arm, instruction in tasks.items():
            full = as_query(r["answer"], r["passage"], instruction)
            n = len(tok.encode(full, add_special_tokens=False))
            if n > 3072:
                raise ValueError("input limit")
            row = {k: v for k, v in r.items() if k not in {"answer", "passage"}}
            row.update(arm=arm, tokens=n, prompt_hash=hashlib.sha256(full.encode()).hexdigest())
            jobs.append((n, full, row))
            result.append(row)
    jobs.sort(key=lambda x: x[0])
    tick = time.perf_counter()
    for lo in range(0, len(jobs), probe.batch):
        batch = jobs[lo : lo + probe.batch]
        enc = tok(
            [x[1] for x in batch], return_tensors="pt", padding=True, add_special_tokens=False
        )
        with probe.torch.inference_mode():
            scores = (
                probe.model(**enc, use_cache=False, logits_to_keep=1)
                .logits[:, 0, yn]
                .float()
                .tolist()
            )
        for (_, _, out), pair in zip(batch, scores, strict=True):
            out["margin"] = round(pair[0] - pair[1], 6)
        if lo % (8 * probe.batch) == 0:
            print(lo + len(batch), "/", len(jobs), round(time.perf_counter() - tick, 1), flush=True)
    return {
        "rows": result,
        "elapsed": round(time.perf_counter() - tick, 2),
        "mean_tokens": mean(r["tokens"] for r in result),
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    p.add_argument("--task", choices=["specialist", "control", "rank"], required=True)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--bs", type=int, default=6)
    args = p.parse_args()
    records = rows(args.input)
    if not records or not all(
        set(r) <= {"id", "split", "answer", "passage", "chunk_id"} for r in records
    ):
        raise ValueError("unexpected input fields")
    probe = SmallProbe(args.model, args.bs, specialist=args.task != "control")
    if args.task == "control":
        result = choice_judge.score_statements(
            probe, records, args.bs, prompt_fn=scope_judge.prompt
        )
    else:
        instructions = (
            INSTRUCTIONS if args.task == "specialist" else {"relevant": INSTRUCTIONS["relevant"]}
        )
        result = rank(probe, records, instructions)
    result.update(input_sha=sha(args.input), model=probe.meta)
    args.output.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", "utf8")
    print(len(result["rows"]), result["elapsed"], flush=True)


if __name__ == "__main__":
    main()
