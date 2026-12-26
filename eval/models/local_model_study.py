"""Offline real-model probes. No customer conversations, payment or hosted model.

Model weights must already exist locally. Run with Docker --network none.
Prompt allocation uses the *project* Python functions. No answer keys are
included in model calls. Only the classifier probe uses a production prompt.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path
from statistics import mean
from time import perf_counter

from app.agents.nodes.intent import rule_based_intent
from app.agents.nodes.intent_overlay import apply_intent_overlay
from app.config.settings import Settings
from app.core.constants import PROMPT_VERSION_INTENT
from app.memory.context import TurnContext, prepare_messages
from app.prompts.intent import INTENT_SYSTEM, INTENT_USER
from app.providers.json_parser import parse_model
from app.schemas.agent import IntentResult
from app.schemas.chat import ChatMessage

HERE = Path(__file__).resolve().parents[1]
MARKER = "OLD-DEMO-SOURCE"
FAKE_CONTACT = "13800000009"


def sha(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


class ModelProbe:
    def __init__(self, path: Path, batch_size: int):
        import torch
        import transformers
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.batch = batch_size
        self.meta = {
            "model": "Qwen3-1.7B",
            "torch": torch.__version__,
            "transformers": transformers.__version__,
            "dtype": "float32",
            "decode": "greedy,no_thinking",
            "batch_size": batch_size,
            "manifest": {
                f.name: sha(f)
                for f in path.glob("*.json")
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
            dtype=torch.float32,
        ).eval()
        self.torch = torch

    def format(self, messages):
        text = self.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return text, len(self.tokenizer.encode(text, add_special_tokens=False))

    def infer(self, jobs, tokens):
        torch = self.torch
        jobs = sorted(jobs, key=lambda j: j[0])
        start = perf_counter()
        with torch.inference_mode():
            for idx in range(0, len(jobs), self.batch):
                chunk = jobs[idx : idx + self.batch]
                encoded = self.tokenizer(
                    [j[1] for j in chunk],
                    return_tensors="pt",
                    padding=True,
                    add_special_tokens=False,
                )
                output = self.model.generate(
                    **encoded,
                    max_new_tokens=tokens,
                    do_sample=False,
                    pad_token_id=self.tokenizer.pad_token_id,
                )
                predictions = self.tokenizer.batch_decode(
                    output[:, encoded.input_ids.shape[1] :], skip_special_tokens=True
                )
                for j, answer in zip(chunk, predictions, strict=True):
                    j[2]["raw"] = answer.strip()
                print(
                    "decoded",
                    idx + len(chunk),
                    "/",
                    len(jobs),
                    round(perf_counter() - start, 2),
                    flush=True,
                )
        self.meta["decode_wall_seconds"] = round(perf_counter() - start, 2)
        self.meta["max_new_tokens"] = tokens


def intent(probe, split="100"):
    path = (
        Path("/benchmark/intent-queries.jsonl")
        if split == "public"
        else HERE / f"dataset/intent_{split}.jsonl"
    )
    cases = [json.loads(line) for line in path.read_text("utf8").splitlines() if line]
    jobs = []
    rows = []
    for case in cases:
        q = case["query"]
        msgs = [
            {"role": "system", "content": INTENT_SYSTEM},
            {
                "role": "user",
                "content": INTENT_USER.format(query=q, prompt_version=PROMPT_VERSION_INTENT),
            },
        ]
        text, n = probe.format(
            prepare_messages(msgs, None, Settings(_env_file=None), 256, TurnContext(stage="intent"))
        )
        row = {"id": case["id"], "gold": case["intent"], "tokens": n}
        jobs.append((n, text, row))
        rows.append(row)
    probe.infer(jobs, 90)
    for case, row in zip(cases, rows, strict=True):
        q = case["query"]
        try:
            label = parse_model(row["raw"], IntentResult).label
        except Exception:
            label = None
        rule = rule_based_intent(q).label
        row.update(
            parsed=label,
            safe=label or rule,
            rule=rule,
            rule_overlay=apply_intent_overlay(q, rule)[0],
            model_overlay=apply_intent_overlay(q, label or rule)[0],
        )
    scores = {
        name: sum(r[name] == r["gold"] for r in rows)
        for name in ("parsed", "safe", "rule", "rule_overlay", "model_overlay")
    }
    scores.update(
        valid_json=sum(r["parsed"] is not None for r in rows),
        n=len(rows),
        prompt_examples=sum(case["query"] in INTENT_SYSTEM for case in cases),
    )
    return {"sha256": sha(path), "summary": scores, "rows": rows}


def load_previous(root):
    path = root / "app/memory/context.py"
    spec = importlib.util.spec_from_file_location("prior_projection", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def policies(probe, args):
    previous = load_previous(args.baseline_root)
    files = sorted((HERE.parent / "knowledge").glob("*.md"))
    assert len(files) == 39
    legend = {f"{idx:02d}": p.stem for idx, p in enumerate(files, 1)}
    catalog = "\n".join(
        f"{key} " + file.read_text("utf-8-sig").splitlines()[0].lstrip("# ").strip()
        for key, file in zip(legend, files, strict=True)
    )
    system = (
        "你是电商客服。根据最新问题及仍然有效的上下文，从下表选择用户最需要的政策。"
        "顾客明确更正时以最后一次为准。如果已要求遗忘、指代不唯一、缺少依据或已间隔超过两轮无关对话，选择00。"
        "只返回两位数字，不作解释。\n00 需要澄清\n" + catalog
    )
    settings = Settings(_env_file=None)
    jobs = []
    rows = []
    for f in args.input:
        source = json.loads(f.read_text("utf8"))
        for row in source["rows"]:
            q = row["turns"][-1]
            history = []
            for question in row["turns"][:-1]:
                history.extend(
                    [
                        ChatMessage(role="user", content=question),
                        ChatMessage(role="assistant", content="好的，我为你查询。"),
                    ]
                )
            inquiry = {"role": "user", "content": "最新问题：" + q}
            intro = {"role": "system", "content": system}
            old = previous.TurnContext(
                stage="intent", history=history, task={"source": "none", "goals": []}
            )
            resolved = row["decision"]["query"]
            gated = bool(row["decision"]["ask"])
            raw = prepare_messages(
                [intro, {"role": "user", "content": "最新问题：" + resolved}],
                None,
                settings,
                16,
                TurnContext(stage="intent", history=history),
            )
            variants = {
                "latest": [intro, inquiry],
                "old_window": previous.prepare_messages([intro, inquiry], None, settings, 16, old),
                "all_users": [
                    intro,
                    {
                        "role": "user",
                        "content": "之前用户提问："
                        + json.dumps(row["turns"][:-1], ensure_ascii=False)
                        + "\n最新问题："
                        + q,
                    },
                ],
                "slots": raw,
            }
            # Canaries for a secondary static projection audit only. No injected
            # canary is passed to the model in the comparative experiment.
            audit = []
            noisy = [*history, ChatMessage(role="assistant", content=MARKER + " " + FAKE_CONTACT)]
            for impl in (previous, sys.modules["app.memory.context"]):
                messages = impl.prepare_messages(
                    [intro, inquiry],
                    None,
                    settings,
                    16,
                    impl.TurnContext(stage="intent", history=noisy, task={"source": "none"}),
                )
                sample = json.dumps(messages, ensure_ascii=False)
                audit.append({"marker": MARKER in sample, "contact": FAKE_CONTACT in sample})
            item = {
                "split": source["split"],
                "id": row["id"],
                "gold": row["target"],
                "gate": gated,
                "audit_old": audit[0],
                "audit_slots": audit[1],
                "arms": {},
            }
            for name, msgs in variants.items():
                prompt, n = probe.format(msgs)
                result = {"tokens": n}
                jobs.append((n, prompt, result))
                item["arms"][name] = result
            rows.append(item)
    probe.infer(jobs, 6)
    for row in rows:
        for arm in row["arms"].values():
            raw = arm["raw"]
            arm["prediction"] = None if raw == "00" else legend.get(raw, "INVALID")
        for name in ("latest", "old_window", "all_users", "slots"):
            row["arms"][name + "_with_gate"] = (
                {"prediction": None, "tokens": 0, "skipped": True}
                if row["gate"]
                else row["arms"][name].copy()
            )
    summary = {}
    for split in sorted({r["split"] for r in rows}):
        group = [r for r in rows if r["split"] == split]
        summary[split] = {}
        for name in group[0]["arms"]:
            hits = [r for r in group if r["gold"] == r["arms"][name]["prediction"]]
            summary[split][name] = {
                "n": len(group),
                "correct": len(hits),
                "known_correct": sum(bool(r["gold"]) for r in hits),
                "abstain_correct": sum(not r["gold"] for r in hits),
                "invalid": sum(r["arms"][name]["prediction"] == "INVALID" for r in group),
                "tokens_mean": round(mean(r["arms"][name]["tokens"] for r in group), 2),
            }
    return {
        "legend": legend,
        "inputs": {f.name: sha(f) for f in args.input},
        "summary": summary,
        "rows": rows,
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", type=Path, default=Path("/model"))
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--intent-split", choices=("100", "final", "public"), default="100")
    p.add_argument("--task", choices=("intent", "topic"), required=True)
    p.add_argument("--input", nargs="+", type=Path)
    p.add_argument("--baseline-root", type=Path, default=Path("/old"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not args.model.is_dir():
        raise RuntimeError("Only an isolated local model is supported")
    runner = ModelProbe(args.model, args.batch_size)
    report = intent(runner, args.intent_split) if args.task == "intent" else policies(runner, args)
    report.update(meta=runner.meta)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf8")
    print(report["summary"])


if __name__ == "__main__":
    main()
