"""Real local Qwen tool selection + paired prefill latency on synthetic requests.

Feed the whole request once, then compare the logits with reuse of blocks
from an earlier request. Stop cacheability at the first user message even
when values match. No provider endpoint is used and no action is dispatched.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import os
import re
import statistics
from itertools import combinations
from pathlib import Path
from time import perf_counter

from app.agents.tool_instructions import advise
from eval.models.local_model_study import ModelProbe

LAYOUTS = ("baseline", "current", "skill_after_tools")


def grade(answer, row, layout):
    matches = re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", answer, re.S)
    if not matches:
        voluntary = bool(answer.strip()) and not re.search(r"tool_call|[{}]", answer)
        return {
            "names": [],
            "status": "stop" if voluntary else "invalid",
            "ok": bool(row["allow_stop"] and voluntary),
        }
    if len(matches) != 1:
        return {"names": [], "status": "multiple", "ok": False}
    try:
        call = json.loads(matches[0])
        name = call["name"]
        args = call["arguments"]
        if not isinstance(args, dict) or not isinstance(name, str):
            raise ValueError
    except (KeyError, ValueError, TypeError):
        return {"names": [], "status": "invalid", "ok": False}
    by_name = {t["function"]["name"]: t["function"] for t in row["variants"][layout]["tools"]}
    allowed = name in by_name
    schema = by_name[name]["parameters"] if allowed else {}
    props = schema.get("properties", {})
    complete = all(k in args and args[k] not in ("", None) for k in schema.get("required", ()))
    aligned = all(
        (k not in props and k not in args) or args.get(k) == v for k, v in row["arguments"].items()
    )
    status = (
        "not_disclosed"
        if not allowed
        else "wrong_tool"
        if name not in row["eligible_first"]
        else "unexpected_fields"
        if set(args) - props.keys()
        else "missing"
        if not complete
        else "object"
        if not aligned
        else "matched"
    )
    return {"names": [name], "status": status, "ok": status == "matched"}


def template(tokenizer, row, layout):
    variant = row["variants"][layout]
    text = tokenizer.apply_chat_template(
        variant["messages"],
        tools=variant["tools"],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )
    boundary = text.index("<|im_start|>user")
    ids = tokenizer.encode(text, add_special_tokens=False)
    static = tokenizer.encode(text[:boundary], add_special_tokens=False)
    while static and static != ids[: len(static)]:
        static.pop()
    assert static and len(static) < len(ids)
    return text, ids, static


def with_guidance(rows):
    result = copy.deepcopy(rows)
    for row in result:
        variants = row["variants"]
        for old, new in (("current", "guided"), ("skill_after_tools", "guided_late")):
            variant = copy.deepcopy(variants[old])
            rules = variant["messages"][int(old == "skill_after_tools")]
            assert rules["role"] == "system"
            names = {x["function"]["name"] for x in variant["tools"]}
            before, sep, step = rules["content"].partition("本轮步骤：")
            assert sep
            rules["content"] = before + sep + advise(row["skill"], names, step)
            variants[new] = variant
    return result


def tool_calls(probe, rows, layouts=LAYOUTS):
    output = []
    jobs = []
    for source in rows:
        item = {
            k: source[k]
            for k in ("id", "score", "skill", "eligible_first", "arguments", "allow_stop")
        }
        item["arms"] = {}
        for layout in layouts:
            text, ids, static = template(probe.tokenizer, source, layout)
            entry = {"length": len(ids), "eligible_prefix": len(static)}
            jobs.append((len(ids), text, entry))
            item["arms"][layout] = entry
        output.append(item)
    # Only deduplicate byte-identical requests. Preserve the number of
    # logical calls in the report while measuring actual physical work.
    unique = {}
    if "guided" in layouts:
        for length, text, entry in jobs:
            unique.setdefault(text, (length, text, entry))
        probe.infer(list(unique.values()), 96)
        for _, text, entry in jobs:
            entry["raw"] = unique[text][2]["raw"]
    else:
        probe.infer(jobs, 96)
    for row, source in zip(output, rows, strict=True):
        for layout, entry in row["arms"].items():
            entry.update(grade(entry["raw"], source, layout))
    summary = {}
    for name, group in [
        ("all", output),
        ("required", [r for r in output if r["score"] == "required"]),
        ("ambiguous", [r for r in output if r["score"] == "ambiguous"]),
        ("original_negative_script", [r for r in output if r["score"] == "exclude"]),
    ]:
        summary[name] = {
            arm: {
                "ok": sum(r["arms"][arm]["ok"] for r in group),
                "n": len(group),
                "tokens": sum(r["arms"][arm]["length"] for r in group),
            }
            for arm in layouts
        }
    return {
        "rows": output,
        "summary": summary,
        "logical": len(jobs),
        "inferences": len(unique) or len(jobs),
    }


def prefix_pair(a, b, block):
    n = 0
    for left, right in zip(a, b, strict=False):
        if left != right:
            break
        n += 1
    return n // block * block


def choose_pairs(rows, per_group):
    # Deterministic stratification without using the model's quality or timing.
    by_id = {r["id"]: r for r in rows if r["skill"]}
    chosen = []
    for same in (True, False):
        pairs = [
            (a, b)
            for a, b in combinations(sorted(by_id), 2)
            if (by_id[a]["skill"] == by_id[b]["skill"]) == same
        ]
        pairs.sort(key=lambda p: hashlib.sha256(("kv-v1" + str(p)).encode()).digest())
        for a, b in pairs[:per_group]:
            chosen.append((by_id[a], by_id[b], "same" if same else "cross"))
    return chosen


def times(probe, rows, block=64, per_group=5, rounds=3):
    torch = probe.torch
    model = probe.model

    def forward(ids, cache=None):
        return model(input_ids=ids, use_cache=True, past_key_values=cache, logits_to_keep=1)

    results = []
    pairs = choose_pairs(rows, per_group)
    with torch.inference_mode():
        for _ in range(2):
            forward(torch.tensor([template(probe.tokenizer, rows[0], "current")[1]]))
        for index, (a, b, group) in enumerate(pairs):
            for layout in LAYOUTS[index % 3 :] + LAYOUTS[: index % 3]:
                _, _, key = template(probe.tokenizer, a, layout)
                _, full, requested = template(probe.tokenizer, b, layout)
                clip = prefix_pair(key, requested, block)
                assert clip < len(full) and key[:clip] == full[:clip]
                prompt = torch.tensor([full])
                t0 = perf_counter()
                source = forward(prompt[:, :clip]).past_key_values if clip else None
                prep = perf_counter() - t0
                memory = 0
                if source is not None:
                    memory = sum(
                        t.numel() * t.element_size()
                        for layer in source.layers
                        for t in (layer.keys, layer.values)
                    )
                for trial in range(rounds):
                    logs = {}
                    ends = {}
                    for arm in ("full", "reuse") if (index + trial) % 2 else ("reuse", "full"):
                        start = perf_counter()
                        cold = arm == "full"
                        cache = None if cold else copy.deepcopy(source)
                        after_copy = perf_counter()
                        out = forward(prompt if cold else prompt[:, clip:], cache)
                        logit = out.logits[0, -1].clone()
                        finish = perf_counter()
                        logs[arm] = {
                            key: round(1000 * v, 4)
                            for key, v in {
                                "ms": finish - start,
                                "clone_ms": after_copy - start,
                                "forward_ms": finish - after_copy,
                            }.items()
                        }
                        ends[arm] = logit
                        del out, cache
                    results.append(
                        {
                            "from": a["id"],
                            "to": b["id"],
                            "group": group,
                            "layout": layout,
                            "repeat": trial,
                            "tokens": len(full),
                            "shared": clip,
                            "allocated_bytes": memory,
                            "initial_fill_ms": round(1000 * prep, 2),
                            "max_logit_delta": float((ends["full"] - ends["reuse"]).abs().max()),
                            "same_next_token": bool(
                                ends["full"].argmax() == ends["reuse"].argmax()
                            ),
                            **logs,
                        }
                    )
                del source
                print(index + 1, len(pairs), layout, clip, flush=True)
    summary = {}
    for group in ("same", "cross", "all"):
        summary[group] = {}
        for layout in LAYOUTS:
            subset = [
                r
                for r in results
                if r["layout"] == layout and (group == "all" or group == r["group"])
            ]

            def avg(xs):
                return round(statistics.mean(xs), 2)

            summary[group][layout] = {
                "n": len(subset),
                "same_next_token": sum(r["same_next_token"] for r in subset),
                "shared": avg(r["shared"] for r in subset),
                "tokens": avg(r["tokens"] for r in subset),
                "full_ms": avg(r["full"]["ms"] for r in subset),
                "reuse_ms": avg(r["reuse"]["ms"] for r in subset),
                "precompute_ms": avg(r["initial_fill_ms"] for r in subset),
                "clone_ms": avg(r["reuse"]["clone_ms"] for r in subset),
                "cache_mib": avg(r["allocated_bytes"] / (2**20) for r in subset),
                "speedup": round(
                    sum(r["full"]["ms"] for r in subset) / sum(r["reuse"]["ms"] for r in subset), 3
                ),
            }
    return {
        "rows": results,
        "summary": summary,
        "timing": "single CPU prefill, includes copy and forward, excludes tokenizer, generation and one-time precompute",
        "block": block,
        "pairs_per_group": per_group,
        "rounds": rounds,
    }


def main():
    cli = argparse.ArgumentParser()
    cli.add_argument("--input", type=Path, default=Path("/benchmark/kv-requests.json"))
    cli.add_argument("--model", type=Path, default=Path("/model"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument(
        "--task", choices=["prefill", "selection", "guidance", "contrast"], required=True
    )
    cli.add_argument("--pairs", type=int, default=5)
    cli.add_argument("--rounds", type=int, default=3)
    cli.add_argument("--batch-size", type=int, default=4)
    args = cli.parse_args()
    if os.environ.get("HF_HUB_OFFLINE") != "1" or not args.model.is_dir():
        raise RuntimeError("Local offline weights required")
    data = json.loads(args.input.read_text("utf-8"))
    assert data["synthetic"] is True and len(data["rows"]) in (32, 45)
    assert len({r["id"] for r in data["rows"]}) == len(data["rows"])
    probe = ModelProbe(args.model, args.batch_size)
    if args.task == "selection":
        report = tool_calls(probe, data["rows"])
    elif args.task in {"guidance", "contrast"}:
        layouts = ("guided", "guided_late")
        if args.task == "contrast":
            layouts = LAYOUTS + layouts
        report = tool_calls(probe, with_guidance(data["rows"]), layouts)
    else:
        report = times(probe, data["rows"], per_group=args.pairs, rounds=args.rounds)
    report.update(meta=probe.meta, source=hashlib.sha256(args.input.read_bytes()).hexdigest())
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf-8")
    print(report["summary"])


if __name__ == "__main__":
    main()
