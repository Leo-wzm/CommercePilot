"""Matched topic routing: latest, recent window, all customer turns, and resolved focus."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

from app.config.settings import Settings
from app.memory.context import TurnContext, mask_contact, prepare_messages
from app.providers.deepseek import DeepSeekProvider
from app.repositories.db import create_engine, create_session_factory, init_schema
from app.schemas.chat import ChatMessage
from eval.acceptance.meter import case
from eval.knowledge.context_study import questions, variants
from eval.models.provider_study import PRIVATE

SIZES = {"dev": 42, "challenge": 36, "final": 60}
LAYOUTS = ("latest", "window4", "all_users", "slots")
ROOT = Path(__file__).resolve().parents[2]


def menus() -> tuple[dict[str, str], dict]:
    docs = sorted((ROOT / "knowledge").glob("*.md"))
    if len(docs) != 39:
        raise ValueError("Missing policy documents")
    legend = {f"{i:02d}": p.stem for i, p in enumerate(docs, 1)}
    catalog = "\n".join(
        n + " " + p.read_text("utf-8-sig").splitlines()[0].lstrip("# ").strip()
        for n, p in zip(legend, docs, strict=True)
    )
    system = (
        "你是电商客服。根据最新问题及仍然有效的上下文，从下表选择用户最需要的政策。"
        "顾客明确更正时以最后一次为准。如果已要求遗忘、指代不唯一、缺少依据或已间隔超过两轮无关对话，选择00。"
        "只返回两位数字，不作解释。\n00 需要澄清\n" + catalog
    )
    return legend, {"role": "system", "content": system}


def projections(turns: list[str], query: str, system: dict, cfg: Settings) -> dict:
    history = [
        item
        for q in turns[:-1]
        for item in (
            ChatMessage(role="user", content=q),
            ChatMessage(role="assistant", content="好的，我为你查询。"),
        )
    ]
    inquiry = {"role": "user", "content": "最新问题：" + turns[-1]}
    # Match the previous intent-stage four-message view, without importing an old checkout.
    window: dict = {
        "task": {"goals": []},
        "recent_messages": [m.model_dump(exclude_none=True) for m in history[-4:]],
        "knowledge_version": None,
    }
    message = (
        "会话背景（仅供理解指代，历史政策和业务状态不作为当前证据，也不代表操作授权）：\n"
        + json.dumps(window, ensure_ascii=False)
    )
    slots = prepare_messages(
        [system, {"role": "user", "content": "最新问题：" + query}],
        None,
        cfg,
        16,
        TurnContext(stage="intent", history=history),
    )
    return {
        "latest": [system, inquiry],
        "window4": [system, {"role": "user", "content": message}, inquiry],
        "all_users": [
            system,
            {
                "role": "user",
                "content": "之前用户提问："
                + json.dumps(turns[:-1], ensure_ascii=False)
                + "\n"
                + inquiry["content"],
            },
        ],
        "slots": slots,
    }


async def projected(cfg: Settings, system: dict, legend: dict) -> list[dict]:
    engine = create_engine(cfg.model_copy(update={"database_url": "sqlite+aiosqlite:///:memory:"}))
    inputs = []
    try:
        await init_schema(engine)
        async with create_session_factory(engine)() as db:
            for split, n in SIZES.items():
                samples, digest = questions(split)
                stamp = json.loads(
                    (ROOT / f"eval/reports/persistent/topic-{split}05.json").read_bytes()
                )
                if len(samples) != n or digest != stamp["sha256"]:
                    raise ValueError("Unexpected topic set")
                for row in samples:
                    turns = [mask_contact(q) for q in row["turns"]]
                    _, decisions = await variants(db, turns, cfg)
                    decision = decisions["idle2"]
                    views = projections(turns, decision["query"], system, cfg)
                    if row["target"] not in (*legend.values(), None) or PRIVATE.search(
                        json.dumps(views, ensure_ascii=False)
                    ):
                        raise ValueError("Invalid topic or unsafe input projection")
                    inputs.append(
                        dict(
                            id=row["id"],
                            split=split,
                            gold=row["target"],
                            gate=bool(decision["ask"]),
                            redacted=turns != row["turns"],
                            views=views,
                        )
                    )
    finally:
        await engine.dispose()
    return inputs


def summarize(rows: list[dict]) -> dict:
    result = {}
    for name in LAYOUTS:
        for gate in (False, True):
            vals = [r["arms"][name] for r in rows]
            pred = [
                None if gate and r["gate"] else v["prediction"]
                for r, v in zip(rows, vals, strict=True)
            ]
            result[name + ("_with_gate" if gate else "")] = dict(
                correct=sum(r["gold"] == v for r, v in zip(rows, pred, strict=True)),
                n=len(rows),
                invalid=pred.count("INVALID"),
                calls=sum(not (gate and r["gate"]) for r in rows),
                prompt_tokens=sum(
                    v["tokens"] for r, v in zip(rows, vals, strict=True) if not (gate and r["gate"])
                ),
            )
    return result


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    legend, system = menus()
    rows = await projected(cfg, system, legend)

    async def one(row: dict):
        answers = {}
        for name, view in row.pop("views").items():
            with case("context", f"{row['split']}-{row['id']}-{name}"):
                response = await provider.generate(view, max_tokens=16, temperature=0)
            code = response.content.strip()
            answers[name] = dict(
                prediction=None if code == "00" else legend.get(code, "INVALID"),
                tokens=response.usage.prompt_tokens,
            )
        row["arms"] = answers

    async with asyncio.TaskGroup() as tg:
        for row in rows:
            tg.create_task(one(row))
    return dict(
        rows=rows,
        summary=summarize(rows),
        splits={k: summarize([r for r in rows if r["split"] == k]) for k in SIZES},
    )
