"""HTTP-independent end-to-end conversation checks using the real ChatService."""

from __future__ import annotations

import time
from pathlib import Path

from app.config.settings import Settings
from app.providers.deepseek import DeepSeekProvider
from app.schemas.chat import ChatRequest
from eval.acceptance.commerce import fixture
from eval.acceptance.meter import case, receipts
from eval.runner import E2E_PATH, _keyword_hit, load_jsonl


async def run(provider: DeepSeekProvider, cfg: Settings, out: Path) -> dict:
    inputs = load_jsonl(E2E_PATH)
    if len(inputs) != 16:
        raise ValueError("Unexpected E2E set")
    rows = []
    async with fixture(provider, cfg, out, aftersale=False) as (app, _):
        for row in inputs:
            q = row["query"]
            with case("e2e", row["id"]):
                started = time.monotonic()
                answer = await app.chat_service.chat(
                    ChatRequest(message=q, user_id=row.get("user_id") or "u_demo"),
                    trace_id=f"eval_{row['id']}",
                )
                duration = round(1000 * (time.monotonic() - started), 1)
                attempts = receipts()
            labels = row.get("expect_keywords") or []
            rows.append(
                dict(
                    id=row["id"],
                    intent=answer.intent.value if answer.intent else None,
                    attempts=len(attempts),
                    duration_ms=None if any(a["replayed"] for a in attempts) else duration,
                    refusal=answer.refused == row["expect_refused"]
                    if isinstance(row.get("expect_refused"), bool)
                    else None,
                    keywords=_keyword_hit(answer.answer, labels) if labels else None,
                    tool_proxy=bool(
                        "ORD" in answer.answer or answer.pending_action or "库存" in answer.answer
                    )
                    if any(word in q for word in ("ORD", "取消", "库存"))
                    else None,
                )
            )

    def count(k):
        included = [r[k] for r in rows if r[k] is not None]
        return {"correct": sum(included), "n": len(included)}

    return {
        "rows": rows,
        "summary": {
            "n": len(rows),
            "local_cases": sum(not r["attempts"] for r in rows),
            **{k: count(k) for k in ("refusal", "keywords", "tool_proxy")},
        },
    }
