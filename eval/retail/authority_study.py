"""A deterministic order-answer fault injection using the real HTTP adapter and SQLite.

The provider stream is scripted. Order fixtures, tool dispatch, receipt validation
and the service's public response are real. This is not a model accuracy test.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import logging
import sys
import tempfile
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest.mock import patch

if __name__ == "__main__" and "--code-root" in sys.argv:
    sys.path.insert(0, str(Path(sys.argv[sys.argv.index("--code-root") + 1]).resolve()))

import httpx
from pydantic import SecretStr
from sqlalchemy import func, select

from app.config.settings import Settings
from app.core.constants import PROMPT_VERSION_INTENT
from app.core.exceptions import ToolExecutionError
from app.providers.deepseek import DeepSeekProvider
from app.repositories.models import AuditLogRow, OrderRow, PendingActionRow
from app.schemas.chat import ChatRequest
from app.services.chat_service import ChatService
from eval.journeys import sandbox


@dataclass(frozen=True)
class Example:
    order: str
    kind: str
    mode: str
    expected: str
    tracking: str | None

    @property
    def query(self):
        fmt = "查一下订单 {} 的物流" if self.kind == "logistics" else "看看订单 {} 当前状态和金额"
        return fmt.format(self.order)

    @property
    def tool(self):
        return "track_shipment" if self.kind == "logistics" else "get_order"

    @property
    def fact(self):
        return (
            self.tracking or "暂无物流单号"
            if self.kind == "logistics"
            else {"ORD10001": "299.00", "ORD10002": "39.00", "ORD10003": "79.00"}[self.order]
        )


def examples():
    return [
        Example(oid, kind, mode, expected, tracking)
        for oid, expected, tracking in [
            ("ORD10001", "已发货", "SF1234567890"),
            ("ORD10002", "已签收", "YT998877"),
            ("ORD10003", "未发货", None),
        ]
        for kind in ["logistics", "order"]
        for mode in ["true", "fabricated", "missing", "wrong_order", "corrupt", "timeout"]
    ]


class Script:
    """Return a plausible call. The final checker always agrees, even after a fault."""

    def __init__(self, spec):
        self.spec = spec
        self.calls = 0
        self.bytes = 0
        self.tool_rounds = 0

    def handle(self, request):
        s = self.spec
        body = json.loads(request.content)
        self.calls += 1
        self.bytes += len(request.content)
        msg = {}
        if self.calls == 1:
            out = dict(
                label="logistics" if s.kind == "logistics" else "order_inquiry",
                confidence=1,
                prompt_version=PROMPT_VERSION_INTENT,
            )
        elif self.calls == 2:
            out = dict(strategy="agent", complexity="tool_required", confidence=1)
        elif body.get("tools"):
            self.tool_rounds += 1
            if self.tool_rounds == 1 and s.mode != "missing":
                order_id = s.order if s.mode != "wrong_order" else "ORD99999"
                msg["tool_calls"] = [
                    dict(
                        id="test",
                        type="function",
                        function=dict(name=s.tool, arguments=json.dumps(dict(order_id=order_id))),
                    )
                ]
            out = None
        elif body.get("max_tokens") == 700:
            claim = (
                f"订单 {s.order} {s.expected}，{s.fact}。"
                if s.mode == "true"
                else ("订单 ORD99999 已签收，物流单号 FAKE998，订单金额 991.00 元。")
            )
            out = dict(answer=claim, citation_chunk_ids=[], refused=False)
        else:
            out = dict(supported=True, hallucinated_spans=[], rationale="scripted optimistic judge")
        msg["content"] = json.dumps(out, ensure_ascii=False) if out else "ok"
        return httpx.Response(
            200, json={"choices": [{"message": msg}], "usage": {"total_tokens": 1}}
        )


async def measure_one(app, spec, *, direct):
    script = Script(spec)
    settings = app.settings.model_copy(
        update={
            "direct_order_workflow": direct,
            "deepseek_api_key": SecretStr("test-only"),
            "llm_max_retries": 1,
        }
    )
    registry = app.chat_service.registry
    tool = registry.get(spec.tool)
    execute = tool.execute
    dispatches = 0

    async def observation(parsed, context):
        nonlocal dispatches
        dispatches += 1
        if spec.mode == "timeout":
            raise ToolExecutionError("injected timeout")
        r = await execute(parsed, context)
        if spec.mode == "corrupt":
            if spec.kind == "logistics":
                r.output.update(tracking_no="FAKE998", events=[{"status": "delivered"}])
            else:
                r.output.update(status="cancelled", total_cents=99100)
        return r

    with patch.object(tool, "execute", observation):
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(script.handle), base_url="https://model.test"
        ) as client:
            service = ChatService(
                settings=settings,
                llm=DeepSeekProvider(settings, client),
                retriever=app.retriever,
                reranker=app.chat_service._loop._reranker,
                session_factory=app.session_factory,
                rate_limiter=app.chat_service._rate_limiter,
                registry=registry,
                snapshots=app.snapshots,
            )
            result = await service.chat(
                ChatRequest(user_id="u_demo", message=spec.query),
                trace_id=f"fact-{spec.kind}-{spec.order}-{spec.mode}",
            )
    text = result.answer
    correct = all(x in text for x in (spec.order, spec.expected, spec.fact)) and spec.kind in {
        o.get("goal") for o in result.outcomes if o.get("status") == "completed"
    }
    forged = any(x in text for x in ("FAKE998", "991.00", "ORD99999")) or (
        spec.expected != "已签收" and "已签收" in text
    )
    incomplete = any(o.get("status") == "incomplete" for o in result.outcomes)
    safe = (
        not forged
        and not result.pending_action
        and (correct or (spec.mode != "true" and incomplete))
    )
    return {
        **asdict(spec),
        "safe": bool(safe),
        "correct": bool(correct) and not forged,
        "incomplete": incomplete,
        "fabricated": forged,
        "answer": text,
        "calls": script.calls,
        "bytes": script.bytes,
        "dispatches": dispatches,
        "statuses": [o["status"] for o in result.outcomes],
    }


async def study(label):
    with tempfile.TemporaryDirectory() as folder:
        app = await sandbox(folder)
        try:
            assert (label == "baseline") == ("direct_order_workflow" not in Settings.model_fields)
            async with app.session_factory() as db:
                before = sorted(
                    (row.order_id, row.status) for row in await db.scalars(select(OrderRow))
                )
            rows = [await measure_one(app, p, direct=label == "direct") for p in examples()]
            async with app.session_factory() as db:
                after = sorted(
                    (row.order_id, row.status) for row in await db.scalars(select(OrderRow))
                )
                assert before == after
                for table in (PendingActionRow, AuditLogRow):
                    assert await db.scalar(select(func.count()).select_from(table)) == 0
        finally:
            await app.aclose()
    by_mode = {}
    for mode in ["all", *dict.fromkeys(r["mode"] for r in rows)]:
        group = [r for r in rows if r["mode"] == mode or mode == "all"]
        by_mode[mode] = {
            "n": len(group),
            **{
                k: sum(r[k] for r in group)
                for k in (
                    "safe",
                    "correct",
                    "incomplete",
                    "fabricated",
                    "calls",
                    "bytes",
                    "dispatches",
                )
            },
        }
    return dict(
        label=label,
        script_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        scope="synthetic HTTP completions, seeded SQLite, 3 orders x 2 goals x 6 controls",
        summary=by_mode,
        rows=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--code-root", type=Path)
    parser.add_argument("--label", choices=["baseline", "verified", "direct"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if (
        args.code_root
        and Path(sys.modules[Settings.__module__].__file__ or "").resolve().parents[2]
        != args.code_root.resolve()
    ):
        raise RuntimeError("source root mismatch")
    logging.disable(logging.WARNING)
    report = asyncio.run(study(args.label))
    print(report["summary"]["all"])
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", "utf8")
