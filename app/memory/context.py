"""Request-local context, bounded model inputs, and complete-call accounting.

No framework messages or hidden global conversation state: one ContextVar binds
the current request; every provider call receives a fresh bounded projection.
"""

from __future__ import annotations

import asyncio
import copy
import json
import re
from collections.abc import AsyncIterator, Iterator
from contextlib import contextmanager, nullcontext
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Any

from app.config.settings import Settings
from app.core.exceptions import ContextOverflow, LLMOutputError
from app.core.model_budget import BudgetExceeded, ModelBudget
from app.core.request_intent import line_read_order
from app.core.task import ORDER, SKU, resolve_task as resolve_task
from app.core.tool_reply import matches_call
from app.memory.aggregates import enrich
from app.memory.observations import compact, fit
from app.memory.receipt_view import project_receipt
from app.providers.base import LLMProvider, LLMResponse
from app.schemas.chat import ChatMessage
from app.schemas.common import TokenUsage


@dataclass
class TurnContext:
    stage: str = "default"
    summary: str = ""
    history: list[ChatMessage] = field(default_factory=list)
    task: dict[str, Any] = field(default_factory=dict)
    knowledge_version: str | None = None
    usage: TokenUsage = field(default_factory=TokenUsage)
    calls: list[dict[str, Any]] = field(default_factory=list)
    budget: ModelBudget = field(default_factory=ModelBudget)


_turn: ContextVar[TurnContext | None] = ContextVar("turn_context", default=None)


@contextmanager
def turn_context(context: TurnContext) -> Iterator[None]:
    token = _turn.set(context)
    try:
        yield
    finally:
        _turn.reset(token)


def set_stage(stage: str) -> None:
    ctx = _turn.get()
    if ctx is not None:
        # Child tasks share the ledger, but a stage change is task-local.
        _turn.set(replace(ctx, stage=stage))


def encoded_size(value: Any) -> int:
    """Conservative UTF-8 byte estimate, including serialized message/tool fields."""
    return len(json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"))


def project_result(value: Any, *, depth: int = 0) -> Any:
    """Bound large observations while keeping JSON valid and key business fields."""
    if isinstance(value, str):
        return value if len(value) <= 600 else value[:600] + "…[truncated]"
    if isinstance(value, dict):
        return {k: project_result(v, depth=depth + 1) for k, v in value.items()}
    if isinstance(value, list):
        return [project_result(v, depth=depth + 1) for v in value[: (3 if depth > 0 else 6)]]
    return value


def background_for(ctx: TurnContext) -> dict[str, Any]:
    """Project only fields that the stage needs. The resolved question carries
    the subject for routing and retrieval. The order of these keys is stable.
    """
    if ctx.stage in {"verify", "summary", "retrieval", "intent", "route"}:
        return {}
    task = ctx.task
    fields: dict[str, Any] = {}
    source = task.get("source", "none")
    if (
        source in {"reference", "case", "explicit"}
        and task.get("verified")
        or (ctx.stage == "default" and "source" not in task)
    ):
        order = task.get("active_order_id")
        if isinstance(order, str) and ORDER.fullmatch(order):
            fields["active_order_id"] = order
    if source in {"catalog", "sku_reference", "sku_explicit"} and SKU.fullmatch(
        str(task.get("active_sku", ""))
    ):
        fields["active_sku"] = task["active_sku"]
    if ctx.stage == "tools":
        goals = [
            {"kind": g["kind"], "mode": g["mode"]}
            for g in task.get("goals", [])
            if g.get("kind")
            in {"order", "logistics", "product", "refund", "return", "refund_status", "cancel"}
            and g.get("mode") in {"read", "consult", "apply", "excluded"}
        ]
        if goals:
            fields["goals"] = goals
    return {"task": fields} if fields else {}


_EMAIL = re.compile(r"[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}", re.ASCII)
_PHONE = re.compile(r"(?<!\d)(?:\+?86[ -]?)?1[3-9]\d(?:[ -]?\d){8}(?!\d)")
_SECRET = re.compile(
    r"(?:(?:手机验证码|验证码|密码|口令|卡密|身份证号?|银行卡号|信用卡号)[为是：:\s]*)(?:[0-9a-zA-Z!@$%&*_.-]{4,})",
    re.I,
)
_ID = re.compile(r"(?<![0-9A-Za-z])\d{17}[\dXx](?![0-9A-Za-z])")


def mask_contact(value: str) -> str:
    """Minimize common contact and credential strings; no general PII guarantee."""
    for pattern in (_EMAIL, _PHONE, _SECRET, _ID):
        value = pattern.sub("[已隐藏]", value)
    return value


_PRIVATE = frozenset(
    {
        "user_id",
        "user_name",
        "customer_name",
        "customer_id",
        "real_name",
        "id_card",
        "identity_no",
        "address",
        "shipping_address",
        "delivery_address",
        "recipient",
        "recipient_name",
        "city",
        "postal_code",
        "proof_ref",
        "email",
        "phone",
        "mobile",
        "mobile_phone",
        "contact",
        "token",
        "authorization",
        "api_key",
        "password",
        "reason",
        "fallback_error",
        "details",
        "recovery",
        "secret",
        "access_token",
        "refresh_token",
        "credential",
        "credentials",
        "contact_name",
        "receiver",
        "address_line_1",
        "address_line_2",
    }
)


def _private_field(key: str) -> bool:
    normalized = re.sub(r"(?<=[a-z])(?=[A-Z])", "_", str(key)).lower().replace("-", "_")
    return normalized in _PRIVATE or normalized.startswith(("receiver_", "recipient_"))


def observation_for_model(item: Any) -> Any:
    """Keep live order facts, strip identifiers not needed for decisions."""
    if isinstance(item, dict):
        if "name" in item and ("success" in item or "output" in item):
            item = project_receipt(item)
        return {k: observation_for_model(v) for k, v in item.items() if not _private_field(k)}
    if isinstance(item, list):
        return [observation_for_model(v) for v in item]
    if isinstance(item, str):
        return mask_contact(item)
    return item


class InvalidToolGroup(LLMOutputError):
    """Malformed native call/response sequence. Shrinking it cannot make it valid."""


def _validate_pairs(messages: list[dict[str, Any]]) -> dict[int, dict[str, Any]]:
    """Index each result by position. Provider call identifiers may repeat in later groups."""
    awaiting: dict[str, dict[str, Any]] = {}
    bound: dict[int, dict[str, Any]] = {}
    for i, msg in enumerate(messages):
        role = msg.get("role")
        if role == "tool":
            ident = msg.get("tool_call_id")
            if not isinstance(ident, str) or ident not in awaiting or msg.get("tool_calls"):
                raise InvalidToolGroup("unexpected or duplicate tool observation")
            bound[i] = awaiting.pop(ident)
            continue
        if awaiting:
            raise InvalidToolGroup("missing tool observation before the next message")
        if role != "assistant" and msg.get("tool_calls"):
            raise InvalidToolGroup("only assistant messages may request tools")
        if role == "assistant":
            calls = msg.get("tool_calls")
            if calls is None:
                continue
            if not isinstance(calls, list):
                raise InvalidToolGroup("invalid tool call collection")
            for call in calls:
                ident = call.get("id") if isinstance(call, dict) else None
                if not isinstance(ident, str) or not ident.strip() or ident in awaiting:
                    raise InvalidToolGroup("invalid or duplicate tool call id")
                fn = call.get("function")
                if (
                    not isinstance(fn, dict)
                    or not isinstance(fn.get("name"), str)
                    or not fn["name"].strip()
                ):
                    raise InvalidToolGroup("missing function name")
                awaiting[ident] = fn
    if awaiting:
        raise InvalidToolGroup("incomplete tool group")
    return bound


def _bound_observation(raw: Any, query: str, fn: dict[str, Any], declared: Any) -> dict[str, Any]:
    # Do not interpret the payload as another tool's response or another
    # customer's order. A mismatched response can only signal failure.
    name = fn["name"]
    try:
        body = json.loads(raw) if isinstance(raw, str) else raw
        args = fn.get("arguments") or {}
        args = json.loads(args) if isinstance(args, str) else args
    except (ValueError, RecursionError):
        args = body = None
    if (
        isinstance(body, dict)
        and (declared is None or declared == name)
        and (
            (body.get("success") is False and body.get("name") == name)
            or (
                isinstance(args, dict)
                and isinstance(body.get("output"), dict)
                and isinstance(body.get("name"), str)
                and matches_call(name, args, body["name"], body["output"], allow_fallback=True)
            )
        )
    ):
        return _safe_tool(body, query)
    return {
        "name": "unavailable",
        "success": False,
        "output": {},
        "truncated": True,
        "source_incomplete": True,
        "error": "工具回执不匹配，不能作为依据",
    }


_STATUS = re.compile("发货|发出|签收|配送|寄出|到货|订单.{0,16}(?:状态|进度)|出库|物流|运输")
_MORE = re.compile(
    "价格|单价|金额|多少钱|总价|实付|商品|买的|买[了过]|明细|清单|内容|几件|多少件|数量|付款|支付|下单|运费|定制|退|取消|改址|换货|转人工|对账|[Ss][Kk][Uu][-_:]"
)


def _safe_tool(item: Any, query: str) -> dict[str, Any]:
    """Tool observations use a closed schema; user text and function arguments do not."""
    # Invalid and anonymous envelopes never fall back to the generic recursive scrubber.
    if (
        not isinstance(item, dict)
        or not isinstance(item.get("name"), str)
        or not isinstance(item.get("success"), bool)
    ):
        item = {}
    public = observation_for_model(item if item else project_receipt({}))
    if public["name"] == "get_order_items" and public["success"] and line_read_order(query):
        out = public["output"]
        if isinstance(out.get("items"), list):
            out["items"] = [
                {k: v for k, v in item.items() if k in {"item_id", "sku", "quantity"}}
                for item in out["items"]
            ]
    if (
        public["name"] == "get_order"
        and public["success"]
        and _STATUS.search(query)
        and not _MORE.search(query)
    ):
        out = public["output"]
        allowed = {
            "order_id",
            "status",
            "shipped_at",
            "delivered_at",
            "tracking_no",
            "fallback_from",
        }
        if out.keys() - allowed:
            public["output"] = {key: v for key, v in out.items() if key in allowed}
            public["omitted"] = {"non_public_fields": True}
    return public


def render_observations(items: list[dict[str, Any]], query: str, *, budget: int = 3700) -> str:
    """Constrain tool evidence embedded in generation / verification prompts."""
    if budget < 2:
        raise LLMOutputError("insufficient observation budget for a JSON container")
    projected = enrich([item if isinstance(item, dict) else {} for item in items], query)
    safe = [_safe_tool(item, query) for item in projected]
    for raw, item in zip(projected, safe, strict=True):
        # enrich recalculates these facts on the original complete results.
        if item.get("success") and not item.get("source_incomplete") and "derived" in raw:
            item["derived"] = observation_for_model(raw["derived"])
    outputs = fit(safe, mask_contact(query), budget - 1 - len(safe))
    text = "[" + ",".join(outputs) + "]"
    if len(text.encode()) > budget:
        # Never infer a live status from an empty or incomplete receipt.
        for notice in (
            '{"truncated":true,"error":"证据过长，请缩小查询范围"}',
            '{"truncated":true}',
            "{}",
        ):
            if len(notice.encode()) <= budget:
                return notice
    return text


def _observation(raw: str, *, tool_query: str | None = None) -> Any:
    try:
        item = json.loads(raw)
        return observation_for_model(item) if tool_query is None else _safe_tool(item, tool_query)
    except (ValueError, RecursionError):
        return {"truncated": True, "error": "工具内容非有效 JSON，未采用"}


def prepare_messages(
    messages: list[dict[str, Any]],
    tools: list[dict[str, Any]] | None,
    settings: Settings,
    max_tokens: int,
    context: TurnContext | None = None,
) -> list[dict[str, Any]]:
    bindings = _validate_pairs(messages)
    prepared = copy.deepcopy(messages)
    limit = min(settings.token_budget, settings.model_context_limit)
    reserve = max(max_tokens, settings.output_token_reserve)
    input_limit = limit - reserve - max(256, limit // 10)
    if input_limit <= 0:
        raise LLMOutputError("context budget is smaller than the output reserve")
    background = background_for(context) if context else {}
    observations: list[tuple[dict[str, Any], Any]] = []
    query = ""
    for offset, msg in enumerate(prepared):
        role = msg.get("role")
        raw = msg.get("content")
        if role == "assistant":
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                arguments = fn.get("arguments")
                if isinstance(arguments, str):
                    fn["arguments"] = compact(_observation(arguments))
                elif arguments is not None:
                    fn["arguments"] = compact(observation_for_model(arguments))
            if isinstance(raw, str):
                msg["content"] = mask_contact(raw)
        if role == "user" and isinstance(raw, str):
            query = msg["content"] = mask_contact(raw)
        elif role == "tool":
            data = _bound_observation(raw, query, bindings[offset], msg.pop("name", None))
            msg["content"] = compact(data)
            observations.append((msg, data))
    prefix = {
        "role": "user",
        "content": "对象索引（只用于定位，请重新查证。操作需单独确认）：\n",
    }
    position = next((i for i, m in enumerate(prepared) if m.get("role") != "system"), len(prepared))

    def assembled() -> list[dict[str, Any]]:
        if not background:
            return prepared
        return (
            prepared[:position]
            + [
                {
                    **prefix,
                    "content": prefix["content"]
                    + json.dumps(background, ensure_ascii=False, separators=(",", ":")),
                }
            ]
            + prepared[position:]
        )

    def size() -> int:
        return encoded_size({"messages": assembled(), "tools": tools or []})

    def refit() -> None:
        for message, _ in observations:
            message["content"] = ""
        projected = fit(
            [data for _, data in observations],
            query,
            input_limit - size(),
            settings.observation_mode,
            escaped=True,
        )
        for (message, _), payload in zip(observations, projected, strict=True):
            message["content"] = payload

    if observations and size() > input_limit:
        refit()
    removed = False
    # Remove oldest COMPLETE tool groups only. Never orphan a tool_call_id.
    while size() > input_limit:
        starts = [i for i, m in enumerate(prepared) if m.get("tool_calls")]
        start = starts[0] if len(starts) > 1 else None
        if start is None:
            break
        end = start + 1
        expected = {c["id"] for c in prepared[start]["tool_calls"]}
        seen: set[str] = set()
        while end < len(prepared) and prepared[end].get("role") == "tool":
            seen.add(prepared[end].get("tool_call_id", ""))
            end += 1
        if seen != expected or end == len(prepared) or end - start - 1 != len(expected):
            break  # Keep the latest observation; fail safely if it cannot fit.
        del prepared[start:end]
        removed = True
    if removed:
        # Reuse ONLY the retained sanitized observations. Budget released by
        # removed groups can restore item lines or full policy sections.
        retained = {id(message) for message in prepared}
        observations = [pair for pair in observations if id(pair[0]) in retained]
        refit()
    if size() > input_limit:
        raise LLMOutputError(
            "mandatory context exceeds the configured budget; no model request sent"
        )
    return assembled()


class ContextualLLM:
    """Provider adapter shared by routing, rewriting, planning, generation and checks."""

    def __init__(self, provider: LLMProvider, settings: Settings) -> None:
        self.provider = provider
        self.settings = settings

    async def ping(self) -> bool:
        return await self.provider.ping()

    async def aclose(self) -> None:
        closer = getattr(self.provider, "aclose", None)
        if closer:
            await closer()

    async def generate(
        self,
        messages: list[dict[str, Any]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
        tools: list[dict[str, Any]] | None = None,
    ) -> LLMResponse:
        context = _turn.get()
        try:
            bounded = prepare_messages(messages, tools, self.settings, max_tokens, context)
        except InvalidToolGroup:
            if context:
                context.calls.append({"stage": context.stage, "skipped": "invalid_tool_group"})
            raise
        except LLMOutputError as exc:
            if context:
                context.calls.append({"stage": context.stage, "skipped": "context_overflow"})
            raise ContextOverflow(exc.message) from exc
        size = encoded_size({"messages": bounded, "tools": tools or []})
        record: dict[str, Any] = {
            "stage": context.stage if context else "default",
            "input_estimate": size,
            "input_bytes": size,
            "projected_fields": list(background_for(context).get("task", {})) if context else [],
            "tool_schema_count": len(tools or []),
            "removed_messages": max(
                0, len(messages) + int(bool(context and background_for(context))) - len(bounded)
            ),
        }
        try:
            admission = (
                context.budget.admission(self.settings, context.stage, size)
                if context
                else nullcontext()
            )
            async with admission:
                response = await self.provider.generate(
                    bounded,
                    temperature=temperature,
                    max_tokens=max_tokens,
                    response_format=response_format,
                    tools=tools,
                )
        except BudgetExceeded as exc:
            if context:
                context.calls.append({**record, "skipped": exc.reason})
            raise
        except asyncio.CancelledError:
            if context:
                context.calls.append({**record, "error_type": "CancelledError"})
            raise
        except Exception as exc:
            if context:
                context.calls.append({**record, "error_type": type(exc).__name__})
            raise
        if context is not None:
            for name in ("prompt_tokens", "completion_tokens", "total_tokens"):
                setattr(
                    context.usage,
                    name,
                    getattr(context.usage, name) + getattr(response.usage, name),
                )
            context.calls.append(
                {
                    **record,
                    "usage": response.usage.model_dump(),
                    "tool_calls": len(response.tool_calls),
                }
            )
        return response

    async def stream(
        self,
        messages: list[dict[str, str]],
        *,
        temperature: float = 0.0,
        max_tokens: int = 1024,
        response_format: dict[str, str] | None = None,
    ) -> AsyncIterator[str]:
        response = await self.generate(
            messages,
            temperature=temperature,
            max_tokens=max_tokens,
            response_format=response_format,
        )
        yield response.content
