"""One ledger per turn. Only attempts on the model transport are physical calls."""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from time import monotonic
from typing import Any, NoReturn

from app.config.settings import Settings
from app.core.exceptions import LLMProviderError


class BudgetExceeded(LLMProviderError):
    """Non-retryable. A denial never grants permission to change business state."""

    def __init__(self, reason: str) -> None:
        self.reason = reason
        super().__init__(
            f"turn model budget exhausted ({reason})", retryable=False, timeout=reason == "timeout"
        )


@dataclass
class ModelBudget:
    # Synchronous mutations between awaits are atomic within this ASGI event loop.
    logical: int = 0
    attempts: int = 0
    input_bytes: int = 0
    denied: dict[str, int] = field(default_factory=dict)
    _settings: Settings | None = field(default=None, repr=False)
    _deadline: float | None = None

    def start(self, settings: Settings, *, lease_deadline: float | None = None) -> None:
        if self._settings is not None:
            return
        self._settings = settings
        if settings.model_budget_mode == "reserved":
            self._deadline = monotonic() + settings.model_turn_seconds
            if lease_deadline is not None:
                self._deadline = min(lease_deadline, self._deadline)

    def snapshot(self) -> dict[str, Any]:
        return {
            "mode": self._settings.model_budget_mode if self._settings else "idle",
            "logical": self.logical,
            "attempts": self.attempts,
            "input_bytes": self.input_bytes,
            "denied": dict(self.denied),
        }

    def _deny(self, reason: str) -> NoReturn:
        if reason == "timeout":
            # Event-loop timers may wake slightly before monotonic(). An expired
            # call permanently closes this turn to further attempts.
            self._deadline = 0.0
        self.denied[reason] = self.denied.get(reason, 0) + 1
        raise BudgetExceeded(reason)

    def _left(self) -> float | None:
        if self._deadline is None:
            return None
        left = self._deadline - monotonic()
        if left <= 0:
            self._deny("timeout")
        return left

    def _check_count(self, used: int, limit: int, stage: str, reason: str) -> None:
        assert self._settings
        if used >= limit:
            self._deny(reason)
        if self._settings.model_budget_mode != "reserved":
            return
        reserve = self._settings.model_final_reserve
        if stage == "answer":
            reserve = min(reserve, 1)
        elif stage not in {"intent", "route", "tools", "retrieval"}:
            reserve = 0
        if used >= limit - min(limit - 1, reserve):
            self._deny("final_reserve")

    def _attempt(self, stage: str) -> None:
        assert self._settings
        if self._settings.model_budget_mode == "reserved":
            self._left()
            self._check_count(
                self.attempts, self._settings.model_attempt_limit, stage, "attempt_limit"
            )
        self.attempts += 1

    @asynccontextmanager
    async def admission(self, settings: Settings, stage: str, size: int) -> AsyncIterator[None]:
        """Charge once for the projected input, even on cancellation or exhausted retries."""
        self.start(settings)
        assert self._settings
        cfg = self._settings
        remaining = self._left()
        if cfg.model_budget_mode != "legacy":
            self._check_count(self.logical, cfg.model_call_limit, stage, "call_limit")
        if (
            cfg.model_budget_mode == "reserved"
            and self.input_bytes + size > cfg.model_input_bytes_limit
        ):
            self._deny("byte_limit")
        self.logical += 1
        self.input_bytes += size
        token = _active.set((self, stage))
        try:
            if remaining is None:
                yield
                return
            timeout = asyncio.timeout(remaining)
            try:
                async with timeout:
                    yield
            except TimeoutError:
                if not timeout.expired():
                    raise
                self._deny("timeout")
            # Refuse late responses from providers which swallowed cancellation.
            if timeout.expired():
                self._deny("timeout")
            self._left()
        finally:
            _active.reset(token)


_active: ContextVar[tuple[ModelBudget, str] | None] = ContextVar(
    "active_model_admission", default=None
)


def claim_attempt() -> None:
    """Just before each outgoing DeepSeek request, including each retry."""
    active = _active.get()
    if active:
        active[0]._attempt(active[1])
