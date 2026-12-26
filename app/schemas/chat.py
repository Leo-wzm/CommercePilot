"""Chat request/response and action-proposal schemas."""

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from app.core.enums import IntentLabel, QueryComplexity, RetrievalStrategy, ToolRisk
from app.schemas.common import LatencyBreakdown, TokenUsage
from app.schemas.retrieval import Citation


class ChatMessage(BaseModel):
    role: Literal["user", "assistant", "system", "tool"]
    content: str
    name: str | None = None


class CaseSelection(BaseModel):
    """Select one existing service case for another review. No tool arguments."""

    model_config = ConfigDict(extra="forbid")
    case_id: str = Field(pattern=r"^case_[a-f0-9]{32}$")
    version: int = Field(strict=True, ge=1, le=2_147_483_647)


class ChatRequest(BaseModel):
    message: str = Field(min_length=1, max_length=4000)
    session_id: str | None = Field(default=None, min_length=1, max_length=64)
    user_id: str = Field(default="anonymous", min_length=1, max_length=64)
    expected_session_version: int | None = Field(default=None, ge=0, strict=True)
    stream: bool = False
    resume_case: CaseSelection | None = None
    confirm_action_id: str | None = Field(default=None, min_length=1, max_length=64)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=128)


class ActionProposal(BaseModel):
    action_id: str
    tool_name: str
    arguments: dict[str, Any]
    risk: ToolRisk
    summary: str
    expires_at: datetime | None = None


class ChatResponse(BaseModel):
    outcomes: list[dict[str, Any]] = Field(default_factory=list)
    receipt: dict[str, Any] | None = None
    case_id: str | None = None
    answer: str
    session_id: str
    session_version: int | None = None
    trace_id: str
    intent: IntentLabel | None = None
    complexity: QueryComplexity | None = None
    strategy: RetrievalStrategy | None = None
    citations: list[Citation] = Field(default_factory=list)
    pending_action: ActionProposal | None = None
    refused: bool = False
    error_code: str | None = None
    token_usage: TokenUsage = Field(default_factory=TokenUsage)
    latency: LatencyBreakdown = Field(default_factory=LatencyBreakdown)
