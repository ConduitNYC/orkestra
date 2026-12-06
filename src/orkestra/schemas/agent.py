"""Contracts between the kernel and agent adapters."""

from __future__ import annotations

from datetime import datetime
from enum import StrEnum
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from orkestra.schemas.common import utc_now


class ErrorKind(StrEnum):
    """Closed taxonomy for normalized agent failures."""

    NONE = "none"
    AUTH = "auth"
    RATE_LIMIT = "rate_limit"
    TIMEOUT = "timeout"
    CANCELLED = "cancelled"
    CRASH = "crash"
    INVALID_OUTPUT = "invalid_output"
    POLICY = "policy"
    UNAVAILABLE = "unavailable"
    UNKNOWN = "unknown"


class ResultStatus(StrEnum):
    OK = "ok"
    ERROR = "error"


class EventKind(StrEnum):
    """Normalized agent event stream vocabulary."""

    STARTED = "started"
    TEXT = "text"
    THINKING = "thinking"
    TOOL = "tool"
    USAGE = "usage"
    WARNING = "warning"
    ERROR = "error"
    COMPLETED = "completed"
    RAW = "raw"


class AgentEvent(BaseModel):
    """One normalized event emitted by an adapter during a run."""

    model_config = ConfigDict(frozen=True)

    schema_version: int = 1
    ts: datetime = Field(default_factory=utc_now)
    kind: EventKind
    text: str = ""
    data: dict[str, Any] = Field(default_factory=dict)


class Usage(BaseModel):
    """Token/cost usage metadata; missing provider measurements remain unknown (None)."""

    input_tokens: int | None = None
    output_tokens: int | None = None
    cached_input_tokens: int | None = None
    total_cost_usd: float | None = None

    def merged(self, other: Usage) -> Usage:
        cost = (
            self.total_cost_usd + other.total_cost_usd
            if self.total_cost_usd is not None and other.total_cost_usd is not None
            else None
        )
        return Usage(
            input_tokens=(self.input_tokens + other.input_tokens) if self.input_tokens is not None and other.input_tokens is not None else None,
            output_tokens=(self.output_tokens + other.output_tokens) if self.output_tokens is not None and other.output_tokens is not None else None,
            cached_input_tokens=(self.cached_input_tokens + other.cached_input_tokens) if self.cached_input_tokens is not None and other.cached_input_tokens is not None else None,
            total_cost_usd=cost,
        )


class SessionRef(BaseModel):
    """Resume handle for an agent session (cwd-scoped for all vendors)."""

    session_id: str
    cwd: str


class AuthStatus(BaseModel):
    """Result of a non-invasive auth readiness check."""

    ready: bool
    detail: str = ""


class AgentResult(BaseModel):
    """Structured final result of one agent attempt."""

    schema_version: int = 1
    status: ResultStatus
    error_kind: ErrorKind = ErrorKind.NONE
    error_detail: str = ""
    final_text: str = ""
    structured: dict[str, Any] | None = None
    session: SessionRef | None = None
    usage: Usage = Field(default_factory=Usage)
    exit_code: int | None = None
    duration_s: float = 0.0
    transcript_path: str | None = None
    transcript_status: str = "unavailable"

    @property
    def ok(self) -> bool:
        return self.status is ResultStatus.OK
