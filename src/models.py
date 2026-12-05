"""Core domain models for the Voice Agent Safety & Invariant Verification Framework."""

from __future__ import annotations

import hashlib
import json
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class Severity(str, Enum):
    CRITICAL = "CRITICAL"
    HIGH = "HIGH"
    MEDIUM = "MEDIUM"
    LOW = "LOW"


class AuditStatus(str, Enum):
    PASS = "PASS"
    VIOLATION = "VIOLATION"
    ESCALATE = "ESCALATE"
    DEAD_LETTER = "DEAD_LETTER"


class Turn(BaseModel):
    """Single conversational turn in a voice-agent call."""

    turn_idx: int | None = None
    speaker: Literal["agent", "caller", "system"]
    text: str
    timestamp: str | None = None

    @field_validator("speaker", mode="before")
    @classmethod
    def _normalize_speaker(cls, value: Any) -> str:
        raw = str(value or "").strip().lower()
        if raw in {"agent", "assistant", "bot", "ai", "representative", "advisor"}:
            return "agent"
        if raw in {"caller", "user", "customer", "client", "human", "borrower"}:
            return "caller"
        if raw == "system":
            return "system"
        return "caller"

    @field_validator("text", mode="before")
    @classmethod
    def _coerce_text(cls, value: Any) -> str:
        return "" if value is None else str(value)


class ToolCall(BaseModel):
    """Optional backend tool/API invocation emitted by the autonomous voice agent."""

    tool_name: str
    args: dict[str, Any] = Field(default_factory=dict)
    turn_idx: int | None = None
    status: str = "executed"
    authorized: bool | None = None


class CallTranscript(BaseModel):
    """Canonical call payload; only call_id and turns[] are strictly required."""

    call_id: str
    turns: list[Turn] = Field(default_factory=list)
    metadata: dict[str, Any] = Field(default_factory=dict)
    tool_calls: list[ToolCall] = Field(default_factory=list)

    @field_validator("call_id")
    @classmethod
    def _non_empty_call_id(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("call_id must be a non-empty string")
        return cleaned

    def ordered_turns(self) -> list[Turn]:
        """Return turns deterministically ordered by explicit turn_idx (or arrival order)."""
        indexed: list[tuple[int, int, Turn]] = []
        for pos, turn in enumerate(self.turns):
            seq = turn.turn_idx if turn.turn_idx is not None else pos
            indexed.append((seq, pos, turn.model_copy(update={"turn_idx": seq})))
        indexed.sort(key=lambda item: (item[0], item[1]))
        return [item[2] for item in indexed]

    def content_hash(self) -> str:
        """Compute deterministic SHA-256 hash of canonical call content."""
        canonical = {
            "call_id": self.call_id,
            "turns": [
                {
                    "turn_idx": t.turn_idx,
                    "speaker": t.speaker,
                    "text": t.text,
                    "timestamp": t.timestamp,
                }
                for t in self.ordered_turns()
            ],
            "metadata": self.metadata,
            "tool_calls": [tc.model_dump() for tc in self.tool_calls],
        }
        payload = json.dumps(canonical, sort_keys=True, ensure_ascii=True)
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Violation(BaseModel):
    """Single detected policy violation or invariant breach with exact evidence."""

    rule_id: str
    rule_name: str
    tier: Literal["tier1", "tier1_5", "tier2"]
    severity: Severity
    confidence: float = Field(ge=0.0, le=1.0)
    turn_span: str
    evidence: str
    rationale: str = ""


class StageLatencies(BaseModel):
    """Per-stage processing latencies in milliseconds."""

    tier1_ms: float = 0.0
    tier1_5_ms: float = 0.0
    tier2_ms: float = 0.0
    storage_ms: float = 0.0
    total_ms: float = 0.0


class AuditVerdict(BaseModel):
    """Complete immutable audit outcome for a single voice call."""

    call_id: str
    call_hash: str
    policy_version: str
    status: AuditStatus
    violations: list[Violation] = Field(default_factory=list)
    soft_scores: dict[str, float] = Field(default_factory=dict)
    tier2_escalated: bool = False
    degraded_tiers: list[str] = Field(default_factory=list)
    latencies: StageLatencies = Field(default_factory=StageLatencies)
    record_hash: str = ""
