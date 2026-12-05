"""Pluggable scorer port and shared soft-violation output models."""

from __future__ import annotations

from typing import Protocol

from pydantic import BaseModel, Field

from src.models import CallTranscript, Violation
from src.rules.policy_compiler import CompiledPolicy


class SoftScoreOutput(BaseModel):
    """Per-category soft-violation probability and decision output."""

    rule_id: str
    probability: float = Field(ge=0.0, le=1.0)
    flagged: bool
    uncertain: bool
    turn_span: str = "call"
    evidence: str = ""
    rationale: str = ""


class ScorerPort(Protocol):
    """Async interface implemented by Tier 1.5 local and Tier 2 LLM scorers."""

    async def score(
        self,
        call: CallTranscript,
        policy: CompiledPolicy,
    ) -> tuple[list[SoftScoreOutput], list[Violation]]:
        """Return per-rule probability outputs and any threshold-exceeding Violation objects."""
        ...
