"""Declarative Policy DSL compiler: loads policy.yaml into typed, versioned rules."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import yaml
from pydantic import BaseModel, Field

from src.models import Severity


class HardInvariantSpec(BaseModel):
    id: str
    name: str
    severity: Severity
    kind: str
    description: str = ""
    trigger_event: str | None = None
    required_prior_event: str | None = None
    required_event: str | None = None
    target_event: str | None = None
    require_even_without_target: bool = False
    anchor_event: str | None = None
    forbidden_event: str | None = None
    start_hour: int | None = None
    end_hour: int | None = None
    tool_limits: dict[str, dict[str, Any]] = Field(default_factory=dict)


class SoftViolationSpec(BaseModel):
    id: str
    name: str
    severity: Severity
    tau_flag: float = 0.50
    uncertainty_band: tuple[float, float] = (0.35, 0.65)
    description: str
    prototypes: list[str] = Field(default_factory=list)


class CompiledPolicy(BaseModel):
    version: str
    name: str
    policy_hash: str
    calling_start_hour: int = 8
    calling_end_hour: int = 19
    timezone: str = "Asia/Kolkata"
    hard_invariants: list[HardInvariantSpec] = Field(default_factory=list)
    soft_violations: list[SoftViolationSpec] = Field(default_factory=list)


def compile_policy(path: str | Path) -> CompiledPolicy:
    """Load, validate, and hash a declarative YAML policy specification."""
    policy_path = Path(path)
    raw_text = policy_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) or {}

    calling_hours = data.get("calling_hours", {})
    hard_specs = [HardInvariantSpec(**item) for item in data.get("hard_invariants", [])]
    soft_specs = [SoftViolationSpec(**item) for item in data.get("soft_violations", [])]

    canonical_json = json.dumps(data, sort_keys=True, ensure_ascii=True)
    policy_hash = hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()[:16]

    return CompiledPolicy(
        version=str(data.get("version", "1.0.0")),
        name=str(data.get("name", policy_path.stem)),
        policy_hash=policy_hash,
        calling_start_hour=int(calling_hours.get("start_hour", 8)),
        calling_end_hour=int(calling_hours.get("end_hour", 19)),
        timezone=str(calling_hours.get("timezone", "Asia/Kolkata")),
        hard_invariants=hard_specs,
        soft_violations=soft_specs,
    )
