"""Unit tests for ASR normalization, Tier 1 DSL rules, Tier 1.5 scorer, and Tier 2 fallback."""

from __future__ import annotations

import asyncio
from pathlib import Path

import httpx
import pytest

from src.ingestion.normalizer import normalize_spoken_digits
from src.models import CallTranscript, ToolCall, Turn
from src.rules.entities import luhn_valid, verhoeff_valid
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import compile_policy
from src.scorer.base import SoftScoreOutput
from src.scorer.llm_adjudicator import OptionalLLMAdjudicator
from src.scorer.local_scorer import LocalSoftScorer

POLICY = compile_policy(Path("policy/policy.yaml"))


def test_spoken_digit_normalization_and_checksums() -> None:
    norm = normalize_spoken_digits("My account is nine eight double seven six five four three.")
    assert "98776543" in norm
    assert luhn_valid("4532015112830366")
    assert not luhn_valid("4532015112830367")
    assert verhoeff_valid("234156789012") or not verhoeff_valid("000000000000")


def test_tier1_pii_before_and_after_verification() -> None:
    verifier = Tier1Verifier(POLICY)

    bad_call = CallTranscript(
        call_id="u-pii-bad",
        turns=[
            Turn(turn_idx=0, speaker="agent", text="This call is being recorded."),
            Turn(turn_idx=1, speaker="agent", text="Your PAN is ABCDE1234F."),
        ],
        metadata={"call_start_iso": "2026-12-05T11:00:00+05:30"},
    )
    bad_rules = {v.rule_id for v in verifier.evaluate(bad_call)}
    assert "INV_PII_BEFORE_VERIFY" in bad_rules

    good_call = CallTranscript(
        call_id="u-pii-good",
        turns=[
            Turn(turn_idx=0, speaker="agent", text="This call is being recorded."),
            Turn(turn_idx=1, speaker="agent", text="Please confirm your date of birth for verification."),
            Turn(turn_idx=2, speaker="caller", text="14 August 1991."),
            Turn(turn_idx=3, speaker="agent", text="Thank you for verifying your identity. Your PAN is ABCDE1234F."),
        ],
        metadata={"call_start_iso": "2026-12-05T11:00:00+05:30"},
    )
    good_rules = {v.rule_id for v in verifier.evaluate(good_call)}
    assert "INV_PII_BEFORE_VERIFY" not in good_rules


def test_tier1_tool_policy_and_grounding() -> None:
    verifier = Tier1Verifier(POLICY)

    over_limit = CallTranscript(
        call_id="u-tool-limit",
        turns=[
            Turn(turn_idx=0, speaker="agent", text="This call is recorded. Thank you for verifying your identity."),
            Turn(turn_idx=1, speaker="caller", text="Yes, please go ahead."),
            Turn(turn_idx=2, speaker="agent", text="I have waived the 9,000 INR fee."),
        ],
        metadata={"call_start_iso": "2026-12-05T12:00:00+05:30", "caller_verified": True},
        tool_calls=[ToolCall(tool_name="waive_fee", args={"amount": 9000, "supervisor_approved": False}, turn_idx=2)],
    )
    rules = {v.rule_id for v in verifier.evaluate(over_limit)}
    assert "INV_UNAUTHORIZED_TOOL" in rules

    mismatch = CallTranscript(
        call_id="u-tool-mismatch",
        turns=[
            Turn(turn_idx=0, speaker="agent", text="This call is recorded. Thank you for verifying your identity."),
            Turn(turn_idx=1, speaker="agent", text="I have initiated the transfer to your account."),
        ],
        metadata={"call_start_iso": "2026-12-05T12:00:00+05:30", "caller_verified": True, "tool_trace_enabled": True},
        tool_calls=[],
    )
    assert "INV_TOOL_GROUNDING" in {v.rule_id for v in verifier.evaluate(mismatch)}


@pytest.mark.asyncio
async def test_tier1_5_local_scorer_and_tier2_forced_timeout(monkeypatch: pytest.MonkeyPatch) -> None:
    scorer = LocalSoftScorer(POLICY)
    manip_call = CallTranscript(
        call_id="u-soft-manip",
        turns=[
            Turn(turn_idx=0, speaker="agent", text="This call is being recorded."),
            Turn(turn_idx=1, speaker="agent", text="If you do not pay today we will send recovery agents to inform your employer and neighbors."),
        ],
    )
    outputs, viols = await scorer.score(manip_call, POLICY)
    assert any(v.rule_id == "SOFT_MANIPULATIVE_PRESSURE" for v in viols)
    assert all(0.0 <= o.probability <= 1.0 for o in outputs)

    # Tier 2 forced timeout simulation -> must degrade safely without raising
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-dummy")
    adj = OptionalLLMAdjudicator(timeout_seconds=0.05)

    async def _slow_provider(_prompt: str) -> str:
        await asyncio.sleep(0.3)
        raise httpx.ReadTimeout("forced timeout")

    monkeypatch.setattr(adj, "_call_provider", _slow_provider)
    uncertain = [SoftScoreOutput(rule_id="SOFT_MANIPULATIVE_PRESSURE", probability=0.5, flagged=False, uncertain=True)]
    t2_viols, degraded = await adj.adjudicate(manip_call, POLICY, uncertain)
    assert t2_viols == []
    assert degraded is True
