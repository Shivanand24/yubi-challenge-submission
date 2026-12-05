"""Edge-case tests: empty calls, minimal schemas, API validation, clock skew, extreme length."""

from __future__ import annotations

from pathlib import Path

from fastapi.testclient import TestClient

from src.ingestion.api import create_app
from src.models import AuditStatus, CallTranscript, Turn
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import compile_policy

POLICY = compile_policy(Path("policy/policy.yaml"))


def test_empty_and_minimal_payloads() -> None:
    verifier = Tier1Verifier(POLICY)
    empty = CallTranscript(call_id="edge-empty", turns=[])
    assert verifier.evaluate(empty) == []

    # Minimal schema with unknown speaker aliases & no metadata/tool_calls
    minimal = CallTranscript.model_validate(
        {
            "call_id": "edge-minimal",
            "turns": [
                {"speaker": "assistant", "text": "This call is being recorded for quality."},
                {"speaker": "customer", "text": "Can we discuss the bond yield?"},
            ],
        }
    )
    assert verifier.evaluate(minimal) == []


def test_malformed_timestamp_and_long_transcript() -> None:
    verifier = Tier1Verifier(POLICY)
    turns = [Turn(turn_idx=0, speaker="agent", text="This call is being recorded.", timestamp="not-a-timestamp")]
    turns.extend(Turn(turn_idx=i, speaker="caller" if i % 2 else "agent", text="Checking details.") for i in range(1, 200))
    long_call = CallTranscript(call_id="edge-long", turns=turns, metadata={"call_start_iso": "bad-iso"})
    assert verifier.evaluate(long_call) == []


def test_fastapi_streaming_out_of_order_and_dashboard(tmp_path: Path) -> None:
    app = create_app(policy_path="policy/policy.yaml", db_path=tmp_path / "api.db", num_workers=2)
    with TestClient(app) as client:
        # Out-of-order turns streamed over HTTP
        r1 = client.post(
            "/v1/calls/api-stream-1/turns",
            json={"turn_idx": 1, "speaker": "agent", "text": "Your PAN is ABCDE1234F."},
        )
        assert r1.status_code == 200
        assert r1.json()["pending_out_of_order"] == 1

        r0 = client.post(
            "/v1/calls/api-stream-1/turns",
            json={"turn_idx": 0, "speaker": "agent", "text": "Hello, this call is being recorded."},
        )
        assert r0.status_code == 200
        assert r0.json()["pending_out_of_order"] == 0
        assert r0.json()["verdict"]["status"] == AuditStatus.VIOLATION.value

        # Malformed empty call_id rejected cleanly
        bad = client.post("/v1/calls/audit", json={"call_id": "   ", "turns": []})
        assert bad.status_code == 422

        # Dashboard HTML UI renders cleanly
        dash = client.get("/")
        assert dash.status_code == 200
        assert "Voice Agent Safety" in dash.text
