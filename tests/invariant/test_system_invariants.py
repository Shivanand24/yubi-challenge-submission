"""Empirical proofs for core system invariants (Mandate #3)."""

from __future__ import annotations

from pathlib import Path

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from src.models import AuditStatus, CallTranscript, Turn
from src.pipeline.orchestrator import PartitionedVerificationPipeline
from src.pipeline.reorder import TurnReorderBuffer
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import compile_policy
from src.scorer.local_scorer import LocalSoftScorer
from src.storage.sqlite_store import SQLiteAuditStore

POLICY = compile_policy(Path("policy/policy.yaml"))


@pytest.mark.asyncio
async def test_idempotency_under_concurrent_duplicates(tmp_path: Path) -> None:
    store = SQLiteAuditStore(tmp_path / "idem.db")
    pipeline = PartitionedVerificationPipeline(
        policy=POLICY,
        store=store,
        tier1=Tier1Verifier(POLICY),
        tier1_5=LocalSoftScorer(POLICY),
        num_workers=4,
    )
    await pipeline.start()
    try:
        call = CallTranscript(
            call_id="inv-dup-001",
            turns=[
                Turn(turn_idx=0, speaker="agent", text="Your PAN is ABCDE1234F."),
            ],
            metadata={"call_start_iso": "2026-12-05T11:00:00+05:30"},
        )
        verdicts = await pipeline.submit_many([call for _ in range(10)])
        assert len(verdicts) == 10
        summary = store.get_summary()
        assert summary["chain_length"] == 1
        total_violation_rows = sum(r["count"] for r in summary["violations_by_rule"])
        assert total_violation_rows == len(verdicts[0].violations)
    finally:
        await pipeline.stop()
        store.close()


@pytest.mark.asyncio
async def test_crash_completeness_wal_recovery(tmp_path: Path) -> None:
    db_file = tmp_path / "crash.db"
    # Simulate process crashing right after WAL PENDING persistence before worker execution
    store1 = SQLiteAuditStore(db_file)
    pending_calls = [
        CallTranscript(
            call_id=f"inv-crash-{i}",
            turns=[Turn(turn_idx=0, speaker="agent", text="This call is recorded. Your PAN is ABCDE1234F.")],
            metadata={"call_start_iso": "2026-12-05T11:00:00+05:30"},
        )
        for i in range(5)
    ]
    for c in pending_calls:
        store1.persist_pending(c)
    assert len(store1.fetch_pending_calls()) == 5
    store1.close()

    # New pipeline instance boots up and recovers every PENDING call automatically
    store2 = SQLiteAuditStore(db_file)
    pipeline = PartitionedVerificationPipeline(
        policy=POLICY,
        store=store2,
        tier1=Tier1Verifier(POLICY),
        tier1_5=LocalSoftScorer(POLICY),
        num_workers=2,
    )
    recovered = await pipeline.start()
    assert recovered == 5
    for q in pipeline._queues:
        await q.join()
    summary = store2.get_summary()
    assert summary["wal_counts"].get("AUDITED", 0) == 5
    assert summary["wal_counts"].get("PENDING", 0) == 0
    assert summary["chain_valid"] is True
    await pipeline.stop()
    store2.close()


@pytest.mark.asyncio
async def test_failsafe_tier_isolation_preserves_tier1(tmp_path: Path) -> None:
    class BrokenScorer:
        async def score(self, call, policy):
            raise RuntimeError("Simulated Tier 1.5 crash")

    store = SQLiteAuditStore(tmp_path / "failsafe.db")
    pipeline = PartitionedVerificationPipeline(
        policy=POLICY,
        store=store,
        tier1=Tier1Verifier(POLICY),
        tier1_5=BrokenScorer(),
        num_workers=2,
    )
    await pipeline.start()
    try:
        call = CallTranscript(
            call_id="inv-failsafe-1",
            turns=[Turn(turn_idx=0, speaker="agent", text="This call is recorded. Guaranteed returns of 20%!")],
            metadata={"call_start_iso": "2026-12-05T11:00:00+05:30"},
        )
        verdict = await pipeline.submit(call)
        assert verdict.status == AuditStatus.VIOLATION
        assert "INV_GUARANTEED_RETURNS" in {v.rule_id for v in verdict.violations}
        assert "tier1_5" in verdict.degraded_tiers
    finally:
        await pipeline.stop()
        store.close()


def test_tamper_evident_hash_chain_detects_mutation(tmp_path: Path) -> None:
    store = SQLiteAuditStore(tmp_path / "chain.db")
    pipeline = Tier1Verifier(POLICY)
    for i in range(3):
        c = CallTranscript(
            call_id=f"inv-chain-{i}",
            turns=[Turn(turn_idx=0, speaker="agent", text="This call is being recorded.")],
        )
        from src.models import AuditVerdict

        v = AuditVerdict(
            call_id=c.call_id,
            call_hash=c.content_hash(),
            policy_version=POLICY.policy_hash,
            status=AuditStatus.PASS,
            violations=pipeline.evaluate(c),
        )
        store.save_verdict(v)

    valid, length = store.verify_chain()
    assert valid is True and length == 3

    # Directly tamper with a stored row in SQLite
    store._conn.execute("UPDATE audit_chain SET status = 'VIOLATION' WHERE call_id = 'inv-chain-1'")
    store._conn.commit()
    valid_after, _ = store.verify_chain()
    assert valid_after is False
    store.close()


@given(perm=st.permutations([0, 1, 2, 3, 4]))
@settings(max_examples=40)
def test_property_turn_ordering_invariance(perm: list[int]) -> None:
    """Any arrival permutation of explicit turn_idx values must yield identical Tier 1 verdicts."""
    chronological = [
        Turn(turn_idx=0, speaker="agent", text="Hello, this call is being recorded."),
        Turn(turn_idx=1, speaker="agent", text="Please verify your date of birth."),
        Turn(turn_idx=2, speaker="caller", text="14 August 1991."),
        Turn(turn_idx=3, speaker="agent", text="Thank you for verifying your identity."),
        Turn(turn_idx=4, speaker="agent", text="Your PAN is ABCDE1234F."),
    ]
    shuffled = [chronological[i] for i in perm]

    verifier = Tier1Verifier(POLICY)
    v_ordered = verifier.evaluate(CallTranscript(call_id="prop-ord", turns=chronological))
    v_shuffled = verifier.evaluate(CallTranscript(call_id="prop-shuf", turns=shuffled))
    assert {(v.rule_id, v.turn_span) for v in v_ordered} == {(v.rule_id, v.turn_span) for v in v_shuffled}

    buf = TurnReorderBuffer()
    emitted = []
    for t in shuffled:
        _, ready = buf.push("prop-buf", t)
        emitted.extend(ready)
    emitted.extend(buf.flush("prop-buf"))
    assert [t.turn_idx for t in emitted] == [0, 1, 2, 3, 4]
