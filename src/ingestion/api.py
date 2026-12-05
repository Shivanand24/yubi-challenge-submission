"""FastAPI streaming & batch ingestion API + Audit Console UI."""

from __future__ import annotations

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse

from src.models import AuditVerdict, CallTranscript, Turn
from src.pipeline.orchestrator import PartitionedVerificationPipeline
from src.pipeline.reorder import TurnReorderBuffer
from src.reporting.dashboard import render_dashboard_html
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import compile_policy
from src.scorer.local_scorer import LocalSoftScorer
from src.storage.sqlite_store import SQLiteAuditStore


def create_app(
    *,
    policy_path: str | Path = "policy/policy.yaml",
    db_path: str | Path = "artifacts/audit.db",
    num_workers: int = 4,
) -> FastAPI:
    policy = compile_policy(policy_path)
    store = SQLiteAuditStore(db_path=db_path)
    tier1 = Tier1Verifier(policy)
    tier1_5 = LocalSoftScorer(policy)
    pipeline = PartitionedVerificationPipeline(
        policy=policy,
        store=store,
        tier1=tier1,
        tier1_5=tier1_5,
        num_workers=num_workers,
    )
    reorder_buffer = TurnReorderBuffer()

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        await pipeline.start()
        yield
        await pipeline.stop()
        store.close()

    app = FastAPI(
        title="Yubi Voice Agent Safety & Invariant Verifier",
        version="0.1.0",
        lifespan=lifespan,
    )
    app.state.pipeline = pipeline
    app.state.store = store
    app.state.policy = policy
    app.state.reorder = reorder_buffer

    @app.get("/health")
    async def health() -> dict[str, Any]:
        chain_ok, chain_len = store.verify_chain()
        return {
            "status": "ok",
            "policy": policy.name,
            "policy_version": policy.policy_hash,
            "chain_valid": chain_ok,
            "chain_length": chain_len,
            "tier2_enabled": pipeline.tier2.enabled,
        }

    @app.get("/", response_class=HTMLResponse)
    async def dashboard() -> str:
        summary = store.get_summary()
        return render_dashboard_html(summary, policy.name, policy.policy_hash)

    @app.post("/v1/calls/audit", response_model=AuditVerdict)
    async def audit_call(call: CallTranscript) -> AuditVerdict:
        return await pipeline.submit(call)

    @app.post("/v1/calls/{call_id}/turns")
    async def ingest_turn(call_id: str, turn: Turn) -> dict[str, Any]:
        seq_idx, ready_turns = reorder_buffer.push(call_id, turn)
        assembled = store.append_turn(call_id, turn.model_copy(update={"turn_idx": seq_idx}), seq_idx)
        buffered_gap = reorder_buffer.pending_count(call_id)
        # Evaluate only contiguous prefix when waiting on out-of-order gap, or full sorted trace if contiguous
        verdict = await pipeline.submit(assembled)
        return {
            "call_id": call_id,
            "assigned_turn_idx": seq_idx,
            "contiguous_emitted": len(ready_turns),
            "pending_out_of_order": buffered_gap,
            "verdict": verdict.model_dump(),
        }

    @app.get("/v1/calls/{call_id}", response_model=AuditVerdict)
    async def get_call_verdict(call_id: str) -> AuditVerdict:
        verdict = store.get_verdict(call_id)
        if verdict is None:
            raise HTTPException(status_code=404, detail=f"No verdict found for call_id={call_id}")
        return verdict

    @app.get("/v1/summary")
    async def get_summary() -> dict[str, Any]:
        return store.get_summary()

    return app
