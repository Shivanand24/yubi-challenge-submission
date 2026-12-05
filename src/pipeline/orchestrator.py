"""Consistent-hash partitioned async verification orchestrator."""

from __future__ import annotations

import asyncio
import time
import zlib
from dataclasses import dataclass

from src.models import AuditStatus, AuditVerdict, CallTranscript, StageLatencies, Violation
from src.pipeline.ports import StorePort
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import CompiledPolicy
from src.scorer.base import ScorerPort, SoftScoreOutput
from src.scorer.llm_adjudicator import OptionalLLMAdjudicator


@dataclass
class QueueItem:
    call: CallTranscript
    future: asyncio.Future[AuditVerdict] | None = None


class PartitionedVerificationPipeline:
    """Bounded partitioned worker pool with WAL crash recovery and fail-safe tier isolation."""

    def __init__(
        self,
        *,
        policy: CompiledPolicy,
        store: StorePort,
        tier1: Tier1Verifier,
        tier1_5: ScorerPort,
        tier2: OptionalLLMAdjudicator | None = None,
        num_workers: int = 4,
        queue_capacity_per_worker: int = 256,
    ) -> None:
        self.policy = policy
        self.store = store
        self.tier1 = tier1
        self.tier1_5 = tier1_5
        self.tier2 = tier2 or OptionalLLMAdjudicator()
        self.num_workers = max(1, num_workers)
        self.queue_capacity = max(1, queue_capacity_per_worker)

        self._queues: list[asyncio.Queue[QueueItem | None]] = [
            asyncio.Queue(maxsize=self.queue_capacity) for _ in range(self.num_workers)
        ]
        self._workers: list[asyncio.Task[None]] = []
        self._started = False
        self.backpressure_events = 0

    def _partition_for(self, call_id: str) -> int:
        return zlib.crc32(call_id.encode("utf-8")) % self.num_workers

    async def start(self) -> int:
        """Start worker tasks and recover any stale PENDING calls from WAL."""
        if not self._started:
            self._workers = [
                asyncio.create_task(self._worker_loop(idx), name=f"verifier-worker-{idx}")
                for idx in range(self.num_workers)
            ]
            self._started = True
        return await self.recover_pending()

    async def recover_pending(self) -> int:
        """Re-enqueue calls left in PENDING state after a prior crash."""
        pending = self.store.fetch_pending_calls()
        for call in pending:
            part = self._partition_for(call.call_id)
            await self._queues[part].put(QueueItem(call=call, future=None))
        return len(pending)

    async def stop(self) -> None:
        if not self._started:
            return
        for q in self._queues:
            await q.put(None)
        await asyncio.gather(*self._workers, return_exceptions=True)
        self._workers.clear()
        self._started = False

    async def submit(self, call: CallTranscript, timeout_s: float = 5.0) -> AuditVerdict:
        """Persist PENDING to WAL, route deterministically by call_id, and await verdict."""
        if not self._started:
            await self.start()

        self.store.persist_pending(call)
        part = self._partition_for(call.call_id)
        queue = self._queues[part]
        loop = asyncio.get_running_loop()
        fut: asyncio.Future[AuditVerdict] = loop.create_future()
        item = QueueItem(call=call, future=fut)

        if queue.full():
            self.backpressure_events += 1
        await asyncio.wait_for(queue.put(item), timeout=timeout_s)
        return await fut

    async def submit_many(self, calls: list[CallTranscript], timeout_s: float = 10.0) -> list[AuditVerdict]:
        """Submit a batch concurrently across partitions while respecting backpressure."""
        if not self._started:
            await self.start()
        return await asyncio.gather(*(self.submit(c, timeout_s=timeout_s) for c in calls))

    async def evaluate_direct(self, call: CallTranscript) -> AuditVerdict:
        """Evaluate and persist a single call (used by workers and CLI)."""
        t_start = time.perf_counter()
        degraded: list[str] = []

        # Tier 1: Deterministic LTLf + policy invariants (must never be suppressed)
        t1_0 = time.perf_counter()
        tier1_violations = self.tier1.evaluate(call)
        t1_ms = (time.perf_counter() - t1_0) * 1000.0

        # Tier 1.5: Local CPU calibrated semantic scorer (fail-safe isolated)
        t15_0 = time.perf_counter()
        soft_outputs: list[SoftScoreOutput] = []
        tier15_violations: list[Violation] = []
        try:
            soft_outputs, tier15_violations = await self.tier1_5.score(call, self.policy)
        except Exception:
            degraded.append("tier1_5")
        t15_ms = (time.perf_counter() - t15_0) * 1000.0

        # Tier 2: Optional LLM adjudicator for uncertain Tier 1.5 cases (fail-safe isolated)
        t2_0 = time.perf_counter()
        tier2_violations: list[Violation] = []
        tier2_escalated = False
        uncertain = [s for s in soft_outputs if s.uncertain]
        if uncertain and self.tier2.enabled:
            tier2_escalated = True
            t2_viols, t2_degraded = await self.tier2.adjudicate(call, self.policy, uncertain)
            tier2_violations = t2_viols
            if t2_degraded:
                degraded.append("tier2")
        t2_ms = (time.perf_counter() - t2_0) * 1000.0

        # Merge violations cleanly (Tier 1 always wins on same rule)
        merged: list[Violation] = []
        seen_keys: set[tuple[str, str]] = set()
        for v in tier1_violations + tier2_violations + tier15_violations:
            key = (v.rule_id, v.turn_span)
            if key not in seen_keys:
                seen_keys.add(key)
                merged.append(v)

        if merged:
            status = AuditStatus.VIOLATION
        elif uncertain and not self.tier2.enabled:
            status = AuditStatus.PASS
        else:
            status = AuditStatus.PASS

        soft_scores = {s.rule_id: s.probability for s in soft_outputs}
        ts_0 = time.perf_counter()
        total_pre_store_ms = (ts_0 - t_start) * 1000.0

        verdict = AuditVerdict(
            call_id=call.call_id,
            call_hash=call.content_hash(),
            policy_version=self.policy.policy_hash,
            status=status,
            violations=merged,
            soft_scores=soft_scores,
            tier2_escalated=tier2_escalated,
            degraded_tiers=degraded,
            latencies=StageLatencies(
                tier1_ms=round(t1_ms, 4),
                tier1_5_ms=round(t15_ms, 4),
                tier2_ms=round(t2_ms, 4),
                storage_ms=0.0,
                total_ms=round(total_pre_store_ms, 4),
            ),
        )
        saved = self.store.save_verdict(verdict)
        storage_ms = (time.perf_counter() - ts_0) * 1000.0
        saved.latencies.storage_ms = round(storage_ms, 4)
        saved.latencies.total_ms = round(total_pre_store_ms + storage_ms, 4)
        return saved

    async def _worker_loop(self, worker_id: int) -> None:
        queue = self._queues[worker_id]
        while True:
            item = await queue.get()
            if item is None:
                queue.task_done()
                break
            try:
                self.store.persist_pending(item.call)
                verdict = await self.evaluate_direct(item.call)
                if item.future is not None and not item.future.done():
                    item.future.set_result(verdict)
            except Exception as exc:
                self.store.mark_dead_letter(item.call.call_id, str(exc))
                if item.future is not None and not item.future.done():
                    item.future.set_exception(exc)
            finally:
                queue.task_done()
