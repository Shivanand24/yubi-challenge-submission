# Voice Agent Safety & Invariant Verification Framework — Build Plan
> Problem Statement 4: an audit/monitoring layer that ingests voice-agent call transcripts and detects policy violations and safety breaches.

---

## Repository Structure (per the challenge's required schema)

```
yubi-challenge-<name>/
├── README.md              # architectural execution flow, run commands
├── SUBMISSION.md          # per the required template
├── Dockerfile             # or pinned lockfile (pyproject.toml + lock)
├── Makefile               # must exist if README advertises `make run`; `docker run` itself must also work standalone, without make, as a fallback
├── src/                   # modular codebase
│   ├── ingestion/          # CLI + HTTP entrypoints for feeding transcripts in
│   ├── rules/              # Tier 1: deterministic invariant checks
│   ├── scorer/             # Tier 1.5 local scorer + optional Tier 2 LLM adjudicator
│   ├── pipeline/
│   ├── storage/
│   └── reporting/          # satisfies SUBMISSION.md §3 "User Interface Design wherever applicable"
├── policy/
│   └── policy.yaml         # declarative rule spec
├── pyproject.toml + lockfile  # strict dependency pinning (Mandate #2)
└── tests/
    ├── unit/
    ├── invariant/
    ├── edge/
    └── adversarial/
```

**Concrete primitives behind `pipeline/` and `storage/`** (named explicitly, since SUBMISSION.md §4 requires justifying data structures/runtime primitives against the workload profile, not just naming folders):
- **Concurrency/partitioning:** per-`call_id` partitioned worker queues (consistent hashing over bounded `asyncio.Queue`s) — turns for the same call always land on the same worker with no global lock, while different calls run in parallel with backpressure. Note this guarantees *no cross-worker race on a call*, but not sequence correctness by itself — see below
- **Turn-sequence correctness (distinct from partitioning):** every turn carries an explicit `turn_idx` (defaulting to arrival order if the sender omits it). A small per-call reorder buffer/watermark holds a turn that arrives out of sequence (e.g. turn 4 before turn 3) until the gap is filled, or the FSM re-evaluates from turns sorted by `turn_idx` rather than arrival order — partitioning alone does not guarantee this, since FIFO delivery within a worker still processes turns in whatever order they arrived over the network
- **Storage:** SQLite in WAL mode (or DuckDB), with a unique `(call_id, rule_id, turn_span)` constraint enforcing idempotency, and SHA-256 hash-chained audit records for tamper-evident provenance
- Both sit behind `QueuePort`/`StorePort` interfaces so a horizontally-scaled swap (Redis Streams / Postgres) can be named as the concrete §7 10x-remediation path without rewriting the default path
- **Crash-completeness gap to close:** an in-memory `asyncio.Queue` loses whatever's buffered if the process is killed — it has no durability of its own. So every incoming call/turn is persisted to SQLite with `status = PENDING` *before* it's acknowledged to the sender or pushed onto the worker queue; on startup or worker recovery, a sweep picks up any stale `PENDING` rows and resumes them. This is what actually makes the completeness invariant (`ingested == audited + dead_letter`) hold across both an in-worker exception and a full process restart — the queue alone doesn't give you that

---

## Why the Architecture Is Built This Way

The LLM is kept as an **optional, pluggable Tier 2**, never a required dependency, because Mandate #1 (one-command execution in 3 minutes) and Mandate #2 (zero-setup container reproducibility) mean the evaluation environment may have no API key and no outbound internet. The pipeline runs fully offline by default:

- **Tier 1 — deterministic rules**, compiled from `policy.yaml`, covering both single-turn checks and stateful/cross-turn invariants (e.g. PII disclosed only after identity verification occurred at a prior turn — not checkable from a single sentence) and tool-call grounding (comparing spoken claims against a `tool_calls[]` field, catching both unauthorized actions and hallucinated commitments)
- **Tier 1.5 — local CPU scorer** (no GPU, no network) for soft violations: manipulative language, false commitments, escalation failures. Two constraints that matter here: (1) it must not be trained directly on the synthetic generator's own templates/vocabulary — doing so overfits to those exact phrasings and collapses on genuinely out-of-sample data, which risks the Mandate #4 generalization check; use either a frozen zero-shot semantic/NLI scorer against the `policy.yaml` violation descriptions, or enforce template-disjoint train/eval splits if a trained classifier is used. (2) it must stay lightweight enough not to blow the 3-minute cold-build budget — CPU-only `onnxruntime` with a small quantized model (~20-90MB) or `scikit-learn` on compact embeddings, with weights baked into the image, not a `torch` + full HuggingFace checkpoint pulled at build/start time
- **Tier 2 — optional LLM adjudicator**, called only on genuinely uncertain Tier 1.5 confidence scores, and only if an API key is present; its absence is the expected default, not an error path

This also answers the realistic workload math: 100,000 calls/day isn't flat — BFSI voice calling runs inside regulatory hours (roughly 8 AM–7 PM), so the real average is closer to ~2.8 calls/sec with 10–30 calls/sec bursts, and at ~20-30 turns/call that's millions of turn-events/day. Calling an LLM on every turn at that volume isn't viable, which is the direct justification for the tiered design (useful material for SUBMISSION.md §7).

---

## Build Phases

### Phase 1 — Core Pipeline
- Transcript schema: only `call_id` and `turns[]` (with `speaker`/`text`) are required; `metadata`, `timestamps`, and `tool_calls[]` are optional with sane defaults, so an out-of-sample transcript or an external opposing agent sending a minimal payload still evaluates cleanly instead of being schema-rejected
- CLI entrypoint: `verify --input <path.jsonl> --policy <policy.yaml> --out <report.json>`
- HTTP entrypoint (FastAPI): `POST /v1/calls/{call_id}/turns` (incremental) and `POST /v1/calls/audit` (full-call) — gives Mandate #4's "stress workloads and live opposing agents" something external to actually call
- Synthetic transcript generator with known-violation ground truth
- Policy DSL compiler: `policy.yaml` → runnable rule/FSM evaluators
- Tier 1 rules implemented, including stateful invariants and tool-call grounding
- Tier 1.5 local scorer implemented per the overfitting/weight constraints above (template-disjoint splits or zero-shot semantic scoring; CPU-only, small, weights baked into the image)
- Tier 2 LLM adjudicator wired behind a swappable interface, invoked only on uncertain cases
- Unit tests per rule and per scorer tier
- **`docker run` / `make run` default command runs a self-contained end-to-end sample + invariant check and exits `0` with a summary report** — it must not start the FastAPI server in the foreground as the default command, since a grader invoking the one-command execution path would hang waiting for a process that never exits. Keep the HTTP server behind a separate explicit `serve` command/mode for live testing
- **Validate cold `docker build` + `docker run` completes within 3 minutes, with no API key present** — do this now, not later

### Phase 2 — Scale & Invariants
- Load generator modeling the realistic bursty workload (not a flat rate)
- Concurrent processing with backpressure handling
- Prove the system invariants Mandate #3/#4 ask for:
  - **Completeness:** no call is silently dropped under worker crashes
  - **Idempotency:** same `call_id` processed twice never double-flags
  - **Fail-safe tier isolation:** a Tier 1.5/Tier 2 failure never suppresses a Tier 1 hard-invariant flag
  - **Strict turn ordering:** out-of-order streaming delivery still evaluates state transitions correctly
  - **Tamper-evident provenance:** every verdict traceable to `call_hash + policy_version + evidence`
- Automated tests for these invariants, including property-based tests and edge cases (empty calls, malformed input, duplicate IDs, extreme lengths, clock skew)

### Phase 3 — Dynamic & Adversarial Generalization (Mandate #4)
- Hand-crafted adversarial transcripts: paraphrased violations, violations split across turns, filler/hedging disguises, prompt-injection attempts against both the voice agent persona and the scorer itself
- A dynamic mutator/generator that produces new adversarial cases on each run, rather than relying only on a fixed static set — this is what proves generalization instead of overfitting to hardcoded lookup tables (explicitly forbidden by Mandate #4)
- Detection rate measured and compared across the easy synthetic set, the static adversarial set, and the dynamic mutator's output

### Phase 4 — Benchmarks (SUBMISSION.md §6/§7)
- Latency percentiles (p50/p95/p99) per stage and end-to-end
- Precision/recall/false-negative-rate across all three test sets, with confidence intervals
- Calibration metrics (ECE/Brier score, calibration curve) for the Tier 1.5 scorer — explicitly named in SUBMISSION.md §6
- Throughput at steady state and burst, at the corrected workload scale
- Speedup: naive "LLM scores every call" baseline vs. the tiered cascade
- 10x-scale bottleneck analysis with a named component and proposed remediation
- Finish the reporting UI (CLI or lightweight FastAPI view) — satisfies §3
- Record environment parameters and baseline data assumptions explicitly (CPU/RAM, worker count, turns/call distribution, violation base rate) — SUBMISSION.md §6 names this as a required element, not implied context

### Phase 5 — SUBMISSION.md & Submission Logistics
- Write SUBMISSION.md to the exact required header and section schema (800-word limit):
  - Header fields: Problem Number & Title, Candidate Name, Institution & Roll Identifier (`College Name | Roll Number`), GitHub Repository Link, Target Commit Hash
  - §1 Problem Definition
  - §2 Solution Approach (step-by-step from user POV, decision trade-offs)
  - §3 User Interface Design (the reporting view from Phase 4)
  - §4 System Architecture (include the FSM/stateful-invariant formulation as the required mathematical/domain formulation)
  - §5 Invariants, Concurrency & Edge Conditions (the five invariants from Phase 2)
  - §6 Empirical Benchmarks (the Phase 4 numbers, including calibration curves)
  - §7 Trade-Off Analysis & Scalability Limits (the 10x bottleneck + tiered-cascade speedup)
  - §8 AI Assistance Audit Log — two required parts: (a) name every LLM engine/AI dev tool actually used during the build, not just the one caught bug, and (b) at least one case where AI generated flawed logic you caught and fixed — the external-API-as-hard-dependency issue from this plan's own revision history is a real, usable example
- With 8 sections plus the header, the 800-word limit leaves roughly 85-95 words per section — keep a running scratch log of decisions and AI-caught bugs during Phases 1-4 rather than reconstructing §7/§8 from memory at the end, and run a final word count check before freezing
- Confirm one-command execution still completes within 3 minutes on a fresh clone (should already be known-good from Phase 1)
- Submission logistics: freeze the target commit SHA, confirm the repo is public/reviewer-accessible, submit name + roll number + problem ID + repo URL + commit SHA to the coordinator before Sunday 5:00 PM IST, do not push again after freezing

---

## Evaluation Criteria Mapping (the challenge's own grading weights)

| Pillar | Weight | Primarily proven in |
|---|---|---|
| Correctness & System Invariants | 35% | Phases 1–3 |
| Software Engineering Rigor & Maintainability | 25% | Phases 1–2 (clean modular code, reproducibility, tests) |
| Performance Optimization & Quantitative Depth | 20% | Phase 4 |
| Technical Defense & Architectural Mastery | 20% | Phase 5, built on decisions made throughout |