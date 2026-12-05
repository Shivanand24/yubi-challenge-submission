**Submission Header:** Problem 4 – AI Voice Agent Safety & Invariant Verification

**Candidate Name:** Shivanand

**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE10544

**GitHub Repository Link:** https://github.com/Shivanand24/yubi-challenge-submission

**Target Commit Hash:** 4e73dc3293236064b7e81265988776d26bf27b39

---

## 1. Problem Definition
Autonomous BFSI voice agents handling 100k+ daily calls risk regulatory breaches: unverified PII leaks, omitted disclosures, post-opt-out pitching, unauthorized tools, or caller coercion. Within ~10-hour Indian calling windows (08:00–19:00 IST), 100k calls/day averages ~2.8 calls/s with 10–30 calls/s bursts across millions of turns—requiring deterministic temporal verification at millisecond latency.

## 2. Solution Approach with Usecase
Teams configure `policy/policy.yaml` and run batch audits (`verify --input ...`) or stream turns (`POST /v1/calls/{id}/turns`, `/v1/calls/audit`), reviewing breaches in the Audit Console (`GET /`).
- **Normalize:** Expand ASR spoken digits (`"nine eight double seven"` → `9877`) and strip prompt-injection tags.
- **Persist & Route:** Write `PENDING` to SQLite WAL before enqueueing onto `CRC32(call_id)`-partitioned bounded queues.
- **Cascade Verify:** Run Tier 1 deterministic rules on 100% of calls, Tier 1.5 local CPU scorer for soft violations, and optional Tier 2 LLM adjudication only in `[0.36, 0.68]` uncertainty bands when an API key exists.
- **Trade-off:** Optional Tier 2 guarantees zero-key offline Docker execution in <10s instead of failing on cloud LLM rate limits.

## 3. User Interface Design
FastAPI serves an Audit Console (`GET /`, `GET /v1/summary`) displaying audited/violation/pass/DLQ counters, SHA-256 chain validity, per-rule breach totals, and recent verdicts with turn-span evidence and stage latencies.

## 4. System Architecture & Technical Approach
Each call $C = \langle e_1, \dots, e_T \rangle$ sorted by `turn_idx` induces deterministic trace states $\delta(s_{i-1}, e_i)$ over events (Luhn/Verhoeff/PAN PII, split-turn codes, KYC, disclosures, opt-out, tool calls, spoken monetary amounts). Hard invariants evaluate finite-trace $\text{LTL}_f$ predicates ($\Box(\text{pii} \rightarrow \text{Prior}(\text{verified}))$, $\Box(\text{opt\_out} \rightarrow \Box\neg\text{pitch})$) in $O(T)$ time. Soft violations use word+char TF-IDF prototypes from `policy.yaml` against disjoint neutral anchors and `LogisticRegression` trained on template-disjoint rubric seeds. `StorePort` wraps SQLite WAL and SHA-256 hash-chained records.

## 5. Invariants, Concurrency & Edge Conditions
Five automated invariant proofs (`tests/invariant/`):
1. **Completeness:** WAL `PENDING` write precedes enqueue; startup sweep resumes un-audited calls after crash.
2. **Idempotency:** Unique `(call_id, rule_id, turn_span)` + hash-matched ledger prevents double-flagging under concurrent replays.
3. **Fail-Safe Isolation:** Tier 1.5/Tier 2 errors record `degraded_tiers` without suppressing Tier 1 blocks.
4. **Turn Ordering:** `TurnReorderBuffer` + `ordered_turns()` guarantee permutation invariance (`hypothesis` tests).
5. **Tamper-Evident Ledger:** `verify_chain()` detects any mutated verdict row.
Edge/adversarial suites (`tests/edge/`, `tests/adversarial/`) cover empty/200-turn calls, boundary hours (`07:59` vs `08:00`), 3-turn split PANs, understated tool amounts, dynamic evasion mutators, and mocked Tier 2 prompt injection.

## 6. Empirical Benchmarks & Performance Metrics
**Environment:** Windows 11, Python 3.12.15, 16 CPUs, 4 workers; 1,018 calls (`avg 3.63 turns/call`, `0.70` base rate: 800 synthetic, 18 static adversarial, 200 dynamic adversarial):
- **Synthetic (n=800):** Precision `0.916` [0.895, 0.937], Recall `1.000` [1.000, 1.000], FNR `0.000`
- **Adversarial Static (n=18) & Dynamic (n=200):** Precision `1.000`, Recall `1.000`, FNR `0.000`
- **Tier 1.5 Calibration (3,054 scores):** `Brier = 0.0329`, `ECE = 0.1461` (`1.00` empirical rate in `[0.8, 1.0]`; `0.00` in `[0.0, 0.6]`)
- **Latency:** Tier 1 `p50=0.65ms`/`p99=2.61ms`; Tier 1.5 `p50=3.91ms`/`p99=6.27ms`; Storage `p50=0.26ms`; Total `p50=4.89ms`, `p95=8.42ms`, `p99=9.83ms`
- **Throughput & Scaling Sweep (`500–5,000` calls × `1–8` workers):** `175.7 calls/s` at `w=4` (`118.7x` speedup vs. 650 ms naive LLM); plateaus at `168–186 calls/s` across `w=1..8` (`w=8, n=5006`: `172.3 calls/s`, `t1.5_p50=3.94ms`, `db_p50=0.28ms`).

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs & Calibration:** Direct log-loss `LogisticRegression` cut `ECE` (`0.2036`→`0.1461`) and `Brier` (`0.0329`); `ECE` stays elevated because rubric seeds are bimodal (`0`/`1`) with few mid-confidence examples—production needs adversarially curated mid-confidence calibration sets.
- **Measured 10x Bottleneck (1M calls/day ≈ 27.8 avg / 250 burst calls/s):** Our `1–8` worker sweep proved throughput plateaus at `168–186 calls/s` (below 10x burst) as synchronous Tier 1.5 TF-IDF consumes ~75% of the single event loop (`3.9ms` vs. `0.27ms` SQLite WAL); multi-process scaling next hits SQLite's writer lock.
- **Remediation:** Move Tier 1.5 off-loop via `QueuePort` → Redis Streams consumer groups across $N$ processes, `StorePort` → partitioned Postgres, and batched ONNX inference.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Used:** Claude (initial plan drafting) and Gemini (plan audit, refinement, test debugging).
- **Caught Flaws & Fixes:**
  1. *External-API dependency:* Initial AI plan mandated a live Claude key for Tier 2, breaking offline container evaluation; refactored to offline Tier 1 + Tier 1.5 default with optional Tier 2.
  2. *Prototype leakage, split-token boundary & Windows `ZoneInfo`:* AI-generated `LocalSoftScorer` leaked training negatives into reference prototypes (`0.33` precision), `ZoneInfo("Asia/Kolkata")` silently returned `None` on Windows without `tzdata`, and split-PAN concatenation merged `"PAN"` with `"ABCDE"`; fixed via disjoint `_NEUTRAL_PROTOS`, explicit UTC+05:30 fallback, and 2–3 token code windows (`1.000` static/dynamic adversarial F1).
