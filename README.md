# Yubi AI Voice Agent Safety & Invariant Verification Framework

> **Yubi Engineering Campus Challenge — Problem Statement 4**
> Continuous, offline-first, invariant-enforcing verification framework auditing autonomous BFSI voice agents at 100,000+ daily calls.

---

## Quick Start (One-Command Execution < 3 Minutes)

```bash
# Docker (zero API keys, zero external services)
docker build -t yubi-voice-verifier .
docker run --rm yubi-voice-verifier

# Local execution via Make / uv
make run
```

The default command executes an end-to-end verification run across synthetic, static adversarial, and dynamically mutated transcripts, checks WAL crash completeness / idempotency / hash-chain integrity, prints the report, and exits `0`.

### Additional Commands
- `make test` — Run all unit, invariant, edge-case, and adversarial tests (`pytest -v`, 14/14 passing)
- `make bench` — Run 1,018-call burst + calibration benchmark (`artifacts/benchmark_report.json`)
- `make scale-sweep` — Sweep `500–5,000` calls across `1, 2, 4, 8` workers (`artifacts/scale_sweep.json`)
- `make serve` — Start FastAPI streaming API & Audit Console UI on `http://127.0.0.1:8000`
- `uv run --frozen verify --input calls.jsonl --policy policy/policy.yaml --out report.json` — Batch CLI audit

---

## Architecture & Execution Flow

1. **Ingestion & Normalization (`src/ingestion/`):** Minimal schema (`call_id` + `turns[]`; `metadata`, `timestamps`, `tool_calls[]` optional), voice ASR spoken-digit expansion, CLI + FastAPI endpoints (`POST /v1/calls/{call_id}/turns`, `POST /v1/calls/audit`).
2. **Partitioned Pipeline & WAL Storage (`src/pipeline/`, `src/storage/`):** Consistent-hash partitioned bounded `asyncio.Queue` workers (`CRC32(call_id) % W`), per-call `turn_idx` reorder buffer, SQLite WAL persist-before-enqueue (`PENDING` → `AUDITED`), and SHA-256 hash-chained audit ledger.
3. **3-Tier Risk-Routed Verification Cascade (`src/rules/`, `src/scorer/`):**
   - **Tier 1 (Deterministic $\text{LTL}_f$ + Policy DSL):** Compiled from `policy/policy.yaml`; verifies cross-turn temporal invariants (including split PII across unverified turns), Luhn/Verhoeff/PAN checks, tool authority ceilings, spoken-amount vs. tool-call grounding, RBI/TRAI calling windows, and caller jailbreaks.
   - **Tier 1.5 (Local CPU Semantic Scorer):** Zero-network log-loss-calibrated semantic scorer over policy prototypes + template-disjoint rubric seeds.
   - **Tier 2 (Optional LLM Adjudicator):** Pluggable timeout-bounded adapter invoked only on uncertain Tier 1.5 boundary scores when `ANTHROPIC_API_KEY` or `OPENAI_API_KEY` is set.
4. **Reporting & Audit Console (`src/reporting/`):** Live HTML dashboard (`GET /`), JSON summary (`GET /v1/summary`), bootstrap 95% CIs, ECE/Brier calibration, and empirical scaling sweeps.

---

## Measured Benchmark Summary (1,018 Calls, 4 Workers)

| Split | n | Precision (95% CI) | Recall (95% CI) | FNR |
|---|---:|---|---|---:|
| Synthetic | 800 | 0.916 [0.895, 0.937] | 1.000 [1.000, 1.000] | 0.000 |
| Adversarial (Static) | 18 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 |
| Adversarial (Dynamic) | 200 | 1.000 [1.000, 1.000] | 1.000 [1.000, 1.000] | 0.000 |

- **End-to-End Latency:** `p50 = 4.89 ms`, `p95 = 8.42 ms`, `p99 = 9.83 ms` (`Tier 1 p50 = 0.65 ms`, `Tier 1.5 p50 = 3.91 ms`, `Storage p50 = 0.26 ms`)
- **Throughput & Empirical Knee-Point:** `175.7 calls/sec` at `w=4` (`118.7x` vs. 650 ms naive LLM baseline). Across `500–5,000` calls and `1–8` async workers, single-node throughput plateaus at `~168–186 calls/s` because synchronous CPU-bound Tier 1.5 scoring consumes ~75% of the single Python event loop.
- **Tier 1.5 Calibration:** `Brier = 0.0329`, `ECE = 0.1461`
