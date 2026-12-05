"""Command-line entrypoint for batch verification, end-to-end demo, benchmarks, and serving."""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from pathlib import Path
from typing import Any

import uvicorn

from src.adversarial.mutator import build_static_adversarial_set, generate_dynamic_adversarial_set
from src.ingestion.api import create_app
from src.ingestion.generator import LabeledCall, generate_synthetic_dataset
from src.models import CallTranscript
from src.pipeline.orchestrator import PartitionedVerificationPipeline
from src.reporting.dashboard import format_cli_report
from src.reporting.metrics import (
    build_scale_projection,
    collect_environment_info,
    compute_calibration_metrics,
    evaluate_detection_metrics,
    latency_percentiles,
)
from src.rules.fsm import Tier1Verifier
from src.rules.policy_compiler import compile_policy
from src.scorer.local_scorer import LocalSoftScorer
from src.storage.sqlite_store import SQLiteAuditStore


async def _run_suite(
    *,
    policy_path: Path,
    db_path: Path,
    synthetic_count: int,
    dynamic_adv_count: int,
    num_workers: int,
) -> dict[str, Any]:
    if db_path.exists():
        db_path.unlink()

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
        queue_capacity_per_worker=512,
    )
    await pipeline.start()

    try:
        syn = generate_synthetic_dataset(count=synthetic_count, seed=42)
        adv_static = build_static_adversarial_set()
        adv_dyn = generate_dynamic_adversarial_set(count=dynamic_adv_count, seed=None)
        all_labeled: list[LabeledCall] = syn + adv_static + adv_dyn

        t0 = time.perf_counter()
        verdicts = await pipeline.submit_many([item.call for item in all_labeled], timeout_s=180.0)
        elapsed_s = max(time.perf_counter() - t0, 1e-6)

        # Verify idempotency invariant by re-submitting first 20 calls
        sample_replays = [item.call for item in all_labeled[: min(20, len(all_labeled))]]
        await pipeline.submit_many(sample_replays, timeout_s=10.0)

        # Verify completeness invariant (ingested == audited + dlq) & hash chain
        summary = store.get_summary()
        audited_cnt = summary["wal_counts"].get("AUDITED", 0)
        dlq_cnt = summary["wal_counts"].get("DEAD_LETTER", 0)
        completeness_ok = (audited_cnt + dlq_cnt) == len(all_labeled)
        chain_ok, chain_len = store.verify_chain()
        idempotency_ok = chain_len == len(all_labeled)

        verdict_map = {v.call_id: v for v in verdicts}
        syn_verdicts = [verdict_map[item.call.call_id] for item in syn]
        static_verdicts = [verdict_map[item.call.call_id] for item in adv_static]
        dyn_verdicts = [verdict_map[item.call.call_id] for item in adv_dyn]

        lat_dict = {
            "tier1_ms": latency_percentiles([v.latencies.tier1_ms for v in verdicts]),
            "tier1_5_ms": latency_percentiles([v.latencies.tier1_5_ms for v in verdicts]),
            "storage_ms": latency_percentiles([v.latencies.storage_ms for v in verdicts]),
            "total_ms": latency_percentiles([v.latencies.total_ms for v in verdicts]),
        }

        throughput = len(all_labeled) / elapsed_s
        report = {
            "policy_name": policy.name,
            "policy_version": policy.policy_hash,
            "environment": collect_environment_info(num_workers=num_workers, labeled=all_labeled),
            "splits": {
                "synthetic": evaluate_detection_metrics(syn, syn_verdicts),
                "adversarial_static": evaluate_detection_metrics(adv_static, static_verdicts),
                "adversarial_dynamic": evaluate_detection_metrics(adv_dyn, dyn_verdicts),
            },
            "calibration": compute_calibration_metrics(all_labeled, verdicts),
            "latency_ms": lat_dict,
            "scale_projection": build_scale_projection(throughput, lat_dict["total_ms"]["mean"]),
            "invariants": {
                "completeness_ok": completeness_ok,
                "idempotency_ok": idempotency_ok,
                "chain_valid": chain_ok,
                "chain_length": chain_len,
                "backpressure_events": pipeline.backpressure_events,
            },
        }
        return report
    finally:
        await pipeline.stop()
        store.close()


async def _verify_file(input_path: Path, policy_path: Path, out_path: Path) -> dict[str, Any]:
    policy = compile_policy(policy_path)
    store = SQLiteAuditStore(":memory:")
    pipeline = PartitionedVerificationPipeline(
        policy=policy,
        store=store,
        tier1=Tier1Verifier(policy),
        tier1_5=LocalSoftScorer(policy),
        num_workers=4,
    )
    await pipeline.start()
    try:
        calls: list[CallTranscript] = []
        for idx, line in enumerate(input_path.read_text(encoding="utf-8").splitlines()):
            stripped = line.strip()
            if not stripped:
                continue
            raw = json.loads(stripped)
            if "call_id" not in raw:
                raw["call_id"] = f"line-{idx}"
            calls.append(CallTranscript.model_validate(raw))

        verdicts = await pipeline.submit_many(calls, timeout_s=30.0)
        summary = store.get_summary()
        output = {
            "policy_name": policy.name,
            "policy_version": policy.policy_hash,
            "total_calls": len(verdicts),
            "summary": summary,
            "verdicts": [v.model_dump() for v in verdicts],
        }
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(output, indent=2), encoding="utf-8")
        return output
    finally:
        await pipeline.stop()
        store.close()


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="verify", description="Yubi Voice Agent Safety & Invariant Verifier")
    sub = parser.add_subparsers(dest="command", required=True)

    p_demo = sub.add_parser("run-demo", help="Run end-to-end sample, adversarial, and invariant verification")
    p_demo.add_argument("--policy", default="policy/policy.yaml")
    p_demo.add_argument("--out", default="artifacts/demo_report.json")
    p_demo.add_argument("--db", default="artifacts/demo_audit.db")

    p_ver = sub.add_parser("verify", help="Verify a JSONL file of call transcripts")
    p_ver.add_argument("--input", required=True)
    p_ver.add_argument("--policy", default="policy/policy.yaml")
    p_ver.add_argument("--out", required=True)

    p_bench = sub.add_parser("benchmark", help="Run high-volume burst benchmark and calibration report")
    p_bench.add_argument("--calls", type=int, default=1000)
    p_bench.add_argument("--workers", type=int, default=4)
    p_bench.add_argument("--policy", default="policy/policy.yaml")
    p_bench.add_argument("--out", default="artifacts/benchmark_report.json")
    p_bench.add_argument("--db", default="artifacts/bench_audit.db")

    p_sweep = sub.add_parser("scale-sweep", help="Sweep call volume and worker count to measure knee-point")
    p_sweep.add_argument("--volumes", default="500,1000,2000,5000")
    p_sweep.add_argument("--workers", default="1,2,4,8")
    p_sweep.add_argument("--policy", default="policy/policy.yaml")
    p_sweep.add_argument("--out", default="artifacts/scale_sweep.json")

    p_srv = sub.add_parser("serve", help="Start FastAPI streaming API & audit UI")
    p_srv.add_argument("--host", default="127.0.0.1")
    p_srv.add_argument("--port", type=int, default=8000)
    p_srv.add_argument("--policy", default="policy/policy.yaml")
    p_srv.add_argument("--db", default="artifacts/audit.db")

    args = parser.parse_args(argv)

    if args.command == "run-demo":
        report = asyncio.run(
            _run_suite(
                policy_path=Path(args.policy),
                db_path=Path(args.db),
                synthetic_count=120,
                dynamic_adv_count=36,
                num_workers=4,
            )
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(format_cli_report(report))
        inv = report["invariants"]
        if not (inv["completeness_ok"] and inv["idempotency_ok"] and inv["chain_valid"]):
            return 1
        return 0

    if args.command == "verify":
        res = asyncio.run(_verify_file(Path(args.input), Path(args.policy), Path(args.out)))
        print(f"Audited {res['total_calls']} calls -> {args.out}")
        return 0

    if args.command == "benchmark":
        syn_n = max(12, int(args.calls * 0.8))
        dyn_n = max(6, args.calls - syn_n)
        report = asyncio.run(
            _run_suite(
                policy_path=Path(args.policy),
                db_path=Path(args.db),
                synthetic_count=syn_n,
                dynamic_adv_count=dyn_n,
                num_workers=args.workers,
            )
        )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(format_cli_report(report))
        return 0

    if args.command == "scale-sweep":
        volumes = [int(v.strip()) for v in args.volumes.split(",") if v.strip()]
        worker_counts = [int(w.strip()) for w in args.workers.split(",") if w.strip()]
        sweep_rows: list[dict[str, Any]] = []
        for w in worker_counts:
            for vol in volumes:
                res = asyncio.run(
                    _run_suite(
                        policy_path=Path(args.policy),
                        db_path=Path(f"artifacts/sweep_w{w}_n{vol}.db"),
                        synthetic_count=int(vol * 0.8),
                        dynamic_adv_count=vol - int(vol * 0.8),
                        num_workers=w,
                    )
                )
                row = {
                    "workers": w,
                    "calls": res["environment"]["dataset_calls"],
                    "throughput_cps": res["scale_projection"]["measured_node_throughput_cps"],
                    "p50_ms": res["latency_ms"]["total_ms"]["p50"],
                    "p95_ms": res["latency_ms"]["total_ms"]["p95"],
                    "p99_ms": res["latency_ms"]["total_ms"]["p99"],
                    "tier1_5_p50_ms": res["latency_ms"]["tier1_5_ms"]["p50"],
                    "storage_p50_ms": res["latency_ms"]["storage_ms"]["p50"],
                    "storage_p99_ms": res["latency_ms"]["storage_ms"]["p99"],
                    "backpressure_events": res["invariants"]["backpressure_events"],
                }
                sweep_rows.append(row)
                print(
                    f"w={w} calls={vol+6:5d} -> {row['throughput_cps']:6.1f} calls/s | "
                    f"p50={row['p50_ms']:5.2f}ms p95={row['p95_ms']:5.2f}ms p99={row['p99_ms']:5.2f}ms | "
                    f"t1.5_p50={row['tier1_5_p50_ms']:4.2f}ms db_p50={row['storage_p50_ms']:4.2f}ms "
                    f"bp={row['backpressure_events']}"
                )
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps({"sweep": sweep_rows}, indent=2), encoding="utf-8")
        return 0

    if args.command == "serve":
        app = create_app(policy_path=args.policy, db_path=args.db)
        uvicorn.run(app, host=args.host, port=args.port)
        return 0

    return 1


def verify_entrypoint(argv: list[str] | None = None) -> int:
    """Direct entrypoint for `verify --input ... --policy ... --out ...`."""
    raw_args = sys.argv[1:] if argv is None else argv
    if raw_args and raw_args[0] in {"run-demo", "verify", "benchmark", "serve", "-h", "--help"}:
        return main(raw_args)
    return main(["verify", *raw_args])


if __name__ == "__main__":
    sys.exit(main())
