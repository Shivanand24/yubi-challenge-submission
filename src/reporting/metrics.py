"""Statistical evaluation, calibration metrics (ECE/Brier), and 10x scale analysis."""

from __future__ import annotations

import os
import platform
import random
from typing import Any

import numpy as np

from src.ingestion.generator import LabeledCall
from src.models import AuditVerdict


def latency_percentiles(values: list[float]) -> dict[str, float]:
    if not values:
        return {"p50": 0.0, "p95": 0.0, "p99": 0.0, "mean": 0.0}
    arr = np.array(values, dtype=np.float64)
    return {
        "p50": round(float(np.percentile(arr, 50)), 4),
        "p95": round(float(np.percentile(arr, 95)), 4),
        "p99": round(float(np.percentile(arr, 99)), 4),
        "mean": round(float(np.mean(arr)), 4),
    }


def _prf_from_pairs(pairs: list[tuple[set[str], set[str]]]) -> tuple[float, float, float, float]:
    tp = fp = fn = 0
    for expected, predicted in pairs:
        tp += len(expected & predicted)
        fp += len(predicted - expected)
        fn += len(expected - predicted)
    prec = tp / (tp + fp) if (tp + fp) > 0 else 1.0
    rec = tp / (tp + fn) if (tp + fn) > 0 else 1.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    fnr = fn / (tp + fn) if (tp + fn) > 0 else 0.0
    return prec, rec, f1, fnr


def evaluate_detection_metrics(
    labeled: list[LabeledCall],
    verdicts: list[AuditVerdict],
    bootstrap_samples: int = 300,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute rule-level precision/recall/FNR with 95% bootstrap confidence intervals."""
    verdict_by_id = {v.call_id: v for v in verdicts}
    pairs: list[tuple[set[str], set[str]]] = []
    for item in labeled:
        v = verdict_by_id.get(item.call.call_id)
        predicted = {viol.rule_id for viol in v.violations} if v else set()
        pairs.append((item.expected_rules, predicted))

    prec, rec, f1, fnr = _prf_from_pairs(pairs)

    rng = random.Random(seed)
    precs: list[float] = []
    recs: list[float] = []
    fnrs: list[float] = []
    n = len(pairs)
    if n > 0:
        for _ in range(bootstrap_samples):
            sample = [pairs[rng.randrange(n)] for _ in range(n)]
            p_b, r_b, _, fnr_b = _prf_from_pairs(sample)
            precs.append(p_b)
            recs.append(r_b)
            fnrs.append(fnr_b)

    def _ci(arr: list[float]) -> list[float]:
        if not arr:
            return [0.0, 0.0]
        return [
            round(float(np.percentile(arr, 2.5)), 4),
            round(float(np.percentile(arr, 97.5)), 4),
        ]

    return {
        "n_calls": n,
        "precision": round(prec, 4),
        "precision_ci95": _ci(precs),
        "recall": round(rec, 4),
        "recall_ci95": _ci(recs),
        "f1": round(f1, 4),
        "fnr": round(fnr, 4),
        "fnr_ci95": _ci(fnrs),
    }


def compute_calibration_metrics(
    labeled: list[LabeledCall],
    verdicts: list[AuditVerdict],
    n_bins: int = 5,
) -> dict[str, Any]:
    """Compute Brier Score, Expected Calibration Error (ECE), and reliability bins for Tier 1.5."""
    verdict_by_id = {v.call_id: v for v in verdicts}
    probs: list[float] = []
    labels: list[int] = []

    for item in labeled:
        v = verdict_by_id.get(item.call.call_id)
        if not v or not v.soft_scores:
            continue
        for rule_id, prob in v.soft_scores.items():
            probs.append(float(prob))
            labels.append(1 if rule_id in item.expected_rules else 0)

    if not probs:
        return {"n_predictions": 0, "brier_score": 0.0, "ece": 0.0, "bins": []}

    p_arr = np.array(probs, dtype=np.float64)
    y_arr = np.array(labels, dtype=np.float64)
    brier = float(np.mean((p_arr - y_arr) ** 2))

    ece = 0.0
    bins_out: list[dict[str, Any]] = []
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    for b in range(n_bins):
        lo, hi = float(edges[b]), float(edges[b + 1])
        mask = (p_arr >= lo) & (p_arr <= hi if b == n_bins - 1 else p_arr < hi)
        cnt = int(np.sum(mask))
        if cnt == 0:
            bins_out.append({"range": f"[{lo:.1f},{hi:.1f}]", "count": 0, "avg_conf": None, "empirical_freq": None})
            continue
        avg_conf = float(np.mean(p_arr[mask]))
        emp_freq = float(np.mean(y_arr[mask]))
        ece += (cnt / len(p_arr)) * abs(avg_conf - emp_freq)
        bins_out.append(
            {
                "range": f"[{lo:.1f},{hi:.1f}]",
                "count": cnt,
                "avg_conf": round(avg_conf, 4),
                "empirical_freq": round(emp_freq, 4),
            }
        )

    return {
        "n_predictions": len(probs),
        "brier_score": round(brier, 4),
        "ece": round(ece, 4),
        "bins": bins_out,
    }


def collect_environment_info(num_workers: int, labeled: list[LabeledCall]) -> dict[str, Any]:
    avg_turns = (
        sum(len(item.call.turns) for item in labeled) / len(labeled) if labeled else 0.0
    )
    viol_calls = sum(1 for item in labeled if item.expected_rules)
    return {
        "os": platform.platform(),
        "python_version": platform.python_version(),
        "cpu_count": os.cpu_count() or 1,
        "pipeline_workers": num_workers,
        "dataset_calls": len(labeled),
        "avg_turns_per_call": round(avg_turns, 2),
        "violation_base_rate": round(viol_calls / len(labeled), 4) if labeled else 0.0,
    }


def build_scale_projection(throughput_calls_per_sec: float, mean_total_ms: float) -> dict[str, Any]:
    """Model 1x (100k calls/day BFSI window) and 10x (1M calls/day) headroom + speedup."""
    naive_llm_ms_per_call = 650.0  # conservative external LLM API RTT
    speedup = round(naive_llm_ms_per_call / max(mean_total_ms, 0.01), 2)
    return {
        "1x_bfsi_window_avg_cps": 2.78,   # 100k calls / 10h calling window (08:00-19:00)
        "1x_bfsi_burst_cps": 25.0,
        "10x_bfsi_window_avg_cps": 27.78, # 1M calls / 10h
        "10x_bfsi_burst_cps": 250.0,
        "measured_node_throughput_cps": round(throughput_calls_per_sec, 2),
        "cascade_speedup_vs_naive_llm": speedup,
        "10x_primary_bottleneck": "Single-process asyncio event-loop CPU saturation in Tier 1.5 TF-IDF/scoring (~172-185 calls/s plateau across 1-8 async workers), followed by SQLite single-writer lock across worker processes",
        "10x_remediation": "Move Tier 1.5 off the event loop into multi-process workers via QueuePort->Redis Streams, swap StorePort->partitioned Postgres, and batch ONNX inference",
    }
