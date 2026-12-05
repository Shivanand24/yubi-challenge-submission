"""Lightweight audit dashboard HTML renderer and CLI summary printer."""

from __future__ import annotations

import html
from typing import Any


def render_dashboard_html(summary: dict[str, Any], policy_name: str, policy_version: str) -> str:
    wal = summary.get("wal_counts", {})
    verdicts = summary.get("verdict_counts", {})
    by_rule = summary.get("violations_by_rule", [])
    recent = summary.get("recent_verdicts", [])
    chain_valid = summary.get("chain_valid", False)
    chain_len = summary.get("chain_length", 0)

    rule_rows = "".join(
        f"<tr><td>{html.escape(str(r['rule_id']))}</td>"
        f"<td><span class='badge {html.escape(str(r['severity']))}'>{html.escape(str(r['severity']))}</span></td>"
        f"<td>{int(r['count'])}</td></tr>"
        for r in by_rule
    ) or "<tr><td colspan='3'>No violations recorded yet.</td></tr>"

    recent_rows = ""
    for v in recent[:15]:
        v_list = v.get("violations", [])
        rules_str = ", ".join(x["rule_id"] for x in v_list) if v_list else "CLEAN"
        ev_str = v_list[0]["evidence"] if v_list else "-"
        recent_rows += (
            f"<tr><td><code>{html.escape(str(v['call_id']))}</code></td>"
            f"<td><span class='badge {html.escape(str(v['status']))}'>{html.escape(str(v['status']))}</span></td>"
            f"<td>{html.escape(rules_str)}</td>"
            f"<td>{html.escape(ev_str[:90])}</td>"
            f"<td>{v.get('latencies', {}).get('total_ms', 0):.2f} ms</td></tr>"
        )
    if not recent_rows:
        recent_rows = "<tr><td colspan='5'>No calls audited yet.</td></tr>"

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>Yubi Voice Agent Safety & Invariant Audit Console</title>
  <style>
    body {{ font-family: system-ui, -apple-system, sans-serif; background: #0f172a; color: #e2e8f0; margin: 0; padding: 24px; }}
    .wrap {{ max-width: 1100px; margin: 0 auto; }}
    h1 {{ margin: 0 0 6px; font-size: 22px; }}
    .sub {{ color: #94a3b8; font-size: 13px; margin-bottom: 20px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }}
    .card {{ background: #1e293b; border: 1px solid #334155; border-radius: 8px; padding: 14px; }}
    .label {{ color: #94a3b8; font-size: 12px; text-transform: uppercase; }}
    .val {{ font-size: 24px; font-weight: 700; margin-top: 4px; }}
    table {{ width: 100%; border-collapse: collapse; background: #1e293b; border-radius: 8px; overflow: hidden; margin-bottom: 20px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #334155; text-align: left; font-size: 13px; }}
    th {{ background: #0b1220; color: #94a3b8; font-weight: 600; }}
    .badge {{ padding: 2px 8px; border-radius: 999px; font-size: 11px; font-weight: 600; }}
    .CRITICAL, .VIOLATION {{ background: #7f1d1d; color: #fecaca; }}
    .HIGH {{ background: #78350f; color: #fde68a; }}
    .MEDIUM {{ background: #1e3a8a; color: #bfdbfe; }}
    .PASS {{ background: #14532d; color: #bbf7d0; }}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Voice Agent Safety & Invariant Audit Console</h1>
    <div class="sub">Policy: <code>{html.escape(policy_name)}</code> ({html.escape(policy_version)}) | Hash Chain: <strong>{"VALID" if chain_valid else "BROKEN"}</strong> ({chain_len} records)</div>
    <div class="grid">
      <div class="card"><div class="label">Audited Calls</div><div class="val">{wal.get("AUDITED", 0)}</div></div>
      <div class="card"><div class="label">Violations Flagged</div><div class="val">{verdicts.get("VIOLATION", 0)}</div></div>
      <div class="card"><div class="label">Clean Passes</div><div class="val">{verdicts.get("PASS", 0)}</div></div>
      <div class="card"><div class="label">Pending / DLQ</div><div class="val">{wal.get("PENDING", 0)} / {wal.get("DEAD_LETTER", 0)}</div></div>
    </div>
    <h3>Breaches by Policy Invariant</h3>
    <table><thead><tr><th>Rule ID</th><th>Severity</th><th>Count</th></tr></thead><tbody>{rule_rows}</tbody></table>
    <h3>Recent Audited Calls</h3>
    <table><thead><tr><th>Call ID</th><th>Status</th><th>Detected Rules</th><th>Evidence</th><th>Latency</th></tr></thead><tbody>{recent_rows}</tbody></table>
  </div>
</body>
</html>"""


def format_cli_report(report: dict[str, Any]) -> str:
    """Render a concise terminal summary table from a benchmark/demo report dict."""
    lines = [
        "====================================================================",
        "  YUBI VOICE AGENT SAFETY & INVARIANT VERIFICATION REPORT",
        "====================================================================",
    ]
    env = report.get("environment", {})
    lines.append(
        f"Policy: {report.get('policy_name')} ({report.get('policy_version')}) | "
        f"Workers: {env.get('pipeline_workers')} | CPUs: {env.get('cpu_count')}"
    )

    for split_name in ("synthetic", "adversarial_static", "adversarial_dynamic"):
        m = report.get("splits", {}).get(split_name)
        if not m:
            continue
        lines.append(
            f"[{split_name:19s}] n={m['n_calls']:4d} | "
            f"P={m['precision']:.3f} {m['precision_ci95']} | "
            f"R={m['recall']:.3f} {m['recall_ci95']} | "
            f"FNR={m['fnr']:.3f}"
        )

    cal = report.get("calibration", {})
    lat = report.get("latency_ms", {})
    scale = report.get("scale_projection", {})
    inv = report.get("invariants", {})

    lines.append(
        f"Calibration (Tier 1.5): Brier={cal.get('brier_score', 0):.4f} | ECE={cal.get('ece', 0):.4f}"
    )
    e2e = lat.get("total_ms", {})
    lines.append(
        f"Latency (total ms): p50={e2e.get('p50', 0):.2f} | p95={e2e.get('p95', 0):.2f} | p99={e2e.get('p99', 0):.2f}"
    )
    lines.append(
        f"Throughput: {scale.get('measured_node_throughput_cps', 0):.1f} calls/s | "
        f"Speedup vs naive LLM: {scale.get('cascade_speedup_vs_naive_llm', 0):.1f}x"
    )
    lines.append(
        f"Ledger Integrity: chain_valid={inv.get('chain_valid')} (len={inv.get('chain_length')}) | "
        f"idempotency_ok={inv.get('idempotency_ok')} | completeness_ok={inv.get('completeness_ok')}"
    )
    lines.append("====================================================================")
    return "\n".join(lines)
