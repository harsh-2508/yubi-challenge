"""Console summary, JSON telemetry export, and self-contained HTML compliance dashboard."""

from __future__ import annotations

from dataclasses import asdict
import json
from pathlib import Path

from src.simulation.orchestrator import SimulationSummary


def print_console_summary(summary: SimulationSummary) -> None:
    """Render structured executive metrics to stdout."""
    print("=" * 78)
    print("YUBI AUTONOMOUS PORTFOLIO MANAGEMENT SYSTEM (50 ACCOUNTS x 2-YEAR HORIZON)")
    print("=" * 78)
    print(
        f"Mode: {'ADVERSARIAL STRESS' if summary.adversarial_mode else 'STANDARD MULTI-AGENT'} | "
        f"Accounts: {summary.num_accounts} | Horizon: {summary.num_days} days | Seed: {summary.seed}"
    )
    print(
        f"Runtime: {summary.wall_time_seconds:.3f}s ({summary.account_days_per_sec:,.1f} acct-days/sec) | "
        f"Latency p50={summary.p50_account_tick_ms:.3f}ms p95={summary.p95_account_tick_ms:.3f}ms "
        f"p99={summary.p99_account_tick_ms:.3f}ms"
    )
    print("-" * 78)
    print(f"Initial Total AUM      : ${summary.total_initial_aum:,.2f}")
    print(f"Final Total AUM        : ${summary.total_final_aum:,.2f} ({summary.aggregate_return_pct:+.2f}%)")
    print(f"Mean Account Sharpe    : {summary.mean_account_sharpe:.3f} | Mean Sortino: {summary.mean_account_sortino:.3f}")
    print(f"Worst Account Drawdown : {summary.worst_account_max_drawdown:.2f}%")
    print("-" * 78)
    print(f"Compliance Breaches    : {summary.total_compliance_breaches}  [TARGET: 0]")
    print(f"Unsuitable Trades      : {summary.total_unsuitable_trades}  [TARGET: 0]")
    print(f"Executed Fills         : {summary.total_fills:,}")
    print(f"Rejected Proposals     : {summary.total_rejected_proposals:,}")
    print(f"Auto-Remediations      : {summary.total_remediation_orders:,}")
    print(f"Corrupted Ticks Caught : {summary.corrupted_ticks_sanitized}")
    print(f"SHA-256 Audit Chain    : {'VERIFIED' if summary.audit_chain_verified else 'FAILED'}")
    print("-" * 78)
    print("Risk Profile Breakdown:")
    for prof, stats in summary.profile_stats.items():
        print(
            f"  {prof:<22} n={int(stats['count']):<2} | "
            f"AvgRet={stats['mean_return_pct']:+6.2f}% | "
            f"Sharpe={stats['mean_sharpe']:5.3f} | "
            f"MaxDD={stats['max_drawdown_pct']:5.2f}%"
        )
    print("=" * 78)


def export_reports(summary: SimulationSummary, output_dir: str | Path) -> tuple[Path, Path]:
    """Write machine-readable JSON telemetry and an interactive HTML executive dashboard."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "simulation_report.json"
    payload = asdict(summary)
    payload["breach_details"] = [v.model_dump(mode="json") for v in summary.breach_details]
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    html_path = out / "dashboard.html"
    nav_points = summary.aggregate_nav_curve
    min_nav = min(nav_points) if nav_points else 0.0
    max_nav = max(nav_points) if nav_points else 1.0
    span = max(max_nav - min_nav, 1.0)
    svg_w, svg_h = 860, 220
    coords = []
    for idx, val in enumerate(nav_points):
        x = (idx / max(len(nav_points) - 1, 1)) * (svg_w - 20) + 10
        y = svg_h - 15 - ((val - min_nav) / span) * (svg_h - 30)
        coords.append(f"{x:.1f},{y:.1f}")
    polyline = " ".join(coords)

    rows_html = "\n".join(
        f"<tr><td>{a['account_id']}</td><td>{a['risk_profile']}</td>"
        f"<td>${a['initial_nav']:,.0f}</td><td>${a['final_nav']:,.0f}</td>"
        f"<td>{a['return_pct']:+.2f}%</td><td>{a['sharpe']:.3f}</td>"
        f"<td>{a['max_drawdown_pct']:.2f}%</td><td>{a['breaches']}</td></tr>"
        for a in summary.account_summaries
    )

    html = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<title>Yubi Autonomous Portfolio Management Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0b1020; color: #e6ebf5; margin: 24px; }}
  h1 {{ margin-bottom: 4px; }}
  .sub {{ color: #9aa7c2; margin-bottom: 20px; }}
  .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 20px; }}
  .card {{ background: #141b33; border: 1px solid #243055; border-radius: 10px; padding: 14px; }}
  .label {{ color: #9aa7c2; font-size: 12px; text-transform: uppercase; }}
  .val {{ font-size: 22px; font-weight: 700; margin-top: 6px; }}
  .ok {{ color: #34d399; }}
  .panel {{ background: #141b33; border: 1px solid #243055; border-radius: 10px; padding: 16px; margin-bottom: 20px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 13px; }}
  th, td {{ padding: 8px 10px; border-bottom: 1px solid #243055; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
</style>
</head>
<body>
  <h1>Yubi Wealth — Autonomous Portfolio Management System</h1>
  <div class="sub">{summary.num_accounts} Client Accounts &times; {summary.num_days} Trading Days | Audit Chain: {'VERIFIED' if summary.audit_chain_verified else 'FAILED'}</div>
  <div class="grid">
    <div class="card"><div class="label">Compliance Breaches</div><div class="val ok">{summary.total_compliance_breaches}</div></div>
    <div class="card"><div class="label">Unsuitable Trades</div><div class="val ok">{summary.total_unsuitable_trades}</div></div>
    <div class="card"><div class="label">Final Total AUM</div><div class="val">${summary.total_final_aum:,.0f}</div></div>
    <div class="card"><div class="label">Mean Sharpe / Max DD</div><div class="val">{summary.mean_account_sharpe:.2f} / {summary.worst_account_max_drawdown:.1f}%</div></div>
  </div>
  <div class="panel">
    <h3>Aggregate AUM Trajectory (2-Year Horizon)</h3>
    <svg width="{svg_w}" height="{svg_h}" viewBox="0 0 {svg_w} {svg_h}">
      <polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{polyline}" />
    </svg>
  </div>
  <div class="panel">
    <h3>50-Account Ledger &amp; Compliance Matrix</h3>
    <table>
      <thead><tr><th>Account</th><th>Profile</th><th>Initial AUM</th><th>Final AUM</th><th>Return</th><th>Sharpe</th><th>Max DD</th><th>Breaches</th></tr></thead>
      <tbody>{rows_html}</tbody>
    </table>
  </div>
</body>
</html>"""
    html_path.write_text(html, encoding="utf-8")
    return json_path, html_path
