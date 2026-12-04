"""Console summary, JSON telemetry export, and offline dark-theme executive dashboard."""

from __future__ import annotations

from dataclasses import asdict
import html
import json
from pathlib import Path
from typing import List, Sequence

from src.simulation.orchestrator import SimulationSummary


def _safe_json_for_script(obj: object) -> str:
    """Serialize JSON safely for inline <script> blocks without </script> XSS breakouts."""
    return (
        json.dumps(obj)
        .replace("<", "\\u003c")
        .replace(">", "\\u003e")
        .replace("&", "\\u0026")
    )


def print_console_summary(summary: SimulationSummary) -> None:
    """Render structured executive, financial, and compliance metrics to stdout."""
    print("=" * 82)
    print("YUBI AUTONOMOUS PORTFOLIO MANAGEMENT SYSTEM (50 ACCOUNTS x 2-YEAR HORIZON)")
    print("=" * 82)
    print(
        f"Mode: {'ADVERSARIAL STRESS' if summary.adversarial_mode else 'STANDARD MULTI-AGENT'} | "
        f"Accounts: {summary.num_accounts} | Horizon: {summary.num_days} days | Seed: {summary.seed}"
    )
    print(
        f"Runtime: {summary.wall_time_seconds:.3f}s ({summary.account_days_per_sec:,.1f} acct-days/sec) | "
        f"Latency p50={summary.p50_account_tick_ms:.3f}ms p95={summary.p95_account_tick_ms:.3f}ms "
        f"p99={summary.p99_account_tick_ms:.3f}ms"
    )
    print("-" * 82)
    print(f"Initial Total AUM          : ${summary.total_initial_aum:,.2f}")
    print(f"Net External Cashflows     : ${summary.net_external_cashflows:+,.2f}")
    print(f"Net Investment P&L         : ${summary.net_investment_pnl:+,.2f}")
    print(f"Final Total AUM            : ${summary.total_final_aum:,.2f}")
    print("-" * 82)
    print(
        f"Aggregate TWR (Net Fees)   : {summary.aggregate_twr_pct:+.2f}% "
        f"(Ann: {summary.annualized_twr_pct:+.2f}% | Vol: {summary.annualized_volatility_pct:.2f}%)"
    )
    print(
        f"Aggregate Sharpe / Sortino : {summary.aggregate_sharpe:.3f} / {summary.aggregate_sortino:.3f} "
        f"| Agg MaxDD (TWR): {summary.aggregate_max_drawdown_pct:.2f}%"
    )
    print(
        f"Passive 60/40 Benchmark    : {summary.benchmark_twr_pct:+.2f}% "
        f"(Ann: {summary.benchmark_annualized_pct:+.2f}% | Vol: {summary.benchmark_volatility_pct:.2f}% | "
        f"Sharpe: {summary.benchmark_sharpe:.3f} | MaxDD: {summary.benchmark_max_drawdown_pct:.2f}%)"
    )
    print(f"Excess Ann Return vs Bench : {summary.excess_annualized_return_pct:+.2f}%")
    print(
        f"Mean Account TWR / Sharpe  : {summary.mean_account_twr_pct:+.2f}% / {summary.mean_account_sharpe:.3f} "
        f"| Worst Account MaxDD: {summary.worst_account_max_drawdown:.2f}%"
    )
    print(
        f"Total Transaction Costs    : ${summary.total_transaction_costs_usd:,.2f} "
        f"| Mean Ann Turnover: {summary.mean_annualized_turnover_pct:.1f}%"
    )
    print("-" * 82)
    print(f"Guard Compliance Breaches  : {summary.total_compliance_breaches}  [TARGET: 0]")
    print(f"Independent Oracle Breaches: {summary.oracle_compliance_breaches}  [TARGET: 0]")
    print(f"Unsuitable Trades          : {summary.total_unsuitable_trades}  [TARGET: 0]")
    print(f"Executed Fills             : {summary.total_fills:,}")
    print(f"Rejected Proposals         : {summary.total_rejected_proposals:,}")
    print(f"Auto-Remediations          : {summary.total_remediation_orders:,}")
    print(f"Corrupted Ticks Caught     : {summary.corrupted_ticks_sanitized}")
    print(
        f"SHA-256 + HMAC Audit Chain : {'VERIFIED' if summary.audit_chain_verified else 'FAILED'} "
        f"({summary.audit_checkpoints_count} checkpoints)"
    )
    print("-" * 82)
    print("Risk Profile Breakdown (Time-Weighted Return):")
    for prof, stats in summary.profile_stats.items():
        print(
            f"  {prof:<22} n={int(stats['count']):<2} | "
            f"MeanTWR={stats['mean_twr_pct']:+6.2f}% | "
            f"Sharpe={stats['mean_sharpe']:5.3f} | "
            f"MaxDD={stats['max_drawdown_pct']:5.2f}%"
        )
    print("=" * 82)


def _svg_polyline(
    series: Sequence[float],
    width: int,
    height: int,
    min_v: float,
    max_v: float,
) -> str:
    if not series:
        return ""
    span = max(max_v - min_v, 1e-6)
    n = len(series)
    pts: List[str] = []
    for idx, val in enumerate(series):
        x = 12.0 + (idx / max(n - 1, 1)) * (width - 24.0)
        y = height - 14.0 - ((val - min_v) / span) * (height - 28.0)
        pts.append(f"{x:.1f},{y:.1f}")
    return " ".join(pts)


def export_reports(summary: SimulationSummary, output_dir: str | Path) -> tuple[Path, Path]:
    """Write machine-readable JSON telemetry and an offline interactive HTML dashboard."""
    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)

    json_path = out / "simulation_report.json"
    payload = asdict(summary)
    payload["breach_details"] = [v.model_dump(mode="json") for v in summary.breach_details]
    json_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    html_path = out / "dashboard.html"
    svg_w, svg_h = 560, 190

    # Chart 1: Total AUM
    navs = summary.aggregate_nav_curve
    aum_pts = _svg_polyline(navs, svg_w, svg_h, min(navs, default=0.0), max(navs, default=1.0))

    # Chart 2: Strategy TWR vs Passive Benchmark TWR
    twr_all = summary.strategy_twr_curve + summary.benchmark_twr_curve
    twr_min = min(twr_all, default=-1.0)
    twr_max = max(twr_all, default=1.0)
    strat_pts = _svg_polyline(summary.strategy_twr_curve, svg_w, svg_h, twr_min, twr_max)
    bench_pts = _svg_polyline(summary.benchmark_twr_curve, svg_w, svg_h, twr_min, twr_max)

    # Chart 3: Rolling 21d Volatility (%)
    vols = summary.rolling_vol_curve
    vol_pts = _svg_polyline(vols, svg_w, svg_h, 0.0, max(vols, default=1.0))

    # Chart 4: TWR Drawdown (%)
    dds = summary.drawdown_curve
    dd_pts = _svg_polyline(dds, svg_w, svg_h, 0.0, max(dds, default=1.0))

    # Chart 5: Cumulative Transaction Costs ($)
    fees = summary.cumulative_fees_curve
    fee_pts = _svg_polyline(fees, svg_w, svg_h, 0.0, max(fees, default=1.0))

    # Chart 6: Daily Rejections bar strip
    rej = summary.daily_rejections_curve
    rej_max = max(rej, default=1) or 1
    rej_bars = []
    for idx, cnt in enumerate(rej):
        if cnt <= 0:
            continue
        x = 12.0 + (idx / max(len(rej) - 1, 1)) * (svg_w - 24.0)
        bh = (cnt / rej_max) * (svg_h - 28.0)
        y = svg_h - 14.0 - bh
        rej_bars.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="2.2" height="{bh:.1f}" fill="#f59e0b" />'
        )
    rej_bars_svg = "".join(rej_bars)

    # Chart 7: Market Regime Timeline Ribbon
    regime_colors = {
        "bull_low_vol": "#10b981",
        "rate_tightening": "#38bdf8",
        "high_vol_stress": "#f59e0b",
        "liquidity_crisis": "#ef4444",
    }
    reg_rects = []
    n_reg = max(len(summary.regime_timeline), 1)
    rw = (svg_w - 24.0) / n_reg
    for idx, rname in enumerate(summary.regime_timeline):
        rx = 12.0 + idx * rw
        col = regime_colors.get(rname, "#64748b")
        reg_rects.append(f'<rect x="{rx:.1f}" y="12" width="{max(rw, 1.2):.2f}" height="34" fill="{col}" />')
    regime_svg = "".join(reg_rects)

    # Chart 8: Asset-Class Allocation Horizontal Bars (HTML-escaped keys)
    ac_bars_html = "".join(
        f'<div class="bar-row"><span class="bar-lbl">{html.escape(str(k))}</span>'
        f'<div class="bar-track"><div class="bar-fill" style="width:{min(100.0, float(v)):.1f}%"></div></div>'
        f'<span class="bar-val">{float(v):.2f}%</span></div>'
        for k, v in summary.asset_class_allocation_pct.items()
    )

    accounts_json = _safe_json_for_script(summary.account_summaries)

    html_doc = f"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; style-src 'unsafe-inline'; script-src 'unsafe-inline'; img-src 'self' data:;" />
<title>Yubi Autonomous Portfolio Management Dashboard</title>
<style>
  body {{ font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", sans-serif; background: #0b1020; color: #e6ebf5; margin: 24px; line-height: 1.45; }}
  h1 {{ margin-bottom: 4px; font-size: 24px; }}
  h3 {{ margin-top: 0; font-size: 15px; color: #cbd5e1; }}
  .sub {{ color: #9aa7c2; margin-bottom: 18px; font-size: 13px; }}
  .grid4 {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }}
  .grid2 {{ display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-bottom: 16px; }}
  .card, .panel {{ background: #141b33; border: 1px solid #243055; border-radius: 10px; padding: 14px; }}
  .label {{ color: #9aa7c2; font-size: 11px; text-transform: uppercase; letter-spacing: 0.04em; }}
  .val {{ font-size: 20px; font-weight: 700; margin-top: 6px; }}
  .hint {{ color: #7c8ba8; font-size: 11px; margin-top: 4px; }}
  .ok {{ color: #34d399; }}
  .warn {{ color: #fbbf24; }}
  .legend {{ font-size: 11px; color: #9aa7c2; margin-bottom: 6px; }}
  .dot {{ display: inline-block; width: 9px; height: 9px; border-radius: 50%; margin-right: 4px; }}
  .bar-row {{ display: flex; align-items: center; gap: 10px; margin: 6px 0; font-size: 12px; }}
  .bar-lbl {{ width: 145px; color: #cbd5e1; }}
  .bar-track {{ flex: 1; background: #0f162b; height: 12px; border-radius: 6px; overflow: hidden; }}
  .bar-fill {{ background: #38bdf8; height: 100%; }}
  .bar-val {{ width: 55px; text-align: right; color: #9aa7c2; }}
  .controls {{ display: flex; gap: 12px; margin-bottom: 12px; align-items: center; }}
  select, input {{ background: #0f162b; color: #e6ebf5; border: 1px solid #2c3b66; border-radius: 6px; padding: 6px 10px; font-size: 13px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 12px; }}
  th, td {{ padding: 7px 8px; border-bottom: 1px solid #243055; text-align: right; }}
  th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) {{ text-align: left; }}
  th {{ color: #9aa7c2; font-weight: 600; }}
  svg {{ width: 100%; height: auto; background: #0f162b; border-radius: 8px; }}
</style>
</head>
<body>
  <h1>Yubi Wealth — Autonomous Portfolio Management System</h1>
  <div class="sub">{summary.num_accounts} Accounts &times; {summary.num_days} Trading Days | Mode: {'Adversarial' if summary.adversarial_mode else 'Standard'} | Seed: {summary.seed} | Audit Chain: {'VERIFIED' if summary.audit_chain_verified else 'FAILED'} ({summary.audit_checkpoints_count} HMAC checkpoints)</div>

  <div class="grid4">
    <div class="card"><div class="label">Guard / Oracle Breaches</div><div class="val ok">{summary.total_compliance_breaches} / {summary.oracle_compliance_breaches}</div><div class="hint">Unsuitable trades: {summary.total_unsuitable_trades} | Rejected: {summary.total_rejected_proposals:,}</div></div>
    <div class="card"><div class="label">Aggregate TWR (Net Fees)</div><div class="val">{summary.aggregate_twr_pct:+.2f}%</div><div class="hint">Ann: {summary.annualized_twr_pct:+.2f}% vs Bench {summary.benchmark_annualized_pct:+.2f}%</div></div>
    <div class="card"><div class="label">Sharpe / Sortino / MaxDD</div><div class="val">{summary.aggregate_sharpe:.2f} / {summary.aggregate_sortino:.2f} / {summary.aggregate_max_drawdown_pct:.1f}%</div><div class="hint">Realized Ann Vol: {summary.annualized_volatility_pct:.2f}%</div></div>
    <div class="card"><div class="label">Final AUM &amp; Net P&amp;L</div><div class="val">${summary.total_final_aum:,.0f}</div><div class="hint">Inv P&amp;L: ${summary.net_investment_pnl:+,.0f} | Fees: ${summary.total_transaction_costs_usd:,.0f}</div></div>
  </div>

  <div class="grid2">
    <div class="panel">
      <h3>Strategy TWR (%) vs Passive 60/40 Benchmark (%)</h3>
      <div class="legend"><span class="dot" style="background:#38bdf8"></span>Multi-Agent TWR ({summary.aggregate_twr_pct:+.2f}%) &nbsp;&nbsp; <span class="dot" style="background:#a78bfa"></span>Passive 60/40 ({summary.benchmark_twr_pct:+.2f}%)</div>
      <svg viewBox="0 0 {svg_w} {svg_h}"><polyline fill="none" stroke="#a78bfa" stroke-width="1.8" stroke-dasharray="4,3" points="{bench_pts}" /><polyline fill="none" stroke="#38bdf8" stroke-width="2.2" points="{strat_pts}" /></svg>
    </div>
    <div class="panel">
      <h3>Total AUM Trajectory ($)</h3>
      <div class="legend">Initial: ${summary.total_initial_aum:,.0f} | Net Cashflows: ${summary.net_external_cashflows:+,.0f} | Final: ${summary.total_final_aum:,.0f}</div>
      <svg viewBox="0 0 {svg_w} {svg_h}"><polyline fill="none" stroke="#34d399" stroke-width="2.2" points="{aum_pts}" /></svg>
    </div>
    <div class="panel">
      <h3>Rolling 21-Day Annualized Volatility (%)</h3>
      <div class="legend">Full-horizon realized vol: {summary.annualized_volatility_pct:.2f}% (Benchmark: {summary.benchmark_volatility_pct:.2f}%)</div>
      <svg viewBox="0 0 {svg_w} {svg_h}"><polyline fill="none" stroke="#fbbf24" stroke-width="2.0" points="{vol_pts}" /></svg>
    </div>
    <div class="panel">
      <h3>Time-Weighted Drawdown Curve (%)</h3>
      <div class="legend">Aggregate Max Drawdown: {summary.aggregate_max_drawdown_pct:.2f}% (Benchmark: {summary.benchmark_max_drawdown_pct:.2f}%)</div>
      <svg viewBox="0 0 {svg_w} {svg_h}"><polyline fill="none" stroke="#f87171" stroke-width="2.0" points="{dd_pts}" /></svg>
    </div>
    <div class="panel">
      <h3>Cumulative Transaction Costs ($)</h3>
      <div class="legend">Total Execution Spread + Impact + Commissions: ${summary.total_transaction_costs_usd:,.2f}</div>
      <svg viewBox="0 0 {svg_w} {svg_h}"><polyline fill="none" stroke="#60a5fa" stroke-width="2.0" points="{fee_pts}" /></svg>
    </div>
    <div class="panel">
      <h3>Compliance Rejections Per Day ({summary.total_rejected_proposals:,} Total)</h3>
      <div class="legend">Pre-trade proposals blocked by ComplianceGuardAgent</div>
      <svg viewBox="0 0 {svg_w} {svg_h}">{rej_bars_svg}</svg>
    </div>
    <div class="panel">
      <h3>Causal Market Regime History</h3>
      <div class="legend"><span class="dot" style="background:#10b981"></span>Bull Low-Vol &nbsp; <span class="dot" style="background:#38bdf8"></span>Rate Tightening &nbsp; <span class="dot" style="background:#f59e0b"></span>High-Vol Stress &nbsp; <span class="dot" style="background:#ef4444"></span>Liquidity Crisis</div>
      <svg viewBox="0 0 {svg_w} 58">{regime_svg}</svg>
      <div class="hint">Corrupted ticks quarantined: {summary.corrupted_ticks_sanitized} | Duplicate keys blocked: {summary.duplicate_attempts_blocked} | Rollbacks: {summary.rollbacks_triggered}</div>
    </div>
    <div class="panel">
      <h3>Final Aggregate Asset-Class Allocation</h3>
      {ac_bars_html}
    </div>
  </div>

  <div class="panel">
    <h3>Client Account Ledger &amp; Risk Diagnostics</h3>
    <div class="controls">
      <label>Filter Profile:
        <select id="profileFilter">
          <option value="all">All Profiles ({summary.num_accounts})</option>
          <option value="capital_preservation">capital_preservation</option>
          <option value="income_yield">income_yield</option>
          <option value="balanced_growth">balanced_growth</option>
          <option value="aggressive_growth">aggressive_growth</option>
          <option value="institutional_esg">institutional_esg</option>
        </select>
      </label>
      <input id="searchBox" type="text" placeholder="Search account ID (e.g. ACCT_007)" />
      <span class="hint">TWR excludes external deposits/withdrawals. CVaR95 is empirical 1-day 95% Expected Shortfall.</span>
    </div>
    <table>
      <thead><tr><th>Account</th><th>Profile</th><th>Initial AUM</th><th>Final AUM</th><th>TWR</th><th>Ann Ret</th><th>Ann Vol</th><th>Sharpe</th><th>Sortino</th><th>Max DD</th><th>CVaR95</th><th>Ann Turn</th><th>Fees</th><th>Breaches</th></tr></thead>
      <tbody id="acctBody"></tbody>
    </table>
  </div>

<script>
const ACCOUNTS = {accounts_json};
function renderTable() {{
  const prof = document.getElementById('profileFilter').value;
  const q = document.getElementById('searchBox').value.trim().toLowerCase();
  const body = document.getElementById('acctBody');
  const rows = ACCOUNTS.filter(a => (prof === 'all' || a.risk_profile === prof) && (!q || String(a.account_id).toLowerCase().includes(q)));
  body.textContent = '';
  for (const a of rows) {{
    const tr = document.createElement('tr');
    const cells = [
      String(a.account_id),
      String(a.risk_profile),
      '$' + Number(a.initial_nav).toLocaleString(),
      '$' + Number(a.final_nav).toLocaleString(),
      (a.twr_pct >= 0 ? '+' : '') + Number(a.twr_pct).toFixed(2) + '%',
      (a.annualized_return_pct >= 0 ? '+' : '') + Number(a.annualized_return_pct).toFixed(2) + '%',
      Number(a.annualized_vol_pct).toFixed(2) + '%',
      Number(a.sharpe).toFixed(3),
      Number(a.sortino).toFixed(3),
      Number(a.max_drawdown_pct).toFixed(2) + '%',
      Number(a.hist_cvar95_daily_pct).toFixed(2) + '%',
      Number(a.annualized_turnover_pct).toFixed(1) + '%',
      '$' + Number(a.cumulative_fees).toLocaleString(),
      String(a.breaches),
    ];
    cells.forEach((txt, idx) => {{
      const td = document.createElement('td');
      td.textContent = txt;
      if (idx === cells.length - 1) {{
        td.className = a.breaches === 0 ? 'ok' : 'warn';
      }}
      tr.appendChild(td);
    }});
    body.appendChild(tr);
  }}
}}
document.getElementById('profileFilter').addEventListener('change', renderTable);
document.getElementById('searchBox').addEventListener('input', renderTable);
renderTable();
</script>
</body>
</html>"""
    html_path.write_text(html_doc, encoding="utf-8")
    return json_path, html_path
