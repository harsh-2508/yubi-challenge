**Submission Header:** Problem 5 – Autonomous Portfolio Management System
**Candidate Name:** Harshvardhan Singh Thakur
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE10913 | NEOID: G5G2Y3L5
**GitHub Repository Link:** https://github.com/harsh-2508/yubi-challenge
**Target Commit Hash:** 9138b58faece1e8744176b2169d17092d037ae12

## 1. Problem Definition
Continuous wealth management across 50 heterogeneous client accounts over two years (504 trading days) requires balancing risk-adjusted returns with unbreakable suitability and regulatory invariants. Market shocks, credit downgrades, ESG controversies, corrupted ticks, mid-horizon Investment Policy Statement (IPS) updates, and faulty upstream AI proposals must never produce compliance breaches, overdrafts, or unsuitable trades.

## 2. Solution Approach with Usecase
A deterministic, zero-trust multi-agent pipeline operates daily across 50 accounts spanning five risk profiles (Capital Preservation, Income Yield, Balanced Growth, Aggressive Growth, Institutional ESG):
1. `MarketRegimeAgent` quarantines corrupted/halted ticks and estimates regime and shrunk return/covariance matrices.
2. `ClientMandateAgent` scores asset eligibility and detects drift, cashflow, or rating breaches.
3. `QuantStrategistAgent` and `FixedIncomeAgent` solve constrained convex optimization.
4. `ComplianceGuardAgent` validates every order and post-trade state, rejecting breaches and synthesizing deterministic remediation trades.
5. `ExecutionLedgerAgent` commits fills with idempotency keys and SHA-256 audit chaining.

*Trade-off:* Drift/cadence triggers (`|dw| >= 2%` or 10-day cadence, plus immediate triggers on regime shift, cashflow, or breach) replace daily full solves, cutting turnover and latency ~8x without sacrificing compliance.

## 3. User Interface Design
Running `make run` prints a structured terminal summary and exports `reports/dashboard.html` (dark-theme executive UI showing compliance count, AUM SVG trajectory, Sharpe/drawdown cards, and a 50-account ledger table) alongside `reports/simulation_report.json`.

## 4. System Architecture & Technical Approach
For each account $i$, portfolio optimization minimizes:
$$\min_{w \in \Delta^{N}} \; -\mu_{\text{eff}}^\top w_{\text{assets}} - r_f w_{\text{cash}} + \frac{\gamma_i}{2} w_{\text{assets}}^\top \Sigma_t w_{\text{assets}} + \lambda_{\text{tc}} \|w - w_{t^-}\|_2^2$$
subject to cash floor, single-asset/sector caps, asset-class bands, turnover cap, and ex-ante volatility/VaR ceilings ($\sqrt{w^\top \Sigma_t w} \le \sigma_i^{\max}$).
- **Covariance:** 63-day Ledoit-Wolf shrinkage with eigenvalue flooring guarantees positive-definiteness even when $T < N$.
- **Solver:** Analytical-gradient SLSQP (`scipy.optimize`) warm-started from a strictly feasible analytical seed, with deterministic radial de-risking fallback.
- **Data Structures:** Pydantic v2 typed contracts, NumPy contiguous arrays for $O(N^2)$ risk checks, and an append-only SHA-256 linked audit ledger.

## 5. Invariants, Concurrency & Edge Conditions
`ComplianceGuardAgent` enforces 11 invariants (`INV-01` through `INV-11`) independently of strategists:
- Restricted, non-accredited, ESG-flagged, and risk-tier violations blocked (`INV-01`, `INV-07`).
- Credit rating downgrades (e.g., `BBB` $\to$ `BB`) trigger immediate same-day forced divestment (`INV-02`).
- Single-asset, sector, and asset-class bounds (`INV-03`, `INV-04`, `INV-11`).
- Cash floor, zero shorting/leverage, and ex-ante vol/95% VaR ceilings (`INV-05`, `INV-06`).
- Daily turnover & ADV liquidity caps (`INV-08`, `INV-09`), plus finite numeric & idempotency checks (`INV-10`).
- **Concurrency/Atomicity:** `ExecutionLedgerAgent` checkpoints cash/positions, deduplicates `day:account:proposal_id` keys, enforces exact cash conservation, and rolls back atomically on any anomaly.
- **Edge Cases Tested:** `NaN`/negative price ticks, trading halts, mid-year IPS tightening, duplicate fills, and `RogueProposerAgent` adversarial attacks.

## 6. Empirical Benchmarks & Performance Metrics
Evaluated on Python 3.13.2 (Apple Silicon macOS, 50 accounts × 504 days = 25,200 account-days, 24-asset regime-switching factor-Student-t market, seed 42):
- **Standard Run:** `5.723s` wall time (`4,403.2` account-days/sec); per-account latency `p50=0.052ms`, `p95=1.035ms`, `p99=1.292ms`. AUM grew `$174.62M` $\to$ `$199.71M` (`+14.37%`), mean Sharpe `0.306`, Sortino `0.431`, **0 compliance breaches**, **0 unsuitable trades**, `47,750` fills, SHA-256 chain `VERIFIED`.
- **Adversarial Stress Run (`RogueProposerAgent` active):** `6.260s` (`4,025.3` account-days/sec); `3,070` proposals rejected (including all `3,024` rogue injections), identical `47,750` clean fills and `$199.71M` final AUM, **0 compliance breaches**, **0 unsuitable trades**.
- **Out-of-Sample Proof:** Seeds `7`, `99`, and `2025` under adversarial stress all achieved **0 breaches** and **0 unsuitable trades**.

## 7. Trade-Off Analysis & Scalability Limits
- **Trade-offs:** In-memory state + Python/NumPy loops maximize auditability and development velocity over C++/Rust compiled binaries; convex quadratic approximation trades exact integer lot rounding for sub-millisecond convergence.
- **10x Scale Bottlenecks (500 accounts / 250 assets):** Sequential per-account Python SLSQP calls and $O(N^2)$ covariance projections per account would push wall time near ~60s.
- **Remediation:** Shard accounts across worker processes by `account_id`, vectorize covariance/risk checks across account matrices in BLAS/JAX, and migrate the audit log to batched PostgreSQL/TimescaleDB writes.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools Utilized:** Gemini 4 Hydrogen (High) via Antigravity coding assistant for architecture scaffolding, test generation, and optimization debugging.
- **Defect Diagnosis & Fix:** Initial simulator code added a positive `factor_mean` drift on top of `asset.base_expected_return / 252.0`, double-counting equity risk premia and artificially inflating 2-year returns (+67%) and Sharpe ratios (2.47). Diagnosed via empirical profile attribution, removed duplicate factor drift (keeping risk premia solely in asset priors and negative shocks in stress regimes), and recalibrated Markov transitions. Additionally caught a Day-0 onboarding vs. `max_daily_turnover` conflict and added missing `asset_class_min` and sector-trim steps to `ComplianceGuardAgent._build_remediation_orders()`.
