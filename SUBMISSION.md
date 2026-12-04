**Submission Header:** Problem 5 – Autonomous Portfolio Management System
**Candidate Name:** Harshvardhan Singh Thakur
**Institution & Roll Identifier:** Vellore Institute of Technology | 23BCE10913 | NEOID: G5G2Y3L5
**GitHub Repository Link:** https://github.com/harsh-2508/yubi-challenge
**Target Commit Hash:** cf2c950d0c1b38e32730c1e7890d5e9cab6f4350

## 1. Problem Definition
Continuous asset management across 50 heterogeneous client accounts over two years (504 trading days) requires optimizing risk-adjusted returns while maintaining zero compliance breaches and zero unsuitable trades across regime shifts, rating downgrades, ESG controversies, corrupted ticks, mid-horizon IPS updates, and faulty upstream AI proposals.

## 2. Solution Approach with Usecase
A deterministic, zero-trust multi-agent pipeline operates daily across 50 accounts spanning five risk profiles (Capital Preservation, Income Yield, Balanced Growth, Aggressive Growth, Institutional ESG):
1. `MarketRegimeAgent` quarantines corrupted/halted ticks and causally infers regime and shrunk covariance/returns without reading hidden simulator state.
2. `ClientMandateAgent` evaluates asset eligibility and detects drift, cashflow, or rating breaches.
3. `QuantStrategistAgent` and `FixedIncomeAgent` solve convex constrained optimization.
4. `ComplianceGuardAgent` gates every order and synthesizes deterministic remediation trades.
5. `ExecutionLedgerAgent` settles atomically with per-account locks, idempotency, and SHA-256 + HMAC checkpoints.
6. `IndependentComplianceOracle` independently audits realized fills and state post-settlement.

*Trade-off:* Rebalancing triggers on $\ge 3.5\%$ drift, 21-day cadence, regime shifts, cashflows, or breaches rather than daily full solves, halving transaction friction.

## 3. User Interface Design
`make run` prints an executive financial/compliance summary and exports `reports/simulation_report.json` plus an offline dark-theme `reports/dashboard.html` displaying strategy vs. passive 60/40 TWR, AUM, rolling volatility, TWR drawdown, transaction costs, rejections, regime ribbon, asset-class bars, and an interactive filterable 50-account table.

## 4. System Architecture & Technical Approach
Each rebalance solves the convex quadratic program:
$$\min_{w \in \Delta^{N}} \; -\mu_{\text{eff}}^\top w_{\text{assets}} - r_f w_{\text{cash}} + \frac{\gamma_i}{2} w_{\text{assets}}^\top \Sigma_t w_{\text{assets}} + \lambda_{\text{tc}} \|w - w_{t^-}\|_2^2$$
subject to matrix-vectorized linear bounds ($A_{\text{ineq}} w \le b_{\text{ineq}}$ for sector, asset-class min/max, cash floor) and quadratic volatility/VaR caps, followed by exact convex L1 turnover projection.
- **Covariance:** Vectorized 63-day Ledoit-Wolf (2004) shrinkage with eigenvalue flooring guarantees SPD matrices even when $T < N$.
- **Solver & Diagnostics:** Analytical-gradient SLSQP (verified via `check_grad`), explicit `InfeasibleMandateError` detection, feasible analytical fallback, and CVaR$_{95\%}$ diagnostics.

## 5. Invariants, Concurrency & Edge Conditions
Both `ComplianceGuardAgent` and decoupled `IndependentComplianceOracle` verify `INV-01`–`INV-11`: restricted/ESG/accredited checks (`INV-01`), rating floors (`INV-02`), asset/sector/class caps (`INV-03`, `INV-04`, `INV-11`), cash floor/no shorting/no overdraft (`INV-05`), ex-ante vol & 95% VaR ceilings (`INV-06`), risk-tier suitability (`INV-07`), turnover & ADV liquidity caps (`INV-08`, `INV-09`), and finite numerics/spoofed-price/idempotency checks (`INV-10`).
- **Concurrency & Security:** Per-account `RLock` prevents concurrent double-spend races; staged idempotency keys commit only after canonical-JSON audit chaining and periodic HMAC-SHA256 checkpoints succeed (in-memory checkpointing cannot defend against privileged host-memory compromise without external anchoring).

## 6. Empirical Benchmarks & Performance Metrics
Environment: Python 3.13.2, Apple Silicon macOS, 50 accounts × 504 days (25,200 account-days), 24-asset ex-dividend regime-switching simulator, seed 42, vs. passive 60/40 benchmark (identical cashflows/fees):
- **Standard (`6.240s`, `4,038.4` acct-days/s):** `p50=0.067ms`, `p95=1.236ms`, `p99=1.429ms`, RSS `108.17MB`. Aggregate TWR `+1.58%` (`+0.79%` ann, vol `10.72%`, Sharpe `-0.246`, MaxDD `16.55%`) vs. Passive 60/40 TWR `-2.54%` (`-1.28%` ann, vol `11.57%`, Sharpe `-0.399`, MaxDD `20.82%`), `+2.07%` excess ann return, `$1.004M` fees, **0 Guard / 0 Oracle breaches**, **0 unsuitable trades**, SHA-256 + HMAC `VERIFIED`.
- **Adversarial (`6.402s`):** Blocked all `3,024` `RogueProposerAgent` injections (`0` breaches).
- **Out-of-Sample & 10× Scale:** Seeds `7`, `99`, `2025` all achieved `0/0` breaches (TWR `+1.32%`, `+8.42%`, `+10.59%`). At 10× (`500×504` = 252,000 acct-days): `61.517s`, `4,096.4` acct-days/s, `p99=1.432ms`, RSS `271.83MB`, `0/0` breaches.

## 7. Trade-Off Analysis & Scalability Limits
In-memory Python/NumPy prioritizes audit clarity over compiled C++; L1 convex scaling preserves feasibility without MILP lot rounding. At 500,000 accounts, sequential Python SLSQP and single-node memory would saturate; remediation requires account-sharded stateless workers, batched BLAS/JAX solves, and partitioned ACID PostgreSQL ledgers.

## 8. AI Assistance Audit Log (Mandatory)
- **Tools:** Gemini 4 Hydrogen (High) via Antigravity assistant for scaffolding, refactoring, audit verification, and testing.
- **Defects Diagnosed & Fixed:** (1) Initial simulator double-counted yields (paying quarterly dividends without ex-dividend price drops) and leaked `snapshot.regime` to `MarketRegimeAgent`; fixed via ex-dividend return splitting and causal volatility/return regime inference. (2) `ExecutionLedgerAgent` previously mutated `_processed_idempotency_keys` before batch completion, blocking retries after rollback; fixed by staging keys until audit commit succeeds. (3) Initial reporting conflated external inflows with returns; replaced with TWR, TWR-based MaxDD, and an independent `IndependentComplianceOracle`.
