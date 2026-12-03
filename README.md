# Yubi Autonomous Portfolio Management System (Problem 5)

An enterprise-grade multi-agent asset management platform engineered to continuously manage **50 heterogeneous client accounts** over a **2-year (504 trading days) horizon** with **zero compliance breaches**, **zero unsuitable trades**, and a **tamper-evident SHA-256 hash-chained audit trail**.

---

## One-Command Execution Routine

Run the complete 50-account × 504-day simulation, invariant verification, and HTML/JSON dashboard export in under 10 seconds:

```bash
make run
```

Or via Docker (strictly pinned `python:3.13.2-slim` image):

```bash
make docker-build && make docker-run
```

Additional commands:
- `make test` — Run the full `pytest` unit, edge-case, adversarial, and multi-seed invariant suite.
- `make adversarial` — Execute the 50-account × 2-year simulation with `RogueProposerAgent` actively injecting toxic, restricted, and malformed trades.
- `make benchmark` — Run both standard and adversarial benchmarks back-to-back and report latency percentiles (`p50`/`p95`/`p99`) and throughput (`account-days/sec`).

---

## Architectural Execution Flow

Each trading day $t \in [0, 503]$, the orchestrator coordinates five specialized, decoupled agents across all 50 client accounts:

```
MarketSnapshot(t)
   │
   ▼
[1. MarketRegimeAgent]         ──▶ Sanitizes NaN/negative/outlier ticks, updates 63-day Ledoit-Wolf
   │                               covariance & Bayesian shrinkage returns, infers macro regime
   ▼
[2. ClientMandateAgent]        ──▶ Evaluates live IPS suitability per account (rating floors, ESG,
   │                               accredited flags, concentration, cash floor, ex-ante vol/VaR)
   ▼
[3. Strategist Agents]         ──▶ QuantStrategistAgent (convex SLSQP MVO + turnover penalty) &
   │                               FixedIncomeAgent (duration/YTM tilts); RogueProposerAgent in stress mode
   ▼
[4. ComplianceGuardAgent]      ──▶ Non-bypassable zero-trust gate checking INV-01..INV-11 pre- & post-trade;
   │                               rejects breaches and synthesizes deterministic remediation orders
   ▼
[5. ExecutionLedgerAgent]      ──▶ Atomic double-entry commit with idempotency keys, spread + sqrt(ADV)
                                   impact, cash conservation check, rollback, & SHA-256 audit chaining
```

---

## Repository Structure

```text
yubi/
├── README.md                 # Architectural overview and one-command execution instructions
├── SUBMISSION.md             # Concise engineering write-up (<= 800 words)
├── Dockerfile                # Reproducible container definition (Python 3.13.2-slim)
├── pyproject.toml            # Package metadata and pinned runtime dependencies
├── requirements.txt          # Exact pinned package lockfile
├── Makefile                  # Single-command run, test, adversarial, benchmark, docker targets
├── src/
│   ├── cli.py                # CLI entrypoint (`run`, `benchmark`)
│   ├── domain/               # Enums, Pydantic models, Ledoit-Wolf & risk/return math
│   ├── market/               # 24-instrument universe & regime-switching stochastic simulator
│   ├── accounts/             # 50-client profile generator & mid-horizon IPS/cashflow events
│   ├── agents/               # MarketRegime, ClientMandate, Quant/FixedIncome/Rogue Strategists, ComplianceGuard
│   ├── ledger/               # Atomic double-entry ExecutionLedgerAgent & SHA-256 audit chain
│   └── simulation/           # Orchestrator, console summary, JSON telemetry & HTML dashboard
└── tests/
    ├── test_unit.py          # Math, tick sanitization, idempotency, atomic rollback tests
    ├── test_adversarial.py   # Rogue proposer blocking & bond downgrade remediation tests
    └── test_invariants.py    # 50-account x 504-day standard, adversarial, & out-of-sample seed proofs
```

---

## Generated Artifacts

After running `make run`, inspect:
- `reports/simulation_report.json` — Machine-readable telemetry, latency percentiles, and per-account risk metrics.
- `reports/dashboard.html` — Self-contained interactive HTML compliance matrix and aggregate AUM trajectory.
