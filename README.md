# Yubi Autonomous Portfolio Management System (Problem 5)

An enterprise-grade multi-agent asset management platform engineered to continuously manage **50 heterogeneous client accounts** over a **2-year (504 trading days) horizon** with **zero compliance breaches**, **zero unsuitable trades**, independent post-trade oracle verification, and a **SHA-256 + HMAC-checkpointed audit trail**.

---

## One-Command Execution Routine

Run the complete 50-account × 504-day simulation, independent oracle audit, benchmark comparison, and HTML/JSON dashboard export in ~6 seconds:

```bash
make run
```

Or via Docker (pinned `python:3.13.2-slim` image):

```bash
make docker-build && make docker-run
```

Additional commands:
- `make test` — Run the 21-test `pytest` suite (unit, adversarial, gradient checks, concurrency, audit tampering, 100 randomized property trials, and multi-seed 50-account invariants).
- `make adversarial` — Execute the 50-account × 2-year simulation with `RogueProposerAgent` actively injecting toxic, restricted, and malformed trades.
- `make benchmark` — Run both standard and adversarial benchmarks back-to-back with Time-Weighted Return (TWR) vs. Passive 60/40 Benchmark comparison and latency percentiles.

---

## Architectural Execution Flow

Each trading day $t \in [0, 503]$, the orchestrator coordinates six decoupled components across all 50 client accounts:

```text
MarketSnapshot(t)
   │
   ▼
[1. MarketRegimeAgent]          ──▶ Sanitizes NaN/negative/outlier ticks, updates 63-day Ledoit-Wolf
   │                                covariance & causally infers macro regime (zero hidden-state leakage)
   ▼
[2. ClientMandateAgent]         ──▶ Evaluates live IPS suitability per account (rating floors, ESG,
   │                                accredited flags, concentration, cash floor, ex-ante vol/VaR)
   ▼
[3. Strategist Agents]          ──▶ QuantStrategistAgent (vectorized convex SLSQP MVO + L1 turnover
   │                                projection) & FixedIncomeAgent; RogueProposerAgent in stress mode
   ▼
[4. ComplianceGuardAgent]       ──▶ Non-bypassable zero-trust gate checking INV-01..INV-11 pre- & post-trade;
   │                                rejects breaches and synthesizes deterministic remediation orders
   ▼
[5. ExecutionLedgerAgent]       ──▶ Thread-safe account locks, atomic double-entry commit, idempotency,
   │                                spread + sqrt(ADV) slippage, rollback, & SHA-256 + HMAC checkpoints
   ▼
[6. IndependentComplianceOracle]──▶ Standalone post-execution verifier auditing realized state & fills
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
│   ├── domain/               # Enums, Pydantic models, Ledoit-Wolf/TWR/CVaR math, IndependentComplianceOracle
│   ├── market/               # 24-instrument universe & regime-switching ex-dividend stochastic simulator
│   ├── accounts/             # 50-client profile generator & mid-horizon IPS/cashflow events
│   ├── agents/               # MarketRegime, ClientMandate, Quant/FixedIncome/Rogue Strategists, ComplianceGuard
│   ├── ledger/               # Account-locked ExecutionLedgerAgent, rollback, & SHA-256 + HMAC audit chain
│   └── simulation/           # Orchestrator, passive 60/40 benchmark, console summary, JSON & HTML dashboard
└── tests/
    ├── test_unit.py          # Math, tick sanitization, idempotency, atomic rollback tests
    ├── test_adversarial.py   # Rogue proposer blocking & bond downgrade remediation tests
    ├── test_invariants.py    # 50-account x 504-day standard, adversarial, & out-of-sample seed proofs
    └── test_property_and_security.py  # Numerical grad checks, 11-invariant oracle, concurrency, tampering, 100-trial fuzz
```
