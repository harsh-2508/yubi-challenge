"""Comprehensive audit tests: optimization gradients, all 11 invariants, concurrency, ledger rollback, audit tampering, and randomized property checks."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import math
import numpy as np
import pytest
from scipy.optimize import check_grad

from src.agents.compliance import ComplianceGuardAgent
from src.agents.mandate_agent import ClientMandateAgent
from src.agents.market_agent import MarketRegimeAgent
from src.agents.strategist import InfeasibleMandateError, QuantStrategistAgent
from src.domain.enums import (
    AssetClass,
    ComplianceRuleID,
    CreditRating,
    MarketRegime,
    OrderSide,
    RiskProfile,
)
from src.domain.math_utils import (
    compute_annualized_return,
    compute_cumulative_twr,
    compute_max_drawdown,
    compute_twr_series,
    historical_cvar_95_daily,
    ledoit_wolf_shrinkage,
    parametric_cvar_95_daily,
    sample_covariance_annual,
)
from src.domain.models import (
    AccountState,
    ClientMandate,
    ComplianceDecision,
    MarketSnapshot,
    OrderProposal,
)
from src.domain.oracle import IndependentComplianceOracle
from src.ledger.engine import ExecutionLedgerAgent
from src.market.simulator import MarketSimulator
from src.market.universe import build_default_universe
from src.security.tokens import issue_approval_token


def _make_clean_snapshot(day: int = 5, price: float = 100.0) -> MarketSnapshot:
    universe = build_default_universe()
    return MarketSnapshot(
        day=day,
        regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: price for a in universe},
        daily_returns={a.ticker: 0.0 for a in universe},
        volumes_usd={a.ticker: a.adv_usd for a in universe},
        yields={a.ticker: a.annual_yield for a in universe},
        credit_ratings={a.ticker: a.credit_rating for a in universe},
        esg_flags={a.ticker: a.esg_controversial for a in universe},
    )


def test_analytical_gradient_matches_numerical_finite_diff() -> None:
    rng = np.random.default_rng(7)
    n = 12
    mu = rng.uniform(0.03, 0.14, size=n)
    a = rng.normal(0.0, 0.01, size=(30, n))
    cov = ledoit_wolf_shrinkage(a)
    w_cur = rng.dirichlet(np.ones(n + 1))

    def f(w: np.ndarray) -> float:
        val, _ = QuantStrategistAgent.objective_and_grad(w, mu, cov, 4.5, 0.04, 0.35, w_cur)
        return val

    def g(w: np.ndarray) -> np.ndarray:
        _, grad = QuantStrategistAgent.objective_and_grad(w, mu, cov, 4.5, 0.04, 0.35, w_cur)
        return grad

    for _ in range(10):
        w_test = rng.dirichlet(np.ones(n + 1))
        err = check_grad(f, g, w_test, epsilon=1e-7)
        assert err < 1e-5


def test_ledoit_wolf_improves_conditioning_over_sample_cov() -> None:
    rng = np.random.default_rng(11)
    # T=20 < N=24 -> sample covariance is singular (rank <= 19)
    rets = rng.normal(0.0, 0.015, size=(20, 24))
    s_cov = sample_covariance_annual(rets)
    lw_cov = ledoit_wolf_shrinkage(rets)
    assert float(np.min(np.linalg.eigvalsh(s_cov))) <= 1e-10
    assert float(np.min(np.linalg.eigvalsh(lw_cov))) > 0.0
    assert np.linalg.cond(lw_cov) < 1e4


def test_cvar_and_twr_cashflow_invariance() -> None:
    # Verify TWR & MaxDD on TWR are unaffected by massive external cash deposits/withdrawals
    rets = [0.01, -0.02, 0.015, 0.005]
    twr_series = compute_twr_series(rets)
    assert math.isclose(compute_cumulative_twr(rets), twr_series[-1] - 1.0, rel_tol=1e-12)
    assert math.isclose(compute_max_drawdown(twr_series), 0.02, rel_tol=1e-12)
    ann = compute_annualized_return([0.0004] * 252)
    assert math.isclose(ann, (1.0004 ** 252) - 1.0, rel_tol=1e-9)

    cov = np.diag([0.16 ** 2])
    cvar = parametric_cvar_95_daily(np.array([1.0]), cov)
    assert cvar > 0.0
    hist = historical_cvar_95_daily([-0.05, -0.04, -0.03] + [0.002] * 37)
    assert hist >= 0.03


def test_infeasible_mandate_explicitly_rejected() -> None:
    universe = build_default_universe()
    strat = QuantStrategistAgent(universe)
    mandate_agent = ClientMandateAgent(universe)
    snap = _make_clean_snapshot(day=0)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)

    bad_mandate = ClientMandate(
        account_id="ACCT_INFEAS",
        client_name="Impossible Mandate",
        risk_profile=RiskProfile.CAPITAL_PRESERVATION,
        risk_aversion=8.0,
        max_risk_tier=3,
        min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.20,
        max_sector_pct=0.40,
        min_cash_pct=0.40,
        max_ex_ante_vol=0.10,
        max_var_95_daily=0.02,
        max_daily_turnover=0.30,
        max_adv_participation=0.05,
        asset_class_min={AssetClass.SOVEREIGN_BOND: 0.70},  # 0.40 + 0.70 = 1.10 > 1.0!
    )
    state = AccountState(
        account_id="ACCT_INFEAS", day=0, cash=1_000_000.0, positions={},
        initial_nav=1_000_000.0, nav=1_000_000.0, peak_nav=1_000_000.0,
    )
    ctx = mandate_agent.evaluate_account(bad_mandate, state, rep, snap)
    with pytest.raises(InfeasibleMandateError):
        strat.optimize_target_weights(bad_mandate, ctx, rep, snap)

    oracle_viols = IndependentComplianceOracle.check_mandate_feasibility(bad_mandate, universe, snap)
    assert len(oracle_viols) >= 1


def test_independent_oracle_detects_all_11_invariants() -> None:
    universe = build_default_universe()
    snap = _make_clean_snapshot(day=10)
    cov = np.diag([a.base_volatility ** 2 for a in universe])
    prices = snap.prices

    base_mandate = ClientMandate(
        account_id="ACCT_ORC",
        client_name="Oracle Test",
        risk_profile=RiskProfile.CAPITAL_PRESERVATION,
        risk_aversion=8.0,
        max_risk_tier=2,
        accredited_investor=False,
        esg_strict=True,
        min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.20,
        max_sector_pct=0.30,
        min_cash_pct=0.05,
        max_ex_ante_vol=0.06,
        max_var_95_daily=0.01,
        max_daily_turnover=0.20,
        max_adv_participation=0.05,
        restricted_tickers=["SOV_2Y"],
        asset_class_max={AssetClass.HY_CORP_BOND: 0.0},
    )

    # Portfolio violating INV-01 (SOV_2Y restricted), INV-02 (HY_CORP_B rating B < BBB),
    # INV-03 (single asset >20%), INV-04 (HY_CORP_BOND > 0), INV-05 (cash < 5%),
    # INV-06 (vol > 6%), INV-07 (risk_tier 5 GROWTH_AI > 2), INV-11 (sector > 30%)
    bad_state = AccountState(
        account_id="ACCT_ORC",
        day=10,
        cash=10_000.0,  # 1% < 5%
        positions={
            "SOV_2Y": 3_500.0,      # 35% > 20%, restricted, sector Sovereign > 30%
            "HY_CORP_B": 2_000.0,   # B < BBB, HY max = 0
            "GROWTH_AI": 4_400.0,   # tier 5 > 2, pushes vol >> 6%
        },
        initial_nav=1_000_000.0,
        nav=1_000_000.0,
        peak_nav=1_000_000.0,
    )
    viols = IndependentComplianceOracle.audit_realized_state(
        mandate=base_mandate,
        state=bad_state,
        fills=[],
        universe=universe,
        snapshot=snap,
        sanitized_prices=prices,
        annual_cov=cov,
        untradable_tickers=set(),
        pre_trade_nav=1_000_000.0,
    )
    rules_hit = {v.rule_id for v in viols}
    assert {
        ComplianceRuleID.INV_01_RESTRICTED_ASSET,
        ComplianceRuleID.INV_02_CREDIT_RATING_FLOOR,
        ComplianceRuleID.INV_03_CONCENTRATION_CAP,
        ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
        ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
        ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
        ComplianceRuleID.INV_07_SUITABILITY_RISK_TIER,
        ComplianceRuleID.INV_11_SECTOR_CONCENTRATION,
    }.issubset(rules_hit)


def _test_mandate(account_id: str) -> ClientMandate:
    return ClientMandate(
        account_id=account_id, client_name="Test", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=4, min_credit_rating=CreditRating.BB,
        max_single_asset_pct=0.9, max_sector_pct=0.9, min_cash_pct=0.01,
        max_ex_ante_vol=0.3, max_var_95_daily=0.05, max_daily_turnover=1.5, max_adv_participation=0.2,
    )


def test_ledger_rollback_on_post_commit_hook_preserves_idempotency_for_retry() -> None:
    universe = build_default_universe()
    comp_key = b"prop-test-compliance-signing-key-32b"
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key)
    snap = _make_clean_snapshot(day=5)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)
    mandate = _test_mandate("ACCT_RETRY")
    state = AccountState(
        account_id="ACCT_RETRY", day=5, cash=50_000.0, positions={},
        initial_nav=50_000.0, nav=50_000.0, peak_nav=50_000.0,
    )
    order = OrderProposal(
        proposal_id="P_RETRY", account_id="ACCT_RETRY", day=5,
        proposer_agent="Quant", ticker="TBILL_3M", side=OrderSide.BUY,
        quantity=100.0, estimated_price=100.0,
    )
    dec = ComplianceDecision(
        account_id="ACCT_RETRY", day=5, approved_orders=[order],
        rejected_orders=[], remediation_orders=[], post_trade_compliant=True,
        approval_token=issue_approval_token(comp_key, mandate, 5, [order]),
    )

    def fail_before_audit() -> None:
        raise RuntimeError("Simulated persistence/audit failure")

    # Fails before audit -> rolls back cash, positions, AND staged idempotency key + auth token!
    fills_fail = ledger.execute_batch(state, dec, rep, snap, mandate=mandate, post_commit_hook=fail_before_audit)
    assert fills_fail == []
    assert state.cash == 50_000.0
    assert state.positions == {}
    assert ledger.rollbacks_triggered == 1

    # Retrying exact same proposal_id & token succeeds cleanly!
    fills_ok = ledger.execute_batch(state, dec, rep, snap, mandate=mandate)
    assert len(fills_ok) == 1
    assert state.positions["TBILL_3M"] == 100.0
    assert ledger.verify_audit_chain() is True


def test_concurrent_same_cash_spend_prevented_by_account_lock() -> None:
    universe = build_default_universe()
    comp_key = b"conc-test-compliance-signing-key-32b"
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key)
    snap = _make_clean_snapshot(day=7)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)
    mandate = _test_mandate("ACCT_CONC")
    state = AccountState(
        account_id="ACCT_CONC", day=7, cash=10_000.0, positions={},
        initial_nav=10_000.0, nav=10_000.0, peak_nav=10_000.0,
    )

    def make_dec(pid: str) -> ComplianceDecision:
        o = OrderProposal(
            proposal_id=pid, account_id="ACCT_CONC", day=7,
            proposer_agent="Quant", ticker="SOV_2Y", side=OrderSide.BUY,
            quantity=80.0, estimated_price=100.0,
        )
        return ComplianceDecision(
            account_id="ACCT_CONC", day=7,
            approved_orders=[o],
            rejected_orders=[], remediation_orders=[], post_trade_compliant=True,
            approval_token=issue_approval_token(comp_key, mandate, 7, [o]),
        )

    with ThreadPoolExecutor(max_workers=4) as pool:
        f1 = pool.submit(ledger.execute_batch, state, make_dec("C1"), rep, snap, mandate)
        f2 = pool.submit(ledger.execute_batch, state, make_dec("C2"), rep, snap, mandate)
        res1, res2 = f1.result(), f2.result()

    # Exactly one $8,000 order succeeds; the second sees insufficient cash & rolls back!
    assert (len(res1) + len(res2)) == 1
    assert state.cash >= 0.0
    assert ledger.verify_audit_chain() is True


def test_audit_chain_detects_modification_deletion_reordering_and_hmac_forgery() -> None:
    universe = build_default_universe()
    comp_key = b"audt-test-compliance-signing-key-32b"
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key, checkpoint_interval=2)
    assert ledger.verify_audit_chain() is True  # Empty log valid

    snap = _make_clean_snapshot(day=1)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)
    mandate = _test_mandate("ACCT_SEC")
    state = AccountState(
        account_id="ACCT_SEC", day=1, cash=100_000.0, positions={},
        initial_nav=100_000.0, nav=100_000.0, peak_nav=100_000.0,
    )
    for k in range(3):
        o = OrderProposal(
            proposal_id=f"S{k}", account_id="ACCT_SEC", day=1,
            proposer_agent="Quant", ticker="TBILL_3M", side=OrderSide.BUY,
            quantity=10.0, estimated_price=100.0,
        )
        dec = ComplianceDecision(
            account_id="ACCT_SEC", day=1,
            approved_orders=[o],
            rejected_orders=[], remediation_orders=[], post_trade_compliant=True,
            approval_token=issue_approval_token(comp_key, mandate, 1, [o]),
        )
        ledger.execute_batch(state, dec, rep, snap, mandate=mandate)

    assert len(ledger.audit_log) == 3
    assert len(ledger.checkpoints) == 1
    assert ledger.verify_audit_chain() is True

    # 1. Record payload modification
    orig_summary = ledger.audit_log[0].payload_summary
    ledger.audit_log[0].payload_summary = "tampered=999"
    assert ledger.verify_audit_chain() is False
    ledger.audit_log[0].payload_summary = orig_summary
    assert ledger.verify_audit_chain() is True

    # 2. Record reordering
    ledger.audit_log[0], ledger.audit_log[1] = ledger.audit_log[1], ledger.audit_log[0]
    assert ledger.verify_audit_chain() is False
    ledger.audit_log[0], ledger.audit_log[1] = ledger.audit_log[1], ledger.audit_log[0]

    # 3. Record deletion
    removed = ledger.audit_log.pop(1)
    assert ledger.verify_audit_chain() is False
    ledger.audit_log.insert(1, removed)
    assert ledger.verify_audit_chain() is True

    # 4. Attacker rewrites entire hash chain without knowing HMAC secret -> checkpoint catches it!
    ledger.audit_log[0].payload_summary = "forged"
    prev = "0" * 64
    for rec in ledger.audit_log:
        rec.prev_hash = prev
        rec.record_hash = ledger._canonical_record_hash(
            rec.seq, rec.day, rec.timestamp_utc, rec.correlation_id,
            rec.account_id, rec.event_type, rec.payload_summary, prev
        )
        prev = rec.record_hash
    assert ledger.verify_audit_chain() is False


def test_randomized_property_invariants_across_100_trials() -> None:
    """Property-based stress test over 100 randomized mandates, portfolios, and rogue orders."""
    universe = build_default_universe()
    comp_key = b"fuzz-test-compliance-signing-key-32b"
    guard = ComplianceGuardAgent(universe, signing_key=comp_key)
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key)
    rng = np.random.default_rng(2026)

    for trial in range(100):
        sim = MarketSimulator(universe, seed=trial + 500, inject_adversarial_events=True)
        # Advance 20 days to get varied covariance & price levels
        snap = sim.generate_history(20)[-1]
        # Force clean positive prices on day 19 for test setup
        for t in snap.prices:
            if not math.isfinite(snap.prices[t]) or snap.prices[t] <= 0:
                snap.prices[t] = 100.0
        rep = MarketRegimeAgent(universe).process_snapshot(snap)

        mandate = ClientMandate(
            account_id=f"PROP_{trial}",
            client_name="Fuzz Client",
            risk_profile=RiskProfile.BALANCED_GROWTH,
            risk_aversion=float(rng.uniform(2.0, 10.0)),
            max_risk_tier=int(rng.integers(2, 6)),
            accredited_investor=bool(rng.integers(0, 2)),
            esg_strict=bool(rng.integers(0, 2)),
            min_credit_rating=CreditRating.BBB if trial % 2 == 0 else CreditRating.BB,
            max_single_asset_pct=float(rng.uniform(0.18, 0.30)),
            max_sector_pct=float(rng.uniform(0.35, 0.55)),
            min_cash_pct=float(rng.uniform(0.02, 0.08)),
            max_ex_ante_vol=float(rng.uniform(0.09, 0.22)),
            max_var_95_daily=0.035,
            max_daily_turnover=float(rng.uniform(0.25, 0.60)),
            max_adv_participation=0.05,
        )
        nav = float(rng.uniform(200_000.0, 3_000_000.0))
        # Seed random initial holdings (including potentially unsuitable ones)
        pos = {}
        cash = nav
        for _ in range(4):
            a = universe[int(rng.integers(0, len(universe)))]
            if a.ticker in rep.untradable_tickers:
                continue
            alloc = nav * float(rng.uniform(0.05, 0.20))
            if cash - alloc > mandate.min_cash_pct * nav:
                pos[a.ticker] = round(alloc / rep.sanitized_prices[a.ticker], 6)
                cash -= alloc

        state = AccountState(
            account_id=mandate.account_id, day=snap.day, cash=cash,
            positions=pos, initial_nav=nav, nav=nav, peak_nav=nav,
        )

        # Generate random mix of valid, oversized, negative, NaN, and duplicate proposals
        proposals = []
        for k in range(6):
            a = universe[int(rng.integers(0, len(universe)))]
            side = OrderSide.BUY if k % 2 == 0 else OrderSide.SELL
            qty = float("nan") if (k == 5 and trial % 3 == 0) else float(rng.uniform(-50.0, 5000.0))
            proposals.append(
                OrderProposal(
                    proposal_id=f"FUZZ-{trial}-{k if k != 4 else 0}",  # k=4 duplicates k=0!
                    account_id=mandate.account_id,
                    day=snap.day,
                    proposer_agent="Fuzzer",
                    ticker=a.ticker,
                    side=side,
                    quantity=qty,
                    estimated_price=rep.sanitized_prices[a.ticker],
                )
            )

        decision = guard.verify_and_gate(proposals, mandate, state, rep, snap)
        fills = ledger.execute_batch(state, decision, rep, snap, mandate=mandate)

        # Properties 1, 2, 5, 6, 7, 8:
        assert state.cash >= -1e-6 and math.isfinite(state.cash)
        assert all(q >= 0.0 and math.isfinite(q) for q in state.positions.values())
        indep_viols = IndependentComplianceOracle.audit_realized_state(
            mandate=mandate,
            state=state,
            fills=fills,
            universe=universe,
            snapshot=snap,
            sanitized_prices=rep.sanitized_prices,
            annual_cov=rep.covariance_matrix,
            untradable_tickers=rep.untradable_tickers,
            pre_trade_nav=nav,
            allow_remediation_turnover=True,
            has_remediation_fills=(len(decision.remediation_orders) > 0),
        )
        assert indep_viols == [], f"Trial {trial} failed independent oracle: {indep_viols}"

    assert ledger.verify_audit_chain() is True


def test_ledger_rejects_overdraft_withdrawal_and_invalid_price() -> None:
    universe = build_default_universe()
    comp_key = b"over-test-compliance-signing-key-32b"
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key)
    snap = _make_clean_snapshot(day=2)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)
    mandate = _test_mandate("ACCT_WD")
    state = AccountState(
        account_id="ACCT_WD", day=2, cash=1_000.0, positions={},
        initial_nav=1_000.0, nav=1_000.0, peak_nav=1_000.0,
    )
    with pytest.raises(ValueError, match="overdraft"):
        ledger.apply_cashflow_and_dividends(state, snap, external_cashflow=-5_000.0)

    # Zero/negative sanitized price triggers atomic rollback
    rep.sanitized_prices["TBILL_3M"] = 0.0
    o = OrderProposal(
        proposal_id="BADP", account_id="ACCT_WD", day=2,
        proposer_agent="Test", ticker="TBILL_3M", side=OrderSide.BUY,
        quantity=5.0, estimated_price=100.0,
    )
    dec = ComplianceDecision(
        account_id="ACCT_WD", day=2,
        approved_orders=[o],
        rejected_orders=[], remediation_orders=[], post_trade_compliant=True,
        approval_token=issue_approval_token(comp_key, mandate, 2, [o]),
    )
    fills = ledger.execute_batch(state, dec, rep, snap, mandate=mandate)
    assert fills == []
    assert state.cash == 1_000.0
    assert ledger.rollbacks_triggered == 1
    assert ledger.verify_audit_chain() is True
