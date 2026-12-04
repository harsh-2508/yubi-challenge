"""Unit tests for financial math, market tick sanitization, and ledger conservation."""

from __future__ import annotations

import math
import numpy as np

from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import AssetClass, CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.math_utils import (
    compute_max_drawdown,
    compute_sharpe_ratio,
    ledoit_wolf_shrinkage,
    parametric_var_95_daily,
    portfolio_annual_volatility,
)
from src.domain.models import (
    AccountState,
    ClientMandate,
    ComplianceDecision,
    MarketSnapshot,
    OrderProposal,
)
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe
from src.security.tokens import issue_approval_token


def test_ledoit_wolf_positive_definite_and_symmetric() -> None:
    rng = np.random.default_rng(123)
    # Rank-deficient matrix: fewer rows than columns (10 obs, 24 assets)
    rets = rng.normal(0.0, 0.01, size=(10, 24))
    cov = ledoit_wolf_shrinkage(rets)
    assert cov.shape == (24, 24)
    assert np.allclose(cov, cov.T, atol=1e-12)
    eigvals = np.linalg.eigvalsh(cov)
    assert float(np.min(eigvals)) > 0.0


def test_financial_metrics_sanity() -> None:
    cov = np.diag([0.10 ** 2, 0.20 ** 2])
    w = np.array([0.5, 0.5])
    vol = portfolio_annual_volatility(w, cov)
    assert math.isclose(vol, math.sqrt(0.25 * 0.01 + 0.25 * 0.04), rel_tol=1e-6)
    var95 = parametric_var_95_daily(w, cov)
    assert 0.0 < var95 < 0.05

    navs = [100.0, 120.0, 90.0, 110.0]
    assert math.isclose(compute_max_drawdown(navs), 0.25, rel_tol=1e-6)
    assert compute_sharpe_ratio([0.001] * 100) == 0.0  # zero variance


def test_market_agent_quarantines_corrupted_ticks() -> None:
    universe = build_default_universe()
    agent = MarketRegimeAgent(universe)
    snap0 = MarketSnapshot(
        day=0,
        regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in universe},
        daily_returns={a.ticker: 0.0 for a in universe},
        volumes_usd={a.ticker: a.adv_usd for a in universe},
        yields={a.ticker: a.annual_yield for a in universe},
        credit_ratings={a.ticker: a.credit_rating for a in universe},
        esg_flags={a.ticker: a.esg_controversial for a in universe},
    )
    rep0 = agent.process_snapshot(snap0)
    assert not rep0.untradable_tickers

    # Inject NaN, negative price, and extreme 200% unverified spike
    bad_prices = {a.ticker: 101.0 for a in universe}
    bad_prices["EM_LATAM"] = float("nan")
    bad_prices["GOLD_ETF"] = -5.0
    bad_prices["GROWTH_AI"] = 350.0
    snap1 = snap0.model_copy(
        update={
            "day": 1,
            "prices": bad_prices,
            "halted_tickers": ["GROWTH_BIOTECH"],
        }
    )
    rep1 = agent.process_snapshot(snap1)
    assert {"EM_LATAM", "GOLD_ETF", "GROWTH_AI"}.issubset(rep1.sanitized_corrupted_tickers)
    assert "GROWTH_BIOTECH" in rep1.untradable_tickers
    assert rep1.sanitized_prices["EM_LATAM"] == 100.0
    assert rep1.sanitized_prices["GOLD_ETF"] == 100.0
    assert rep1.sanitized_prices["GROWTH_AI"] == 100.0


def test_ledger_idempotency_and_atomic_rollback() -> None:
    universe = build_default_universe()
    comp_key = b"unit-test-compliance-signing-key-32b"
    ledger = ExecutionLedgerAgent(universe, compliance_hmac_key=comp_key)
    snap = MarketSnapshot(
        day=1,
        regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in universe},
        daily_returns={a.ticker: 0.0 for a in universe},
        volumes_usd={a.ticker: a.adv_usd for a in universe},
        yields={a.ticker: a.annual_yield for a in universe},
        credit_ratings={a.ticker: a.credit_rating for a in universe},
        esg_flags={a.ticker: a.esg_controversial for a in universe},
    )
    rep = MarketRegimeAgent(universe).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_TEST", client_name="Unit Test", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.5, max_sector_pct=0.5, min_cash_pct=0.01,
        max_ex_ante_vol=0.20, max_var_95_daily=0.04, max_daily_turnover=1.0, max_adv_participation=0.1,
    )
    state = AccountState(
        account_id="ACCT_TEST",
        day=1,
        cash=10_000.0,
        positions={},
        initial_nav=10_000.0,
        nav=10_000.0,
        peak_nav=10_000.0,
    )

    order = OrderProposal(
        proposal_id="P1",
        account_id="ACCT_TEST",
        day=1,
        proposer_agent="Test",
        ticker="TBILL_3M",
        side=OrderSide.BUY,
        quantity=50.0,
        estimated_price=100.0,
    )
    decision = ComplianceDecision(
        account_id="ACCT_TEST",
        day=1,
        approved_orders=[order],
        rejected_orders=[],
        remediation_orders=[],
        post_trade_compliant=True,
        approval_token=issue_approval_token(comp_key, mandate, 1, [order]),
    )
    fills1 = ledger.execute_batch(state, decision, rep, snap, mandate=mandate)
    assert len(fills1) == 1
    cash_after_1 = state.cash
    # Replay same decision/token -> blocked by token replay guard!
    fills2 = ledger.execute_batch(state, decision, rep, snap, mandate=mandate)
    assert len(fills2) == 0
    assert state.cash == cash_after_1
    assert ledger.security_rejections == 1

    # Fresh token with same proposal_id -> blocked by ledger idempotency key!
    decision_dup = decision.model_copy(
        update={"approval_token": issue_approval_token(comp_key, mandate, 1, [order])}
    )
    fills_dup = ledger.execute_batch(state, decision_dup, rep, snap, mandate=mandate)
    assert len(fills_dup) == 0
    assert ledger.duplicate_attempts_blocked == 1

    # Oversized buy exceeding cash triggers full atomic rollback
    bad_order = OrderProposal(
        proposal_id="P2",
        account_id="ACCT_TEST",
        day=1,
        proposer_agent="Test",
        ticker="TBILL_3M",
        side=OrderSide.BUY,
        quantity=500.0,
        estimated_price=100.0,
    )
    bad_decision = ComplianceDecision(
        account_id="ACCT_TEST",
        day=1,
        approved_orders=[bad_order],
        rejected_orders=[],
        remediation_orders=[],
        post_trade_compliant=True,
        approval_token=issue_approval_token(comp_key, mandate, 1, [bad_order]),
    )
    fills3 = ledger.execute_batch(state, bad_decision, rep, snap, mandate=mandate)
    assert len(fills3) == 0
    assert state.cash == cash_after_1
    assert ledger.verify_audit_chain() is True
