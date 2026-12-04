"""Denial-of-service & resource-exhaustion defense tests."""

from __future__ import annotations

import pytest

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.market.universe import build_default_universe
from src.security import InputSecurityError
from src.simulation.orchestrator import PortfolioSimulationOrchestrator


def test_orchestrator_rejects_excessive_accounts_or_days() -> None:
    with pytest.raises(InputSecurityError):
        PortfolioSimulationOrchestrator(num_accounts=50_000, num_days=10)
    with pytest.raises(InputSecurityError):
        PortfolioSimulationOrchestrator(num_accounts=5, num_days=50_000)


def test_compliance_guard_caps_excessive_proposal_flood() -> None:
    u = build_default_universe()
    guard = ComplianceGuardAgent(u)
    snap = MarketSnapshot(
        day=1, regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u}, daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u}, yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u}, esg_flags={a.ticker: a.esg_controversial for a in u},
    )
    rep = MarketRegimeAgent(u).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_DOS", client_name="DoS", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.25, max_sector_pct=0.45, min_cash_pct=0.05,
        max_ex_ante_vol=0.14, max_var_95_daily=0.025, max_daily_turnover=0.35, max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_DOS", day=1, cash=500_000.0, positions={},
        initial_nav=500_000.0, nav=500_000.0, peak_nav=500_000.0,
    )

    flood = [
        OrderProposal(
            proposal_id=f"FLOOD-{k}", account_id="ACCT_DOS", day=1, proposer_agent="Flooder",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=1.0, estimated_price=100.0,
        )
        for k in range(700)
    ]
    decision = guard.verify_and_gate(flood, mandate, state, rep, snap)
    # Proposals above MAX_PROPOSALS_PER_BATCH (500) are rejected cleanly
    assert len(decision.rejected_orders) >= 200
