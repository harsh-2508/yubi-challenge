"""Zero-trust agent boundary tests: cross-account order injection & rogue proposer isolation."""

from __future__ import annotations

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe


def _snapshot(day: int = 3) -> MarketSnapshot:
    u = build_default_universe()
    return MarketSnapshot(
        day=day,
        regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u},
        daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u},
        yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u},
        esg_flags={a.ticker: a.esg_controversial for a in u},
    )


def test_cross_account_and_cross_day_proposals_rejected_at_guard() -> None:
    u = build_default_universe()
    comp_key = b"agent-trust-compliance-key-32bytes"
    guard = ComplianceGuardAgent(u, signing_key=comp_key)
    ledger = ExecutionLedgerAgent(u, compliance_hmac_key=comp_key)
    snap = _snapshot(day=3)
    rep = MarketRegimeAgent(u).process_snapshot(snap)

    mandate = ClientMandate(
        account_id="ACCT_001", client_name="Client 1", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.25, max_sector_pct=0.45, min_cash_pct=0.05,
        max_ex_ante_vol=0.14, max_var_95_daily=0.025, max_daily_turnover=0.35,
        max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_001", day=3, cash=500_000.0, positions={},
        initial_nav=500_000.0, nav=500_000.0, peak_nav=500_000.0,
    )

    # Altered account_id and altered day proposals injected into ACCT_001 batch
    proposals = [
        OrderProposal(
            proposal_id="X-ACCT", account_id="ACCT_999", day=3, proposer_agent="Rogue",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=100.0, estimated_price=100.0,
        ),
        OrderProposal(
            proposal_id="X-DAY", account_id="ACCT_001", day=2, proposer_agent="Rogue",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=100.0, estimated_price=100.0,
        ),
        OrderProposal(
            proposal_id="X-PRICE", account_id="ACCT_001", day=3, proposer_agent="Rogue",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=100.0, estimated_price=50.0,  # >5% price spoof
        ),
    ]

    decision = guard.verify_and_gate(proposals, mandate, state, rep, snap)
    assert len(decision.approved_orders) == 0
    assert len(decision.rejected_orders) == 3
    fills = ledger.execute_batch(state, decision, rep, snap, mandate=mandate)
    assert fills == []
    assert state.cash == 500_000.0
