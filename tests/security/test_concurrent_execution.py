"""Concurrent execution & race condition security tests."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe


def test_parallel_double_spend_race_serialized_safely() -> None:
    u = build_default_universe()
    comp_key = b"race-test-compliance-key-32bytes"
    guard = ComplianceGuardAgent(u, signing_key=comp_key)
    ledger = ExecutionLedgerAgent(u, compliance_hmac_key=comp_key)
    snap = MarketSnapshot(
        day=4, regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u}, daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u}, yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u}, esg_flags={a.ticker: a.esg_controversial for a in u},
    )
    rep = MarketRegimeAgent(u).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_RACE", client_name="Race", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=3.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.9, max_sector_pct=0.9, min_cash_pct=0.05,
        max_ex_ante_vol=0.20, max_var_95_daily=0.04, max_daily_turnover=0.9, max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_RACE", day=4, cash=10_000.0, positions={},
        initial_nav=10_000.0, nav=10_000.0, peak_nav=10_000.0,
    )

    decisions = []
    for k in range(5):
        o = OrderProposal(
            proposal_id=f"RACE-{k}", account_id="ACCT_RACE", day=4, proposer_agent="Quant",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=60.0, estimated_price=100.0,  # $6,000 each
        )
        decisions.append(guard.verify_and_gate([o], mandate, state, rep, snap))

    with ThreadPoolExecutor(max_workers=5) as pool:
        results = list(
            pool.map(lambda d: ledger.execute_batch(state, d, rep, snap, mandate=mandate), decisions)
        )

    # At most 1 of the 5 x $6,000 batches can fit in $10,000 cash -> zero overdraft!
    total_fills = sum(len(r) for r in results)
    assert total_fills == 1
    assert state.cash >= 0.0
    assert ledger.verify_audit_chain() is True
