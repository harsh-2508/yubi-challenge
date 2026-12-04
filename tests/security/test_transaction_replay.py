"""Transaction replay and duplicate execution defense tests."""

from __future__ import annotations

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe
from src.security.tokens import issue_approval_token


def test_token_replay_and_idempotency_replay_both_blocked() -> None:
    u = build_default_universe()
    comp_key = b"replay-test-compliance-key-32byt"
    guard = ComplianceGuardAgent(u, signing_key=comp_key)
    ledger = ExecutionLedgerAgent(u, compliance_hmac_key=comp_key)
    snap = MarketSnapshot(
        day=2, regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u}, daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u}, yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u}, esg_flags={a.ticker: a.esg_controversial for a in u},
    )
    rep = MarketRegimeAgent(u).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_REP", client_name="Replay", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.5, max_sector_pct=0.5, min_cash_pct=0.05,
        max_ex_ante_vol=0.15, max_var_95_daily=0.03, max_daily_turnover=0.5, max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_REP", day=2, cash=100_000.0, positions={},
        initial_nav=100_000.0, nav=100_000.0, peak_nav=100_000.0,
    )

    order = OrderProposal(
        proposal_id="REP-1", account_id="ACCT_REP", day=2, proposer_agent="Quant",
        ticker="TBILL_3M", side=OrderSide.BUY, quantity=50.0, estimated_price=100.0,
    )
    decision = guard.verify_and_gate([order], mandate, state, rep, snap)
    fills_first = ledger.execute_batch(state, decision, rep, snap, mandate=mandate)
    assert len(fills_first) == 1
    cash_after = state.cash

    # Replay exact same ComplianceDecision -> blocked by consumed auth_id token guard
    assert ledger.execute_batch(state, decision, rep, snap, mandate=mandate) == []
    assert ledger.security_rejections == 1
    assert state.cash == cash_after

    # Mint a fresh token for the same proposal_id -> blocked by ledger idempotency key
    fresh_tok = issue_approval_token(comp_key, mandate, 2, [order])
    replayed_dec = decision.model_copy(update={"approval_token": fresh_tok})
    assert ledger.execute_batch(state, replayed_dec, rep, snap, mandate=mandate) == []
    assert ledger.duplicate_attempts_blocked == 1
    assert state.cash == cash_after
