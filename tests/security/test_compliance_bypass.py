"""Compliance bypass & token forgery penetration tests against ExecutionLedgerAgent."""

from __future__ import annotations

import time

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, ComplianceDecision, MarketSnapshot, OrderProposal
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe


def _setup() -> tuple:
    u = build_default_universe()
    comp_key = b"bypass-test-compliance-key-32byt"
    guard = ComplianceGuardAgent(u, signing_key=comp_key, approval_ttl_seconds=60)
    ledger = ExecutionLedgerAgent(u, compliance_hmac_key=comp_key)
    snap = MarketSnapshot(
        day=5, regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u}, daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u}, yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u}, esg_flags={a.ticker: a.esg_controversial for a in u},
    )
    rep = MarketRegimeAgent(u).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_001", client_name="Client 1", risk_profile=RiskProfile.CAPITAL_PRESERVATION,
        risk_aversion=8.0, max_risk_tier=2, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.25, max_sector_pct=0.45, min_cash_pct=0.05,
        max_ex_ante_vol=0.08, max_var_95_daily=0.015, max_daily_turnover=0.35,
        max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_001", day=5, cash=1_000_000.0, positions={},
        initial_nav=1_000_000.0, nav=1_000_000.0, peak_nav=1_000_000.0,
    )
    return u, comp_key, guard, ledger, snap, rep, mandate, state


def test_direct_execution_without_approval_token_blocked() -> None:
    _, _, _, ledger, snap, rep, mandate, state = _setup()
    rogue_order = OrderProposal(
        proposal_id="BYPASS-1", account_id="ACCT_001", day=5, proposer_agent="Rogue",
        ticker="GROWTH_AI", side=OrderSide.BUY, quantity=5000.0, estimated_price=100.0,
    )
    forged_decision = ComplianceDecision(
        account_id="ACCT_001", day=5, approved_orders=[rogue_order],
        rejected_orders=[], remediation_orders=[], post_trade_compliant=True,
        approval_token=None,
    )
    fills = ledger.execute_batch(state, forged_decision, rep, snap, mandate=mandate)
    assert fills == []
    assert state.cash == 1_000_000.0
    assert ledger.security_rejections == 1


def test_forged_signature_and_modified_order_quantity_blocked() -> None:
    _, _, guard, ledger, snap, rep, mandate, state = _setup()
    valid_order = OrderProposal(
        proposal_id="ORD-1", account_id="ACCT_001", day=5, proposer_agent="Quant",
        ticker="SOV_2Y", side=OrderSide.BUY, quantity=1000.0, estimated_price=100.0,
    )
    decision = guard.verify_and_gate([valid_order], mandate, state, rep, snap)
    assert decision.approval_token is not None

    # 1. Attacker tampers with approved order quantity after ComplianceGuard signed
    tampered_order = valid_order.model_copy(update={"quantity": 9000.0})
    tampered_dec = decision.model_copy(update={"approved_orders": [tampered_order]})
    assert ledger.execute_batch(state, tampered_dec, rep, snap, mandate=mandate) == []

    # 2. Attacker weakens mandate after ComplianceGuard signed
    weak_mandate = mandate.model_copy(update={"max_risk_tier": 5, "min_cash_pct": 0.01})
    assert ledger.execute_batch(state, decision, rep, snap, mandate=weak_mandate) == []

    # 3. Attacker forges signature bits
    bad_tok = decision.approval_token.model_copy(update={"signature": "a" * 64})
    forged_sig_dec = decision.model_copy(update={"approval_token": bad_tok})
    assert ledger.execute_batch(state, forged_sig_dec, rep, snap, mandate=mandate) == []

    # 4. Expired approval token blocked
    expired_fills = ledger.execute_batch(
        state, decision, rep, snap, mandate=mandate, now_epoch=int(time.time()) + 5000
    )
    assert expired_fills == []
    assert ledger.security_rejections == 4
    assert state.cash == 1_000_000.0
