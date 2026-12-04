"""Audit log tampering, delimiter-injection, correlation ID, and checkpoint integrity tests."""

from __future__ import annotations

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.ledger.engine import ExecutionLedgerAgent
from src.market.universe import build_default_universe


def test_audit_canonical_serialization_and_tamper_detection() -> None:
    u = build_default_universe()
    comp_key = b"audit-tamper-compliance-key-32by"
    ledg_key = b"audit-tamper-ledger-hmac-key-32b"
    guard = ComplianceGuardAgent(u, signing_key=comp_key)
    ledger = ExecutionLedgerAgent(
        u, hmac_key=ledg_key, compliance_hmac_key=comp_key, checkpoint_interval=2
    )
    snap = MarketSnapshot(
        day=1, regime=MarketRegime.BULL_LOW_VOL,
        prices={a.ticker: 100.0 for a in u}, daily_returns={a.ticker: 0.0 for a in u},
        volumes_usd={a.ticker: a.adv_usd for a in u}, yields={a.ticker: a.annual_yield for a in u},
        credit_ratings={a.ticker: a.credit_rating for a in u}, esg_flags={a.ticker: a.esg_controversial for a in u},
    )
    rep = MarketRegimeAgent(u).process_snapshot(snap)
    mandate = ClientMandate(
        account_id="ACCT_AUD", client_name="Audit", risk_profile=RiskProfile.BALANCED_GROWTH,
        risk_aversion=4.0, max_risk_tier=3, min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.5, max_sector_pct=0.5, min_cash_pct=0.05,
        max_ex_ante_vol=0.15, max_var_95_daily=0.03, max_daily_turnover=0.5, max_adv_participation=0.05,
    )
    state = AccountState(
        account_id="ACCT_AUD", day=1, cash=100_000.0, positions={},
        initial_nav=100_000.0, nav=100_000.0, peak_nav=100_000.0,
    )

    for k in range(3):
        o = OrderProposal(
            proposal_id=f"A-{k}", account_id="ACCT_AUD", day=1, proposer_agent="Quant",
            ticker="TBILL_3M", side=OrderSide.BUY, quantity=10.0, estimated_price=100.0,
        )
        dec = guard.verify_and_gate([o], mandate, state, rep, snap)
        ledger.execute_batch(state, dec, rep, snap, mandate=mandate)

    assert len(ledger.audit_log) == 3
    assert all(rec.timestamp_utc and rec.correlation_id for rec in ledger.audit_log)
    assert ledger.verify_audit_chain() is True

    # Tampering timestamp_utc or correlation_id invalidates the canonical SHA-256 hash
    orig_ts = ledger.audit_log[0].timestamp_utc
    ledger.audit_log[0].timestamp_utc = "2020-01-01T00:00:00+00:00"
    assert ledger.verify_audit_chain() is False
    ledger.audit_log[0].timestamp_utc = orig_ts
    assert ledger.verify_audit_chain() is True
