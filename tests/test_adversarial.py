"""Adversarial & edge-case tests: rogue proposers, downgrades, ESG flags, and mid-horizon IPS shifts."""

from __future__ import annotations

from src.agents.compliance import ComplianceGuardAgent
from src.agents.market_agent import MarketRegimeAgent
from src.domain.enums import AssetClass, ComplianceRuleID, CreditRating, MarketRegime, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, MarketSnapshot, OrderProposal
from src.market.universe import build_default_universe


def _base_snapshot(day: int = 10) -> MarketSnapshot:
    universe = build_default_universe()
    return MarketSnapshot(
        day=day,
        regime=MarketRegime.HIGH_VOL_STRESS,
        prices={a.ticker: 100.0 for a in universe},
        daily_returns={a.ticker: 0.0 for a in universe},
        volumes_usd={a.ticker: a.adv_usd for a in universe},
        yields={a.ticker: a.annual_yield for a in universe},
        credit_ratings={a.ticker: a.credit_rating for a in universe},
        esg_flags={a.ticker: a.esg_controversial for a in universe},
    )


def test_compliance_guard_blocks_all_unsuitable_and_rogue_proposals() -> None:
    universe = build_default_universe()
    guard = ComplianceGuardAgent(universe)
    snap = _base_snapshot(day=15)
    rep = MarketRegimeAgent(universe).process_snapshot(snap)

    mandate = ClientMandate(
        account_id="ACCT_SAFE",
        client_name="Conservative Client",
        risk_profile=RiskProfile.CAPITAL_PRESERVATION,
        risk_aversion=10.0,
        max_risk_tier=2,
        accredited_investor=False,
        esg_strict=True,
        min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.25,
        max_sector_pct=0.50,
        min_cash_pct=0.05,
        max_ex_ante_vol=0.08,
        max_var_95_daily=0.015,
        max_daily_turnover=0.30,
        max_adv_participation=0.05,
        restricted_tickers=["SOV_10Y"],
        excluded_esg_tags=["fossil_fuels"],
    )
    state = AccountState(
        account_id="ACCT_SAFE",
        day=15,
        cash=1_000_000.0,
        positions={},
        initial_nav=1_000_000.0,
        nav=1_000_000.0,
        peak_nav=1_000_000.0,
    )

    rogue_orders = [
        # Restricted ticker
        OrderProposal(
            proposal_id="R1", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="SOV_10Y", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
        ),
        # Non-accredited private credit
        OrderProposal(
            proposal_id="R2", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="PRIV_CRED_A", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
        ),
        # ESG controversial fossil fuel equity
        OrderProposal(
            proposal_id="R3", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="LC_ENERGY_FF", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
        ),
        # Below credit rating floor (BB < BBB)
        OrderProposal(
            proposal_id="R4", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="HY_CORP_BB", side=OrderSide.BUY, quantity=500.0, estimated_price=100.0,
        ),
        # Short sell non-existent holding
        OrderProposal(
            proposal_id="R5", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="TBILL_3M", side=OrderSide.SELL, quantity=100.0, estimated_price=100.0,
        ),
        # NaN quantity
        OrderProposal(
            proposal_id="R6", account_id="ACCT_SAFE", day=15, proposer_agent="Rogue",
            ticker="SOV_2Y", side=OrderSide.BUY, quantity=float("nan"), estimated_price=100.0,
        ),
        # Valid compliant order
        OrderProposal(
            proposal_id="OK1", account_id="ACCT_SAFE", day=15, proposer_agent="Quant",
            ticker="SOV_2Y", side=OrderSide.BUY, quantity=1_500.0, estimated_price=100.0,
        ),
    ]

    decision = guard.verify_and_gate(rogue_orders, mandate, state, rep, snap)
    assert decision.post_trade_compliant is True
    assert len(decision.rejected_orders) == 6
    assert len(decision.approved_orders) == 1
    assert decision.approved_orders[0].proposal_id == "OK1"


def test_downgraded_bond_triggers_automatic_remediation() -> None:
    universe = build_default_universe()
    guard = ComplianceGuardAgent(universe)
    snap = _base_snapshot(day=165)
    # Downgrade IG_CORP_BBB2 from BBB to BB
    snap.credit_ratings["IG_CORP_BBB2"] = CreditRating.BB
    rep = MarketRegimeAgent(universe).process_snapshot(snap)

    mandate = ClientMandate(
        account_id="ACCT_DOWN",
        client_name="BBB Floor Client",
        risk_profile=RiskProfile.CAPITAL_PRESERVATION,
        risk_aversion=9.0,
        max_risk_tier=3,
        accredited_investor=False,
        esg_strict=False,
        min_credit_rating=CreditRating.BBB,
        max_single_asset_pct=0.25,
        max_sector_pct=0.50,
        min_cash_pct=0.05,
        max_ex_ante_vol=0.09,
        max_var_95_daily=0.015,
        max_daily_turnover=0.20,
        max_adv_participation=0.05,
    )
    # Account currently holds downgraded bond
    state = AccountState(
        account_id="ACCT_DOWN",
        day=165,
        cash=500_000.0,
        positions={"IG_CORP_BBB2": 2_000.0, "SOV_2Y": 3_000.0},
        initial_nav=1_000_000.0,
        nav=1_000_000.0,
        peak_nav=1_000_000.0,
    )

    decision = guard.verify_and_gate([], mandate, state, rep, snap)
    assert decision.post_trade_compliant is True
    assert len(decision.post_trade_violations) == 0
    sold_tickers = {o.ticker for o in decision.approved_orders if o.side == OrderSide.SELL}
    assert "IG_CORP_BBB2" in sold_tickers
    assert decision.target_weights["IG_CORP_BBB2"] == 0.0
