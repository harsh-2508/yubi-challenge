"""Independent post-trade compliance oracle decoupled from ComplianceGuardAgent."""

from __future__ import annotations

import math
from typing import Dict, List, Set

import numpy as np

from src.domain.enums import AssetClass, ComplianceRuleID, CreditRating, OrderSide
from src.domain.models import (
    AccountState,
    AssetSpec,
    ClientMandate,
    ComplianceViolation,
    Fill,
    MarketSnapshot,
)


class IndependentComplianceOracle:
    """Standalone verifier auditing realized portfolio state and fills against INV-01..INV-11.

    Intentionally shares zero code with ComplianceGuardAgent or ClientMandateAgent.
    """

    @staticmethod
    def check_mandate_feasibility(
        mandate: ClientMandate,
        universe: List[AssetSpec],
        snapshot: MarketSnapshot,
    ) -> List[ComplianceViolation]:
        """Verify that `mandate` constraints define a non-empty feasible region."""
        violations: List[ComplianceViolation] = []
        min_sum = sum(max(0.0, v) for v in mandate.asset_class_min.values())
        if mandate.min_cash_pct + min_sum > 1.0 + 1e-6:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=(
                        f"Infeasible mandate: min_cash ({mandate.min_cash_pct:.3f}) + "
                        f"asset_class_min sum ({min_sum:.3f}) > 1.0"
                    ),
                    observed_value=mandate.min_cash_pct + min_sum,
                    limit_value=1.0,
                )
            )
        for ac, min_w in mandate.asset_class_min.items():
            max_w = mandate.asset_class_max.get(ac, 1.0)
            if min_w > max_w + 1e-6:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Infeasible mandate: {ac.value} min ({min_w:.3f}) > max ({max_w:.3f})",
                        observed_value=min_w,
                        limit_value=max_w,
                    )
                )
        return violations

    @classmethod
    def audit_realized_state(
        cls,
        mandate: ClientMandate,
        state: AccountState,
        fills: List[Fill],
        universe: List[AssetSpec],
        snapshot: MarketSnapshot,
        sanitized_prices: Dict[str, float],
        annual_cov: np.ndarray,
        untradable_tickers: Set[str],
        pre_trade_nav: float,
        allow_remediation_turnover: bool = False,
        has_remediation_fills: bool = False,
    ) -> List[ComplianceViolation]:
        """Independently verify all 11 invariants on the post-execution AccountState and Fills."""
        violations = cls.check_mandate_feasibility(mandate, universe, snapshot)
        asset_by_tkr = {a.ticker: a for a in universe}

        # INV-10: Finite cash and positive NAV
        if not math.isfinite(state.cash) or state.cash < -1e-6:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Overdraft or non-finite cash: {state.cash}",
                    observed_value=state.cash if math.isfinite(state.cash) else None,
                    limit_value=0.0,
                )
            )

        holdings_val = 0.0
        for tkr, qty in state.positions.items():
            if not math.isfinite(qty) or qty < -1e-8:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=tkr,
                        message=f"Negative or non-finite holding {qty} for {tkr}",
                    )
                )
            p = sanitized_prices.get(tkr, float("nan"))
            if not math.isfinite(p) or p <= 0.0:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=tkr,
                        message=f"Invalid price {p} for held ticker {tkr}",
                    )
                )
                continue
            holdings_val += max(0.0, qty) * p

        nav = state.cash + holdings_val
        if not math.isfinite(nav) or nav <= 0.0:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Non-positive or non-finite realized NAV: {nav}",
                )
            )
            return violations

        # INV-05: Cash floor and leverage check
        cash_w = state.cash / nav
        if cash_w < mandate.min_cash_pct - 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Realized cash weight {cash_w:.4f} < floor {mandate.min_cash_pct:.4f}",
                    observed_value=cash_w,
                    limit_value=mandate.min_cash_pct,
                )
            )

        # Verify every fill independently (INV-01, INV-02, INV-07, INV-09, INV-10)
        seen_idem: Set[str] = set()
        gross_turnover_notional = 0.0
        for fill in fills:
            if fill.idempotency_key in seen_idem:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=fill.ticker,
                        message=f"Duplicate fill idempotency key {fill.idempotency_key}",
                    )
                )
            seen_idem.add(fill.idempotency_key)

            if fill.ticker in untradable_tickers:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_09_LIQUIDITY_AND_HALT,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=fill.ticker,
                        message=f"Executed fill in untradable/halted ticker {fill.ticker}",
                    )
                )
            asset = asset_by_tkr[fill.ticker]
            adv = max(snapshot.volumes_usd.get(fill.ticker, asset.adv_usd), 1.0)
            adv_cap = 0.25 if has_remediation_fills else mandate.max_adv_participation
            if fill.gross_notional > adv * adv_cap + 1e-3:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_09_LIQUIDITY_AND_HALT,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=fill.ticker,
                        message=f"Fill notional {fill.gross_notional:.2f} > ADV cap",
                        observed_value=fill.gross_notional / adv,
                        limit_value=adv_cap,
                    )
                )
            gross_turnover_notional += fill.gross_notional

            if fill.side == OrderSide.BUY:
                esg_flag = snapshot.esg_flags.get(fill.ticker, asset.esg_controversial)
                rating = snapshot.credit_ratings.get(fill.ticker, asset.credit_rating)
                if (
                    fill.ticker in mandate.restricted_tickers
                    or (asset.accredited_only and not mandate.accredited_investor)
                    or (mandate.esg_strict and esg_flag)
                    or (asset.esg_tag and asset.esg_tag in mandate.excluded_esg_tags)
                ):
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            ticker=fill.ticker,
                            message=f"Unsuitable BUY fill on restricted/ESG/non-accredited {fill.ticker}",
                        )
                    )
                if rating != CreditRating.NR and rating < mandate.min_credit_rating:
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_02_CREDIT_RATING_FLOOR,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            ticker=fill.ticker,
                            message=f"Unsuitable BUY fill below credit floor on {fill.ticker}",
                        )
                    )
                if asset.risk_tier > mandate.max_risk_tier:
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_07_SUITABILITY_RISK_TIER,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            ticker=fill.ticker,
                            message=f"Unsuitable BUY fill exceeding max_risk_tier on {fill.ticker}",
                        )
                    )

        # INV-08: Daily turnover
        turnover_frac = (0.5 * gross_turnover_notional) / max(pre_trade_nav, 1e-9)
        if snapshot.day > 0 and not allow_remediation_turnover:
            if turnover_frac > mandate.max_daily_turnover + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_08_TURNOVER_LIMIT,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Realized turnover {turnover_frac:.4f} > {mandate.max_daily_turnover:.4f}",
                        observed_value=turnover_frac,
                        limit_value=mandate.max_daily_turnover,
                    )
                )

        # Held portfolio checks (INV-01..04, INV-06, INV-07, INV-11)
        w = np.zeros(len(universe), dtype=np.float64)
        sector_w: Dict[str, float] = {}
        ac_w: Dict[AssetClass, float] = {}

        for idx, asset in enumerate(universe):
            tkr = asset.ticker
            qty = max(0.0, state.positions.get(tkr, 0.0))
            wi = (qty * sanitized_prices[tkr]) / nav
            w[idx] = wi
            sector_w[asset.sector] = sector_w.get(asset.sector, 0.0) + wi
            ac_w[asset.asset_class] = ac_w.get(asset.asset_class, 0.0) + wi

            if wi > 1e-6:
                if tkr not in untradable_tickers:
                    esg_flag = snapshot.esg_flags.get(tkr, asset.esg_controversial)
                    rating = snapshot.credit_ratings.get(tkr, asset.credit_rating)
                    if (
                        tkr in mandate.restricted_tickers
                        or (asset.accredited_only and not mandate.accredited_investor)
                        or (mandate.esg_strict and esg_flag)
                        or (asset.esg_tag and asset.esg_tag in mandate.excluded_esg_tags)
                    ):
                        violations.append(
                            ComplianceViolation(
                                rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                ticker=tkr,
                                message=f"Ineligible holding {tkr} remains in portfolio",
                            )
                        )
                    if rating != CreditRating.NR and rating < mandate.min_credit_rating:
                        violations.append(
                            ComplianceViolation(
                                rule_id=ComplianceRuleID.INV_02_CREDIT_RATING_FLOOR,
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                ticker=tkr,
                                message=f"Downgraded holding {tkr} ({rating.name}) remains in portfolio",
                            )
                        )
                    if asset.risk_tier > mandate.max_risk_tier:
                        violations.append(
                            ComplianceViolation(
                                rule_id=ComplianceRuleID.INV_07_SUITABILITY_RISK_TIER,
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                ticker=tkr,
                                message=f"Risk-tier breach holding {tkr} remains in portfolio",
                            )
                        )

                if wi > mandate.max_single_asset_pct + 1e-4:
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_03_CONCENTRATION_CAP,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            ticker=tkr,
                            message=f"Concentration {wi:.4f} > {mandate.max_single_asset_pct:.4f}",
                            observed_value=wi,
                            limit_value=mandate.max_single_asset_pct,
                        )
                    )

        for sec, sw in sector_w.items():
            if sw > mandate.max_sector_pct + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_11_SECTOR_CONCENTRATION,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Sector {sec} weight {sw:.4f} > {mandate.max_sector_pct:.4f}",
                        observed_value=sw,
                        limit_value=mandate.max_sector_pct,
                    )
                )

        for ac, max_w in mandate.asset_class_max.items():
            if ac_w.get(ac, 0.0) > max_w + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Asset class {ac.value} {ac_w.get(ac, 0.0):.4f} > {max_w:.4f}",
                    )
                )

        if snapshot.day > 0:
            for ac, min_w in mandate.asset_class_min.items():
                if ac_w.get(ac, 0.0) < min_w - 1e-3:
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            message=f"Asset class {ac.value} {ac_w.get(ac, 0.0):.4f} < {min_w:.4f}",
                        )
                    )

        # INV-06: Independent ex-ante volatility and 95% VaR check
        ex_vol = math.sqrt(max(0.0, float(w @ annual_cov @ w)))
        var95 = 1.6448536269514722 * (ex_vol / math.sqrt(252.0))
        if ex_vol > mandate.max_ex_ante_vol + 1e-4:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Realized ex-ante vol {ex_vol:.4f} > {mandate.max_ex_ante_vol:.4f}",
                    observed_value=ex_vol,
                    limit_value=mandate.max_ex_ante_vol,
                )
            )
        if var95 > mandate.max_var_95_daily + 1e-4:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Realized 95% VaR {var95:.4f} > {mandate.max_var_95_daily:.4f}",
                    observed_value=var95,
                    limit_value=mandate.max_var_95_daily,
                )
            )

        return violations
