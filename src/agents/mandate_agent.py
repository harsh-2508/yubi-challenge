"""Client Suitability & Mandate Agent: IPS enforcement, drift & downgrade detection."""

from __future__ import annotations

from typing import Dict, List, Set

import numpy as np

from src.agents.base import AccountSuitabilityContext, MarketIntelligenceReport
from src.domain.enums import AssetClass, ComplianceRuleID, CreditRating, MarketRegime
from src.domain.math_utils import parametric_var_95_daily, portfolio_annual_volatility
from src.domain.models import AccountState, AssetSpec, ClientMandate, ComplianceViolation, MarketSnapshot


class ClientMandateAgent:
    """Evaluates account IPS suitability, detects breaches, and triggers rebalances."""

    def __init__(
        self,
        universe: List[AssetSpec],
        rebalance_cadence_days: int = 21,
        drift_threshold: float = 0.035,
    ) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.ticker_to_idx = {a.ticker: i for i, a in enumerate(universe)}
        self.n_assets = len(universe)
        self.rebalance_cadence_days = rebalance_cadence_days
        self.drift_threshold = drift_threshold
        self._last_regime: MarketRegime | None = None
        self._target_weights_cache: Dict[str, np.ndarray] = {}

    def record_target_weights(self, account_id: str, weights: np.ndarray) -> None:
        self._target_weights_cache[account_id] = weights.copy()

    def is_asset_eligible(
        self,
        mandate: ClientMandate,
        asset: AssetSpec,
        snapshot: MarketSnapshot,
    ) -> tuple[bool, ComplianceViolation | None]:
        """Determine if `asset` is permitted under `mandate` given today's ratings/ESG flags."""
        tkr = asset.ticker
        if tkr in mandate.restricted_tickers:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Ticker {tkr} is explicitly restricted by client mandate",
            )
        if asset.accredited_only and not mandate.accredited_investor:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Ticker {tkr} requires accredited investor status",
            )
        esg_flag = snapshot.esg_flags.get(tkr, asset.esg_controversial)
        if mandate.esg_strict and esg_flag:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Ticker {tkr} fails strict ESG screening",
            )
        if asset.esg_tag and asset.esg_tag in mandate.excluded_esg_tags:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_01_RESTRICTED_ASSET,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Ticker {tkr} carries excluded ESG tag '{asset.esg_tag}'",
            )
        if asset.risk_tier > mandate.max_risk_tier:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_07_SUITABILITY_RISK_TIER,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Risk tier {asset.risk_tier} exceeds client max {mandate.max_risk_tier}",
                observed_value=float(asset.risk_tier),
                limit_value=float(mandate.max_risk_tier),
            )
        rating = snapshot.credit_ratings.get(tkr, asset.credit_rating)
        if rating != CreditRating.NR and rating < mandate.min_credit_rating:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_02_CREDIT_RATING_FLOOR,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Credit rating {rating.name} below floor {mandate.min_credit_rating.name}",
                observed_value=float(rating.value),
                limit_value=float(mandate.min_credit_rating.value),
            )
        ac_max = mandate.asset_class_max.get(asset.asset_class, 1.0)
        if ac_max <= 0.0:
            return False, ComplianceViolation(
                rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                account_id=mandate.account_id,
                day=snapshot.day,
                ticker=tkr,
                message=f"Asset class {asset.asset_class.value} capped at 0% for mandate",
                limit_value=0.0,
            )
        return True, None

    def evaluate_account(
        self,
        mandate: ClientMandate,
        state: AccountState,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
        account_index: int = 0,
        had_mutation_today: bool = False,
    ) -> AccountSuitabilityContext:
        """Compute current weights, detect any IPS breaches, and determine rebalance trigger."""
        prices = market_report.sanitized_prices
        holdings_val = sum(
            state.positions.get(tkr, 0.0) * prices[tkr] for tkr in self.tickers
        )
        nav = max(state.cash + holdings_val, 1e-9)

        weights = np.zeros(self.n_assets + 1, dtype=np.float64)
        for i, tkr in enumerate(self.tickers):
            qty = state.positions.get(tkr, 0.0)
            if qty > 0.0:
                weights[i] = (qty * prices[tkr]) / nav
        weights[self.n_assets] = state.cash / nav

        eligible_mask = np.ones(self.n_assets, dtype=bool)
        upper_bounds = np.full(self.n_assets, mandate.max_single_asset_pct, dtype=np.float64)
        violations: List[ComplianceViolation] = []
        mandatory_exits: Set[str] = set()

        sector_weights: Dict[str, float] = {}
        ac_weights: Dict[AssetClass, float] = {}

        for i, asset in enumerate(self.universe):
            tkr = asset.ticker
            w_i = float(weights[i])
            sector_weights[asset.sector] = sector_weights.get(asset.sector, 0.0) + w_i
            ac_weights[asset.asset_class] = ac_weights.get(asset.asset_class, 0.0) + w_i

            ok, viol = self.is_asset_eligible(mandate, asset, snapshot)
            if not ok:
                eligible_mask[i] = False
                upper_bounds[i] = 0.0
                if w_i > 1e-6 and viol is not None:
                    violations.append(viol)
                    mandatory_exits.add(tkr)

            if w_i > mandate.max_single_asset_pct + 1e-5:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_03_CONCENTRATION_CAP,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=tkr,
                        message=f"Concentration {w_i:.4f} exceeds cap {mandate.max_single_asset_pct:.4f}",
                        observed_value=w_i,
                        limit_value=mandate.max_single_asset_pct,
                    )
                )

        # Sector & asset-class bounds check on current portfolio
        for sec, sw in sector_weights.items():
            if sw > mandate.max_sector_pct + 1e-5:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_11_SECTOR_CONCENTRATION,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Sector {sec} weight {sw:.4f} exceeds cap {mandate.max_sector_pct:.4f}",
                        observed_value=sw,
                        limit_value=mandate.max_sector_pct,
                    )
                )
        for ac, min_w in mandate.asset_class_min.items():
            cur_ac = ac_weights.get(ac, 0.0)
            if cur_ac < min_w - 1e-5 and snapshot.day > 0:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Asset class {ac.value} weight {cur_ac:.4f} below min {min_w:.4f}",
                        observed_value=cur_ac,
                        limit_value=min_w,
                    )
                )
        for ac, max_w in mandate.asset_class_max.items():
            cur_ac = ac_weights.get(ac, 0.0)
            if cur_ac > max_w + 1e-5:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Asset class {ac.value} weight {cur_ac:.4f} exceeds max {max_w:.4f}",
                        observed_value=cur_ac,
                        limit_value=max_w,
                    )
                )

        # Cash floor check
        if weights[self.n_assets] < mandate.min_cash_pct - 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Cash {weights[self.n_assets]:.4f} below floor {mandate.min_cash_pct:.4f}",
                    observed_value=float(weights[self.n_assets]),
                    limit_value=mandate.min_cash_pct,
                )
            )

        # Volatility & VaR check
        asset_w = weights[: self.n_assets]
        ex_vol = portfolio_annual_volatility(asset_w, market_report.covariance_matrix)
        var_95 = parametric_var_95_daily(asset_w, market_report.covariance_matrix)
        if ex_vol > mandate.max_ex_ante_vol + 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Ex-ante vol {ex_vol:.4f} exceeds cap {mandate.max_ex_ante_vol:.4f}",
                    observed_value=ex_vol,
                    limit_value=mandate.max_ex_ante_vol,
                )
            )
        if var_95 > mandate.max_var_95_daily + 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Parametric 95% daily VaR {var_95:.4f} exceeds cap {mandate.max_var_95_daily:.4f}",
                    observed_value=var_95,
                    limit_value=mandate.max_var_95_daily,
                )
            )

        # Rebalance triggers
        regime_changed = (
            self._last_regime is not None and market_report.regime != self._last_regime
        )
        cached_target = self._target_weights_cache.get(mandate.account_id)
        max_drift = (
            float(np.max(np.abs(weights - cached_target)))
            if cached_target is not None
            else 1.0
        )

        needs_rebalance = False
        reason = "hold"
        if snapshot.day == 0:
            needs_rebalance = True
            reason = "initial_deployment"
        elif violations:
            needs_rebalance = True
            reason = "compliance_remediation"
        elif had_mutation_today:
            needs_rebalance = True
            reason = "client_mutation"
        elif regime_changed:
            needs_rebalance = True
            reason = f"regime_shift:{market_report.regime.value}"
        elif max_drift >= self.drift_threshold:
            needs_rebalance = True
            reason = f"drift:{max_drift:.3f}"
        elif (snapshot.day + account_index) % self.rebalance_cadence_days == 0:
            needs_rebalance = True
            reason = "scheduled_cadence"

        return AccountSuitabilityContext(
            account_id=mandate.account_id,
            day=snapshot.day,
            nav=nav,
            current_weights=weights,
            eligible_mask=eligible_mask,
            upper_weight_bounds=upper_bounds,
            holding_violations=violations,
            needs_rebalance=needs_rebalance,
            rebalance_reason=reason,
            mandatory_exit_tickers=mandatory_exits,
        )

    def end_of_day(self, regime: MarketRegime) -> None:
        self._last_regime = regime
