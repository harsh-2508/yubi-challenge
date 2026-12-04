"""Non-Bypassable Pre-Trade & Post-Trade Compliance Guard Agent (Zero-Trust Policy Gate)."""

from __future__ import annotations

import math
import os
from typing import Dict, List, Tuple

import numpy as np

from src.agents.base import MarketIntelligenceReport
from src.agents.mandate_agent import ClientMandateAgent
from src.domain.enums import AssetClass, ComplianceRuleID, CreditRating, OrderSide
from src.domain.math_utils import parametric_var_95_daily, portfolio_annual_volatility
from src.domain.models import (
    AccountState,
    AssetSpec,
    ClientMandate,
    ComplianceDecision,
    ComplianceViolation,
    MarketSnapshot,
    OrderProposal,
)
from src.security.tokens import issue_approval_token


class ComplianceGuardAgent:
    """Deterministic formal invariant verifier and automated safe-remediation gate."""

    MAX_PROPOSALS_PER_BATCH = 500

    def __init__(
        self,
        universe: List[AssetSpec],
        signing_key: bytes | None = None,
        approval_ttl_seconds: int = 300,
    ) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.asset_map: Dict[str, AssetSpec] = {a.ticker: a for a in universe}
        self.ticker_to_idx: Dict[str, int] = {a.ticker: i for i, a in enumerate(universe)}
        self.n_assets = len(universe)
        self._mandate_helper = ClientMandateAgent(universe)
        self._signing_key: bytes = signing_key if signing_key is not None else os.urandom(32)
        self._approval_ttl_seconds: int = max(5, int(approval_ttl_seconds))

    def estimate_fee_rate(self, asset: AssetSpec, regime_stress: bool) -> float:
        """Conservative upper-bound fee + half-spread rate for pre-trade cash reservation."""
        spread = (asset.bid_ask_bps / 10_000.0) * (1.8 if regime_stress else 1.0)
        return spread + 0.0005  # spread + 5 bps slippage buffer

    def _validate_single_order(
        self,
        order: OrderProposal,
        mandate: ClientMandate,
        state: AccountState,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
        nav: float,
    ) -> List[ComplianceViolation]:
        """Validate individual order against INV-01, INV-02, INV-07, INV-09, INV-10."""
        violations: List[ComplianceViolation] = []

        # INV-10: Cross-account / cross-day / numeric sanity checks
        if order.account_id != mandate.account_id or order.day != snapshot.day:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    ticker=order.ticker,
                    message=(
                        f"Order account/day mismatch ({order.account_id}, day={order.day}) "
                        f"vs target ({mandate.account_id}, day={snapshot.day})"
                    ),
                )
            )
            return violations

        if (
            not math.isfinite(order.quantity)
            or not math.isfinite(order.estimated_price)
            or order.quantity <= 0.0
            or order.quantity > 1e9
            or order.estimated_price <= 0.0
            or order.estimated_price > 1e7
            or order.ticker not in self.asset_map
        ):
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    ticker=order.ticker,
                    message="Invalid ticker, non-finite quantity/price, or non-positive size",
                )
            )
            return violations

        asset = self.asset_map[order.ticker]
        # INV-10: Reject stale/spoofed estimated_price diverging >5% from sanitized market price
        mkt_p = market_report.sanitized_prices[order.ticker]
        if abs(order.estimated_price / mkt_p - 1.0) > 0.05:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    ticker=order.ticker,
                    message=f"Order estimated_price {order.estimated_price:.4f} diverges >5% from market {mkt_p:.4f}",
                    observed_value=order.estimated_price,
                    limit_value=mkt_p,
                )
            )
        # INV-09: Trading halt / corrupted tick / ADV participation
        if order.ticker in market_report.untradable_tickers:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_09_LIQUIDITY_AND_HALT,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    ticker=order.ticker,
                    message=f"Ticker {order.ticker} is halted or has corrupted tick data",
                )
            )
        else:
            adv = max(snapshot.volumes_usd.get(order.ticker, asset.adv_usd), 1.0)
            order_notional = order.quantity * market_report.sanitized_prices[order.ticker]
            adv_cap = (
                0.25 if order.is_compliance_remediation else mandate.max_adv_participation
            )
            if order_notional > adv * adv_cap:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_09_LIQUIDITY_AND_HALT,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=order.ticker,
                        message=f"Order notional ${order_notional:,.0f} exceeds {adv_cap:.1%} of ADV",
                        observed_value=order_notional / adv,
                        limit_value=adv_cap,
                    )
                )

        if order.side == OrderSide.SELL:
            held = state.positions.get(order.ticker, 0.0)
            if order.quantity > held + 1e-8:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=order.ticker,
                        message=f"Short-sell prohibited: sell qty {order.quantity:.4f} > held {held:.4f}",
                        observed_value=order.quantity,
                        limit_value=held,
                    )
                )
        else:  # BUY suitability checks
            ok, elig_viol = self._mandate_helper.is_asset_eligible(mandate, asset, snapshot)
            if not ok and elig_viol is not None:
                violations.append(elig_viol)

        return violations

    def simulate_post_trade_state(
        self,
        orders: List[OrderProposal],
        state: AccountState,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> tuple[float, Dict[str, float], float]:
        """Simulate exact cash, positions, and NAV after applying candidate `orders`."""
        prices = market_report.sanitized_prices
        positions = dict(state.positions)
        cash = state.cash
        stress = snapshot.regime.value in ("high_vol_stress", "liquidity_crisis")

        # Execute sells first, then buys
        ordered = sorted(orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)
        for o in ordered:
            p = prices[o.ticker]
            fee_rate = self.estimate_fee_rate(self.asset_map[o.ticker], stress)
            notional = o.quantity * p
            fee = notional * fee_rate
            if o.side == OrderSide.SELL:
                qty = min(o.quantity, positions.get(o.ticker, 0.0))
                positions[o.ticker] = max(0.0, positions.get(o.ticker, 0.0) - qty)
                cash += qty * p * (1.0 - fee_rate)
            else:
                positions[o.ticker] = positions.get(o.ticker, 0.0) + o.quantity
                cash -= notional + fee

        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = cash + holdings_val
        return cash, positions, nav

    def check_portfolio_invariants(
        self,
        mandate: ClientMandate,
        cash: float,
        positions: Dict[str, float],
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
        turnover_fraction: float = 0.0,
        allow_remediation_turnover: bool = False,
    ) -> List[ComplianceViolation]:
        """Verify all portfolio-level invariants on a candidate or realized state."""
        prices = market_report.sanitized_prices
        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = cash + holdings_val
        violations: List[ComplianceViolation] = []

        if not math.isfinite(nav) or nav <= 0.0:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Non-positive or non-finite NAV: {nav}",
                )
            )
            return violations

        cash_w = cash / nav
        if cash < -1e-6 or cash_w < mandate.min_cash_pct - 1e-5:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Cash weight {cash_w:.4f} violates floor {mandate.min_cash_pct:.4f}",
                    observed_value=cash_w,
                    limit_value=mandate.min_cash_pct,
                )
            )

        weights = np.zeros(self.n_assets, dtype=np.float64)
        sector_weights: Dict[str, float] = {}
        ac_weights: Dict[AssetClass, float] = {}

        for i, asset in enumerate(self.universe):
            tkr = asset.ticker
            qty = positions.get(tkr, 0.0)
            if qty < -1e-8:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_05_CASH_FLOOR_NO_LEVERAGE,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        ticker=tkr,
                        message=f"Negative share balance {qty:.6f} on {tkr}",
                    )
                )
            w_i = (max(0.0, qty) * prices[tkr]) / nav
            weights[i] = w_i
            sector_weights[asset.sector] = sector_weights.get(asset.sector, 0.0) + w_i
            ac_weights[asset.asset_class] = ac_weights.get(asset.asset_class, 0.0) + w_i

            if w_i > 1e-6:
                ok, elig_viol = self._mandate_helper.is_asset_eligible(mandate, asset, snapshot)
                if not ok and elig_viol is not None:
                    # Only flag if asset wasn't halted (halted assets cannot be sold today)
                    if tkr not in market_report.untradable_tickers:
                        violations.append(elig_viol)
                if w_i > mandate.max_single_asset_pct + 1e-4:
                    violations.append(
                        ComplianceViolation(
                            rule_id=ComplianceRuleID.INV_03_CONCENTRATION_CAP,
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            ticker=tkr,
                            message=f"Single asset {tkr} weight {w_i:.4f} > {mandate.max_single_asset_pct:.4f}",
                            observed_value=w_i,
                            limit_value=mandate.max_single_asset_pct,
                        )
                    )

        for sec, sw in sector_weights.items():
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
            if ac_weights.get(ac, 0.0) > max_w + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Asset class {ac.value} exceeds cap {max_w:.4f}",
                        observed_value=ac_weights.get(ac, 0.0),
                        limit_value=max_w,
                    )
                )

        for ac, min_w in mandate.asset_class_min.items():
            if snapshot.day > 0 and ac_weights.get(ac, 0.0) < min_w - 1e-3:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_04_ASSET_CLASS_BOUNDS,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Asset class {ac.value} weight {ac_weights.get(ac, 0.0):.4f} < min {min_w:.4f}",
                        observed_value=ac_weights.get(ac, 0.0),
                        limit_value=min_w,
                    )
                )

        ex_vol = portfolio_annual_volatility(weights, market_report.covariance_matrix)
        if ex_vol > mandate.max_ex_ante_vol + 1e-4:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Ex-ante vol {ex_vol:.4f} > {mandate.max_ex_ante_vol:.4f}",
                    observed_value=ex_vol,
                    limit_value=mandate.max_ex_ante_vol,
                )
            )

        var95 = parametric_var_95_daily(weights, market_report.covariance_matrix)
        if var95 > mandate.max_var_95_daily + 1e-4:
            violations.append(
                ComplianceViolation(
                    rule_id=ComplianceRuleID.INV_06_VOLATILITY_VAR_CEILING,
                    account_id=mandate.account_id,
                    day=snapshot.day,
                    message=f"Daily 95% VaR {var95:.4f} > {mandate.max_var_95_daily:.4f}",
                    observed_value=var95,
                    limit_value=mandate.max_var_95_daily,
                )
            )

        if snapshot.day > 0 and not allow_remediation_turnover:
            if turnover_fraction > mandate.max_daily_turnover + 1e-4:
                violations.append(
                    ComplianceViolation(
                        rule_id=ComplianceRuleID.INV_08_TURNOVER_LIMIT,
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        message=f"Daily turnover {turnover_fraction:.4f} > {mandate.max_daily_turnover:.4f}",
                        observed_value=turnover_fraction,
                        limit_value=mandate.max_daily_turnover,
                    )
                )

        return violations

    def _build_remediation_orders(
        self,
        mandate: ClientMandate,
        state: AccountState,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> List[OrderProposal]:
        """Generate minimal deterministic sells (and safe sovereign buys if needed) to restore 100% compliance."""
        prices = market_report.sanitized_prices
        positions = dict(state.positions)
        cash = state.cash
        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = max(cash + holdings_val, 1e-9)
        remediation: List[OrderProposal] = []
        stress = snapshot.regime.value in ("high_vol_stress", "liquidity_crisis")

        # Step 1: Liquidate any ineligible holdings (downgraded bonds, ESG-flagged, restricted)
        for asset in self.universe:
            tkr = asset.ticker
            qty = positions.get(tkr, 0.0)
            if qty <= 1e-8 or tkr in market_report.untradable_tickers:
                continue
            ok, _ = self._mandate_helper.is_asset_eligible(mandate, asset, snapshot)
            if not ok:
                remediation.append(
                    OrderProposal(
                        proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-ELIG",
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        proposer_agent="ComplianceGuardAgent",
                        ticker=tkr,
                        side=OrderSide.SELL,
                        quantity=round(qty, 8),
                        estimated_price=prices[tkr],
                        is_compliance_remediation=True,
                        rationale="Forced divestment of ineligible holding",
                    )
                )
                fee_r = self.estimate_fee_rate(asset, stress)
                cash += qty * prices[tkr] * (1.0 - fee_r)
                positions[tkr] = 0.0

        # Step 2: Trim single-asset concentration breaches
        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = max(cash + holdings_val, 1e-9)
        for asset in self.universe:
            tkr = asset.ticker
            qty = positions.get(tkr, 0.0)
            if qty <= 1e-8 or tkr in market_report.untradable_tickers:
                continue
            w = (qty * prices[tkr]) / nav
            cap = min(
                mandate.max_single_asset_pct * 0.96,
                mandate.asset_class_max.get(asset.asset_class, 1.0) * 0.96
                if mandate.asset_class_max.get(asset.asset_class, 1.0) < 1.0
                else 1.0,
            )
            if w > cap:
                excess_val = (w - cap) * nav
                sell_qty = round(min(qty, excess_val / prices[tkr]), 8)
                if sell_qty > 1e-8:
                    remediation.append(
                        OrderProposal(
                            proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-CAP",
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            proposer_agent="ComplianceGuardAgent",
                            ticker=tkr,
                            side=OrderSide.SELL,
                            quantity=sell_qty,
                            estimated_price=prices[tkr],
                            is_compliance_remediation=True,
                            rationale="Trim concentration breach",
                        )
                    )
                    fee_r = self.estimate_fee_rate(asset, stress)
                    cash += sell_qty * prices[tkr] * (1.0 - fee_r)
                    positions[tkr] = max(0.0, qty - sell_qty)

        # Step 2b: Trim sector concentration breaches
        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = max(cash + holdings_val, 1e-9)
        sector_totals: Dict[str, float] = {}
        for asset in self.universe:
            sector_totals[asset.sector] = (
                sector_totals.get(asset.sector, 0.0)
                + (positions.get(asset.ticker, 0.0) * prices[asset.ticker]) / nav
            )
        for sec, sw in sector_totals.items():
            if sw > mandate.max_sector_pct * 0.96:
                excess_sec_val = (sw - mandate.max_sector_pct * 0.95) * nav
                sec_assets = [
                    a
                    for a in self.universe
                    if a.sector == sec
                    and positions.get(a.ticker, 0.0) > 1e-8
                    and a.ticker not in market_report.untradable_tickers
                ]
                sec_assets.sort(key=lambda a: a.base_volatility, reverse=True)
                for asset in sec_assets:
                    if excess_sec_val <= 1.0:
                        break
                    tkr = asset.ticker
                    qty = positions.get(tkr, 0.0)
                    sell_qty = round(min(qty, excess_sec_val / prices[tkr]), 8)
                    if sell_qty > 1e-8:
                        remediation.append(
                            OrderProposal(
                                proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-SEC",
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                proposer_agent="ComplianceGuardAgent",
                                ticker=tkr,
                                side=OrderSide.SELL,
                                quantity=sell_qty,
                                estimated_price=prices[tkr],
                                is_compliance_remediation=True,
                                rationale=f"Trim sector {sec} concentration breach",
                            )
                        )
                        fee_r = self.estimate_fee_rate(asset, stress)
                        proceeds = sell_qty * prices[tkr] * (1.0 - fee_r)
                        cash += proceeds
                        positions[tkr] = max(0.0, qty - sell_qty)
                        excess_sec_val -= sell_qty * prices[tkr]

        # Step 3: Raise cash if below min_cash_pct or de-risk if vol/VaR exceeds ceiling
        for _ in range(3):
            holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
            nav = max(cash + holdings_val, 1e-9)
            w_vec = np.array(
                [(positions.get(t, 0.0) * prices[t]) / nav for t in self.tickers],
                dtype=np.float64,
            )
            ex_vol = portfolio_annual_volatility(w_vec, market_report.covariance_matrix)
            var95 = parametric_var_95_daily(w_vec, market_report.covariance_matrix)
            need_cash = max(0.0, (mandate.min_cash_pct + 0.003) * nav - cash)
            vol_breach = ex_vol > mandate.max_ex_ante_vol * 0.98 or var95 > mandate.max_var_95_daily * 0.98

            if need_cash <= 1.0 and not vol_breach:
                break

            # Sell highest-volatility / highest-weight tradable holdings first
            held_assets = [
                a
                for a in self.universe
                if positions.get(a.ticker, 0.0) > 1e-8
                and a.ticker not in market_report.untradable_tickers
            ]
            held_assets.sort(key=lambda a: a.base_volatility, reverse=True)
            if not held_assets:
                break
            if vol_breach:
                # De-risk risky non-minimum-bound assets by 25%
                for asset in held_assets:
                    tkr = asset.ticker
                    if asset.asset_class in mandate.asset_class_min:
                        continue
                    qty = positions.get(tkr, 0.0)
                    sell_qty = round(qty * 0.25, 8)
                    if sell_qty * prices[tkr] > 50.0:
                        remediation.append(
                            OrderProposal(
                                proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-VOL",
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                proposer_agent="ComplianceGuardAgent",
                                ticker=tkr,
                                side=OrderSide.SELL,
                                quantity=sell_qty,
                                estimated_price=prices[tkr],
                                is_compliance_remediation=True,
                                rationale="De-risk portfolio to satisfy vol/VaR ceiling",
                            )
                        )
                        fee_r = self.estimate_fee_rate(asset, stress)
                        cash += sell_qty * prices[tkr] * (1.0 - fee_r)
                        positions[tkr] = max(0.0, qty - sell_qty)
                        break
            elif need_cash > 1.0:
                for asset in held_assets:
                    tkr = asset.ticker
                    qty = positions.get(tkr, 0.0)
                    sell_qty = round(min(qty, (need_cash * 1.03) / prices[tkr]), 8)
                    if sell_qty > 1e-8:
                        remediation.append(
                            OrderProposal(
                                proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-CASH",
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                proposer_agent="ComplianceGuardAgent",
                                ticker=tkr,
                                side=OrderSide.SELL,
                                quantity=sell_qty,
                                estimated_price=prices[tkr],
                                is_compliance_remediation=True,
                                rationale="Raise cash to restore min_cash_pct floor",
                            )
                        )
                        fee_r = self.estimate_fee_rate(asset, stress)
                        cash += sell_qty * prices[tkr] * (1.0 - fee_r)
                        positions[tkr] = max(0.0, qty - sell_qty)
                        break

        # Step 4: Top up asset_class_min shortfalls using excess cash
        holdings_val = sum(positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = max(cash + holdings_val, 1e-9)
        for ac, min_w in mandate.asset_class_min.items():
            if min_w <= 0.0 or snapshot.day == 0:
                continue
            cur_ac_val = sum(
                positions.get(a.ticker, 0.0) * prices[a.ticker]
                for a in self.universe
                if a.asset_class == ac
            )
            if cur_ac_val / nav < min_w:
                need_val = ((min_w + 0.003) * nav) - cur_ac_val
                avail_cash = max(0.0, cash - (mandate.min_cash_pct + 0.003) * nav)
                buy_budget = min(need_val, avail_cash)
                if buy_budget <= 100.0:
                    continue
                candidates = [
                    a
                    for a in self.universe
                    if a.asset_class == ac
                    and a.ticker not in market_report.untradable_tickers
                    and self._mandate_helper.is_asset_eligible(mandate, a, snapshot)[0]
                ]
                candidates.sort(key=lambda a: a.base_volatility)
                for asset in candidates:
                    if buy_budget <= 100.0:
                        break
                    tkr = asset.ticker
                    fee_r = self.estimate_fee_rate(asset, stress)
                    cur_w = (positions.get(tkr, 0.0) * prices[tkr]) / nav
                    cur_sec_w = sum(
                        (positions.get(a.ticker, 0.0) * prices[a.ticker]) / nav
                        for a in self.universe
                        if a.sector == asset.sector
                    )
                    room_val = min(
                        max(0.0, (mandate.max_single_asset_pct * 0.96 - cur_w) * nav),
                        max(0.0, (mandate.max_sector_pct * 0.96 - cur_sec_w) * nav),
                    )
                    spend = min(buy_budget / (1.0 + fee_r), room_val)
                    if spend > 100.0:
                        qty = round(spend / prices[tkr], 8)
                        # Verify candidate buy does not breach ex-ante volatility/VaR ceilings
                        cand_pos = dict(positions)
                        cand_pos[tkr] = cand_pos.get(tkr, 0.0) + qty
                        cand_cash = cash - qty * prices[tkr] * (1.0 + fee_r)
                        cand_nav = max(
                            cand_cash + sum(cand_pos.get(t, 0.0) * prices[t] for t in self.tickers),
                            1e-9,
                        )
                        cand_w = np.array(
                            [(cand_pos.get(t, 0.0) * prices[t]) / cand_nav for t in self.tickers],
                            dtype=np.float64,
                        )
                        if (
                            portfolio_annual_volatility(cand_w, market_report.covariance_matrix)
                            > mandate.max_ex_ante_vol * 0.98
                            or parametric_var_95_daily(cand_w, market_report.covariance_matrix)
                            > mandate.max_var_95_daily * 0.98
                        ):
                            continue
                        remediation.append(
                            OrderProposal(
                                proposal_id=f"REM-{snapshot.day}-{mandate.account_id}-{tkr}-ACMIN",
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                proposer_agent="ComplianceGuardAgent",
                                ticker=tkr,
                                side=OrderSide.BUY,
                                quantity=qty,
                                estimated_price=prices[tkr],
                                is_compliance_remediation=True,
                                rationale=f"Restore {ac.value} minimum allocation",
                            )
                        )
                        cash = cand_cash
                        positions = cand_pos
                        buy_budget -= qty * prices[tkr] * (1.0 + fee_r)

        return remediation

    def verify_and_gate(
        self,
        proposals: List[OrderProposal],
        mandate: ClientMandate,
        state: AccountState,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> ComplianceDecision:
        """Gate every proposed order; reject breaches and synthesize safe remediation if needed."""
        prices = market_report.sanitized_prices
        holdings_val = sum(state.positions.get(t, 0.0) * prices[t] for t in self.tickers)
        nav = max(state.cash + holdings_val, 1e-9)

        approved: List[OrderProposal] = []
        rejected: List[Tuple[OrderProposal, List[ComplianceViolation]]] = []
        seen_ids = set()

        # Resource-exhaustion guard against oversized proposal floods
        if len(proposals) > self.MAX_PROPOSALS_PER_BATCH:
            excess = proposals[self.MAX_PROPOSALS_PER_BATCH :]
            proposals = proposals[: self.MAX_PROPOSALS_PER_BATCH]
            for extra in excess:
                rejected.append(
                    (
                        extra,
                        [
                            ComplianceViolation(
                                rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                ticker=extra.ticker,
                                message="Proposal batch size limit exceeded",
                            )
                        ],
                    )
                )

        for order in proposals:
            if order.proposal_id in seen_ids:
                rejected.append(
                    (
                        order,
                        [
                            ComplianceViolation(
                                rule_id=ComplianceRuleID.INV_10_NUMERIC_SANITY,
                                account_id=mandate.account_id,
                                day=snapshot.day,
                                ticker=order.ticker,
                                message=f"Duplicate proposal_id {order.proposal_id}",
                            )
                        ],
                    )
                )
                continue
            seen_ids.add(order.proposal_id)

            single_viols = self._validate_single_order(
                order, mandate, state, market_report, snapshot, nav
            )
            if single_viols:
                rejected.append((order, single_viols))
            else:
                approved.append(order)

        # Simulate batch & iteratively drop offending BUYs if portfolio invariants fail
        has_remediation = any(o.is_compliance_remediation for o in approved)
        while approved:
            cash_sim, pos_sim, nav_sim = self.simulate_post_trade_state(
                approved, state, market_report, snapshot
            )
            turn_notional = sum(o.quantity * prices[o.ticker] for o in approved)
            turn_frac = (0.5 * turn_notional) / max(nav, 1e-9)
            port_viols = self.check_portfolio_invariants(
                mandate,
                cash_sim,
                pos_sim,
                market_report,
                snapshot,
                turnover_fraction=turn_frac,
                allow_remediation_turnover=has_remediation,
            )
            if not port_viols:
                break

            # Reject the last BUY order (non-remediation) first
            buy_indices = [
                idx
                for idx, o in enumerate(approved)
                if o.side == OrderSide.BUY and not o.is_compliance_remediation
            ]
            if buy_indices:
                drop_idx = buy_indices[-1]
                dropped = approved.pop(drop_idx)
                rejected.append((dropped, port_viols))
            else:
                # Drop non-remediation SELLs if they break asset_class_min
                sell_indices = [
                    idx
                    for idx, o in enumerate(approved)
                    if o.side == OrderSide.SELL and not o.is_compliance_remediation
                ]
                if sell_indices:
                    drop_idx = sell_indices[-1]
                    dropped = approved.pop(drop_idx)
                    rejected.append((dropped, port_viols))
                else:
                    break

        # Final post-trade verification on approved batch; synthesize remediation if still in breach
        cash_fin, pos_fin, _ = self.simulate_post_trade_state(
            approved, state, market_report, snapshot
        )
        turn_frac_fin = (0.5 * sum(o.quantity * prices[o.ticker] for o in approved)) / max(nav, 1e-9)
        final_viols = self.check_portfolio_invariants(
            mandate,
            cash_fin,
            pos_fin,
            market_report,
            snapshot,
            turnover_fraction=turn_frac_fin,
            allow_remediation_turnover=has_remediation,
        )

        remediation_orders: List[OrderProposal] = []
        if final_viols:
            # Synthesize deterministic remediation from current state
            remediation_orders = self._build_remediation_orders(
                mandate, state, market_report, snapshot
            )
            approved = list(remediation_orders)
            cash_fin, pos_fin, _ = self.simulate_post_trade_state(
                approved, state, market_report, snapshot
            )
            final_viols = self.check_portfolio_invariants(
                mandate,
                cash_fin,
                pos_fin,
                market_report,
                snapshot,
                turnover_fraction=0.0,
                allow_remediation_turnover=True,
            )

        target_weights: Dict[str, float] = {}
        nav_fin = max(
            cash_fin + sum(pos_fin.get(t, 0.0) * prices[t] for t in self.tickers),
            1e-9,
        )
        for t in self.tickers:
            target_weights[t] = (pos_fin.get(t, 0.0) * prices[t]) / nav_fin
        target_weights["CASH"] = cash_fin / nav_fin

        post_ok = len(final_viols) == 0
        approval_tok = (
            issue_approval_token(
                signing_key=self._signing_key,
                mandate=mandate,
                day=snapshot.day,
                approved_orders=approved,
                ttl_seconds=self._approval_ttl_seconds,
            )
            if (post_ok and approved)
            else None
        )

        return ComplianceDecision(
            account_id=mandate.account_id,
            day=snapshot.day,
            approved_orders=approved,
            rejected_orders=rejected,
            remediation_orders=remediation_orders,
            post_trade_compliant=post_ok,
            post_trade_violations=final_viols,
            target_weights=target_weights,
            approval_token=approval_tok,
        )
