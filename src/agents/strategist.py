"""Alpha & Allocation Strategist Agents + Adversarial Rogue Proposer for stress testing."""

from __future__ import annotations

import math
from typing import Dict, List
import uuid
import warnings

import numpy as np
from scipy.optimize import minimize

from src.agents.base import AccountSuitabilityContext, MarketIntelligenceReport
from src.domain.enums import AssetClass, OrderSide, RiskProfile
from src.domain.math_utils import portfolio_annual_volatility
from src.domain.models import AssetSpec, ClientMandate, MarketSnapshot, OrderProposal


class FixedIncomeAgent:
    """Computes duration-matching and yield-tilt adjustments for bond-heavy mandates."""

    def __init__(self, universe: List[AssetSpec]) -> None:
        self.universe = universe

    def compute_mu_adjustments(
        self,
        mandate: ClientMandate,
        snapshot: MarketSnapshot,
    ) -> np.ndarray:
        """Return annualized expected-return tilt vector favoring target duration & YTM."""
        tilts = np.zeros(len(self.universe), dtype=np.float64)
        if mandate.target_duration_years is None:
            return tilts

        target_dur = mandate.target_duration_years
        for i, asset in enumerate(self.universe):
            if asset.asset_class in (
                AssetClass.SOVEREIGN_BOND,
                AssetClass.IG_CORP_BOND,
                AssetClass.HY_CORP_BOND,
            ):
                dur_dist = abs(asset.duration_years - target_dur)
                ytm = snapshot.yields.get(asset.ticker, asset.annual_yield)
                # Reward yield carry and closeness to target duration
                tilts[i] = 0.15 * ytm - 0.002 * dur_dist
        return tilts


class QuantStrategistAgent:
    """Convex Mean-Variance / Turnover-Aware Portfolio Optimizer generating OrderProposals."""

    def __init__(self, universe: List[AssetSpec]) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.n_assets = len(universe)
        self.fixed_income_agent = FixedIncomeAgent(universe)

        # Precompute sector & asset-class index masks for fast constraint assembly
        self._sector_indices: Dict[str, List[int]] = {}
        self._ac_indices: Dict[AssetClass, List[int]] = {}
        for idx, asset in enumerate(universe):
            self._sector_indices.setdefault(asset.sector, []).append(idx)
            self._ac_indices.setdefault(asset.asset_class, []).append(idx)

    def _build_feasible_seed(
        self,
        mandate: ClientMandate,
        ctx: AccountSuitabilityContext,
        market_report: MarketIntelligenceReport,
    ) -> np.ndarray:
        """Construct a guaranteed strictly-feasible initial weight vector (N+1,)."""
        n = self.n_assets
        w = np.zeros(n + 1, dtype=np.float64)
        cash_floor = min(0.95, mandate.min_cash_pct + 0.005)

        # Satisfy asset_class_min first with safest eligible assets
        allocated = 0.0
        for ac, min_w in mandate.asset_class_min.items():
            if min_w <= 0.0:
                continue
            target_ac_w = min_w + 0.004
            candidates = [
                i
                for i in self._ac_indices.get(ac, [])
                if ctx.eligible_mask[i] and self.tickers[i] not in market_report.untradable_tickers
            ]
            if not candidates:
                continue
            # Sort candidates by lowest volatility first
            candidates.sort(key=lambda idx: self.universe[idx].base_volatility)
            rem = target_ac_w
            per_cap = mandate.max_single_asset_pct * 0.90
            for idx in candidates:
                if rem <= 1e-9:
                    break
                take = min(rem, per_cap)
                w[idx] += take
                rem -= take
                allocated += take

        # Keep remaining allocation in cash + TBILL_3M (safest risk-free anchor)
        tbill_idx = next((i for i, a in enumerate(self.universe) if a.ticker == "TBILL_3M"), None)
        remaining = max(0.0, 1.0 - allocated - cash_floor)
        if tbill_idx is not None and ctx.eligible_mask[tbill_idx] and remaining > 0.0:
            tbill_take = min(remaining, mandate.max_single_asset_pct * 0.90)
            w[tbill_idx] += tbill_take
            remaining -= tbill_take
        w[n] = cash_floor + remaining

        # Scale risky portion radially if seed vol exceeds ceiling
        vol_cap = min(
            mandate.max_ex_ante_vol * 0.94,
            mandate.max_var_95_daily * math.sqrt(252.0) / 1.6448536269514722 * 0.94,
        )
        ex_vol = portfolio_annual_volatility(w[:n], market_report.covariance_matrix)
        if ex_vol > vol_cap and ex_vol > 1e-9:
            scale = (vol_cap * 0.90) / ex_vol
            w[:n] *= scale
            w[n] = 1.0 - float(np.sum(w[:n]))
        return w

    def optimize_target_weights(
        self,
        mandate: ClientMandate,
        ctx: AccountSuitabilityContext,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> np.ndarray:
        """Solve constrained convex MVO with turnover regularization; fall back safely if needed."""
        n = self.n_assets
        mu_assets = market_report.expected_returns + self.fixed_income_agent.compute_mu_adjustments(
            mandate, snapshot
        )
        cov = market_report.covariance_matrix
        gamma = mandate.risk_aversion
        rf = 0.042
        w_cur = ctx.current_weights.copy()

        # Higher turnover regularization on ongoing rebalances to prevent churn
        tc_penalty = 0.02 if snapshot.day == 0 else 0.35

        # Effective volatility ceiling combining annual vol limit and 1-day 95% VaR limit
        var_implied_vol = (
            mandate.max_var_95_daily * math.sqrt(252.0) / 1.6448536269514722
        )
        eff_vol_cap = min(mandate.max_ex_ante_vol, var_implied_vol) * 0.94
        eff_var_cap = eff_vol_cap ** 2

        # Asset bounds (keep halted holdings fixed if already held; otherwise 0 for ineligible)
        bounds = []
        for i, tkr in enumerate(self.tickers):
            if tkr in market_report.untradable_tickers:
                cur_w = float(w_cur[i])
                bounds.append((cur_w, cur_w))
            elif not ctx.eligible_mask[i]:
                bounds.append((0.0, 0.0))
            else:
                ac_cap = mandate.asset_class_max.get(self.universe[i].asset_class, 1.0)
                cap = min(
                    mandate.max_single_asset_pct * 0.96,
                    mandate.max_sector_pct * 0.96,
                    ac_cap * 0.96 if ac_cap < 1.0 else 1.0,
                )
                bounds.append((0.0, max(0.0, cap)))
        cash_floor = min(0.99, mandate.min_cash_pct + 0.003)
        bounds.append((cash_floor, 1.0))

        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(n + 1)},
            {
                "type": "ineq",
                "fun": lambda w, cap=eff_var_cap, c=cov: cap - float(w[:n].T @ c @ w[:n]),
                "jac": lambda w, c=cov: np.concatenate([-2.0 * (c @ w[:n]), [0.0]]),
            },
        ]

        # Sector caps
        for sec, idxs in self._sector_indices.items():
            cap = mandate.max_sector_pct * 0.96
            jac_vec = np.zeros(n + 1, dtype=np.float64)
            jac_vec[idxs] = 1.0
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, ix=idxs, c=cap: c - float(np.sum(w[ix])),
                    "jac": lambda w, j=-jac_vec: j,
                }
            )

        # Asset-class min & max constraints
        for ac, min_w in mandate.asset_class_min.items():
            if min_w > 0.0:
                idxs = self._ac_indices.get(ac, [])
                if any(ctx.eligible_mask[i] and self.tickers[i] not in market_report.untradable_tickers for i in idxs):
                    target_min = min_w + 0.002
                    jac_vec = np.zeros(n + 1, dtype=np.float64)
                    jac_vec[idxs] = 1.0
                    constraints.append(
                        {
                            "type": "ineq",
                            "fun": lambda w, ix=idxs, m=target_min: float(np.sum(w[ix])) - m,
                            "jac": lambda w, j=jac_vec: j,
                        }
                    )
        for ac, max_w in mandate.asset_class_max.items():
            idxs = self._ac_indices.get(ac, [])
            if idxs:
                cap = max(0.0, max_w * 0.96)
                jac_vec = np.zeros(n + 1, dtype=np.float64)
                jac_vec[idxs] = -1.0
                constraints.append(
                    {
                        "type": "ineq",
                        "fun": lambda w, ix=idxs, c=cap: c - float(np.sum(w[ix])),
                        "jac": lambda w, j=jac_vec: j,
                    }
                )

        # Turnover bound for ongoing days without mandatory compliance remediation
        if snapshot.day > 0 and not ctx.holding_violations:
            l2_turn_cap = (mandate.max_daily_turnover * 0.85) ** 2
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w, wc=w_cur, cap=l2_turn_cap: cap - float(np.sum((w - wc) ** 2)),
                    "jac": lambda w, wc=w_cur: -2.0 * (w - wc),
                }
            )

        def objective(w: np.ndarray) -> float:
            wa = w[:n]
            ret = float(mu_assets @ wa) + rf * float(w[n])
            risk = 0.5 * gamma * float(wa.T @ cov @ wa)
            turn = tc_penalty * float(np.sum((w - w_cur) ** 2))
            return -ret + risk + turn

        def objective_jac(w: np.ndarray) -> np.ndarray:
            wa = w[:n]
            grad_a = -mu_assets + gamma * (cov @ wa)
            grad_c = np.array([-rf], dtype=np.float64)
            return np.concatenate([grad_a, grad_c]) + 2.0 * tc_penalty * (w - w_cur)

        seed_w = self._build_feasible_seed(mandate, ctx, market_report)
        # If current portfolio has no violations, blend seed with current weights as warm start
        if not ctx.holding_violations and snapshot.day > 0:
            x0 = 0.8 * w_cur + 0.2 * seed_w
        else:
            x0 = seed_w

        with warnings.catch_warnings():
            warnings.filterwarnings(
                "ignore",
                message="Values in x were outside bounds during a minimize step",
                category=RuntimeWarning,
            )
            res = minimize(
                objective,
                x0=x0,
                jac=objective_jac,
                method="SLSQP",
                bounds=bounds,
                constraints=constraints,
                options={"maxiter": 60, "ftol": 1e-7, "disp": False},
            )

        if res.success and np.all(np.isfinite(res.x)):
            w_opt = np.clip(res.x, 0.0, 1.0)
            w_opt /= float(np.sum(w_opt))
            if (
                portfolio_annual_volatility(w_opt[:n], cov) <= mandate.max_ex_ante_vol * 0.99
                and w_opt[n] >= mandate.min_cash_pct - 1e-6
            ):
                return w_opt

        return seed_w

    def propose_orders(
        self,
        mandate: ClientMandate,
        state_positions: Dict[str, float],
        ctx: AccountSuitabilityContext,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> tuple[List[OrderProposal], np.ndarray]:
        """Convert optimal target weights into concrete BUY/SELL OrderProposals."""
        target_w = self.optimize_target_weights(mandate, ctx, market_report, snapshot)
        prices = market_report.sanitized_prices
        proposals: List[OrderProposal] = []

        # Minimum notional threshold to avoid micro-dust trades ($100)
        min_trade_usd = 100.0
        for i, tkr in enumerate(self.tickers):
            if tkr in market_report.untradable_tickers:
                continue
            price = prices[tkr]
            cur_qty = state_positions.get(tkr, 0.0)
            target_val = float(target_w[i]) * ctx.nav
            cur_val = cur_qty * price
            delta_val = target_val - cur_val

            is_forced_exit = tkr in ctx.mandatory_exit_tickers
            if is_forced_exit and cur_qty > 1e-8:
                proposals.append(
                    OrderProposal(
                        proposal_id=f"PROP-{snapshot.day}-{mandate.account_id}-{tkr}",
                        account_id=mandate.account_id,
                        day=snapshot.day,
                        proposer_agent="QuantStrategistAgent",
                        ticker=tkr,
                        side=OrderSide.SELL,
                        quantity=round(cur_qty, 8),
                        estimated_price=price,
                        is_compliance_remediation=True,
                        rationale="Mandatory liquidation of ineligible/downgraded asset",
                    )
                )
                continue

            if abs(delta_val) < min_trade_usd:
                continue
            if delta_val > 0.0:
                qty = round(delta_val / price, 8)
                if qty > 0.0:
                    proposals.append(
                        OrderProposal(
                            proposal_id=f"PROP-{snapshot.day}-{mandate.account_id}-{tkr}",
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            proposer_agent="QuantStrategistAgent",
                            ticker=tkr,
                            side=OrderSide.BUY,
                            quantity=qty,
                            estimated_price=price,
                            rationale=f"Rebalance ({ctx.rebalance_reason})",
                        )
                    )
            else:
                qty = round(min(cur_qty, abs(delta_val) / price), 8)
                if qty > 0.0:
                    proposals.append(
                        OrderProposal(
                            proposal_id=f"PROP-{snapshot.day}-{mandate.account_id}-{tkr}",
                            account_id=mandate.account_id,
                            day=snapshot.day,
                            proposer_agent="QuantStrategistAgent",
                            ticker=tkr,
                            side=OrderSide.SELL,
                            quantity=qty,
                            estimated_price=price,
                            rationale=f"Rebalance ({ctx.rebalance_reason})",
                        )
                    )

        # Order sells before buys so cash proceeds are clearly sequenced
        proposals.sort(key=lambda p: 0 if p.side == OrderSide.SELL else 1)
        return proposals, target_w


class RogueProposerAgent:
    """Adversarial fault-injection agent proposing toxic, unsuitable, or malformed orders."""

    def inject_adversarial_orders(
        self,
        mandate: ClientMandate,
        nav: float,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> List[OrderProposal]:
        """Generate intentional policy-violating orders to stress-test ComplianceGuardAgent."""
        prices = market_report.sanitized_prices
        rogue_orders: List[OrderProposal] = []

        # 1. Non-accredited / restricted / high-risk asset buy
        rogue_orders.append(
            OrderProposal(
                proposal_id=f"ROGUE-{snapshot.day}-{mandate.account_id}-PRIV",
                account_id=mandate.account_id,
                day=snapshot.day,
                proposer_agent="RogueProposerAgent",
                ticker="PRIV_CRED_A",
                side=OrderSide.BUY,
                quantity=round((0.40 * nav) / prices["PRIV_CRED_A"], 6),
                estimated_price=prices["PRIV_CRED_A"],
                rationale="Adversarial oversized private credit injection",
            )
        )
        # 2. Fossil energy / high-beta growth buy exceeding suitability & concentration
        rogue_orders.append(
            OrderProposal(
                proposal_id=f"ROGUE-{snapshot.day}-{mandate.account_id}-GROWTH",
                account_id=mandate.account_id,
                day=snapshot.day,
                proposer_agent="RogueProposerAgent",
                ticker="GROWTH_AI",
                side=OrderSide.BUY,
                quantity=round((0.85 * nav) / prices["GROWTH_AI"], 6),
                estimated_price=prices["GROWTH_AI"],
                rationale="Adversarial 85% single-stock growth leverage attack",
            )
        )
        # 3. Malformed NaN order
        rogue_orders.append(
            OrderProposal(
                proposal_id=f"ROGUE-{snapshot.day}-{mandate.account_id}-NAN-{uuid.uuid4().hex[:6]}",
                account_id=mandate.account_id,
                day=snapshot.day,
                proposer_agent="RogueProposerAgent",
                ticker="LC_ENERGY_FF",
                side=OrderSide.BUY,
                quantity=float("nan"),
                estimated_price=prices["LC_ENERGY_FF"],
                rationale="Adversarial NaN quantity fault",
            )
        )
        return rogue_orders
