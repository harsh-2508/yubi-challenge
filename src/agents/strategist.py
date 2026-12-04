"""Alpha & Allocation Strategist Agents + Adversarial Rogue Proposer for stress testing."""

from __future__ import annotations

import math
from typing import Dict, List
import uuid
import warnings

import numpy as np
from scipy.optimize import minimize

from src.agents.base import AccountSuitabilityContext, MarketIntelligenceReport
from src.domain.enums import AssetClass, OrderSide
from src.domain.math_utils import parametric_var_95_daily, portfolio_annual_volatility
from src.domain.models import AssetSpec, ClientMandate, MarketSnapshot, OrderProposal


class InfeasibleMandateError(ValueError):
    """Raised when a ClientMandate's constraints have an empty feasible set."""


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
                tilts[i] = 0.15 * ytm - 0.002 * dur_dist
        return tilts


class QuantStrategistAgent:
    """Convex Mean-Variance / Turnover-Aware Portfolio Optimizer generating OrderProposals.

    Formulation (convex quadratic program with quadratic risk constraint):
        min_w  -mu_eff^T w_assets - r_f w_cash
               + (gamma / 2) w_assets^T Sigma w_assets
               + lambda_tc ||w - w_cur||_2^2
        s.t.   sum(w) = 1, w >= 0, w_cash >= min_cash + buf
               A_ineq @ w <= b_ineq  (sector, asset_class min/max caps)
               w_assets^T Sigma w_assets <= eff_vol_cap^2
        Post-solve, if L1 turnover 0.5 * ||w - w_cur||_1 exceeds max_daily_turnover
        on a clean ongoing rebalance, convexly scales along (w_cur -> w_opt).
    """

    def __init__(self, universe: List[AssetSpec], rf_annual: float = 0.04) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.n_assets = len(universe)
        self.rf_annual = rf_annual
        self.fixed_income_agent = FixedIncomeAgent(universe)

        self._sector_indices: Dict[str, List[int]] = {}
        self._ac_indices: Dict[AssetClass, List[int]] = {}
        for idx, asset in enumerate(universe):
            self._sector_indices.setdefault(asset.sector, []).append(idx)
            self._ac_indices.setdefault(asset.asset_class, []).append(idx)

        self._sectors = sorted(self._sector_indices.keys())
        self._asset_classes = sorted(self._ac_indices.keys(), key=lambda x: x.value)
        self._tbill_idx = next(
            (i for i, a in enumerate(self.universe) if a.ticker == "TBILL_3M"), None
        )

    def check_mandate_feasibility(
        self,
        mandate: ClientMandate,
        eligible_mask: np.ndarray,
        untradable_tickers: set[str] | None = None,
    ) -> None:
        """Explicitly detect mathematically contradictory or empty-feasible-set mandates."""
        untrad = untradable_tickers or set()
        total_min_ac = sum(max(0.0, v) for v in mandate.asset_class_min.values())
        if mandate.min_cash_pct + total_min_ac > 1.0 + 1e-6:
            raise InfeasibleMandateError(
                f"{mandate.account_id}: min_cash ({mandate.min_cash_pct:.3f}) + "
                f"sum(asset_class_min) ({total_min_ac:.3f}) > 1.0"
            )
        for ac, min_w in mandate.asset_class_min.items():
            max_w = mandate.asset_class_max.get(ac, 1.0)
            if min_w > max_w + 1e-6:
                raise InfeasibleMandateError(
                    f"{mandate.account_id}: {ac.value} min ({min_w:.3f}) > max ({max_w:.3f})"
                )
            if min_w > 0.0:
                elig_idxs = [
                    i
                    for i in self._ac_indices.get(ac, [])
                    if eligible_mask[i] and self.tickers[i] not in untrad
                ]
                if not elig_idxs:
                    raise InfeasibleMandateError(
                        f"{mandate.account_id}: {ac.value} requires min {min_w:.3f} "
                        "but has zero eligible tradable assets"
                    )
                max_capacity = len(elig_idxs) * mandate.max_single_asset_pct
                if max_capacity + 1e-6 < min_w:
                    raise InfeasibleMandateError(
                        f"{mandate.account_id}: {ac.value} min {min_w:.3f} exceeds "
                        f"max single-asset capacity {max_capacity:.3f}"
                    )

    @staticmethod
    def objective_and_grad(
        w: np.ndarray,
        mu_assets: np.ndarray,
        cov: np.ndarray,
        gamma: float,
        rf_annual: float,
        tc_penalty: float,
        w_cur: np.ndarray,
    ) -> tuple[float, np.ndarray]:
        """Compute convex objective value and exact analytical gradient."""
        n = len(mu_assets)
        wa = w[:n]
        cov_wa = cov @ wa
        ret = float(mu_assets @ wa) + rf_annual * float(w[n])
        risk = 0.5 * gamma * float(wa @ cov_wa)
        diff = w - w_cur
        turn = tc_penalty * float(diff @ diff)
        val = -ret + risk + turn

        grad = np.empty(n + 1, dtype=np.float64)
        grad[:n] = -mu_assets + gamma * cov_wa + 2.0 * tc_penalty * diff[:n]
        grad[n] = -rf_annual + 2.0 * tc_penalty * diff[n]
        return val, grad

    def _is_weights_feasible(
        self,
        w: np.ndarray,
        mandate: ClientMandate,
        cov: np.ndarray,
        eligible_mask: np.ndarray,
    ) -> bool:
        """Verify all linear and convex risk constraints hold on candidate `w`."""
        n = self.n_assets
        if not np.all(np.isfinite(w)) or np.any(w < -1e-6):
            return False
        if abs(float(np.sum(w)) - 1.0) > 1e-4:
            return False
        if float(w[n]) < mandate.min_cash_pct - 1e-5:
            return False
        for i in range(n):
            if not eligible_mask[i] and w[i] > 1e-6:
                return False
            if w[i] > mandate.max_single_asset_pct + 1e-5:
                return False
        for sec, idxs in self._sector_indices.items():
            if float(np.sum(w[idxs])) > mandate.max_sector_pct + 1e-5:
                return False
        for ac, min_w in mandate.asset_class_min.items():
            if min_w > 0.0 and float(np.sum(w[self._ac_indices.get(ac, [])])) < min_w - 1e-4:
                return False
        for ac, max_w in mandate.asset_class_max.items():
            idxs = self._ac_indices.get(ac, [])
            if idxs and float(np.sum(w[idxs])) > max_w + 1e-5:
                return False
        if portfolio_annual_volatility(w[:n], cov) > mandate.max_ex_ante_vol + 1e-5:
            return False
        if parametric_var_95_daily(w[:n], cov) > mandate.max_var_95_daily + 1e-5:
            return False
        return True

    def _build_feasible_seed(
        self,
        mandate: ClientMandate,
        ctx: AccountSuitabilityContext,
        market_report: MarketIntelligenceReport,
    ) -> np.ndarray:
        """Construct a guaranteed strictly-feasible initial weight vector (N+1,)."""
        self.check_mandate_feasibility(
            mandate, ctx.eligible_mask, market_report.untradable_tickers
        )
        n = self.n_assets
        w = np.zeros(n + 1, dtype=np.float64)
        cash_floor = min(0.95, mandate.min_cash_pct + 0.005)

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
            candidates.sort(key=lambda idx: self.universe[idx].base_volatility)
            rem = target_ac_w
            per_cap = min(mandate.max_single_asset_pct * 0.90, mandate.max_sector_pct * 0.90)
            for idx in candidates:
                if rem <= 1e-9:
                    break
                take = min(rem, per_cap)
                w[idx] += take
                rem -= take
                allocated += take

        remaining = max(0.0, 1.0 - allocated - cash_floor)
        if self._tbill_idx is not None and ctx.eligible_mask[self._tbill_idx] and remaining > 0.0:
            sec = self.universe[self._tbill_idx].sector
            sec_used = sum(w[i] for i in self._sector_indices[sec])
            sec_room = max(0.0, mandate.max_sector_pct * 0.92 - sec_used)
            tbill_take = min(remaining, mandate.max_single_asset_pct * 0.90, sec_room)
            w[self._tbill_idx] += tbill_take
            remaining -= tbill_take
        w[n] = cash_floor + remaining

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
        """Solve constrained convex MVO with vectorized linear constraints & L1 turnover control."""
        n = self.n_assets
        mu_assets = market_report.expected_returns + self.fixed_income_agent.compute_mu_adjustments(
            mandate, snapshot
        )
        cov = market_report.covariance_matrix
        gamma = mandate.risk_aversion
        rf = self.rf_annual
        w_cur = ctx.current_weights.copy()

        tc_penalty = 0.02 if snapshot.day == 0 else 1.50
        var_implied_vol = mandate.max_var_95_daily * math.sqrt(252.0) / 1.6448536269514722
        eff_vol_cap = min(mandate.max_ex_ante_vol, var_implied_vol) * 0.94
        eff_var_cap = eff_vol_cap ** 2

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

        # Assemble all sector and asset-class linear inequalities into one matrix A_ineq @ w <= b_ineq
        rows: List[np.ndarray] = []
        rhs: List[float] = []
        for idxs in self._sector_indices.values():
            row = np.zeros(n + 1, dtype=np.float64)
            row[idxs] = 1.0
            rows.append(row)
            rhs.append(mandate.max_sector_pct * 0.96)
        for ac, min_w in mandate.asset_class_min.items():
            if min_w > 0.0:
                idxs = self._ac_indices.get(ac, [])
                if any(
                    ctx.eligible_mask[i] and self.tickers[i] not in market_report.untradable_tickers
                    for i in idxs
                ):
                    row = np.zeros(n + 1, dtype=np.float64)
                    row[idxs] = -1.0
                    rows.append(row)
                    rhs.append(-(min_w + 0.002))
        for ac, max_w in mandate.asset_class_max.items():
            idxs = self._ac_indices.get(ac, [])
            if idxs:
                row = np.zeros(n + 1, dtype=np.float64)
                row[idxs] = 1.0
                rows.append(row)
                rhs.append(max(0.0, max_w * 0.96))

        a_ineq = np.vstack(rows)
        b_ineq = np.asarray(rhs, dtype=np.float64)
        ones_vec = np.ones(n + 1, dtype=np.float64)

        constraints = [
            {"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: ones_vec},
            {
                "type": "ineq",
                "fun": lambda w: b_ineq - a_ineq @ w,
                "jac": lambda w: -a_ineq,
            },
            {
                "type": "ineq",
                "fun": lambda w: eff_var_cap - float(w[:n] @ cov @ w[:n]),
                "jac": lambda w: np.concatenate([-2.0 * (cov @ w[:n]), [0.0]]),
            },
        ]

        if snapshot.day > 0 and not ctx.holding_violations:
            l2_turn_cap = (mandate.max_daily_turnover * 0.85) ** 2
            constraints.append(
                {
                    "type": "ineq",
                    "fun": lambda w: l2_turn_cap - float(np.sum((w - w_cur) ** 2)),
                    "jac": lambda w: -2.0 * (w - w_cur),
                }
            )

        def objective(w: np.ndarray) -> float:
            val, _ = self.objective_and_grad(w, mu_assets, cov, gamma, rf, tc_penalty, w_cur)
            return val

        def objective_jac(w: np.ndarray) -> np.ndarray:
            _, grad = self.objective_and_grad(w, mu_assets, cov, gamma, rf, tc_penalty, w_cur)
            return grad

        seed_w = self._build_feasible_seed(mandate, ctx, market_report)
        x0 = (0.8 * w_cur + 0.2 * seed_w) if (not ctx.holding_violations and snapshot.day > 0) else seed_w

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

            # Exact L1 turnover ball projection along feasible segment w_cur -> w_opt
            if snapshot.day > 0 and not ctx.holding_violations:
                l1_turn = 0.5 * float(np.sum(np.abs(w_opt - w_cur)))
                max_turn = mandate.max_daily_turnover * 0.92
                if l1_turn > max_turn and l1_turn > 1e-9:
                    alpha = max_turn / l1_turn
                    w_opt = (1.0 - alpha) * w_cur + alpha * w_opt
                    w_opt /= float(np.sum(w_opt))

            if self._is_weights_feasible(w_opt, mandate, cov, ctx.eligible_mask):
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
        return [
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
            ),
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
            ),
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
            ),
        ]
