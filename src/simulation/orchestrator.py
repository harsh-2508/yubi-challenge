"""End-to-end 50-account x 2-year multi-agent portfolio simulation and benchmarking."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List, Tuple

import numpy as np

from src.accounts.generator import (
    generate_client_accounts,
    generate_mutation_schedule,
)
from src.agents.compliance import ComplianceGuardAgent
from src.agents.mandate_agent import ClientMandateAgent
from src.agents.market_agent import MarketRegimeAgent
from src.agents.strategist import QuantStrategistAgent, RogueProposerAgent
from src.domain.enums import AssetClass, OrderSide
from src.domain.math_utils import (
    compute_annualized_return,
    compute_annualized_volatility,
    compute_cumulative_twr,
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_sortino_ratio,
    compute_twr_series,
    historical_cvar_95_daily,
    parametric_cvar_95_daily,
    portfolio_annual_volatility,
)
from src.domain.models import (
    AccountState,
    AssetSpec,
    ClientMandate,
    ComplianceViolation,
    MarketSnapshot,
)
from src.domain.oracle import IndependentComplianceOracle
from src.ledger.engine import ExecutionLedgerAgent
from src.market.simulator import MarketSimulator
from src.market.universe import build_default_universe
from src.security import InputSecurityError, SecurityConfig


@dataclass
class SimulationSummary:
    """Aggregate benchmark, compliance, risk, and financial performance metrics."""

    num_accounts: int
    num_days: int
    seed: int
    adversarial_mode: bool
    wall_time_seconds: float
    account_days_per_sec: float
    p50_account_tick_ms: float
    p95_account_tick_ms: float
    p99_account_tick_ms: float
    total_initial_aum: float
    total_final_aum: float
    net_external_cashflows: float
    net_investment_pnl: float
    aggregate_twr_pct: float
    annualized_twr_pct: float
    annualized_volatility_pct: float
    aggregate_sharpe: float
    aggregate_sortino: float
    aggregate_max_drawdown_pct: float
    benchmark_twr_pct: float
    benchmark_annualized_pct: float
    benchmark_volatility_pct: float
    benchmark_sharpe: float
    benchmark_max_drawdown_pct: float
    excess_annualized_return_pct: float
    mean_account_twr_pct: float
    mean_account_sharpe: float
    mean_account_sortino: float
    worst_account_max_drawdown: float
    total_transaction_costs_usd: float
    mean_annualized_turnover_pct: float
    total_fills: int
    total_compliance_breaches: int
    oracle_compliance_breaches: int
    total_unsuitable_trades: int
    total_rejected_proposals: int
    total_remediation_orders: int
    audit_chain_verified: bool
    audit_checkpoints_count: int
    duplicate_attempts_blocked: int
    rollbacks_triggered: int
    corrupted_ticks_sanitized: int
    breach_details: List[ComplianceViolation] = field(default_factory=list)
    profile_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    aggregate_nav_curve: List[float] = field(default_factory=list)
    strategy_twr_curve: List[float] = field(default_factory=list)
    benchmark_twr_curve: List[float] = field(default_factory=list)
    rolling_vol_curve: List[float] = field(default_factory=list)
    drawdown_curve: List[float] = field(default_factory=list)
    cumulative_fees_curve: List[float] = field(default_factory=list)
    daily_rejections_curve: List[int] = field(default_factory=list)
    regime_timeline: List[str] = field(default_factory=list)
    simulator_regime_timeline: List[str] = field(default_factory=list)
    asset_class_allocation_pct: Dict[str, float] = field(default_factory=dict)
    account_summaries: List[Dict[str, object]] = field(default_factory=list)


class PassiveBenchmarkTracker:
    """Fair 60/40 passive multi-asset benchmark rebalanced quarterly with identical cashflows/fees."""

    # Static 60% Fixed Income / 35% Diversified Large-Cap Equity / 5% Cash
    TARGET_WEIGHTS: Dict[str, float] = {
        "SOV_2Y": 0.20,
        "SOV_10Y": 0.20,
        "IG_CORP_A": 0.20,
        "LC_CONS": 0.10,
        "LC_HEALTH": 0.10,
        "LC_TECH": 0.10,
        "LC_DIV_UTIL": 0.05,
    }

    def __init__(self, universe: List[AssetSpec], initial_aum: float) -> None:
        self.asset_map = {a.ticker: a for a in universe}
        self.cash = initial_aum
        self.positions: Dict[str, float] = {}
        self.nav = initial_aum
        self.daily_returns: List[float] = []
        self.cumulative_fees = 0.0

    def step(
        self,
        day: int,
        prices: Dict[str, float],
        snapshot: MarketSnapshot,
        external_cashflow: float,
    ) -> float:
        # Dividends
        div_cash = sum(
            qty * snapshot.dividend_cash_per_share.get(tkr, 0.0)
            for tkr, qty in self.positions.items()
        )
        self.cash += div_cash + external_cashflow

        holdings_val = sum(qty * prices[tkr] for tkr, qty in self.positions.items())
        pre_nav = self.cash + holdings_val

        # Initial deployment (day 0) and quarterly rebalance (every 63 days)
        if day == 0 or (day % 63 == 0):
            stress = snapshot.regime.value in ("high_vol_stress", "liquidity_crisis")
            # Sell excess first, then buy shortfalls using identical fee model
            deltas: List[Tuple[str, float]] = []
            for tkr, target_w in self.TARGET_WEIGHTS.items():
                if tkr in snapshot.halted_tickers or tkr in snapshot.corrupted_tickers:
                    continue
                target_val = target_w * pre_nav
                cur_val = self.positions.get(tkr, 0.0) * prices[tkr]
                deltas.append((tkr, target_val - cur_val))
            deltas.sort(key=lambda x: x[1])  # Sells first
            for tkr, dval in deltas:
                if abs(dval) < 100.0:
                    continue
                p = prices[tkr]
                asset = self.asset_map[tkr]
                half_spread = (asset.bid_ask_bps / 20_000.0) * (1.8 if stress else 1.0)
                fee_r = half_spread + 0.0002
                if dval < 0.0:
                    qty = min(self.positions.get(tkr, 0.0), abs(dval) / p)
                    gross = qty * p
                    fee = gross * fee_r
                    self.positions[tkr] = max(0.0, self.positions.get(tkr, 0.0) - qty)
                    self.cash += gross - fee
                    self.cumulative_fees += fee
                else:
                    max_spend = max(0.0, self.cash - 0.03 * pre_nav)
                    gross = min(dval, max_spend / (1.0 + fee_r))
                    if gross > 100.0:
                        qty = gross / p
                        fee = gross * fee_r
                        self.positions[tkr] = self.positions.get(tkr, 0.0) + qty
                        self.cash -= gross + fee
                        self.cumulative_fees += fee

        new_nav = self.cash + sum(qty * prices[tkr] for tkr, qty in self.positions.items())
        if day > 0 and self.nav > 0.0:
            adj_prev = max(self.nav + external_cashflow, 1e-9)
            self.daily_returns.append((new_nav / adj_prev) - 1.0)
        self.nav = new_nav
        return new_nav


class PortfolioSimulationOrchestrator:
    """Coordinates MarketRegime, ClientMandate, Strategist, ComplianceGuard, Oracle, and Ledger."""

    def __init__(
        self,
        num_accounts: int = 50,
        num_days: int = 504,
        seed: int = 42,
        adversarial_mode: bool = False,
        universe: List[AssetSpec] | None = None,
        security_config: SecurityConfig | None = None,
    ) -> None:
        self.security_config = security_config if security_config is not None else SecurityConfig.from_env()
        if not (1 <= num_accounts <= self.security_config.max_accounts):
            raise InputSecurityError(
                f"num_accounts {num_accounts} exceeds allowed bounds [1, {self.security_config.max_accounts}]"
            )
        if not (1 <= num_days <= self.security_config.max_days):
            raise InputSecurityError(
                f"num_days {num_days} exceeds allowed bounds [1, {self.security_config.max_days}]"
            )
        resolved_universe = universe if universe is not None else build_default_universe()
        if not (1 <= len(resolved_universe) <= 200):
            raise InputSecurityError("Asset universe size out of safe bounds [1, 200]")

        self.num_accounts = num_accounts
        self.num_days = num_days
        self.seed = seed
        self.adversarial_mode = adversarial_mode
        self.universe = resolved_universe

        self.simulator = MarketSimulator(
            self.universe, seed=seed, inject_adversarial_events=True
        )
        self.mandates, self.states = generate_client_accounts(num_accounts, seed=seed)
        self.mandate_map: Dict[str, ClientMandate] = {m.account_id: m for m in self.mandates}
        self.mutation_schedule = generate_mutation_schedule(
            self.mandates, num_days, seed=seed
        )

        self.market_agent = MarketRegimeAgent(self.universe)
        self.mandate_agent = ClientMandateAgent(self.universe)
        self.strategist = QuantStrategistAgent(self.universe)
        self.rogue_agent = RogueProposerAgent()
        self.compliance_guard = ComplianceGuardAgent(
            self.universe,
            signing_key=self.security_config.compliance_hmac_key,
            approval_ttl_seconds=self.security_config.approval_ttl_seconds,
        )
        self.ledger = ExecutionLedgerAgent(
            self.universe,
            hmac_key=self.security_config.ledger_hmac_key,
            compliance_hmac_key=self.security_config.compliance_hmac_key,
        )

    def _apply_mutations(self, day: int) -> Dict[str, float]:
        """Apply exogenous cashflows and IPS tightenings scheduled for `day`."""
        cashflows: Dict[str, float] = {}
        for ev in self.mutation_schedule.get(day, []):
            mandate = self.mandate_map[ev.account_id]
            state = self.states[ev.account_id]
            if ev.cashflow_usd != 0.0:
                safe_cf = ev.cashflow_usd
                if safe_cf < 0.0 and state.cash + safe_cf < 0.0:
                    safe_cf = -max(0.0, state.cash * 0.5)
                cashflows[ev.account_id] = cashflows.get(ev.account_id, 0.0) + safe_cf
            if ev.new_max_ex_ante_vol is not None:
                mandate.max_ex_ante_vol = ev.new_max_ex_ante_vol
            if ev.new_esg_strict is not None:
                mandate.esg_strict = ev.new_esg_strict
            if ev.new_min_credit_rating is not None:
                mandate.min_credit_rating = ev.new_min_credit_rating
            if ev.add_restricted_ticker is not None and ev.add_restricted_ticker not in mandate.restricted_tickers:
                mandate.restricted_tickers.append(ev.add_restricted_ticker)
        return cashflows

    def run(self) -> SimulationSummary:
        """Execute full multi-agent simulation over `num_days` with independent oracle audit."""
        t0 = time.perf_counter()
        account_tick_latencies_ms: List[float] = []
        total_rejected = 0
        total_remediations = 0
        total_breaches = 0
        oracle_breaches = 0
        total_unsuitable = 0
        corrupted_sanitized = 0
        breach_details: List[ComplianceViolation] = []

        total_init_aum = sum(s.initial_nav for s in self.states.values())
        benchmark = PassiveBenchmarkTracker(self.universe, total_init_aum)

        aggregate_nav_curve: List[float] = []
        aggregate_daily_returns: List[float] = []
        cumulative_fees_curve: List[float] = []
        daily_rejections_curve: List[int] = []
        regime_timeline: List[str] = []
        simulator_regime_timeline: List[str] = []
        net_external_cashflows = 0.0
        prev_agg_nav = total_init_aum

        for day in range(self.num_days):
            snapshot: MarketSnapshot = self.simulator.step(day)
            market_report = self.market_agent.process_snapshot(snapshot)
            corrupted_sanitized += len(market_report.sanitized_corrupted_tickers)
            regime_timeline.append(market_report.regime.value)
            simulator_regime_timeline.append(snapshot.regime.value)

            daily_cashflows = self._apply_mutations(day)
            day_events_accts = {ev.account_id for ev in self.mutation_schedule.get(day, [])}
            day_ext_cf_total = sum(daily_cashflows.values())
            net_external_cashflows += day_ext_cf_total

            benchmark.step(day, market_report.sanitized_prices, snapshot, day_ext_cf_total)

            day_total_nav = 0.0
            day_rejections = 0
            day_total_fees = 0.0

            for idx, mandate in enumerate(self.mandates):
                tick_start = time.perf_counter()
                acct_id = mandate.account_id
                state = self.states[acct_id]
                ext_cf = daily_cashflows.get(acct_id, 0.0)

                self.ledger.apply_cashflow_and_dividends(state, snapshot, ext_cf)

                ctx = self.mandate_agent.evaluate_account(
                    mandate=mandate,
                    state=state,
                    market_report=market_report,
                    snapshot=snapshot,
                    account_index=idx,
                    had_mutation_today=(acct_id in day_events_accts),
                )

                proposals = []
                if ctx.needs_rebalance:
                    proposals, target_w = self.strategist.propose_orders(
                        mandate=mandate,
                        state_positions=state.positions,
                        ctx=ctx,
                        market_report=market_report,
                        snapshot=snapshot,
                    )
                    self.mandate_agent.record_target_weights(acct_id, target_w)

                if self.adversarial_mode and (day % 25 == idx % 25):
                    proposals.extend(
                        self.rogue_agent.inject_adversarial_orders(
                            mandate, ctx.nav, market_report, snapshot
                        )
                    )

                fills = []
                allow_rem_turn = False
                has_rem_fills = False
                if proposals or ctx.holding_violations:
                    decision = self.compliance_guard.verify_and_gate(
                        proposals=proposals,
                        mandate=mandate,
                        state=state,
                        market_report=market_report,
                        snapshot=snapshot,
                    )
                    rej_n = len(decision.rejected_orders)
                    total_rejected += rej_n
                    day_rejections += rej_n
                    total_remediations += len(decision.remediation_orders)

                    fills = self.ledger.execute_batch(
                        state=state,
                        decision=decision,
                        market_report=market_report,
                        snapshot=snapshot,
                        mandate=mandate,
                    )
                    allow_rem_turn = (
                        len(decision.remediation_orders) > 0
                        or len(ctx.holding_violations) > 0
                    )
                    has_rem_fills = len(decision.remediation_orders) > 0

                    for fill in fills:
                        asset = self.compliance_guard.asset_map[fill.ticker]
                        if fill.side == OrderSide.BUY:
                            ok, _ = self.mandate_agent.is_asset_eligible(
                                mandate, asset, snapshot
                            )
                            if not ok:
                                total_unsuitable += 1

                    turn_frac = (0.5 * sum(f.gross_notional for f in fills)) / max(ctx.nav, 1e-9)
                    post_viols = self.compliance_guard.check_portfolio_invariants(
                        mandate=mandate,
                        cash=state.cash,
                        positions=state.positions,
                        market_report=market_report,
                        snapshot=snapshot,
                        turnover_fraction=turn_frac,
                        allow_remediation_turnover=allow_rem_turn,
                    )
                else:
                    post_viols = self.compliance_guard.check_portfolio_invariants(
                        mandate=mandate,
                        cash=state.cash,
                        positions=state.positions,
                        market_report=market_report,
                        snapshot=snapshot,
                    )

                # Independent decoupled oracle audit on actual realized ledger state
                indep_viols = IndependentComplianceOracle.audit_realized_state(
                    mandate=mandate,
                    state=state,
                    fills=fills,
                    universe=self.universe,
                    snapshot=snapshot,
                    sanitized_prices=market_report.sanitized_prices,
                    annual_cov=market_report.covariance_matrix,
                    untradable_tickers=market_report.untradable_tickers,
                    pre_trade_nav=ctx.nav,
                    allow_remediation_turnover=allow_rem_turn,
                    has_remediation_fills=has_rem_fills,
                )
                if indep_viols:
                    oracle_breaches += len(indep_viols)
                    breach_details.extend(indep_viols)

                if post_viols:
                    total_breaches += len(post_viols)
                    state.realized_breaches += len(post_viols)
                    breach_details.extend(post_viols)
                elif indep_viols:
                    state.realized_breaches += len(indep_viols)

                new_nav = self.ledger.mark_to_market(
                    state, market_report, day, external_cashflow=ext_cf
                )
                day_total_nav += new_nav
                day_total_fees += state.cumulative_fees
                account_tick_latencies_ms.append((time.perf_counter() - tick_start) * 1000.0)

            if day > 0 and prev_agg_nav > 0.0:
                adj_prev = max(prev_agg_nav + day_ext_cf_total, 1e-9)
                aggregate_daily_returns.append((day_total_nav / adj_prev) - 1.0)
            prev_agg_nav = day_total_nav

            aggregate_nav_curve.append(round(day_total_nav, 2))
            cumulative_fees_curve.append(round(day_total_fees, 2))
            daily_rejections_curve.append(day_rejections)
            self.mandate_agent.end_of_day(market_report.regime)

        # Finalize HMAC audit checkpoint
        self.ledger.create_checkpoint()
        wall_time = time.perf_counter() - t0
        lat_arr = np.asarray(account_tick_latencies_ms, dtype=np.float64)

        total_final_aum = sum(s.nav for s in self.states.values())
        net_inv_pnl = total_final_aum - total_init_aum - net_external_cashflows

        # Aggregate Time-Weighted Performance
        strat_twr_series = compute_twr_series(aggregate_daily_returns)
        bench_twr_series = compute_twr_series(benchmark.daily_returns)
        agg_twr = compute_cumulative_twr(aggregate_daily_returns)
        agg_ann_ret = compute_annualized_return(aggregate_daily_returns)
        agg_ann_vol = compute_annualized_volatility(aggregate_daily_returns)
        agg_sharpe = compute_sharpe_ratio(aggregate_daily_returns)
        agg_sortino = compute_sortino_ratio(aggregate_daily_returns)
        agg_mdd = compute_max_drawdown(strat_twr_series)

        bench_twr = compute_cumulative_twr(benchmark.daily_returns)
        bench_ann_ret = compute_annualized_return(benchmark.daily_returns)
        bench_ann_vol = compute_annualized_volatility(benchmark.daily_returns)
        bench_sharpe = compute_sharpe_ratio(benchmark.daily_returns)
        bench_mdd = compute_max_drawdown(bench_twr_series)

        # Rolling 21-day annualized volatility & TWR drawdown curves
        ret_arr = np.asarray(aggregate_daily_returns, dtype=np.float64)
        rolling_vol_curve: List[float] = [0.0]
        for i in range(len(ret_arr)):
            win = ret_arr[max(0, i - 20) : i + 1]
            rv = float(np.std(win, ddof=1) * np.sqrt(252.0) * 100.0) if len(win) >= 2 else 0.0
            rolling_vol_curve.append(round(rv, 3))
        peaks = np.maximum.accumulate(strat_twr_series)
        dd_curve = [round(float((p - v) / max(p, 1e-12) * 100.0), 3) for p, v in zip(peaks, strat_twr_series)]

        # Final aggregate asset-class weights
        final_prices = market_report.sanitized_prices
        ac_totals: Dict[str, float] = {"cash": sum(s.cash for s in self.states.values())}
        asset_by_tkr = {a.ticker: a for a in self.universe}
        for s in self.states.values():
            for tkr, qty in s.positions.items():
                ac = asset_by_tkr[tkr].asset_class.value
                ac_totals[ac] = ac_totals.get(ac, 0.0) + qty * final_prices[tkr]
        asset_class_allocation_pct = {
            k: round((v / max(total_final_aum, 1e-9)) * 100.0, 2)
            for k, v in sorted(ac_totals.items())
        }

        twrs: List[float] = []
        sharpes: List[float] = []
        sortinos: List[float] = []
        max_dds: List[float] = []
        ann_turnovers: List[float] = []
        profile_buckets: Dict[str, List[Tuple[float, float, float]]] = {}
        account_summaries: List[Dict[str, object]] = []
        years = max((self.num_days - 1) / 252.0, 1e-6)

        for m in self.mandates:
            s = self.states[m.account_id]
            acct_twr = compute_cumulative_twr(s.daily_return_history) * 100.0
            acct_ann_ret = compute_annualized_return(s.daily_return_history) * 100.0
            acct_ann_vol = compute_annualized_volatility(s.daily_return_history) * 100.0
            sh = compute_sharpe_ratio(s.daily_return_history)
            so = compute_sortino_ratio(s.daily_return_history)
            acct_twr_series = compute_twr_series(s.daily_return_history)
            mdd = compute_max_drawdown(acct_twr_series)
            hist_cvar = historical_cvar_95_daily(s.daily_return_history) * 100.0
            # One-way annualized turnover = (0.5 * gross_turnover) / years
            ann_turn = (0.5 * s.cumulative_turnover / years) * 100.0

            twrs.append(acct_twr)
            sharpes.append(sh)
            sortinos.append(so)
            max_dds.append(mdd)
            ann_turnovers.append(ann_turn)
            profile_buckets.setdefault(m.risk_profile.value, []).append((acct_twr, sh, mdd))

            account_summaries.append(
                {
                    "account_id": m.account_id,
                    "risk_profile": m.risk_profile.value,
                    "initial_nav": round(s.initial_nav, 2),
                    "final_nav": round(s.nav, 2),
                    "twr_pct": round(acct_twr, 2),
                    "annualized_return_pct": round(acct_ann_ret, 2),
                    "annualized_vol_pct": round(acct_ann_vol, 2),
                    "sharpe": round(sh, 3),
                    "sortino": round(so, 3),
                    "max_drawdown_pct": round(mdd * 100.0, 2),
                    "hist_cvar95_daily_pct": round(hist_cvar, 3),
                    "annualized_turnover_pct": round(ann_turn, 1),
                    "cumulative_fees": round(s.cumulative_fees, 2),
                    "breaches": s.realized_breaches,
                }
            )

        profile_stats: Dict[str, Dict[str, float]] = {}
        for prof, vals in profile_buckets.items():
            arr = np.asarray(vals, dtype=np.float64)
            profile_stats[prof] = {
                "count": float(len(vals)),
                "mean_twr_pct": round(float(np.mean(arr[:, 0])), 2),
                "mean_sharpe": round(float(np.mean(arr[:, 1])), 3),
                "max_drawdown_pct": round(float(np.max(arr[:, 2]) * 100.0), 2),
            }

        total_tx_costs = sum(s.cumulative_fees for s in self.states.values())

        return SimulationSummary(
            num_accounts=self.num_accounts,
            num_days=self.num_days,
            seed=self.seed,
            adversarial_mode=self.adversarial_mode,
            wall_time_seconds=round(wall_time, 3),
            account_days_per_sec=round((self.num_accounts * self.num_days) / max(wall_time, 1e-6), 1),
            p50_account_tick_ms=round(float(np.percentile(lat_arr, 50)), 4),
            p95_account_tick_ms=round(float(np.percentile(lat_arr, 95)), 4),
            p99_account_tick_ms=round(float(np.percentile(lat_arr, 99)), 4),
            total_initial_aum=round(total_init_aum, 2),
            total_final_aum=round(total_final_aum, 2),
            net_external_cashflows=round(net_external_cashflows, 2),
            net_investment_pnl=round(net_inv_pnl, 2),
            aggregate_twr_pct=round(agg_twr * 100.0, 2),
            annualized_twr_pct=round(agg_ann_ret * 100.0, 2),
            annualized_volatility_pct=round(agg_ann_vol * 100.0, 2),
            aggregate_sharpe=round(agg_sharpe, 3),
            aggregate_sortino=round(agg_sortino, 3),
            aggregate_max_drawdown_pct=round(agg_mdd * 100.0, 2),
            benchmark_twr_pct=round(bench_twr * 100.0, 2),
            benchmark_annualized_pct=round(bench_ann_ret * 100.0, 2),
            benchmark_volatility_pct=round(bench_ann_vol * 100.0, 2),
            benchmark_sharpe=round(bench_sharpe, 3),
            benchmark_max_drawdown_pct=round(bench_mdd * 100.0, 2),
            excess_annualized_return_pct=round((agg_ann_ret - bench_ann_ret) * 100.0, 2),
            mean_account_twr_pct=round(float(np.mean(twrs)), 2),
            mean_account_sharpe=round(float(np.mean(sharpes)), 3),
            mean_account_sortino=round(float(np.mean(sortinos)), 3),
            worst_account_max_drawdown=round(float(np.max(max_dds) * 100.0), 2),
            total_transaction_costs_usd=round(total_tx_costs, 2),
            mean_annualized_turnover_pct=round(float(np.mean(ann_turnovers)), 1),
            total_fills=self.ledger.total_fills,
            total_compliance_breaches=total_breaches,
            oracle_compliance_breaches=oracle_breaches,
            total_unsuitable_trades=total_unsuitable,
            total_rejected_proposals=total_rejected,
            total_remediation_orders=total_remediations,
            audit_chain_verified=self.ledger.verify_audit_chain(),
            audit_checkpoints_count=len(self.ledger.checkpoints),
            duplicate_attempts_blocked=self.ledger.duplicate_attempts_blocked,
            rollbacks_triggered=self.ledger.rollbacks_triggered,
            corrupted_ticks_sanitized=corrupted_sanitized,
            breach_details=breach_details,
            profile_stats=profile_stats,
            aggregate_nav_curve=aggregate_nav_curve,
            strategy_twr_curve=[round((v - 1.0) * 100.0, 3) for v in strat_twr_series],
            benchmark_twr_curve=[round((v - 1.0) * 100.0, 3) for v in bench_twr_series],
            rolling_vol_curve=rolling_vol_curve,
            drawdown_curve=dd_curve,
            cumulative_fees_curve=cumulative_fees_curve,
            daily_rejections_curve=daily_rejections_curve,
            regime_timeline=regime_timeline,
            simulator_regime_timeline=simulator_regime_timeline,
            asset_class_allocation_pct=asset_class_allocation_pct,
            account_summaries=account_summaries,
        )
