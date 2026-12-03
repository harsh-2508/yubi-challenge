"""End-to-end 50-account × 2-year multi-agent portfolio management simulation orchestrator."""

from __future__ import annotations

from dataclasses import dataclass, field
import time
from typing import Dict, List

import numpy as np

from src.accounts.generator import (
    AccountMutationEvent,
    generate_client_accounts,
    generate_mutation_schedule,
)
from src.agents.compliance import ComplianceGuardAgent
from src.agents.mandate_agent import ClientMandateAgent
from src.agents.market_agent import MarketRegimeAgent
from src.agents.strategist import QuantStrategistAgent, RogueProposerAgent
from src.domain.math_utils import (
    compute_max_drawdown,
    compute_sharpe_ratio,
    compute_sortino_ratio,
)
from src.domain.models import AccountState, AssetSpec, ClientMandate, ComplianceViolation, MarketSnapshot
from src.ledger.engine import ExecutionLedgerAgent
from src.market.simulator import MarketSimulator
from src.market.universe import build_default_universe


@dataclass
class SimulationSummary:
    """Aggregate benchmark, compliance, and financial performance metrics."""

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
    aggregate_return_pct: float
    mean_account_sharpe: float
    mean_account_sortino: float
    worst_account_max_drawdown: float
    total_fills: int
    total_compliance_breaches: int
    total_unsuitable_trades: int
    total_rejected_proposals: int
    total_remediation_orders: int
    audit_chain_verified: bool
    duplicate_attempts_blocked: int
    corrupted_ticks_sanitized: int
    breach_details: List[ComplianceViolation] = field(default_factory=list)
    profile_stats: Dict[str, Dict[str, float]] = field(default_factory=dict)
    aggregate_nav_curve: List[float] = field(default_factory=list)
    regime_timeline: List[str] = field(default_factory=list)
    account_summaries: List[Dict[str, object]] = field(default_factory=list)


class PortfolioSimulationOrchestrator:
    """Coordinates MarketRegime, ClientMandate, Strategist, ComplianceGuard, and Ledger agents."""

    def __init__(
        self,
        num_accounts: int = 50,
        num_days: int = 504,
        seed: int = 42,
        adversarial_mode: bool = False,
        universe: List[AssetSpec] | None = None,
    ) -> None:
        self.num_accounts = num_accounts
        self.num_days = num_days
        self.seed = seed
        self.adversarial_mode = adversarial_mode
        self.universe = universe if universe is not None else build_default_universe()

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
        self.compliance_guard = ComplianceGuardAgent(self.universe)
        self.ledger = ExecutionLedgerAgent(self.universe)

    def _apply_mutations(self, day: int) -> Dict[str, float]:
        """Apply exogenous cashflows and IPS tightenings scheduled for `day`."""
        cashflows: Dict[str, float] = {}
        for ev in self.mutation_schedule.get(day, []):
            mandate = self.mandate_map[ev.account_id]
            state = self.states[ev.account_id]
            if ev.cashflow_usd != 0.0:
                # Ensure withdrawals do not force negative cash in simulation generator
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
        """Execute full multi-agent simulation over `num_days` and collect invariants/metrics."""
        t0 = time.perf_counter()
        account_tick_latencies_ms: List[float] = []
        total_rejected = 0
        total_remediations = 0
        total_breaches = 0
        total_unsuitable = 0
        corrupted_sanitized = 0
        breach_details: List[ComplianceViolation] = []
        aggregate_nav_curve: List[float] = []
        regime_timeline: List[str] = []

        for day in range(self.num_days):
            snapshot: MarketSnapshot = self.simulator.step(day)
            market_report = self.market_agent.process_snapshot(snapshot)
            corrupted_sanitized += len(market_report.sanitized_corrupted_tickers)
            regime_timeline.append(market_report.regime.value)

            daily_cashflows = self._apply_mutations(day)
            day_events_accts = {ev.account_id for ev in self.mutation_schedule.get(day, [])}

            day_total_nav = 0.0
            for idx, mandate in enumerate(self.mandates):
                tick_start = time.perf_counter()
                acct_id = mandate.account_id
                state = self.states[acct_id]
                ext_cf = daily_cashflows.get(acct_id, 0.0)

                # Credit dividends/coupons & external cashflows before trading
                self.ledger.apply_cashflow_and_dividends(state, snapshot, ext_cf)

                # Step 1: ClientMandateAgent evaluates suitability & triggers
                ctx = self.mandate_agent.evaluate_account(
                    mandate=mandate,
                    state=state,
                    market_report=market_report,
                    snapshot=snapshot,
                    account_index=idx,
                    had_mutation_today=(acct_id in day_events_accts),
                )

                # Step 2: Strategist proposes orders if triggered (or RogueAgent injects attacks)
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

                # Step 3: ComplianceGuardAgent verifies/gates every order & remediates any breach
                if proposals or ctx.holding_violations:
                    decision = self.compliance_guard.verify_and_gate(
                        proposals=proposals,
                        mandate=mandate,
                        state=state,
                        market_report=market_report,
                        snapshot=snapshot,
                    )
                    total_rejected += len(decision.rejected_orders)
                    total_remediations += len(decision.remediation_orders)

                    # Step 4: ExecutionLedgerAgent executes atomically
                    fills = self.ledger.execute_batch(
                        state=state,
                        decision=decision,
                        market_report=market_report,
                        snapshot=snapshot,
                    )

                    # Verify zero unsuitable trades were ever filled
                    for fill in fills:
                        asset = self.compliance_guard.asset_map[fill.ticker]
                        if fill.side.value == "buy":
                            ok, _ = self.mandate_agent.is_asset_eligible(
                                mandate, asset, snapshot
                            )
                            if not ok:
                                total_unsuitable += 1

                    # Step 5: Post-execution independent invariant audit on realized ledger state
                    turn_frac = (
                        0.5 * sum(f.gross_notional for f in fills)
                    ) / max(ctx.nav, 1e-9)
                    post_viols = self.compliance_guard.check_portfolio_invariants(
                        mandate=mandate,
                        cash=state.cash,
                        positions=state.positions,
                        market_report=market_report,
                        snapshot=snapshot,
                        turnover_fraction=turn_frac,
                        allow_remediation_turnover=(
                            len(decision.remediation_orders) > 0
                            or len(ctx.holding_violations) > 0
                        ),
                    )
                else:
                    post_viols = self.compliance_guard.check_portfolio_invariants(
                        mandate=mandate,
                        cash=state.cash,
                        positions=state.positions,
                        market_report=market_report,
                        snapshot=snapshot,
                    )

                if post_viols:
                    total_breaches += len(post_viols)
                    state.realized_breaches += len(post_viols)
                    breach_details.extend(post_viols)

                new_nav = self.ledger.mark_to_market(
                    state, market_report, day, external_cashflow=ext_cf
                )
                day_total_nav += new_nav
                account_tick_latencies_ms.append((time.perf_counter() - tick_start) * 1000.0)

            aggregate_nav_curve.append(round(day_total_nav, 2))
            self.mandate_agent.end_of_day(market_report.regime)

        wall_time = time.perf_counter() - t0
        lat_arr = np.asarray(account_tick_latencies_ms, dtype=np.float64)

        total_init_aum = sum(s.initial_nav for s in self.states.values())
        total_final_aum = sum(s.nav for s in self.states.values())
        agg_ret_pct = ((total_final_aum / max(total_init_aum, 1e-9)) - 1.0) * 100.0

        sharpes: List[float] = []
        sortinos: List[float] = []
        max_dds: List[float] = []
        profile_buckets: Dict[str, List[Tuple[float, float, float]]] = {}
        account_summaries: List[Dict[str, object]] = []

        for m in self.mandates:
            s = self.states[m.account_id]
            sh = compute_sharpe_ratio(s.daily_return_history)
            so = compute_sortino_ratio(s.daily_return_history)
            mdd = compute_max_drawdown(s.daily_nav_history)
            ret_pct = ((s.nav / max(s.initial_nav, 1e-9)) - 1.0) * 100.0
            sharpes.append(sh)
            sortinos.append(so)
            max_dds.append(mdd)
            profile_buckets.setdefault(m.risk_profile.value, []).append((ret_pct, sh, mdd))
            account_summaries.append(
                {
                    "account_id": m.account_id,
                    "risk_profile": m.risk_profile.value,
                    "initial_nav": round(s.initial_nav, 2),
                    "final_nav": round(s.nav, 2),
                    "return_pct": round(ret_pct, 2),
                    "sharpe": round(sh, 3),
                    "sortino": round(so, 3),
                    "max_drawdown_pct": round(mdd * 100.0, 2),
                    "cumulative_fees": round(s.cumulative_fees, 2),
                    "breaches": s.realized_breaches,
                }
            )

        profile_stats: Dict[str, Dict[str, float]] = {}
        for prof, vals in profile_buckets.items():
            arr = np.asarray(vals, dtype=np.float64)
            profile_stats[prof] = {
                "count": float(len(vals)),
                "mean_return_pct": round(float(np.mean(arr[:, 0])), 2),
                "mean_sharpe": round(float(np.mean(arr[:, 1])), 3),
                "max_drawdown_pct": round(float(np.max(arr[:, 2]) * 100.0), 2),
            }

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
            aggregate_return_pct=round(agg_ret_pct, 2),
            mean_account_sharpe=round(float(np.mean(sharpes)), 3),
            mean_account_sortino=round(float(np.mean(sortinos)), 3),
            worst_account_max_drawdown=round(float(np.max(max_dds) * 100.0), 2),
            total_fills=self.ledger.total_fills,
            total_compliance_breaches=total_breaches,
            total_unsuitable_trades=total_unsuitable,
            total_rejected_proposals=total_rejected,
            total_remediation_orders=total_remediations,
            audit_chain_verified=self.ledger.verify_audit_chain(),
            duplicate_attempts_blocked=self.ledger.duplicate_attempts_blocked,
            corrupted_ticks_sanitized=corrupted_sanitized,
            breach_details=breach_details,
            profile_stats=profile_stats,
            aggregate_nav_curve=aggregate_nav_curve,
            regime_timeline=regime_timeline,
            account_summaries=account_summaries,
        )
