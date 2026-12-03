"""Execution & Atomic Double-Entry Ledger Agent with SHA-256 hash-chained audit trail."""

from __future__ import annotations

import hashlib
import math
from typing import Dict, List, Set, Tuple

from src.agents.base import MarketIntelligenceReport
from src.domain.enums import OrderSide
from src.domain.models import (
    AccountState,
    AssetSpec,
    AuditRecord,
    ComplianceDecision,
    Fill,
    MarketSnapshot,
    OrderProposal,
)


class ExecutionLedgerAgent:
    """Executes approved orders atomically with idempotency, market impact, and audit chaining."""

    def __init__(self, universe: List[AssetSpec]) -> None:
        self.asset_map: Dict[str, AssetSpec] = {a.ticker: a for a in universe}
        self.tickers: List[str] = [a.ticker for a in universe]
        self._processed_idempotency_keys: Set[str] = set()
        self.audit_log: List[AuditRecord] = []
        self._last_hash: str = "0" * 64
        self._seq: int = 0
        self.total_fills: int = 0
        self.duplicate_attempts_blocked: int = 0

    def _append_audit(self, day: int, account_id: str, event_type: str, summary: str) -> None:
        payload = f"{self._seq}|{day}|{account_id}|{event_type}|{summary}|{self._last_hash}"
        rec_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()
        self.audit_log.append(
            AuditRecord(
                seq=self._seq,
                day=day,
                account_id=account_id,
                event_type=event_type,
                payload_summary=summary,
                prev_hash=self._last_hash,
                record_hash=rec_hash,
            )
        )
        self._last_hash = rec_hash
        self._seq += 1

    def verify_audit_chain(self) -> bool:
        """Recompute every SHA-256 link in the audit log to verify tamper-free integrity."""
        prev = "0" * 64
        for rec in self.audit_log:
            if rec.prev_hash != prev:
                return False
            payload = (
                f"{rec.seq}|{rec.day}|{rec.account_id}|{rec.event_type}|"
                f"{rec.payload_summary}|{rec.prev_hash}"
            )
            expected = hashlib.sha256(payload.encode("utf-8")).hexdigest()
            if rec.record_hash != expected:
                return False
            prev = rec.record_hash
        return True

    def _execution_cost_rate(
        self,
        asset: AssetSpec,
        notional: float,
        snapshot: MarketSnapshot,
    ) -> float:
        """Compute half-spread + square-root market impact + commission rate."""
        stress = snapshot.regime.value in ("high_vol_stress", "liquidity_crisis")
        half_spread = (asset.bid_ask_bps / 20_000.0) * (1.8 if stress else 1.0)
        adv = max(snapshot.volumes_usd.get(asset.ticker, asset.adv_usd), 1.0)
        impact = 0.015 * math.sqrt(min(notional / adv, 0.5))
        commission = 0.0001
        # Bound below pre-trade reservation rate (spread + 5 bps)
        max_reserved = (asset.bid_ask_bps / 10_000.0) * (1.8 if stress else 1.0) + 0.0005
        return min(max_reserved, half_spread + impact + commission)

    def apply_cashflow_and_dividends(
        self,
        state: AccountState,
        snapshot: MarketSnapshot,
        external_cashflow: float = 0.0,
    ) -> float:
        """Credit coupon/dividend distributions and external client cashflows."""
        div_cash = 0.0
        for tkr, qty in state.positions.items():
            if qty > 0.0:
                div_ps = snapshot.dividend_cash_per_share.get(tkr, 0.0)
                if div_ps > 0.0:
                    div_cash += qty * div_ps
        if div_cash > 0.0 or abs(external_cashflow) > 0.0:
            state.cash = max(0.0, state.cash + div_cash + external_cashflow)
            self._append_audit(
                snapshot.day,
                state.account_id,
                "CASHFLOW",
                f"div={div_cash:.2f},ext={external_cashflow:.2f}",
            )
        return div_cash

    def execute_batch(
        self,
        state: AccountState,
        decision: ComplianceDecision,
        market_report: MarketIntelligenceReport,
        snapshot: MarketSnapshot,
    ) -> List[Fill]:
        """Atomically execute ComplianceGuard-approved orders with full rollback on error."""
        # Record compliance rejections in the hash-chained audit trail
        if decision.rejected_orders:
            rules = ",".join(
                sorted({v.rule_id.value for _, viols in decision.rejected_orders for v in viols})
            )
            self._append_audit(
                snapshot.day,
                state.account_id,
                "COMPLIANCE_REJECT",
                f"count={len(decision.rejected_orders)},rules=[{rules}]",
            )

        orders = decision.approved_orders
        if not orders:
            return []

        # Atomic checkpoint for rollback safety
        backup_cash = state.cash
        backup_positions = dict(state.positions)
        backup_fees = state.cumulative_fees
        backup_turnover = state.cumulative_turnover
        prices = market_report.sanitized_prices

        fills: List[Fill] = []
        ordered = sorted(orders, key=lambda o: 0 if o.side == OrderSide.SELL else 1)
        prev_nav = max(
            state.cash + sum(state.positions.get(t, 0.0) * prices[t] for t in self.tickers),
            1e-9,
        )

        try:
            gross_sell = 0.0
            gross_buy = 0.0
            total_cost = 0.0

            for order in ordered:
                idem_key = f"{snapshot.day}:{state.account_id}:{order.proposal_id}"
                if idem_key in self._processed_idempotency_keys:
                    self.duplicate_attempts_blocked += 1
                    continue

                asset = self.asset_map[order.ticker]
                p = prices[order.ticker]
                qty = float(order.quantity)
                if not math.isfinite(qty) or qty <= 0.0:
                    raise ValueError(f"Non-positive quantity in approved order: {qty}")

                notional = qty * p
                cost_rate = self._execution_cost_rate(asset, notional, snapshot)
                tx_cost = notional * cost_rate

                if order.side == OrderSide.SELL:
                    held = state.positions.get(order.ticker, 0.0)
                    if qty > held + 1e-7:
                        raise ValueError(
                            f"Atomic guard: sell {qty} > held {held} for {order.ticker}"
                        )
                    exec_qty = min(qty, held)
                    gross = exec_qty * p
                    tx_cost = gross * cost_rate
                    state.positions[order.ticker] = max(0.0, held - exec_qty)
                    if state.positions[order.ticker] <= 1e-10:
                        state.positions.pop(order.ticker, None)
                    state.cash += gross - tx_cost
                    gross_sell += gross
                    exec_price = p * (1.0 - cost_rate)
                else:
                    total_debit = notional + tx_cost
                    if total_debit > state.cash + 1e-6:
                        raise ValueError(
                            f"Atomic guard: debit {total_debit:.2f} > cash {state.cash:.2f}"
                        )
                    state.cash -= total_debit
                    state.positions[order.ticker] = state.positions.get(order.ticker, 0.0) + qty
                    gross_buy += notional
                    exec_price = p * (1.0 + cost_rate)

                total_cost += tx_cost
                state.cumulative_fees += tx_cost
                state.cumulative_turnover += notional / prev_nav
                self._processed_idempotency_keys.add(idem_key)

                fills.append(
                    Fill(
                        fill_id=f"FILL-{snapshot.day}-{state.account_id}-{len(fills) + 1}",
                        idempotency_key=idem_key,
                        account_id=state.account_id,
                        day=snapshot.day,
                        ticker=order.ticker,
                        side=order.side,
                        quantity=qty,
                        execution_price=exec_price,
                        gross_notional=notional,
                        transaction_cost=tx_cost,
                    )
                )

            # Conservation check: delta_cash == gross_sell - gross_buy - total_cost
            expected_cash = backup_cash + gross_sell - gross_buy - total_cost
            if abs(state.cash - expected_cash) > 1e-4 or state.cash < -1e-6:
                raise ValueError(
                    f"Cash conservation failure: got {state.cash}, expected {expected_cash}"
                )

            self.total_fills += len(fills)
            if fills:
                self._append_audit(
                    snapshot.day,
                    state.account_id,
                    "EXECUTION_COMMIT",
                    f"fills={len(fills)},sell={gross_sell:.2f},buy={gross_buy:.2f},fees={total_cost:.2f}",
                )
            return fills

        except Exception as exc:
            # Roll back atomically on any anomaly
            state.cash = backup_cash
            state.positions = backup_positions
            state.cumulative_fees = backup_fees
            state.cumulative_turnover = backup_turnover
            self._append_audit(
                snapshot.day,
                state.account_id,
                "ATOMIC_ROLLBACK",
                f"reason={str(exc)}",
            )
            return []

    def mark_to_market(
        self,
        state: AccountState,
        market_report: MarketIntelligenceReport,
        day: int,
        external_cashflow: float = 0.0,
    ) -> float:
        """Update NAV, peak NAV, and daily return history cleanly adjusted for cashflows."""
        prices = market_report.sanitized_prices
        holdings_val = sum(
            qty * prices[tkr] for tkr, qty in state.positions.items() if tkr in prices
        )
        new_nav = state.cash + holdings_val
        prev_nav = state.nav
        if day > 0 and prev_nav > 0.0:
            # Time-weighted daily return adjusting for external cashflow
            adj_prev = max(prev_nav + external_cashflow, 1e-9)
            daily_ret = (new_nav / adj_prev) - 1.0
            state.daily_return_history.append(daily_ret)
        state.nav = new_nav
        state.peak_nav = max(state.peak_nav, new_nav)
        state.day = day
        if day > 0:
            state.daily_nav_history.append(new_nav)
        else:
            state.daily_nav_history[0] = new_nav
        return new_nav
