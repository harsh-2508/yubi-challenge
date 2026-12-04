"""Execution & Atomic Double-Entry Ledger Agent with SHA-256 hash chain & HMAC checkpoints."""

from __future__ import annotations

import hashlib
import hmac
import json
import math
import os
import threading
from typing import Callable, Dict, List, Optional, Set

from src.agents.base import MarketIntelligenceReport
from src.domain.enums import OrderSide
from src.domain.models import (
    AccountState,
    AssetSpec,
    AuditCheckpoint,
    AuditRecord,
    ComplianceDecision,
    Fill,
    MarketSnapshot,
)


class ExecutionLedgerAgent:
    """Executes approved orders atomically with per-account locking, idempotency, and audit integrity.

    Concurrency note:
        Account-level `RLock`s and `_audit_lock` guarantee thread-safe in-process
        serialization and prevent simultaneous batches from double-spending cash.
        State durability across process restarts requires external DB transactions.
    """

    def __init__(
        self,
        universe: List[AssetSpec],
        hmac_key: bytes | None = None,
        checkpoint_interval: int = 500,
    ) -> None:
        self.asset_map: Dict[str, AssetSpec] = {a.ticker: a for a in universe}
        self.tickers: List[str] = [a.ticker for a in universe]
        self._processed_idempotency_keys: Set[str] = set()
        self.audit_log: List[AuditRecord] = []
        self.checkpoints: List[AuditCheckpoint] = []
        self._last_hash: str = "0" * 64
        self._seq: int = 0
        self._checkpoint_interval = max(1, checkpoint_interval)
        # Runtime HMAC secret for checkpoint signing (explicitly documented as in-memory)
        self._hmac_key: bytes = hmac_key if hmac_key is not None else os.urandom(32)
        self._account_locks: Dict[str, threading.RLock] = {}
        self._registry_lock = threading.Lock()
        self._audit_lock = threading.Lock()
        self.total_fills: int = 0
        self.duplicate_attempts_blocked: int = 0
        self.rollbacks_triggered: int = 0

    def _get_account_lock(self, account_id: str) -> threading.RLock:
        with self._registry_lock:
            lock = self._account_locks.get(account_id)
            if lock is None:
                lock = threading.RLock()
                self._account_locks[account_id] = lock
            return lock

    @staticmethod
    def _canonical_record_hash(
        seq: int,
        day: int,
        account_id: str,
        event_type: str,
        payload_summary: str,
        prev_hash: str,
    ) -> str:
        """Canonical JSON serialization eliminates delimiter-injection ambiguity."""
        canonical = json.dumps(
            {
                "seq": seq,
                "day": day,
                "account_id": account_id,
                "event_type": event_type,
                "payload_summary": payload_summary,
                "prev_hash": prev_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def _checkpoint_hmac(self, checkpoint_seq: int, up_to_seq: int, head_hash: str) -> str:
        msg = json.dumps(
            {
                "checkpoint_seq": checkpoint_seq,
                "up_to_audit_seq": up_to_seq,
                "head_hash": head_hash,
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
        return hmac.new(self._hmac_key, msg, hashlib.sha256).hexdigest()

    def create_checkpoint(self) -> AuditCheckpoint | None:
        """Emit an HMAC-SHA256 checkpoint for the current audit chain head."""
        with self._audit_lock:
            if not self.audit_log:
                return None
            cp_seq = len(self.checkpoints)
            up_to = self.audit_log[-1].seq
            head = self._last_hash
            sig = self._checkpoint_hmac(cp_seq, up_to, head)
            cp = AuditCheckpoint(
                checkpoint_seq=cp_seq,
                up_to_audit_seq=up_to,
                head_hash=head,
                hmac_signature=sig,
            )
            self.checkpoints.append(cp)
            return cp

    def _append_audit(self, day: int, account_id: str, event_type: str, summary: str) -> None:
        with self._audit_lock:
            rec_hash = self._canonical_record_hash(
                self._seq, day, account_id, event_type, summary, self._last_hash
            )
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
            if self._seq % self._checkpoint_interval == 0:
                cp_seq = len(self.checkpoints)
                up_to = self.audit_log[-1].seq
                self.checkpoints.append(
                    AuditCheckpoint(
                        checkpoint_seq=cp_seq,
                        up_to_audit_seq=up_to,
                        head_hash=self._last_hash,
                        hmac_signature=self._checkpoint_hmac(cp_seq, up_to, self._last_hash),
                    )
                )

    def verify_audit_chain(self) -> bool:
        """Recompute every SHA-256 link and verify all periodic HMAC checkpoints."""
        prev = "0" * 64
        for expected_seq, rec in enumerate(self.audit_log):
            if rec.seq != expected_seq or rec.prev_hash != prev:
                return False
            expected = self._canonical_record_hash(
                rec.seq,
                rec.day,
                rec.account_id,
                rec.event_type,
                rec.payload_summary,
                rec.prev_hash,
            )
            if rec.record_hash != expected:
                return False
            prev = rec.record_hash

        # Verify HMAC checkpoints match exact historical chain positions
        for idx, cp in enumerate(self.checkpoints):
            if cp.checkpoint_seq != idx:
                return False
            if cp.up_to_audit_seq < 0 or cp.up_to_audit_seq >= len(self.audit_log):
                return False
            if self.audit_log[cp.up_to_audit_seq].record_hash != cp.head_hash:
                return False
            expected_sig = self._checkpoint_hmac(
                cp.checkpoint_seq, cp.up_to_audit_seq, cp.head_hash
            )
            if not hmac.compare_digest(cp.hmac_signature, expected_sig):
                return False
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
        max_reserved = (asset.bid_ask_bps / 10_000.0) * (1.8 if stress else 1.0) + 0.0005
        return min(max_reserved, half_spread + impact + commission)

    def apply_cashflow_and_dividends(
        self,
        state: AccountState,
        snapshot: MarketSnapshot,
        external_cashflow: float = 0.0,
    ) -> float:
        """Credit coupon/dividend distributions and external client cashflows strictly."""
        if not math.isfinite(external_cashflow):
            raise ValueError(f"Non-finite external cashflow: {external_cashflow}")
        with self._get_account_lock(state.account_id):
            div_cash = 0.0
            for tkr, qty in state.positions.items():
                if qty > 0.0:
                    div_ps = snapshot.dividend_cash_per_share.get(tkr, 0.0)
                    if div_ps > 0.0:
                        div_cash += qty * div_ps
            new_cash = state.cash + div_cash + external_cashflow
            if new_cash < -1e-6:
                raise ValueError(
                    f"External withdrawal {external_cashflow:.2f} causes overdraft "
                    f"(cash={state.cash:.2f}, div={div_cash:.2f})"
                )
            if div_cash > 0.0 or abs(external_cashflow) > 0.0:
                state.cash = max(0.0, new_cash)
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
        post_commit_hook: Optional[Callable[[], None]] = None,
    ) -> List[Fill]:
        """Atomically execute ComplianceGuard-approved orders with full rollback on any failure."""
        with self._get_account_lock(state.account_id):
            if decision.rejected_orders:
                rules = ",".join(
                    sorted(
                        {v.rule_id.value for _, viols in decision.rejected_orders for v in viols}
                    )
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

            backup_cash = state.cash
            backup_positions = dict(state.positions)
            backup_fees = state.cumulative_fees
            backup_turnover = state.cumulative_turnover
            prices = market_report.sanitized_prices

            fills: List[Fill] = []
            staged_keys: Set[str] = set()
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
                    if idem_key in self._processed_idempotency_keys or idem_key in staged_keys:
                        self.duplicate_attempts_blocked += 1
                        continue

                    if order.ticker not in self.asset_map:
                        raise ValueError(f"Unknown ticker in execution batch: {order.ticker}")
                    if order.ticker in market_report.untradable_tickers:
                        raise ValueError(f"Halted/corrupted ticker in batch: {order.ticker}")

                    asset = self.asset_map[order.ticker]
                    p = prices.get(order.ticker, float("nan"))
                    qty = float(order.quantity)
                    if not math.isfinite(p) or p <= 0.0:
                        raise ValueError(f"Invalid execution price {p} for {order.ticker}")
                    if not math.isfinite(qty) or qty <= 0.0:
                        raise ValueError(f"Non-positive quantity in approved order: {qty}")

                    notional = qty * p
                    cost_rate = self._execution_cost_rate(asset, notional, snapshot)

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
                        notional = gross
                        exec_price = p * (1.0 - cost_rate)
                    else:
                        tx_cost = notional * cost_rate
                        total_debit = notional + tx_cost
                        if total_debit > state.cash + 1e-6:
                            raise ValueError(
                                f"Atomic guard: debit {total_debit:.2f} > cash {state.cash:.2f}"
                            )
                        state.cash -= total_debit
                        state.positions[order.ticker] = (
                            state.positions.get(order.ticker, 0.0) + qty
                        )
                        gross_buy += notional
                        exec_price = p * (1.0 + cost_rate)

                    total_cost += tx_cost
                    state.cumulative_fees += tx_cost
                    state.cumulative_turnover += notional / prev_nav
                    staged_keys.add(idem_key)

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

                expected_cash = backup_cash + gross_sell - gross_buy - total_cost
                if abs(state.cash - expected_cash) > 1e-4 or state.cash < -1e-6:
                    raise ValueError(
                        f"Cash conservation failure: got {state.cash}, expected {expected_cash}"
                    )

                if post_commit_hook is not None:
                    post_commit_hook()

                if fills:
                    self._append_audit(
                        snapshot.day,
                        state.account_id,
                        "EXECUTION_COMMIT",
                        f"fills={len(fills)},sell={gross_sell:.2f},buy={gross_buy:.2f},fees={total_cost:.2f}",
                    )
                # Commit idempotency keys & fill counter ONLY after audit append succeeds
                self._processed_idempotency_keys.update(staged_keys)
                self.total_fills += len(fills)
                return fills

            except Exception as exc:
                state.cash = backup_cash
                state.positions = backup_positions
                state.cumulative_fees = backup_fees
                state.cumulative_turnover = backup_turnover
                self.rollbacks_triggered += 1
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
        """Update NAV, peak NAV, and TWR daily return cleanly adjusted for external cashflows."""
        with self._get_account_lock(state.account_id):
            prices = market_report.sanitized_prices
            holdings_val = sum(
                qty * prices[tkr] for tkr, qty in state.positions.items() if tkr in prices
            )
            new_nav = state.cash + holdings_val
            prev_nav = state.nav
            if day > 0 and prev_nav > 0.0:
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
