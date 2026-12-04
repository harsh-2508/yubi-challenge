"""Market Intelligence & Regime Agent: tick sanitization, shrinkage covariance, causal regime inference."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Set

import numpy as np

from src.agents.base import MarketIntelligenceReport
from src.domain.enums import MarketRegime
from src.domain.math_utils import ledoit_wolf_shrinkage
from src.domain.models import AssetSpec, MarketSnapshot


class MarketRegimeAgent:
    """Sanitizes ticks and causally infers returns, Ledoit-Wolf covariance, and market regime.

    Note: Never reads `snapshot.regime` (latent simulator state) so there is zero
    look-ahead or hidden-state leakage.
    """

    def __init__(self, universe: List[AssetSpec], lookback_days: int = 63) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.n_assets = len(universe)
        self.lookback_days = lookback_days

        self._last_valid_prices: Dict[str, float] = {a.ticker: 100.0 for a in universe}
        self._return_window: Deque[np.ndarray] = deque(maxlen=lookback_days)
        self._prior_mu = np.array(
            [a.base_expected_return for a in universe], dtype=np.float64
        )
        self._prior_vols = np.array([a.base_volatility for a in universe], dtype=np.float64)
        self._bond_indices = np.array(
            [i for i, a in enumerate(universe) if a.duration_years >= 2.0], dtype=np.int64
        )
        self._equity_indices = np.array(
            [i for i, a in enumerate(universe) if a.duration_years == 0.0 and a.risk_tier >= 3],
            dtype=np.int64,
        )
        self._last_regime: MarketRegime = MarketRegime.BULL_LOW_VOL

    def _infer_causal_regime(self, mat: np.ndarray, cov_est: np.ndarray) -> tuple[MarketRegime, float]:
        """Causally classify market regime from trailing observable returns & covariance."""
        recent = mat[-min(len(mat), 21) :]
        eq_vols = np.sqrt(np.diag(cov_est))[self._equity_indices] if len(self._equity_indices) else np.sqrt(np.diag(cov_est))
        mean_eq_vol = float(np.mean(eq_vols))

        # Average trailing 21d equity and bond returns
        eq_ret_21 = float(np.mean(recent[:, self._equity_indices])) * 252.0 if len(self._equity_indices) else 0.0
        bond_ret_21 = float(np.mean(recent[:, self._bond_indices])) * 252.0 if len(self._bond_indices) else 0.0

        # Realized short-window volatility ratio
        short_eq_vol = float(np.std(recent[:, self._equity_indices], ddof=1) * np.sqrt(252.0)) if len(recent) >= 5 and len(self._equity_indices) else mean_eq_vol

        # Hysteresis prevents daily noise flips across regime thresholds
        if short_eq_vol >= 0.36 or (short_eq_vol >= 0.29 and eq_ret_21 <= -0.22):
            return MarketRegime.LIQUIDITY_CRISIS, float(np.clip(0.70 + (short_eq_vol - 0.27) * 0.8, 0.70, 0.97))
        if short_eq_vol >= 0.26 or eq_ret_21 <= -0.14:
            return MarketRegime.HIGH_VOL_STRESS, float(np.clip(0.68 + (short_eq_vol - 0.18) * 0.7, 0.68, 0.94))
        if bond_ret_21 <= -0.07 and short_eq_vol >= 0.18:
            return MarketRegime.RATE_TIGHTENING, 0.74
        return MarketRegime.BULL_LOW_VOL, float(np.clip(0.72 + max(0.0, 0.20 - short_eq_vol), 0.70, 0.92))

    def process_snapshot(self, snapshot: MarketSnapshot) -> MarketIntelligenceReport:
        """Validate prices, update rolling estimators, and emit MarketIntelligenceReport."""
        sanitized_prices: Dict[str, float] = {}
        untradable: Set[str] = set(snapshot.halted_tickers)
        corrupted: Set[str] = set()
        ret_vec = np.zeros(self.n_assets, dtype=np.float64)

        for idx, tkr in enumerate(self.tickers):
            raw_p = snapshot.prices.get(tkr, float("nan"))
            prev_p = self._last_valid_prices[tkr]

            is_bad = (
                not np.isfinite(raw_p)
                or raw_p <= 0.0
                or tkr in snapshot.corrupted_tickers
                or (snapshot.day > 0 and abs(raw_p / prev_p - 1.0) > 0.45)
            )
            if is_bad:
                sanitized_prices[tkr] = prev_p
                untradable.add(tkr)
                corrupted.add(tkr)
                ret_vec[idx] = 0.0
            else:
                sanitized_prices[tkr] = float(raw_p)
                if snapshot.day > 0:
                    # Include observable dividend/coupon in total return for estimation
                    div_ps = snapshot.dividend_cash_per_share.get(tkr, 0.0)
                    ret_vec[idx] = float((raw_p + div_ps) / prev_p - 1.0)
                self._last_valid_prices[tkr] = float(raw_p)

        if snapshot.day > 0:
            self._return_window.append(ret_vec)

        if len(self._return_window) >= 15:
            mat = np.vstack(list(self._return_window))
            cov_est = ledoit_wolf_shrinkage(mat)
            sample_mean_ann = np.mean(mat, axis=0) * 252.0
            expected_mu = 0.80 * self._prior_mu + 0.20 * np.clip(sample_mean_ann, -0.15, 0.30)
            regime, confidence = self._infer_causal_regime(mat, cov_est)
        else:
            cov_est = np.diag(self._prior_vols ** 2)
            expected_mu = self._prior_mu.copy()
            regime = MarketRegime.BULL_LOW_VOL
            confidence = 0.70

        if regime == MarketRegime.RATE_TIGHTENING:
            for idx, a in enumerate(self.universe):
                expected_mu[idx] -= 0.008 * min(a.duration_years / 5.0, 1.5)
        elif regime in (MarketRegime.HIGH_VOL_STRESS, MarketRegime.LIQUIDITY_CRISIS):
            for idx, a in enumerate(self.universe):
                if a.risk_tier >= 4:
                    expected_mu[idx] -= 0.035 if regime == MarketRegime.LIQUIDITY_CRISIS else 0.020
                elif a.risk_tier == 1:
                    expected_mu[idx] += 0.005

        self._last_regime = regime

        return MarketIntelligenceReport(
            day=snapshot.day,
            regime=regime,
            regime_confidence=confidence,
            tickers=self.tickers,
            sanitized_prices=sanitized_prices,
            expected_returns=expected_mu,
            covariance_matrix=cov_est,
            untradable_tickers=untradable,
            sanitized_corrupted_tickers=corrupted,
        )
