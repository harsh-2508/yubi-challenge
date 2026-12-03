"""Market Intelligence & Regime Agent: tick sanitization, shrinkage covariance, regime detection."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List, Set

import numpy as np

from src.agents.base import MarketIntelligenceReport
from src.domain.enums import MarketRegime
from src.domain.math_utils import ledoit_wolf_shrinkage
from src.domain.models import AssetSpec, MarketSnapshot


class MarketRegimeAgent:
    """Sanitizes market ticks and estimates shrinkage returns/covariance & market regime."""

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
        self._last_regime: MarketRegime = MarketRegime.BULL_LOW_VOL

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
                    ret_vec[idx] = float(raw_p / prev_p - 1.0)
                self._last_valid_prices[tkr] = float(raw_p)

        if snapshot.day > 0:
            self._return_window.append(ret_vec)

        # Estimate annualized covariance matrix via Ledoit-Wolf shrinkage
        if len(self._return_window) >= 15:
            mat = np.vstack(list(self._return_window))
            cov_est = ledoit_wolf_shrinkage(mat)
            sample_mean_ann = np.mean(mat, axis=0) * 252.0
            # Bayesian shrinkage of expected returns toward structural prior + yield
            expected_mu = 0.78 * self._prior_mu + 0.22 * np.clip(sample_mean_ann, -0.15, 0.30)
            avg_realized_vol = float(np.mean(np.sqrt(np.diag(cov_est))))
        else:
            cov_est = np.diag(self._prior_vols ** 2)
            expected_mu = self._prior_mu.copy()
            avg_realized_vol = float(np.mean(self._prior_vols))

        # Apply subtle regime tilt to expected returns without overfitting
        regime = snapshot.regime
        if regime == MarketRegime.RATE_TIGHTENING:
            for idx, a in enumerate(self.universe):
                expected_mu[idx] -= 0.008 * min(a.duration_years / 5.0, 1.5)
        elif regime in (MarketRegime.HIGH_VOL_STRESS, MarketRegime.LIQUIDITY_CRISIS):
            for idx, a in enumerate(self.universe):
                if a.risk_tier >= 4:
                    expected_mu[idx] -= 0.035 if regime == MarketRegime.LIQUIDITY_CRISIS else 0.020
                elif a.risk_tier == 1:
                    expected_mu[idx] += 0.005

        confidence = float(np.clip(0.65 + 0.30 * min(avg_realized_vol / 0.25, 1.0), 0.65, 0.98))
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
