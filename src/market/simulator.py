"""Regime-switching multi-factor stochastic market simulator with exogenous corporate events."""

from __future__ import annotations

from typing import Dict, List, Optional
import numpy as np

from src.domain.enums import AssetClass, CreditRating, MarketRegime
from src.domain.models import AssetSpec, MarketSnapshot


_REGIMES = [
    MarketRegime.BULL_LOW_VOL,
    MarketRegime.RATE_TIGHTENING,
    MarketRegime.HIGH_VOL_STRESS,
    MarketRegime.LIQUIDITY_CRISIS,
]

# Daily Markov transition matrix across regimes (calibrated for multi-regime 2-year paths)
_TRANSITION_MATRIX = np.array(
    [
        [0.980, 0.012, 0.006, 0.002],  # BULL_LOW_VOL
        [0.018, 0.966, 0.013, 0.003],  # RATE_TIGHTENING
        [0.018, 0.018, 0.952, 0.012],  # HIGH_VOL_STRESS
        [0.010, 0.015, 0.055, 0.920],  # LIQUIDITY_CRISIS
    ],
    dtype=np.float64,
)


class MarketSimulator:
    """Generates correlated daily multi-asset returns, regime shifts, downgrades, and tick faults."""

    def __init__(
        self,
        universe: List[AssetSpec],
        seed: int = 42,
        inject_adversarial_events: bool = True,
    ) -> None:
        self.universe = universe
        self.tickers = [a.ticker for a in universe]
        self.rng = np.random.default_rng(seed)
        self.inject_adversarial_events = inject_adversarial_events

        self.prices: Dict[str, float] = {a.ticker: 100.0 for a in universe}
        self.credit_ratings: Dict[str, CreditRating] = {
            a.ticker: a.credit_rating for a in universe
        }
        self.esg_flags: Dict[str, bool] = {
            a.ticker: a.esg_controversial for a in universe
        }
        self.yields: Dict[str, float] = {a.ticker: a.annual_yield for a in universe}
        self.regime_idx: int = 0
        self._loadings = self._build_factor_loadings()

    def _build_factor_loadings(self) -> np.ndarray:
        """Build (N, 4) loadings on [Equity, Duration/Rates, Credit, Commodity/Inflation]."""
        loadings = np.zeros((len(self.universe), 4), dtype=np.float64)
        for i, asset in enumerate(self.universe):
            ac = asset.asset_class
            if ac == AssetClass.CASH_EQUIV:
                loadings[i] = [0.00, 0.02, 0.00, 0.00]
            elif ac == AssetClass.SOVEREIGN_BOND:
                loadings[i] = [-0.05, 0.85 * (asset.duration_years / 8.0), 0.05, -0.10]
            elif ac == AssetClass.IG_CORP_BOND:
                loadings[i] = [0.15, 0.65 * (asset.duration_years / 6.0), 0.45, -0.05]
            elif ac == AssetClass.HY_CORP_BOND:
                loadings[i] = [0.45, 0.25, 0.75, 0.00]
            elif ac == AssetClass.PRIVATE_CREDIT:
                loadings[i] = [0.28, 0.15, 0.55, 0.05]
            elif ac == AssetClass.LARGE_CAP_EQUITY:
                loadings[i] = [0.85, -0.12, 0.20, 0.05]
            elif ac == AssetClass.GROWTH_EQUITY:
                loadings[i] = [1.25, -0.35, 0.25, -0.05]
            elif ac == AssetClass.EM_EQUITY:
                loadings[i] = [0.95, -0.20, 0.40, 0.25]
            elif ac == AssetClass.COMMODITY:
                loadings[i] = [-0.05, 0.15, -0.10, 0.90]
        return loadings

    def generate_history(self, num_days: int) -> List[MarketSnapshot]:
        """Simulate `num_days` sequential trading days (day 0 = initial warm-up snapshot)."""
        snapshots: List[MarketSnapshot] = []
        for day in range(num_days):
            snapshots.append(self.step(day))
        return snapshots

    def step(self, day: int) -> MarketSnapshot:
        """Advance the market simulation by one trading day."""
        # Regime transition
        if day > 0:
            probs = _TRANSITION_MATRIX[self.regime_idx]
            self.regime_idx = int(self.rng.choice(len(_REGIMES), p=probs))
        regime = _REGIMES[self.regime_idx]

        # Regime-specific factor mean shocks (risk premia live in asset.base_expected_return)
        if regime == MarketRegime.BULL_LOW_VOL:
            factor_mean = np.array([0.00005, 0.00000, 0.00002, 0.00000])
            vol_mult = 0.90
            corr_stress = 1.0
        elif regime == MarketRegime.RATE_TIGHTENING:
            factor_mean = np.array([-0.00018, -0.00040, -0.00015, 0.00015])
            vol_mult = 1.25
            corr_stress = 1.15
        elif regime == MarketRegime.HIGH_VOL_STRESS:
            factor_mean = np.array([-0.00075, 0.00010, -0.00060, 0.00020])
            vol_mult = 1.80
            corr_stress = 1.35
        else:  # LIQUIDITY_CRISIS
            factor_mean = np.array([-0.00160, 0.00015, -0.00120, 0.00005])
            vol_mult = 2.40
            corr_stress = 1.55

        # Draw 4 correlated latent factors (heavy-tailed Student-t during stress)
        if regime in (MarketRegime.HIGH_VOL_STRESS, MarketRegime.LIQUIDITY_CRISIS):
            raw_factors = self.rng.standard_t(df=5, size=4) / np.sqrt(5.0 / 3.0)
        else:
            raw_factors = self.rng.normal(0.0, 1.0, size=4)
        factor_vols = np.array([0.009, 0.004, 0.005, 0.008]) * vol_mult * corr_stress
        factors = factor_mean + raw_factors * factor_vols

        daily_returns: Dict[str, float] = {}
        volumes_usd: Dict[str, float] = {}
        dividend_cash: Dict[str, float] = {}
        halted_tickers: List[str] = []
        corrupted_tickers: List[str] = []

        # Exogenous credit rating downgrades and ESG controversies
        if self.inject_adversarial_events:
            if day == 165 and "IG_CORP_BBB2" in self.credit_ratings:
                self.credit_ratings["IG_CORP_BBB2"] = CreditRating.BB
                self.yields["IG_CORP_BBB2"] = min(0.14, self.yields["IG_CORP_BBB2"] + 0.022)
            if day == 290 and "HY_CORP_BB" in self.credit_ratings:
                self.credit_ratings["HY_CORP_BB"] = CreditRating.B
                self.yields["HY_CORP_BB"] = min(0.16, self.yields["HY_CORP_BB"] + 0.025)
            if day == 220 and "LC_FIN" in self.esg_flags:
                # Temporary ESG controversy triggered mid-horizon
                self.esg_flags["LC_FIN"] = True
            if day in (110, 111) and "GROWTH_BIOTECH" in self.prices:
                halted_tickers.append("GROWTH_BIOTECH")

        for idx, asset in enumerate(self.universe):
            tkr = asset.ticker
            if day == 0:
                ret = 0.0
            elif tkr in halted_tickers:
                ret = 0.0
            else:
                # Split total expected return into ex-dividend price drift + periodic cash yield
                price_drift = (asset.base_expected_return - asset.annual_yield) / 252.0
                idio_vol = (asset.base_volatility / np.sqrt(252.0)) * vol_mult * 0.55
                idio = float(self.rng.normal(0.0, idio_vol))
                factor_contrib = float(np.dot(self._loadings[idx], factors))
                ret = float(np.clip(price_drift + factor_contrib + idio, -0.22, 0.22))
                # Downgrade shock on transition day
                if self.inject_adversarial_events and (
                    (day == 165 and tkr == "IG_CORP_BBB2")
                    or (day == 290 and tkr == "HY_CORP_BB")
                ):
                    ret -= 0.045

            cum_price = max(1.0, self.prices[tkr] * (1.0 + ret))

            # Volume shrinks in liquidity crisis
            liq_scale = 0.45 if regime == MarketRegime.LIQUIDITY_CRISIS else 1.0
            vol_noise = float(self.rng.uniform(0.75, 1.30))
            volumes_usd[tkr] = 0.0 if tkr in halted_tickers else asset.adv_usd * liq_scale * vol_noise

            # Quarterly coupon / dividend cash payout every 63 trading days with ex-dividend drop
            if day > 0 and day % 63 == 0 and asset.annual_yield > 0.0 and tkr not in halted_tickers:
                div_ps = round(cum_price * (asset.annual_yield / 4.0), 6)
                dividend_cash[tkr] = div_ps
                ex_price = max(1.0, cum_price - div_ps)
                total_ret = (ex_price + div_ps) / self.prices[tkr] - 1.0
                self.prices[tkr] = ex_price
                daily_returns[tkr] = float(total_ret)
            else:
                dividend_cash[tkr] = 0.0
                self.prices[tkr] = cum_price
                daily_returns[tkr] = ret

        # Build external prices dict (optionally injecting corrupted ticks for MarketRegimeAgent to sanitize)
        observed_prices = dict(self.prices)
        if self.inject_adversarial_events:
            if day == 95 and "EM_LATAM" in observed_prices:
                observed_prices["EM_LATAM"] = float("nan")
                corrupted_tickers.append("EM_LATAM")
            elif day == 340 and "GOLD_ETF" in observed_prices:
                observed_prices["GOLD_ETF"] = -12.5
                corrupted_tickers.append("GOLD_ETF")

        return MarketSnapshot(
            day=day,
            regime=regime,
            prices=observed_prices,
            daily_returns=daily_returns,
            volumes_usd=volumes_usd,
            yields=dict(self.yields),
            credit_ratings=dict(self.credit_ratings),
            esg_flags=dict(self.esg_flags),
            halted_tickers=halted_tickers,
            corrupted_tickers=corrupted_tickers,
            dividend_cash_per_share=dividend_cash,
        )
