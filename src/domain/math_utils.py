"""Quantitative financial math utilities: covariance estimation, risk metrics, performance."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def ledoit_wolf_shrinkage(returns_matrix: np.ndarray, floor_var: float = 1e-6) -> np.ndarray:
    """Compute a positive-definite Ledoit-Wolf shrunk covariance matrix (annualized).

    Args:
        returns_matrix: Array of shape (T, N) of daily asset returns.
        floor_var: Minimum diagonal variance floor to prevent singularity.

    Returns:
        Annualized (N, N) symmetric positive-definite covariance matrix.
    """
    if returns_matrix.ndim != 2:
        raise ValueError("returns_matrix must be 2D (T, N)")
    t_obs, n_assets = returns_matrix.shape
    if t_obs < 5:
        return np.eye(n_assets, dtype=np.float64) * (0.12 ** 2)

    x = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    sample_cov = (x_centered.T @ x_centered) / max(t_obs - 1, 1)

    # Constant-variance diagonal target (Oracle Approximating Shrinkage / LW identity target)
    mu = np.trace(sample_cov) / n_assets
    target = np.eye(n_assets, dtype=np.float64) * max(mu, floor_var)

    # Estimate shrinkage intensity delta
    delta_num = 0.0
    for k in range(t_obs):
        xk = x_centered[k : k + 1, :]
        outer = xk.T @ xk
        diff = outer - sample_cov
        delta_num += float(np.sum(diff * diff))
    delta_num /= (t_obs ** 2)

    frob_diff = float(np.sum((sample_cov - target) ** 2))
    shrinkage = min(1.0, max(0.0, delta_num / max(frob_diff, 1e-12)))

    shrunk = (1.0 - shrinkage) * sample_cov + shrinkage * target
    shrunk = 0.5 * (shrunk + shrunk.T)
    # Enforce strict positive definiteness via eigenvalue clipping
    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, floor_var / 252.0)
    daily_cov = (eigvecs * eigvals) @ eigvecs.T
    daily_cov = 0.5 * (daily_cov + daily_cov.T)
    return daily_cov * 252.0


def portfolio_annual_volatility(weights: np.ndarray, annual_cov: np.ndarray) -> float:
    """Compute ex-ante annualized portfolio volatility sqrt(w^T Sigma w)."""
    var = float(weights.T @ annual_cov @ weights)
    return math.sqrt(max(var, 0.0))


def parametric_var_95_daily(weights: np.ndarray, annual_cov: np.ndarray) -> float:
    """Compute 1-day 95% parametric Value-at-Risk as a positive fraction of NAV."""
    annual_vol = portfolio_annual_volatility(weights, annual_cov)
    daily_vol = annual_vol / math.sqrt(252.0)
    return 1.6448536269514722 * daily_vol


def compute_sharpe_ratio(daily_returns: Sequence[float], rf_annual: float = 0.04) -> float:
    """Compute annualized Sharpe ratio from daily return series."""
    if len(daily_returns) < 2:
        return 0.0
    arr = np.asarray(daily_returns, dtype=np.float64)
    rf_daily = rf_annual / 252.0
    excess = arr - rf_daily
    std = float(np.std(excess, ddof=1))
    if std < 1e-12:
        return 0.0
    return float(np.mean(excess) / std * math.sqrt(252.0))


def compute_sortino_ratio(daily_returns: Sequence[float], rf_annual: float = 0.04) -> float:
    """Compute annualized Sortino ratio using downside semi-deviation."""
    if len(daily_returns) < 2:
        return 0.0
    arr = np.asarray(daily_returns, dtype=np.float64)
    rf_daily = rf_annual / 252.0
    excess = arr - rf_daily
    downside = np.minimum(excess, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside ** 2)))
    if downside_dev < 1e-12:
        return 0.0
    return float(np.mean(excess) / downside_dev * math.sqrt(252.0))


def compute_max_drawdown(nav_series: Sequence[float]) -> float:
    """Compute maximum peak-to-trough drawdown as a positive fraction in [0, 1]."""
    if len(nav_series) < 2:
        return 0.0
    arr = np.asarray(nav_series, dtype=np.float64)
    peaks = np.maximum.accumulate(arr)
    drawdowns = (peaks - arr) / np.maximum(peaks, 1e-12)
    return float(np.max(drawdowns))
