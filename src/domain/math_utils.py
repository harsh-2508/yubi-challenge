"""Quantitative financial math utilities: covariance estimation, risk metrics, and TWR performance."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


_Z_95 = 1.6448536269514722
_SQRT_252 = math.sqrt(252.0)
_PHI_Z95 = math.exp(-0.5 * _Z_95 * _Z_95) / math.sqrt(2.0 * math.pi)


def ledoit_wolf_shrinkage(returns_matrix: np.ndarray, floor_var: float = 1e-6) -> np.ndarray:
    """Compute a positive-definite Ledoit-Wolf (2004) shrunk covariance matrix (annualized).

    Shrinks the MLE sample covariance matrix S = (1/T) X^T X toward the scaled
    identity target mu * I, guaranteeing symmetric positive-definiteness via
    eigenvalue flooring even when T < N.

    Args:
        returns_matrix: Array of shape (T, N) of daily asset returns.
        floor_var: Minimum annualized diagonal variance floor to prevent singularity.

    Returns:
        Annualized (N, N) symmetric positive-definite covariance matrix.
    """
    if returns_matrix.ndim != 2:
        raise ValueError("returns_matrix must be 2D (T, N)")
    t_obs, n_assets = returns_matrix.shape
    if n_assets == 0:
        return np.zeros((0, 0), dtype=np.float64)
    if t_obs < 5:
        return np.eye(n_assets, dtype=np.float64) * max(0.12 ** 2, floor_var)

    x = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    x_centered = x - np.mean(x, axis=0, keepdims=True)
    # Consistent MLE denominator T for Ledoit-Wolf (2004) analytical shrinkage formula
    sample_cov = (x_centered.T @ x_centered) / float(t_obs)

    mu = float(np.trace(sample_cov)) / float(n_assets)
    daily_floor = floor_var / 252.0
    target = np.eye(n_assets, dtype=np.float64) * max(mu, daily_floor)

    # Vectorized Frobenius norm of centered outer products vs sample_cov:
    # sum_k ||x_k x_k^T - S||_F^2 = sum_k ||x_k||_2^4 - T * ||S||_F^2
    sq_norms = np.sum(x_centered * x_centered, axis=1)
    sum_outer_sq = float(np.sum(sq_norms * sq_norms))
    sample_frob_sq = float(np.sum(sample_cov * sample_cov))
    delta_num = max(0.0, (sum_outer_sq - float(t_obs) * sample_frob_sq) / float(t_obs ** 2))

    frob_diff = float(np.sum((sample_cov - target) ** 2))
    shrinkage = min(1.0, max(0.0, delta_num / max(frob_diff, 1e-18))) if frob_diff > 1e-18 else 1.0

    shrunk = (1.0 - shrinkage) * sample_cov + shrinkage * target
    shrunk = 0.5 * (shrunk + shrunk.T)

    eigvals, eigvecs = np.linalg.eigh(shrunk)
    eigvals = np.maximum(eigvals, daily_floor)
    daily_cov = (eigvecs * eigvals) @ eigvecs.T
    daily_cov = 0.5 * (daily_cov + daily_cov.T)
    return daily_cov * 252.0


def sample_covariance_annual(returns_matrix: np.ndarray) -> np.ndarray:
    """Compute unregularized annualized sample covariance matrix for diagnostics."""
    t_obs, n_assets = returns_matrix.shape
    if t_obs < 2:
        return np.eye(n_assets, dtype=np.float64) * (0.12 ** 2)
    x = np.nan_to_num(returns_matrix, nan=0.0, posinf=0.0, neginf=0.0)
    xc = x - np.mean(x, axis=0, keepdims=True)
    cov = (xc.T @ xc) / float(t_obs - 1)
    return 0.5 * (cov + cov.T) * 252.0


def portfolio_annual_volatility(weights: np.ndarray, annual_cov: np.ndarray) -> float:
    """Compute ex-ante annualized portfolio volatility sqrt(w^T Sigma w)."""
    var = float(weights.T @ annual_cov @ weights)
    return math.sqrt(max(var, 0.0))


def parametric_var_95_daily(weights: np.ndarray, annual_cov: np.ndarray) -> float:
    """Compute 1-day 95% normal parametric Value-at-Risk as a positive fraction of NAV."""
    annual_vol = portfolio_annual_volatility(weights, annual_cov)
    daily_vol = annual_vol / _SQRT_252
    return _Z_95 * daily_vol


def parametric_cvar_95_daily(weights: np.ndarray, annual_cov: np.ndarray) -> float:
    """Compute 1-day 95% normal parametric Expected Shortfall (CVaR) diagnostic."""
    annual_vol = portfolio_annual_volatility(weights, annual_cov)
    daily_vol = annual_vol / _SQRT_252
    return (_PHI_Z95 / 0.05) * daily_vol


def historical_cvar_95_daily(daily_returns: Sequence[float]) -> float:
    """Compute empirical 1-day 95% Historical Expected Shortfall (CVaR) as positive loss."""
    if len(daily_returns) < 20:
        return 0.0
    arr = np.asarray(daily_returns, dtype=np.float64)
    q05 = float(np.percentile(arr, 5.0))
    tail = arr[arr <= q05]
    if tail.size == 0:
        return max(0.0, -q05)
    return max(0.0, -float(np.mean(tail)))


def compute_twr_series(daily_returns: Sequence[float]) -> np.ndarray:
    """Construct Time-Weighted Cumulative Wealth Index starting at 1.0."""
    if not daily_returns:
        return np.array([1.0], dtype=np.float64)
    arr = np.asarray(daily_returns, dtype=np.float64)
    wealth = np.empty(len(arr) + 1, dtype=np.float64)
    wealth[0] = 1.0
    wealth[1:] = np.cumprod(1.0 + arr)
    return wealth


def compute_cumulative_twr(daily_returns: Sequence[float]) -> float:
    """Compute total cumulative time-weighted return as a decimal fraction."""
    if not daily_returns:
        return 0.0
    return float(np.prod(1.0 + np.asarray(daily_returns, dtype=np.float64)) - 1.0)


def compute_annualized_return(daily_returns: Sequence[float]) -> float:
    """Compute geometric annualized return assuming 252 trading days/year."""
    n = len(daily_returns)
    if n == 0:
        return 0.0
    cum = compute_cumulative_twr(daily_returns)
    if cum <= -1.0:
        return -1.0
    return float((1.0 + cum) ** (252.0 / float(n)) - 1.0)


def compute_annualized_volatility(daily_returns: Sequence[float]) -> float:
    """Compute realized annualized sample volatility."""
    if len(daily_returns) < 2:
        return 0.0
    return float(np.std(np.asarray(daily_returns, dtype=np.float64), ddof=1) * _SQRT_252)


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
    return float(np.mean(excess) / std * _SQRT_252)


def compute_sortino_ratio(daily_returns: Sequence[float], rf_annual: float = 0.04) -> float:
    """Compute annualized Sortino ratio using downside semi-deviation below daily rf."""
    if len(daily_returns) < 2:
        return 0.0
    arr = np.asarray(daily_returns, dtype=np.float64)
    rf_daily = rf_annual / 252.0
    excess = arr - rf_daily
    downside = np.minimum(excess, 0.0)
    downside_dev = math.sqrt(float(np.mean(downside ** 2)))
    if downside_dev < 1e-12:
        return 0.0
    return float(np.mean(excess) / downside_dev * _SQRT_252)


def compute_max_drawdown(wealth_series: Sequence[float] | np.ndarray) -> float:
    """Compute maximum peak-to-trough drawdown on a wealth/TWR series as a positive fraction."""
    if len(wealth_series) < 2:
        return 0.0
    arr = np.asarray(wealth_series, dtype=np.float64)
    peaks = np.maximum.accumulate(arr)
    drawdowns = (peaks - arr) / np.maximum(peaks, 1e-12)
    return float(np.max(drawdowns))
