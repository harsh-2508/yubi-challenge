"""Shared agent message payloads and protocols."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Set

import numpy as np

from src.domain.enums import MarketRegime
from src.domain.models import ComplianceViolation


@dataclass
class MarketIntelligenceReport:
    """Output emitted by MarketRegimeAgent each trading day."""

    day: int
    regime: MarketRegime
    regime_confidence: float
    tickers: List[str]
    sanitized_prices: Dict[str, float]
    expected_returns: np.ndarray  # Annualized (N,)
    covariance_matrix: np.ndarray  # Annualized (N, N) SPD
    untradable_tickers: Set[str] = field(default_factory=set)
    sanitized_corrupted_tickers: Set[str] = field(default_factory=set)


@dataclass
class AccountSuitabilityContext:
    """Output emitted by ClientMandateAgent for each account on a trading day."""

    account_id: str
    day: int
    nav: float
    current_weights: np.ndarray  # Shape (N + 1,), last index is Cash
    eligible_mask: np.ndarray  # Shape (N,) bool
    upper_weight_bounds: np.ndarray  # Shape (N,)
    holding_violations: List[ComplianceViolation]
    needs_rebalance: bool
    rebalance_reason: str
    mandatory_exit_tickers: Set[str] = field(default_factory=set)
