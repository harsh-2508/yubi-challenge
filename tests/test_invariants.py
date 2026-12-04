"""End-to-end invariant verification across 50 accounts over a 2-year horizon and out-of-sample seeds."""

from __future__ import annotations

import pytest

from src.simulation.orchestrator import PortfolioSimulationOrchestrator


def test_50_accounts_2_years_zero_breaches_standard() -> None:
    orch = PortfolioSimulationOrchestrator(
        num_accounts=50,
        num_days=504,
        seed=42,
        adversarial_mode=False,
    )
    summary = orch.run()
    assert summary.num_accounts == 50
    assert summary.num_days == 504
    assert summary.total_compliance_breaches == 0, f"Breaches: {summary.breach_details[:5]}"
    assert summary.oracle_compliance_breaches == 0
    assert summary.total_unsuitable_trades == 0
    assert summary.audit_chain_verified is True
    assert summary.corrupted_ticks_sanitized >= 2
    assert summary.total_fills > 0
    assert summary.wall_time_seconds < 60.0


def test_50_accounts_2_years_zero_breaches_adversarial_rogue_proposer() -> None:
    orch = PortfolioSimulationOrchestrator(
        num_accounts=50,
        num_days=504,
        seed=42,
        adversarial_mode=True,
    )
    summary = orch.run()
    assert summary.total_compliance_breaches == 0, f"Breaches: {summary.breach_details[:5]}"
    assert summary.oracle_compliance_breaches == 0
    assert summary.total_unsuitable_trades == 0
    assert summary.total_rejected_proposals > 500
    assert summary.audit_chain_verified is True


@pytest.mark.parametrize("seed", [7, 99, 2025])
def test_out_of_sample_seeds_zero_compliance_breaches(seed: int) -> None:
    orch = PortfolioSimulationOrchestrator(
        num_accounts=50,
        num_days=504,
        seed=seed,
        adversarial_mode=True,
    )
    summary = orch.run()
    assert summary.total_compliance_breaches == 0, f"Seed {seed} breaches: {summary.breach_details[:5]}"
    assert summary.total_unsuitable_trades == 0
    assert summary.audit_chain_verified is True
