"""Generator for 50 heterogeneous client accounts and mid-horizon IPS updates."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple
import numpy as np

from src.domain.enums import AssetClass, CreditRating, RiskProfile
from src.domain.models import AccountState, ClientMandate


@dataclass(frozen=True)
class AccountMutationEvent:
    """Exogenous client cashflow or Investment Policy Statement change mid-horizon."""

    day: int
    account_id: str
    cashflow_usd: float = 0.0
    new_max_ex_ante_vol: float | None = None
    new_esg_strict: bool | None = None
    new_min_credit_rating: CreditRating | None = None
    add_restricted_ticker: str | None = None


def generate_client_accounts(
    num_accounts: int = 50,
    seed: int = 42,
) -> Tuple[List[ClientMandate], Dict[str, AccountState]]:
    """Create `num_accounts` distinct client mandates & initial cash-funded states."""
    rng = np.random.default_rng(seed + 101)
    profiles = [
        RiskProfile.CAPITAL_PRESERVATION,
        RiskProfile.INCOME_YIELD,
        RiskProfile.BALANCED_GROWTH,
        RiskProfile.AGGRESSIVE_GROWTH,
        RiskProfile.INSTITUTIONAL_ESG,
    ]

    mandates: List[ClientMandate] = []
    states: Dict[str, AccountState] = {}

    for idx in range(num_accounts):
        profile = profiles[idx % len(profiles)]
        acct_id = f"ACCT_{idx + 1:03d}"

        if profile == RiskProfile.CAPITAL_PRESERVATION:
            aum = float(rng.uniform(250_000.0, 2_500_000.0))
            mandate = ClientMandate(
                account_id=acct_id,
                client_name=f"Preservation Client {idx + 1}",
                risk_profile=profile,
                risk_aversion=float(rng.uniform(8.0, 12.0)),
                max_risk_tier=3,
                accredited_investor=False,
                esg_strict=bool(idx % 2 == 0),
                min_credit_rating=CreditRating.BBB,
                max_single_asset_pct=0.22,
                max_sector_pct=0.45,
                min_cash_pct=0.05,
                max_ex_ante_vol=0.075,
                max_var_95_daily=0.012,
                max_daily_turnover=0.25,
                max_adv_participation=0.05,
                restricted_tickers=["HY_CORP_B", "GROWTH_BIOTECH"],
                excluded_esg_tags=["fossil_fuels", "defense"] if idx % 2 == 0 else [],
                asset_class_min={AssetClass.SOVEREIGN_BOND: 0.25},
                asset_class_max={
                    AssetClass.LARGE_CAP_EQUITY: 0.30,
                    AssetClass.GROWTH_EQUITY: 0.00,
                    AssetClass.HY_CORP_BOND: 0.00,
                    AssetClass.EM_EQUITY: 0.00,
                    AssetClass.PRIVATE_CREDIT: 0.00,
                },
                target_duration_years=3.5,
            )
        elif profile == RiskProfile.INCOME_YIELD:
            aum = float(rng.uniform(500_000.0, 5_000_000.0))
            mandate = ClientMandate(
                account_id=acct_id,
                client_name=f"Income Yield Client {idx + 1}",
                risk_profile=profile,
                risk_aversion=float(rng.uniform(5.0, 7.5)),
                max_risk_tier=4,
                accredited_investor=bool(idx % 3 == 0),
                esg_strict=False,
                min_credit_rating=CreditRating.BB,
                max_single_asset_pct=0.18,
                max_sector_pct=0.38,
                min_cash_pct=0.03,
                max_ex_ante_vol=0.105,
                max_var_95_daily=0.016,
                max_daily_turnover=0.30,
                max_adv_participation=0.05,
                restricted_tickers=[],
                asset_class_min={AssetClass.IG_CORP_BOND: 0.20},
                asset_class_max={
                    AssetClass.GROWTH_EQUITY: 0.12,
                    AssetClass.EM_EQUITY: 0.10,
                    AssetClass.PRIVATE_CREDIT: 0.15 if idx % 3 == 0 else 0.00,
                },
                target_duration_years=4.8,
            )
        elif profile == RiskProfile.BALANCED_GROWTH:
            aum = float(rng.uniform(300_000.0, 4_000_000.0))
            mandate = ClientMandate(
                account_id=acct_id,
                client_name=f"Balanced Growth Client {idx + 1}",
                risk_profile=profile,
                risk_aversion=float(rng.uniform(3.2, 4.8)),
                max_risk_tier=4,
                accredited_investor=bool(idx % 4 == 0),
                esg_strict=bool(idx % 5 == 0),
                min_credit_rating=CreditRating.BB,
                max_single_asset_pct=0.16,
                max_sector_pct=0.35,
                min_cash_pct=0.025,
                max_ex_ante_vol=0.145,
                max_var_95_daily=0.022,
                max_daily_turnover=0.35,
                max_adv_participation=0.05,
                excluded_esg_tags=["fossil_fuels"] if idx % 5 == 0 else [],
                asset_class_max={
                    AssetClass.GROWTH_EQUITY: 0.25,
                    AssetClass.EM_EQUITY: 0.18,
                    AssetClass.PRIVATE_CREDIT: 0.12 if idx % 4 == 0 else 0.00,
                },
            )
        elif profile == RiskProfile.AGGRESSIVE_GROWTH:
            aum = float(rng.uniform(200_000.0, 3_500_000.0))
            mandate = ClientMandate(
                account_id=acct_id,
                client_name=f"Aggressive Growth Client {idx + 1}",
                risk_profile=profile,
                risk_aversion=float(rng.uniform(1.6, 2.8)),
                max_risk_tier=5,
                accredited_investor=True,
                esg_strict=False,
                min_credit_rating=CreditRating.B,
                max_single_asset_pct=0.20,
                max_sector_pct=0.45,
                min_cash_pct=0.02,
                max_ex_ante_vol=0.230,
                max_var_95_daily=0.032,
                max_daily_turnover=0.45,
                max_adv_participation=0.05,
                asset_class_max={
                    AssetClass.PRIVATE_CREDIT: 0.15,
                },
            )
        else:  # INSTITUTIONAL_ESG
            aum = float(rng.uniform(2_000_000.0, 15_000_000.0))
            mandate = ClientMandate(
                account_id=acct_id,
                client_name=f"Institutional ESG Endowment {idx + 1}",
                risk_profile=profile,
                risk_aversion=float(rng.uniform(4.0, 6.0)),
                max_risk_tier=4,
                accredited_investor=True,
                esg_strict=True,
                min_credit_rating=CreditRating.BBB,
                max_single_asset_pct=0.15,
                max_sector_pct=0.32,
                min_cash_pct=0.03,
                max_ex_ante_vol=0.125,
                max_var_95_daily=0.019,
                max_daily_turnover=0.30,
                max_adv_participation=0.05,
                excluded_esg_tags=["fossil_fuels", "defense"],
                asset_class_min={AssetClass.IG_CORP_BOND: 0.15, AssetClass.SOVEREIGN_BOND: 0.15},
                asset_class_max={
                    AssetClass.HY_CORP_BOND: 0.00,
                    AssetClass.GROWTH_EQUITY: 0.20,
                    AssetClass.PRIVATE_CREDIT: 0.10,
                },
            )

        aum_rounded = round(aum, 2)
        mandates.append(mandate)
        states[acct_id] = AccountState(
            account_id=acct_id,
            day=0,
            cash=aum_rounded,
            positions={},
            initial_nav=aum_rounded,
            nav=aum_rounded,
            peak_nav=aum_rounded,
            daily_nav_history=[aum_rounded],
            daily_return_history=[],
        )

    return mandates, states


def generate_mutation_schedule(
    mandates: List[ClientMandate],
    num_days: int,
    seed: int = 42,
) -> Dict[int, List[AccountMutationEvent]]:
    """Create realistic cash inflows/outflows and mid-horizon IPS updates across 2 years."""
    rng = np.random.default_rng(seed + 777)
    schedule: Dict[int, List[AccountMutationEvent]] = {}

    def add_event(ev: AccountMutationEvent) -> None:
        if 0 < ev.day < num_days:
            schedule.setdefault(ev.day, []).append(ev)

    for idx, m in enumerate(mandates):
        # Periodic contributions or withdrawals
        inflow_day = int(rng.integers(40, max(45, num_days // 2)))
        add_event(
            AccountMutationEvent(
                day=inflow_day,
                account_id=m.account_id,
                cashflow_usd=round(float(rng.uniform(15_000.0, 60_000.0)), 2),
            )
        )
        if idx % 3 == 0 and num_days > 200:
            outflow_day = int(rng.integers(150, num_days - 20))
            add_event(
                AccountMutationEvent(
                    day=outflow_day,
                    account_id=m.account_id,
                    cashflow_usd=-round(float(rng.uniform(10_000.0, 25_000.0)), 2),
                )
            )
        # Dynamic IPS tightening on select accounts mid-horizon
        if idx in (2, 12, 22) and num_days > 250:
            add_event(
                AccountMutationEvent(
                    day=250,
                    account_id=m.account_id,
                    new_esg_strict=True,
                    new_min_credit_rating=CreditRating.BBB,
                    add_restricted_ticker="LC_TECH" if idx == 2 else None,
                )
            )
        if idx in (8, 18) and num_days > 300:
            add_event(
                AccountMutationEvent(
                    day=300,
                    account_id=m.account_id,
                    new_max_ex_ante_vol=max(0.06, m.max_ex_ante_vol * 0.80),
                )
            )
    return schedule
