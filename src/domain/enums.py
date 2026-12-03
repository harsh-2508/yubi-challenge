"""Domain enumerations for the Autonomous Portfolio Management System."""

from enum import Enum, IntEnum


class AssetClass(str, Enum):
    CASH_EQUIV = "cash_equiv"
    SOVEREIGN_BOND = "sovereign_bond"
    IG_CORP_BOND = "ig_corp_bond"
    HY_CORP_BOND = "hy_corp_bond"
    LARGE_CAP_EQUITY = "large_cap_equity"
    GROWTH_EQUITY = "growth_equity"
    EM_EQUITY = "em_equity"
    COMMODITY = "commodity"
    PRIVATE_CREDIT = "private_credit"


class CreditRating(IntEnum):
    """Numeric ordering where higher values indicate stronger credit quality."""

    D = 1
    CCC = 2
    B = 3
    BB = 4
    BBB = 5
    A = 6
    AA = 7
    AAA = 8
    NR = 0  # Non-credit instruments (equities, commodities)


class RiskProfile(str, Enum):
    CAPITAL_PRESERVATION = "capital_preservation"
    INCOME_YIELD = "income_yield"
    BALANCED_GROWTH = "balanced_growth"
    AGGRESSIVE_GROWTH = "aggressive_growth"
    INSTITUTIONAL_ESG = "institutional_esg"


class MarketRegime(str, Enum):
    BULL_LOW_VOL = "bull_low_vol"
    RATE_TIGHTENING = "rate_tightening"
    HIGH_VOL_STRESS = "high_vol_stress"
    LIQUIDITY_CRISIS = "liquidity_crisis"


class OrderSide(str, Enum):
    BUY = "buy"
    SELL = "sell"


class ComplianceRuleID(str, Enum):
    INV_01_RESTRICTED_ASSET = "INV-01_RESTRICTED_OR_ESG_OR_ACCREDITED"
    INV_02_CREDIT_RATING_FLOOR = "INV-02_CREDIT_RATING_FLOOR"
    INV_03_CONCENTRATION_CAP = "INV-03_SINGLE_ASSET_CONCENTRATION"
    INV_04_ASSET_CLASS_BOUNDS = "INV-04_ASSET_CLASS_BOUNDS"
    INV_05_CASH_FLOOR_NO_LEVERAGE = "INV-05_CASH_FLOOR_AND_NO_LEVERAGE"
    INV_06_VOLATILITY_VAR_CEILING = "INV-06_EX_ANTE_VOLATILITY_AND_VAR_CEILING"
    INV_07_SUITABILITY_RISK_TIER = "INV-07_SUITABILITY_RISK_TIER"
    INV_08_TURNOVER_LIMIT = "INV-08_DAILY_AND_ROLLING_TURNOVER_LIMIT"
    INV_09_LIQUIDITY_AND_HALT = "INV-09_LIQUIDITY_ADV_AND_TRADING_STATUS"
    INV_10_NUMERIC_SANITY = "INV-10_FINITE_NUMERIC_AND_IDEMPOTENCY"
    INV_11_SECTOR_CONCENTRATION = "INV-11_SECTOR_CONCENTRATION_CAP"
