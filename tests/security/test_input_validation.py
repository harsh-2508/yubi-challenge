"""Input validation, strict schema boundaries, safe JSON parsing, and path traversal defenses."""

from __future__ import annotations

import json
from pathlib import Path
import pytest
from pydantic import ValidationError

from src.domain.enums import CreditRating, OrderSide, RiskProfile
from src.domain.models import AccountState, ClientMandate, StrictOrderProposal
from src.security import InputSecurityError, safe_load_json, validate_safe_output_dir
from src.simulation.reporting import _safe_json_for_script


def test_strict_order_proposal_rejects_nan_inf_negative_and_extra_fields() -> None:
    base = {
        "proposal_id": "P-100",
        "account_id": "ACCT_001",
        "day": 1,
        "proposer_agent": "QuantStrategistAgent",
        "ticker": "TBILL_3M",
        "side": "buy",
        "quantity": 10.0,
        "estimated_price": 100.0,
    }
    assert StrictOrderProposal(**base).quantity == 10.0

    for bad_qty in (float("nan"), float("inf"), float("-inf"), -1.0, 0.0, 1e12):
        with pytest.raises(ValidationError):
            StrictOrderProposal(**{**base, "quantity": bad_qty})

    for bad_price in (float("nan"), float("inf"), -10.0, 0.0, 1e9):
        with pytest.raises(ValidationError):
            StrictOrderProposal(**{**base, "estimated_price": bad_price})

    # Unknown extra field injection rejected
    with pytest.raises(ValidationError):
        StrictOrderProposal(**{**base, "bypass_compliance": True})

    # Log-injection / newline control characters rejected
    with pytest.raises(ValidationError):
        StrictOrderProposal(**{**base, "rationale": "normal\n[SECURITY_VIOLATION] forged"})

    # Invalid ticker / ID injection rejected
    with pytest.raises(ValidationError):
        StrictOrderProposal(**{**base, "ticker": "../../etc/passwd"})


def test_client_mandate_and_account_state_reject_nonfinite_and_invalid_bounds() -> None:
    with pytest.raises(ValidationError):
        ClientMandate(
            account_id="ACCT_1", client_name="Test", risk_profile=RiskProfile.BALANCED_GROWTH,
            risk_aversion=float("nan"), max_risk_tier=3, min_credit_rating=CreditRating.BBB,
            max_single_asset_pct=0.2, max_sector_pct=0.4, min_cash_pct=0.05,
            max_ex_ante_vol=0.1, max_var_95_daily=0.02, max_daily_turnover=0.2,
            max_adv_participation=0.05,
        )

    with pytest.raises(ValidationError):
        AccountState(
            account_id="ACCT_1", cash=-1.0, initial_nav=100.0, nav=100.0, peak_nav=100.0,
        )

    with pytest.raises(ValidationError):
        AccountState(
            account_id="ACCT_1", cash=100.0, positions={"TBILL_3M": -5.0},
            initial_nav=100.0, nav=100.0, peak_nav=100.0,
        )


def test_safe_load_json_rejects_oversized_deep_and_nonfinite_payloads() -> None:
    with pytest.raises(InputSecurityError, match="size"):
        safe_load_json("x" * 2048, max_bytes=1024)

    with pytest.raises(InputSecurityError, match="depth"):
        nested: dict = {"a": 1}
        for _ in range(12):
            nested = {"k": nested}
        safe_load_json(json.dumps(nested), max_depth=6)

    for bad_const in ('{"q": NaN}', '{"q": Infinity}', '{"q": -Infinity}'):
        with pytest.raises(InputSecurityError, match="constant"):
            safe_load_json(bad_const)


def test_path_traversal_and_xss_script_escaping() -> None:
    with pytest.raises(InputSecurityError):
        validate_safe_output_dir("../../etc", base_dir=Path("/Users/harsh/Desktop/yubi"))

    with pytest.raises(InputSecurityError):
        validate_safe_output_dir("/etc/cron.d", base_dir=Path("/Users/harsh/Desktop/yubi"))

    xss_payload = [{"account_id": "</script><script>alert(1)</script>"}]
    escaped = _safe_json_for_script(xss_payload)
    assert "</script>" not in escaped
    assert "\\u003c/script\\u003e" in escaped
