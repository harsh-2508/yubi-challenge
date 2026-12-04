"""Cryptographically signed Compliance Approval Tokens and mandate/order canonical digests."""

from __future__ import annotations

import hashlib
import hmac
import json
import time
import uuid
from typing import TYPE_CHECKING, Sequence

from pydantic import BaseModel, ConfigDict, Field

if TYPE_CHECKING:
    from src.domain.models import ClientMandate, OrderProposal


class ComplianceApprovalToken(BaseModel):
    """HMAC-SHA256 integrity-protected token binding compliance approval to exact orders & mandate."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)

    auth_id: str = Field(min_length=8, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    account_id: str = Field(min_length=1, max_length=64, pattern=r"^[A-Za-z0-9_-]+$")
    day: int = Field(ge=0, le=10_000)
    mandate_hash: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
    orders_digest: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")
    issued_at: int = Field(ge=0)
    expires_at: int = Field(ge=0)
    signature: str = Field(min_length=64, max_length=64, pattern=r"^[a-f0-9]{64}$")


def compute_mandate_hash(mandate: "ClientMandate") -> str:
    """Compute canonical SHA-256 digest of all compliance-relevant mandate fields."""
    payload = {
        "account_id": mandate.account_id,
        "risk_profile": mandate.risk_profile.value,
        "max_risk_tier": mandate.max_risk_tier,
        "accredited_investor": mandate.accredited_investor,
        "esg_strict": mandate.esg_strict,
        "min_credit_rating": int(mandate.min_credit_rating.value),
        "max_single_asset_pct": round(mandate.max_single_asset_pct, 8),
        "max_sector_pct": round(mandate.max_sector_pct, 8),
        "min_cash_pct": round(mandate.min_cash_pct, 8),
        "max_ex_ante_vol": round(mandate.max_ex_ante_vol, 8),
        "max_var_95_daily": round(mandate.max_var_95_daily, 8),
        "max_daily_turnover": round(mandate.max_daily_turnover, 8),
        "max_adv_participation": round(mandate.max_adv_participation, 8),
        "restricted_tickers": sorted(mandate.restricted_tickers),
        "excluded_esg_tags": sorted(mandate.excluded_esg_tags),
        "asset_class_min": {k.value: round(v, 8) for k, v in sorted(mandate.asset_class_min.items(), key=lambda kv: kv[0].value)},
        "asset_class_max": {k.value: round(v, 8) for k, v in sorted(mandate.asset_class_max.items(), key=lambda kv: kv[0].value)},
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def compute_orders_digest(orders: Sequence["OrderProposal"]) -> str:
    """Compute canonical SHA-256 digest over exact approved order list."""
    canonical_orders = [
        {
            "proposal_id": o.proposal_id,
            "account_id": o.account_id,
            "day": o.day,
            "ticker": o.ticker,
            "side": o.side.value,
            "quantity": round(float(o.quantity), 8),
            "estimated_price": round(float(o.estimated_price), 8),
            "is_compliance_remediation": bool(o.is_compliance_remediation),
        }
        for o in orders
    ]
    raw = json.dumps(canonical_orders, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _sign_token_fields(
    signing_key: bytes,
    auth_id: str,
    account_id: str,
    day: int,
    mandate_hash: str,
    orders_digest: str,
    issued_at: int,
    expires_at: int,
) -> str:
    canonical = json.dumps(
        {
            "auth_id": auth_id,
            "account_id": account_id,
            "day": day,
            "mandate_hash": mandate_hash,
            "orders_digest": orders_digest,
            "issued_at": issued_at,
            "expires_at": expires_at,
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hmac.new(signing_key, canonical, hashlib.sha256).hexdigest()


def issue_approval_token(
    signing_key: bytes,
    mandate: "ClientMandate",
    day: int,
    approved_orders: Sequence["OrderProposal"],
    ttl_seconds: int = 300,
    now_epoch: int | None = None,
) -> ComplianceApprovalToken:
    """Issue a short-lived HMAC-SHA256 compliance approval token."""
    issued_at = int(time.time()) if now_epoch is None else int(now_epoch)
    expires_at = issued_at + max(1, int(ttl_seconds))
    auth_id = f"tok_{uuid.uuid4().hex}"
    m_hash = compute_mandate_hash(mandate)
    o_digest = compute_orders_digest(approved_orders)
    sig = _sign_token_fields(
        signing_key,
        auth_id,
        mandate.account_id,
        day,
        m_hash,
        o_digest,
        issued_at,
        expires_at,
    )
    return ComplianceApprovalToken(
        auth_id=auth_id,
        account_id=mandate.account_id,
        day=day,
        mandate_hash=m_hash,
        orders_digest=o_digest,
        issued_at=issued_at,
        expires_at=expires_at,
        signature=sig,
    )


def verify_approval_token(
    token: ComplianceApprovalToken,
    signing_key: bytes,
    account_id: str,
    day: int,
    approved_orders: Sequence["OrderProposal"],
    mandate: "ClientMandate | None" = None,
    now_epoch: int | None = None,
) -> tuple[bool, str]:
    """Verify cryptographic signature, expiry, account/day binding, and order/mandate digests."""
    now = int(time.time()) if now_epoch is None else int(now_epoch)
    if token.account_id != account_id:
        return False, "TOKEN_ACCOUNT_MISMATCH"
    if token.day != day:
        return False, "TOKEN_DAY_MISMATCH"
    if now > token.expires_at:
        return False, "EXPIRED_APPROVAL_TOKEN"
    if token.issued_at > now + 5:
        return False, "FUTURE_DATED_APPROVAL_TOKEN"

    expected_sig = _sign_token_fields(
        signing_key,
        token.auth_id,
        token.account_id,
        token.day,
        token.mandate_hash,
        token.orders_digest,
        token.issued_at,
        token.expires_at,
    )
    if not hmac.compare_digest(token.signature, expected_sig):
        return False, "FORGED_APPROVAL_TOKEN"

    if compute_orders_digest(approved_orders) != token.orders_digest:
        return False, "ORDERS_TAMPERED_AFTER_APPROVAL"

    if mandate is not None and compute_mandate_hash(mandate) != token.mandate_hash:
        return False, "MANDATE_TAMPERED_AFTER_APPROVAL"

    return True, "OK"
