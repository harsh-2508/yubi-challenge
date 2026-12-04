"""Authorization tests: RBAC, cross-account BOLA/IDOR defense, and privilege escalation blocks."""

from __future__ import annotations

import pytest

from src.security.auth import AccessAuthorizer, AuthorizationError, Permission, Principal, Role


def test_cross_account_access_bola_blocked() -> None:
    pm = Principal(
        user_id="pm_alice",
        role=Role.PORTFOLIO_MANAGER,
        authorized_account_ids=frozenset({"ACCT_001", "ACCT_002"}),
    )
    # Allowed on owned account
    AccessAuthorizer.authorize(pm, Permission.PROPOSE_TRADE, account_id="ACCT_001")

    # Blocked on another client's account (BOLA / IDOR)
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(pm, Permission.READ_PORTFOLIO, account_id="ACCT_003")
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(pm, Permission.PROPOSE_TRADE, account_id="ACCT_003")


def test_privilege_escalation_blocked_across_roles() -> None:
    auditor = Principal(
        user_id="aud_bob",
        role=Role.READ_ONLY_AUDITOR,
        authorized_account_ids=frozenset({"ACCT_001"}),
    )
    AccessAuthorizer.authorize(auditor, Permission.READ_AUDIT, account_id="ACCT_001")
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(auditor, Permission.PROPOSE_TRADE, account_id="ACCT_001")
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(auditor, Permission.MODIFY_MANDATE, account_id="ACCT_001")
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(auditor, Permission.ADMIN_CONFIG)

    pm = Principal(
        user_id="pm_alice",
        role=Role.PORTFOLIO_MANAGER,
        authorized_account_ids=frozenset({"ACCT_001"}),
    )
    # Portfolio Manager cannot modify compliance mandates or read system-wide admin config
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(pm, Permission.MODIFY_MANDATE, account_id="ACCT_001")
    with pytest.raises(AuthorizationError):
        AccessAuthorizer.authorize(pm, Permission.ADMIN_CONFIG)
