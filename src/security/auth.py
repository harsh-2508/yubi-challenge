"""Authentication, RBAC + BOLA/IDOR authorization, and brute-force throttling primitives."""

from __future__ import annotations

import hashlib
import hmac
import os
import time
from collections import deque
from dataclasses import dataclass, field
from enum import Enum
from typing import Deque, Dict, FrozenSet, Set


class Role(str, Enum):
    ADMINISTRATOR = "administrator"
    PORTFOLIO_MANAGER = "portfolio_manager"
    COMPLIANCE_OFFICER = "compliance_officer"
    READ_ONLY_AUDITOR = "read_only_auditor"


class Permission(str, Enum):
    READ_PORTFOLIO = "read_portfolio"
    PROPOSE_TRADE = "propose_trade"
    MODIFY_MANDATE = "modify_mandate"
    READ_AUDIT = "read_audit"
    ADMIN_CONFIG = "admin_config"


ROLE_PERMISSIONS: Dict[Role, FrozenSet[Permission]] = {
    Role.ADMINISTRATOR: frozenset(
        {
            Permission.READ_PORTFOLIO,
            Permission.READ_AUDIT,
            Permission.ADMIN_CONFIG,
        }
    ),
    Role.PORTFOLIO_MANAGER: frozenset(
        {
            Permission.READ_PORTFOLIO,
            Permission.PROPOSE_TRADE,
        }
    ),
    Role.COMPLIANCE_OFFICER: frozenset(
        {
            Permission.READ_PORTFOLIO,
            Permission.MODIFY_MANDATE,
            Permission.READ_AUDIT,
        }
    ),
    Role.READ_ONLY_AUDITOR: frozenset(
        {
            Permission.READ_PORTFOLIO,
            Permission.READ_AUDIT,
        }
    ),
}


@dataclass(frozen=True)
class Principal:
    """Authenticated caller identity with scoped account authorization."""

    user_id: str
    role: Role
    authorized_account_ids: FrozenSet[str] = frozenset()
    allow_all_accounts: bool = False


class AuthorizationError(PermissionError):
    """Raised when a principal lacks RBAC permission or object-level account ownership."""


class PasswordHasher:
    """Memory-hard scrypt password hashing (stdlib, zero plaintext storage)."""

    SCRYPT_N = 2 ** 14
    SCRYPT_R = 8
    SCRYPT_P = 1
    DKLEN = 32

    @classmethod
    def hash_password(cls, password: str) -> str:
        if len(password) < 12 or len(password) > 128:
            raise ValueError("Password length must be between 12 and 128 characters")
        salt = os.urandom(16)
        digest = hashlib.scrypt(
            password.encode("utf-8"),
            salt=salt,
            n=cls.SCRYPT_N,
            r=cls.SCRYPT_R,
            p=cls.SCRYPT_P,
            dklen=cls.DKLEN,
        )
        return f"scrypt${cls.SCRYPT_N}${cls.SCRYPT_R}${cls.SCRYPT_P}${salt.hex()}${digest.hex()}"

    @classmethod
    def verify_password(cls, password: str, stored_hash: str) -> bool:
        try:
            algo, n_s, r_s, p_s, salt_hex, digest_hex = stored_hash.split("$", 5)
            if algo != "scrypt":
                return False
            derived = hashlib.scrypt(
                password.encode("utf-8"),
                salt=bytes.fromhex(salt_hex),
                n=int(n_s),
                r=int(r_s),
                p=int(p_s),
                dklen=cls.DKLEN,
            )
            return hmac.compare_digest(derived, bytes.fromhex(digest_hex))
        except Exception:
            return False


@dataclass
class LoginThrottle:
    """Sliding-window brute-force protection with temporary lockout."""

    max_attempts: int = 5
    window_seconds: int = 300
    lockout_seconds: int = 600
    _failures: Dict[str, Deque[float]] = field(default_factory=dict)
    _locked_until: Dict[str, float] = field(default_factory=dict)

    def is_locked(self, subject_key: str, now: float | None = None) -> bool:
        ts = time.time() if now is None else now
        until = self._locked_until.get(subject_key, 0.0)
        return ts < until

    def record_failure(self, subject_key: str, now: float | None = None) -> bool:
        """Record failed auth attempt; returns True if subject is now locked out."""
        ts = time.time() if now is None else now
        dq = self._failures.setdefault(subject_key, deque())
        while dq and (ts - dq[0]) > self.window_seconds:
            dq.popleft()
        dq.append(ts)
        if len(dq) >= self.max_attempts:
            self._locked_until[subject_key] = ts + self.lockout_seconds
            return True
        return False

    def record_success(self, subject_key: str) -> None:
        self._failures.pop(subject_key, None)
        self._locked_until.pop(subject_key, None)


class AccessAuthorizer:
    """Server-side RBAC + object-level (BOLA/IDOR) enforcement."""

    @staticmethod
    def authorize(
        principal: Principal,
        permission: Permission,
        account_id: str | None = None,
    ) -> None:
        allowed_perms = ROLE_PERMISSIONS.get(principal.role, frozenset())
        if permission not in allowed_perms:
            raise AuthorizationError(
                f"Role {principal.role.value} denied permission {permission.value}"
            )
        if account_id is not None:
            if principal.allow_all_accounts and principal.role in (
                Role.ADMINISTRATOR,
                Role.COMPLIANCE_OFFICER,
            ):
                return
            if account_id not in principal.authorized_account_ids:
                raise AuthorizationError(
                    f"Object-level access denied: user {principal.user_id} cannot access {account_id}"
                )
