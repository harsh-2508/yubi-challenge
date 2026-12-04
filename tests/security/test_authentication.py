"""Authentication primitives: scrypt hashing, invalid credentials, and brute-force lockout."""

from __future__ import annotations

import pytest

from src.security.auth import LoginThrottle, PasswordHasher


def test_scrypt_password_hashing_and_verification() -> None:
    pw = "StrongYubi!Pass2026"
    h1 = PasswordHasher.hash_password(pw)
    h2 = PasswordHasher.hash_password(pw)
    assert h1 != h2  # Unique random 16-byte salt per hash
    assert pw not in h1
    assert PasswordHasher.verify_password(pw, h1) is True
    assert PasswordHasher.verify_password("WrongPassword123", h1) is False
    assert PasswordHasher.verify_password(pw, "malformed-hash") is False

    with pytest.raises(ValueError):
        PasswordHasher.hash_password("short")


def test_login_throttle_blocks_bruteforce_attempts() -> None:
    throttle = LoginThrottle(max_attempts=3, window_seconds=60, lockout_seconds=300)
    subj = "user:pm_01|ip:203.0.113.9"
    t0 = 1_700_000_000.0

    assert throttle.is_locked(subj, now=t0) is False
    assert throttle.record_failure(subj, now=t0 + 1) is False
    assert throttle.record_failure(subj, now=t0 + 2) is False
    assert throttle.record_failure(subj, now=t0 + 3) is True  # 3rd failure locks account
    assert throttle.is_locked(subj, now=t0 + 100) is True
    assert throttle.is_locked(subj, now=t0 + 400) is False  # Expired after 300s

    throttle.record_success(subj)
    assert throttle.is_locked(subj, now=t0 + 401) is False
