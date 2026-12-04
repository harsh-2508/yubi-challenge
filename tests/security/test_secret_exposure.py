"""Secret validation, fail-closed startup, log redaction, and repository hygiene tests."""

from __future__ import annotations

from pathlib import Path
import pytest

from src.security import SecurityConfig, SecurityConfigurationError, redact_secrets


def test_production_fail_closed_when_secrets_missing_weak_or_identical() -> None:
    # Missing keys in production -> fail closed
    with pytest.raises(SecurityConfigurationError, match="mandatory"):
        SecurityConfig.from_env({"YUBI_ENV": "production"})

    # Placeholder secret -> fail closed
    with pytest.raises(SecurityConfigurationError, match="placeholder"):
        SecurityConfig.from_env(
            {
                "YUBI_ENV": "production",
                "YUBI_COMPLIANCE_HMAC_KEY": "__REPLACE_WITH_32_BYTE_SECRET__",
                "YUBI_LEDGER_HMAC_KEY": "aB3$dE6^gH9*jK2!mN5@pQ8#sT1%vW4&",
            }
        )

    # Identical keys violate separation of duties -> fail closed
    same_key = "9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08"
    with pytest.raises(SecurityConfigurationError, match="Separation"):
        SecurityConfig.from_env(
            {
                "YUBI_ENV": "production",
                "YUBI_COMPLIANCE_HMAC_KEY": same_key,
                "YUBI_LEDGER_HMAC_KEY": same_key,
            }
        )

    # Valid distinct 256-bit keys succeed
    cfg = SecurityConfig.from_env(
        {
            "YUBI_ENV": "production",
            "YUBI_COMPLIANCE_HMAC_KEY": same_key,
            "YUBI_LEDGER_HMAC_KEY": "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
        }
    )
    assert cfg.env == "production"


def test_log_redaction_strips_secrets_and_repo_has_no_env_file() -> None:
    raw = "auth failed token=super_secret_token_xyz bearer=abc123 hex=" + ("a1b2c3d4" * 8)
    cleaned = redact_secrets(raw)
    assert "super_secret_token_xyz" not in cleaned
    assert ("a1b2c3d4" * 8) not in cleaned
    assert "[REDACTED]" in cleaned

    repo_root = Path(__file__).resolve().parents[2]
    assert not (repo_root / ".env").exists()
    assert (repo_root / ".env.example").exists()
    env_example = (repo_root / ".env.example").read_text(encoding="utf-8")
    assert "__REPLACE_WITH_32_BYTE_SECRET__" in env_example
