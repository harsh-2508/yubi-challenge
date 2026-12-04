"""Security configuration, fail-closed secret validation, log redaction, and safe JSON parsing."""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any


class SecurityConfigurationError(RuntimeError):
    """Raised when mandatory security configuration or secrets fail validation."""


class InputSecurityError(ValueError):
    """Raised when untrusted external input violates schema, size, depth, or path bounds."""


_PLACEHOLDER_PATTERNS = (
    "__REPLACE",
    "CHANGEME",
    "EXAMPLE",
    "DUMMY",
    "TEST_SECRET",
    "PASSWORD",
    "123456",
)

_SECRET_REDACTION_PATTERNS = (
    re.compile(r"(?i)(api[_-]?key|secret|password|token|hmac[_-]?key|authorization|bearer)\s*[:=]\s*(['\"]?)[^\s,;'\"]+\2"),
    re.compile(r"-----BEGIN [A-Z ]+PRIVATE KEY-----[\s\S]+?-----END [A-Z ]+PRIVATE KEY-----"),
    re.compile(r"(?<![A-Fa-f0-9])[A-Fa-f0-9]{64,}(?![A-Fa-f0-9])"),
)


def redact_secrets(text: str) -> str:
    """Redact potential secrets, bearer tokens, private keys, and 256-bit hex secrets from logs/errors."""
    if not text:
        return text
    out = text
    for pat in _SECRET_REDACTION_PATTERNS:
        if pat.groups >= 1:
            out = pat.sub(lambda m: f"{m.group(1)}=[REDACTED]", out)
        else:
            out = pat.sub("[REDACTED]", out)
    return out


def _validate_secret_material(name: str, raw: str) -> bytes:
    """Validate secret length, non-placeholder status, and minimum Shannon character diversity."""
    val = raw.strip()
    upper = val.upper()
    if any(tok in upper for tok in _PLACEHOLDER_PATTERNS):
        raise SecurityConfigurationError(f"Secret {name} contains placeholder material")
    raw_bytes = val.encode("utf-8")
    if len(raw_bytes) < 32:
        raise SecurityConfigurationError(
            f"Secret {name} must be at least 32 bytes (256 bits) for HMAC-SHA256"
        )
    if len(set(val)) < 8:
        raise SecurityConfigurationError(f"Secret {name} has insufficient entropy")
    return raw_bytes


@dataclass(frozen=True)
class SecurityConfig:
    """Validated runtime security configuration with fail-closed production semantics."""

    env: str
    compliance_hmac_key: bytes
    ledger_hmac_key: bytes
    approval_ttl_seconds: int = 300
    max_accounts: int = 2000
    max_days: int = 2520
    max_json_bytes: int = 1_048_576

    @classmethod
    def from_env(cls, env_map: dict[str, str] | None = None) -> "SecurityConfig":
        """Load and validate configuration; fail closed in production if keys are missing/weak."""
        source = env_map if env_map is not None else os.environ
        env_name = source.get("YUBI_ENV", "development").strip().lower()
        if env_name not in ("development", "test", "production"):
            raise SecurityConfigurationError(f"Unsupported YUBI_ENV: {env_name!r}")

        comp_raw = source.get("YUBI_COMPLIANCE_HMAC_KEY", "").strip()
        ledg_raw = source.get("YUBI_LEDGER_HMAC_KEY", "").strip()

        if env_name == "production":
            if not comp_raw or not ledg_raw:
                raise SecurityConfigurationError(
                    "Fail-closed: YUBI_COMPLIANCE_HMAC_KEY and YUBI_LEDGER_HMAC_KEY are mandatory in production"
                )
            comp_key = _validate_secret_material("YUBI_COMPLIANCE_HMAC_KEY", comp_raw)
            ledg_key = _validate_secret_material("YUBI_LEDGER_HMAC_KEY", ledg_raw)
            if comp_key == ledg_key:
                raise SecurityConfigurationError(
                    "Separation of duties violation: compliance and ledger HMAC keys must differ"
                )
        else:
            comp_key = (
                _validate_secret_material("YUBI_COMPLIANCE_HMAC_KEY", comp_raw)
                if comp_raw
                else os.urandom(32)
            )
            ledg_key = (
                _validate_secret_material("YUBI_LEDGER_HMAC_KEY", ledg_raw)
                if ledg_raw
                else os.urandom(32)
            )

        ttl = int(source.get("YUBI_APPROVAL_TTL_SECONDS", "300"))
        if not (5 <= ttl <= 3600):
            raise SecurityConfigurationError("YUBI_APPROVAL_TTL_SECONDS must be in [5, 3600]")

        max_accts = int(source.get("YUBI_MAX_ACCOUNTS", "2000"))
        max_days = int(source.get("YUBI_MAX_DAYS", "2520"))
        max_json = int(source.get("YUBI_MAX_JSON_BYTES", "1048576"))
        if max_accts < 1 or max_accts > 10_000:
            raise SecurityConfigurationError("YUBI_MAX_ACCOUNTS out of safe bounds [1, 10000]")
        if max_days < 1 or max_days > 5040:
            raise SecurityConfigurationError("YUBI_MAX_DAYS out of safe bounds [1, 5040]")
        if max_json < 1024 or max_json > 16_777_216:
            raise SecurityConfigurationError("YUBI_MAX_JSON_BYTES out of safe bounds")

        return cls(
            env=env_name,
            compliance_hmac_key=comp_key,
            ledger_hmac_key=ledg_key,
            approval_ttl_seconds=ttl,
            max_accounts=max_accts,
            max_days=max_days,
            max_json_bytes=max_json,
        )


def _check_json_depth(obj: Any, max_depth: int, current_depth: int = 0) -> None:
    if current_depth > max_depth:
        raise InputSecurityError(f"JSON nesting depth exceeds limit ({max_depth})")
    if isinstance(obj, dict):
        if len(obj) > 5000:
            raise InputSecurityError("JSON object exceeds maximum key count (5000)")
        for k, v in obj.items():
            if not isinstance(k, str) or len(k) > 256:
                raise InputSecurityError("Invalid or oversized JSON key")
            _check_json_depth(v, max_depth, current_depth + 1)
    elif isinstance(obj, list):
        if len(obj) > 10_000:
            raise InputSecurityError("JSON array exceeds maximum length (10000)")
        for item in obj:
            _check_json_depth(item, max_depth, current_depth + 1)


def safe_load_json(raw: str | bytes, max_bytes: int = 1_048_576, max_depth: int = 8) -> Any:
    """Safely parse untrusted JSON rejecting oversized payloads, deep nesting, and NaN/Inf tokens."""
    data = raw.encode("utf-8") if isinstance(raw, str) else raw
    if len(data) > max_bytes:
        raise InputSecurityError(f"JSON payload size {len(data)} exceeds limit {max_bytes}")

    def reject_nonfinite(constant: str) -> Any:
        raise InputSecurityError(f"Non-standard JSON numeric constant rejected: {constant}")

    parsed = json.loads(data.decode("utf-8"), parse_constant=reject_nonfinite)
    _check_json_depth(parsed, max_depth=max_depth)
    return parsed


def validate_safe_output_dir(output_dir: str, base_dir: Path | None = None) -> Path:
    """Prevent path traversal and arbitrary system directory writes for report exports."""
    if not output_dir or "\x00" in output_dir or len(output_dir) > 256:
        raise InputSecurityError("Invalid output directory path")
    root = (base_dir or Path.cwd()).resolve()
    candidate = Path(output_dir)
    if candidate.is_absolute():
        resolved = candidate.resolve()
        # Allow explicit subpath inside workspace or /tmp only
        tmp_root = Path("/tmp").resolve()
        if not (resolved == root or root in resolved.parents or resolved == tmp_root or tmp_root in resolved.parents):
            raise InputSecurityError(
                f"Output directory {resolved} escapes allowed workspace/tmp boundary"
            )
        return resolved

    resolved = (root / candidate).resolve()
    if resolved != root and root not in resolved.parents:
        raise InputSecurityError(f"Path traversal detected in output_dir: {output_dir!r}")
    return resolved
