# Security Architecture & Production Readiness — Yubi Autonomous Portfolio Management System

This document describes the security controls implemented on `security/hardening`, trust boundaries, verified guarantees, and mandatory external infrastructure required prior to public internet deployment.

---

## 1. Control Implementation Status Matrix

| Control Area | Status | Notes |
|---|---|---|
| Input & schema validation (`StrictOrderProposal`, finite checks, safe JSON, path traversal guard) | **Implemented and Tested** | `src/domain/models.py`, `src/security/__init__.py`, `tests/security/test_input_validation.py` |
| Zero-trust compliance binding (`ComplianceApprovalToken` HMAC-SHA256 + replay guard) | **Implemented and Tested** | `src/security/tokens.py`, `src/agents/compliance.py`, `src/ledger/engine.py`, `tests/security/test_compliance_bypass.py` |
| Cross-account & cross-day order rejection | **Implemented and Tested** | `ComplianceGuardAgent._validate_single_order`, `ExecutionLedgerAgent.execute_batch`, `tests/security/test_agent_trust.py` |
| Account locking, idempotency, conservation check, & atomic rollback | **Implemented and Tested** | `ExecutionLedgerAgent`, `tests/security/test_concurrent_execution.py`, `tests/security/test_transaction_replay.py` |
| Canonical SHA-256 hash chain + periodic HMAC checkpoints + UTC/correlation IDs | **Implemented and Tested** | `ExecutionLedgerAgent._append_audit`, `tests/security/test_audit_tampering.py` |
| Fail-closed secret config (`YUBI_ENV=production`) & log/error secret redaction | **Implemented and Tested** | `SecurityConfig`, `redact_secrets`, `.env.example`, `tests/security/test_secret_exposure.py` |
| DoS bounds (account/day limits, JSON depth/size caps, 500-order batch cap) | **Implemented and Tested** | `src/cli.py`, `src/simulation/orchestrator.py`, `tests/security/test_resource_limits.py` |
| Auth & RBAC/BOLA library primitives (`scrypt`, `LoginThrottle`, `AccessAuthorizer`) | **Implemented (Unit-Tested Primitive Ready for API Integration)** | `src/security/auth.py`, `tests/security/test_authentication.py`, `tests/security/test_authorization.py` |
| Non-root hardened `Dockerfile` (`UID 10001`, read-only `src/`, `HEALTHCHECK`) | **Implemented (Not Live-Verified — Docker Daemon Unavailable)** | `Dockerfile` audited; live `docker build`/`trivy` requires running Docker daemon |
| Public HTTP/TLS API Gateway, JWT/OAuth2 issuer, WAF, CORS, rate-limiting proxy | **Recommended but Not Implemented** | No HTTP server is exposed by the CLI simulation engine |
| Durable ACID ledger database (PostgreSQL) & external WORM/KMS audit anchoring | **Requires External Infrastructure** | Current ledger uses in-memory state + checkpoint rollback |
| AWS Cloud Infrastructure (VPC private subnets, Secrets Manager, KMS, CloudTrail, WAF) | **Requires External Infrastructure** | Documented below; no live AWS resources provisioned in this repository |

---

## 2. Security Architecture & Trust Boundaries

1. **Perimeter / CLI Boundary (`src/cli.py`, `src/security/__init__.py`):** Untrusted CLI paths and JSON inputs pass through `validate_safe_output_dir` and `safe_load_json` (size $\le 1\text{ MB}$, depth $\le 8$, strict rejection of `NaN`/`Infinity`). Exceptions are redacted before stderr emission.
2. **Market Ingestion Boundary (`MarketRegimeAgent`):** Sanitizes untrusted `MarketSnapshot` ticks (`NaN`, $\le 0$, >45% spikes, halted assets) and never accesses hidden simulator state (`snapshot.regime`).
3. **Agent-to-Compliance Boundary (`ComplianceGuardAgent`):** Strategists (`QuantStrategistAgent`, `RogueProposerAgent`) cannot call `ExecutionLedgerAgent` directly. `ComplianceGuardAgent` validates account/day ownership, price sanity ($\le 5\%$ divergence), and `INV-01`–`INV-11`, then issues a short-lived HMAC-SHA256 `ComplianceApprovalToken` bound to `account_id`, `day`, `mandate_hash`, and `orders_digest`.
4. **Settlement Boundary (`ExecutionLedgerAgent`):** Fails closed if `ComplianceApprovalToken` is missing, forged, expired, replayed (`auth_id`), or if orders/mandate were modified after approval. Executes under per-account `threading.RLock`.
5. **Independent Verification Boundary (`IndependentComplianceOracle`):** Zero shared code with `ComplianceGuardAgent`; verifies realized ledger state and fills post-settlement.

---

## 3. Authentication & Authorization Model (Future API Blueprint)

No HTTP endpoints are currently exposed. Before internet exposure, place all API routes behind TLS 1.2+ / HSTS reverse proxy and wire `src/security/auth.py`:
- **Authentication:** `PasswordHasher` (`hashlib.scrypt` with random 16-byte salt) + `LoginThrottle` (5-attempt sliding window, 10-minute lockout) + short-lived asymmetric JWTs (15 min) with refresh-token rotation and revocation store. Never accept tokens in URL query strings.
- **RBAC + BOLA/IDOR Defense:** `AccessAuthorizer` enforces role permissions (`administrator`, `portfolio_manager`, `compliance_officer`, `read_only_auditor`) and strict `account_id in principal.authorized_account_ids`.
- **HTTP Headers & Abuse Controls:** Strict `Content-Security-Policy`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, explicit CORS origin allowlist (never `*` with credentials), request body caps, timeouts, and per-IP/user rate limits.

---

## 4. Secrets Management & Data Protection

- Secrets are never committed (`.env`, `*.pem`, `*.key` gitignored; `.env.example` contains placeholders only).
- `SecurityConfig.from_env()` fails closed in `YUBI_ENV=production` if `YUBI_COMPLIANCE_HMAC_KEY` or `YUBI_LEDGER_HMAC_KEY` is missing, weak (<32 bytes / placeholder), or identical (enforcing key separation between compliance signing and ledger checkpointing).
- **Production:** Store signing keys and DB credentials in AWS Secrets Manager / HashiCorp Vault backed by KMS, rotated on a 90-day schedule, injected into container memory at runtime rather than `Dockerfile` layers.
- **If a secret is ever committed to Git:** Immediately revoke/rotate the exposed key in the provider, purge history (`git filter-repo`), and audit access logs; deleting a file in a later commit does not remove it from Git history.

---

## 5. Agent Isolation, Execution Security & Storage Limitations

- **Agent Isolation:** Strategists only emit untrusted `OrderProposal` objects; `RogueProposerAgent` attacks (private credit buys, 85% concentration, `NaN` quantities, cross-account orders, forged decisions) are stopped at `ComplianceGuardAgent` and `ExecutionLedgerAgent`.
- **Execution Integrity:** Sells execute before buys; cash conservation is checked before commit; `staged_keys` and `_consumed_auth_tokens` are committed only after audit append succeeds, guaranteeing clean retries after rollback.
- **Storage Durability Limitation:** The current engine stores account state and audit logs **in memory** with checkpoint rollback. Before multi-worker or public deployment, migrate ledger balances and fills to PostgreSQL with `SERIALIZABLE` / row-locked (`SELECT ... FOR UPDATE`) transactions, least-privilege read/write DB roles, parameterized queries, TLS connections, and encrypted automated backups.

---

## 6. Audit Logging, Monitoring & Known Limitations

- `ExecutionLedgerAgent` records canonical-JSON SHA-256 chained `AuditRecord`s with UTC ISO-8601 timestamps, `correlation_id`, secret redaction (`redact_secrets`), and periodic HMAC-SHA256 `AuditCheckpoint`s (`CASHFLOW`, `COMPLIANCE_REJECT`, `EXECUTION_COMMIT`, `ATOMIC_ROLLBACK`, `SECURITY_VIOLATION`).
- **Known Cryptographic Limitation:** An in-memory SHA-256 hash chain + in-memory HMAC key cannot stop a privileged attacker with root/host-memory access from rewriting the entire log and forging checkpoints. Production requires shipping checkpoints off-host to append-only WORM storage (e.g., S3 Object Lock) or KMS asymmetric signing.
- **Monitoring Alerts:** Alert immediately on any `SECURITY_VIOLATION`, `ATOMIC_ROLLBACK`, `verify_audit_chain() == False`, or `IndependentComplianceOracle` violation.

---

## 7. Deployment Hardening & AWS Reference Checklist

Run hardened container with dropped privileges and read-only rootfs:
```bash
docker run --rm --read-only --tmpfs /tmp:noexec,nosuid \
  --cap-drop=ALL --security-opt=no-new-privileges:true \
  --pids-limit=128 --memory=1g --cpus=2 --network=none yubi-apms:1.0.0
```
**AWS Production Checklist (External Infrastructure):**
- [ ] Private subnets for application & database tiers; zero public DB exposure.
- [ ] ALB with TLS 1.3 + AWS WAF managed rules; Security Groups restricting ingress/egress.
- [ ] IAM task roles with least-privilege access to AWS Secrets Manager & KMS CMKs.
- [ ] CloudTrail, CloudWatch structured log alarms, and encrypted S3 Object Lock audit archive.

---

## 8. Vulnerability Reporting & Incident Response

- **Reporting:** Report security issues privately to the platform security lead; do not open public issues with exploit payloads.
- **Incident Response:** (1) Isolate affected worker/container and halt order settlement (`fail-closed`), (2) preserve memory/audit snapshots and verify `verify_audit_chain()`, (3) rotate `YUBI_COMPLIANCE_HMAC_KEY` and `YUBI_LEDGER_HMAC_KEY`, (4) reconcile `Fill`s against `IndependentComplianceOracle`, and (5) replay only idempotent verified batches.
