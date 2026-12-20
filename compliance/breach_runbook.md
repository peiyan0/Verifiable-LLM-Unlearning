# Security Incident & Personal Data Breach Response Runbook

**Document ID:** `CSR-WP6-IR-001`  
**Regulatory Basis:** GDPR Articles 33 & 34 (72-Hour Supervisory Authority Notification & Data Subject Communication)  
**Applies To:** CSR Unlearning Engine, Audit Probe, Ed25519 Signing Keys, and TOFU/Training Data Stores

---

## 1. Severity Classification Matrix

| Severity | Definition & Examples | Target Containment | Escalation Path |
|---|---|---|---|
| **SEV-1 (Critical)** | Compromise of Ed25519 private signing key; unauthorized disclosure of unforgotten PII/forget-set records; broken SHA-256/Ed25519 chain in `csr_audit_ledger.jsonl`; post-unlearning MIA $\text{AUC} > 0.70$ on certified-erased records. | **< 1 hour** | Incident Commander + DPO + Security Engineering Lead |
| **SEV-2 (High)** | TrustBoundaryProxy PR1 isolation violation (`holdout10` accessed by engine role); DP budget overrun ($\epsilon_{\text{spent}} > \epsilon_{\text{target}}$); missed GDPR Art. 17 30-day SLA. | **< 4 hours** | Security Engineering Lead + DPO |
| **SEV-3 (Medium)** | Single-seed NFR4 utility regression ($< 0.90$) blocking certificate issuance; non-critical checkpoint storage failure with intact ledger. | **< 24 hours** | On-Call ML Engineer |

---

## 2. Phase-by-Phase Response Procedure

### Phase 1: Detection & Triage (0–2 Hours)
1. **Freeze Active Jobs:** Pause scheduled unlearning sweeps and halt new certificate issuance in `DataSubjectRightsHandler`.
2. **Verify Cryptographic Ledger Integrity:**
   ```bash
   python -c "from src.audit_logger import CryptographicAuditLogger; print(CryptographicAuditLogger('results/csr_sweep/csr_audit_ledger.jsonl').verify_chain())"

## 3. Key Rotation & SEV-1 Closure Log

| Incident / Action ID | Timestamp (UTC) | Trigger | Remediation & Rotation Summary | Status |
|---|---|---|---|---|
| `SEV-1-KEY-ROT-001` | `2026-12-18T00:00:00Z` | Private `.ed25519.pem` files and fallback HMAC key found in repo/notebook (`PR3`) | Purged committed private PEMs via `git filter-repo`, enforced `.gitignore` (`!*.pub.pem`), removed hardcoded fallback key in `pilot_audit.ipynb`, generated new Ed25519 keypair (`data/secrets/` local + `*.pub.pem` public key), and verified hash-chain integrity. | **Closed** |