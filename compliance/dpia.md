# Data Protection Impact Assessment (DPIA) — Verifiable Differentially Private LLM Unlearning System

**Document ID:** `CSR-WP6-DPIA-001`  
**Regulatory Basis:** EU/UK GDPR Article 35, Article 17 (Right to Erasure), Article 25 (Data Protection by Design and by Default), Article 32 (Security of Processing)  
**System Version:** CSR Release (LoRA + DP2U + HAMIATCM + Ed25519 Ledger)

---

## 1. Systematic Description of Processing & Purpose

### 1.1 Processing Scope
The system fine-tunes causal language models using Parameter-Efficient Fine-Tuning (LoRA, $r=8, \alpha=16$) on structured question-answer corpora (evaluated on the TOFU benchmark splits: `forget10`, `retain90`, `holdout10`) and executes **Differentially Private Machine Unlearning (DP2U)** upon verified data-subject erasure requests.

### 1.2 Architecture & Role Separation
* **Unlearning Engine (`TrustBoundaryProxy("engine")`):** Executes DP2U ($\epsilon \in \{1.0, 2.0, 4.0\}, \delta = 10^{-5}$, 3 epochs) with Opacus Rényi Differential Privacy (RDP) accounting on `forget10` and `retain90`.
* **Independent Audit Verifier (`TrustBoundaryProxy("verifier")`):** Evaluates post-unlearning models against `holdout10` using 5-query synonym-paraphrased Membership Inference Attacks (HAMIATCM) and LiRA-calibrated log-probability ratios with author-clustered bootstrap confidence intervals ($B = 1{,}000$).
* **Cryptographic Attestation Layer:** Records all unlearning executions, boundary checks, and GDPR rights dispositions in an append-only SHA-256 hash-chained ledger signed with **Ed25519** asymmetric keys (`src/audit_logger.py`) and issues verifiable **Ed25519** erasure certificates (`src/cert_signer.py`).

---

## 2. Necessity and Proportionality Assessment

| Principle (GDPR Art. 5) | Control Implemented | Verification Mechanism |
|---|---|---|
| **Purpose Limitation** | Model adaptation restricted strictly to authorized QA corpora; forget sets are isolated immediately upon Art. 17 intake. | `TrustBoundaryProxy` PR1 isolation checks logged per run. |
| **Data Minimization** | Only LoRA adapter parameters ($r=8$) are updated and checkpointed; raw forget records are purged post-unlearning. | Parameter diff inspection & checkpoint policy. |
| **Storage Limitation** | Forget-set training caches are ephemeral and wiped once Ed25519 erasure attestation passes PR2/NFR4 gates. | `DataSubjectRightsHandler.handle_erasure_request` audit events. |
| **Integrity & Confidentiality** | Gradient clipping, Gaussian noise injection ($\epsilon \le 4.0, \delta = 10^{-5}$), and Ed25519-signed tamper-evident logs. | `CryptographicAuditLogger.verify_chain()` + `verify_certificate()`. |

---

## 3. Risk Identification & Technical Mitigations

| Risk ID | Threat Scenario | Likelihood (Pre) | Severity | Technical & Organizational Mitigation | Residual Risk |
|---|---|---|---|---|---|
| **R-01** | **Membership Inference Attack (MIA)** on forgotten records via surface or paraphrased prompts | High | High | DP2U ($\epsilon \in \{1.0, 2.0, 4.0\}, \delta=10^{-5}$) + multi-epoch retain stabilization; gated by **PR2** ($\text{AUC} \in [0.40, 0.60]$ across 5 HAMIATCM synonym paraphrases). | Low |
| **R-02** | **Under-unlearning** (single-epoch DP noise masking loss without removing memorization) | Medium | High | Increased DP2U schedule to **3 epochs** (`dp2u_epochs=3`) with mandatory post-unlearning HAMIATCM + LiRA verification before certificate issuance. | Low |
| **R-03** | **Catastrophic Utility Degradation** rendering production model unusable | Medium | Medium | Retain-90 joint objective gated by **NFR4** ($\ge 0.90$ Token-F1 and ROUGE-L retention + TOFU Truth Ratio checks). | Low |
| **R-04** | **Verifier-Engine Collusion / Leakage** (holdout set contamination during unlearning) | Low | High | Strict role isolation via `TrustBoundaryProxy`; engine never receives `holdout10` splits. | Low |
| **R-05** | **Audit Log or Certificate Forgery** | Low | High | Migration to **Ed25519** digital signatures + SHA-256 hash chaining (`prev_hash` $\rightarrow$ `entry_hash`). | Negligible |

---

## 4. Data Subject Rights Integration (WP6)

All Chapter III rights (`src/rights_handlers.py`) enforce the statutory 30-day response SLA (GDPR Art. 12(3)):
* **Art. 15 (Access) & Art. 20 (Portability):** Structured JSON export of subject records and processing status.
* **Art. 16 (Rectification):** Queues stale records for DP2U erasure prior to re-ingesting corrected entries.
* **Art. 17 (Erasure / RTBF):** Executes DP2U, verifies $\text{PR2}$ and $\text{NFR4}$ gates, and issues an Ed25519 certificate (withholding attestation if gates fail or if an Art. 17(3) legal hold applies).
* **Art. 18 (Restriction):** Freezes subject records against training/unlearning pipelines until lifted.

---

## 5. Sign-Off & Review Schedule

* **Trigger for Re-Assessment:** Any change to base model family, DP budget ($\epsilon > 4.0$ or $\delta > 10^{-5}$), or cryptographic signature primitives.
* **Review Cadence:** Semi-annual or immediately following any incident handled under `compliance/breach_runbook.md`.