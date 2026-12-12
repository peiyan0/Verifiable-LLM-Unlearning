# MAC5043 — Assignment 2
## Tools, Technologies, Execution Roadmap and Compliance Verification Plan for the Verifiable LLM Unlearning Pipeline

---

| | |
|---|---|
| **Student** | [Your Name] |
| **Student ID** | [Your ID] |
| **Course** | MAC5043 Data Management and Privacy Engineering (September 2026) |
| **Domain** | Privacy-Preserving Machine Learning / LLM Data Governance |
| **Word count (body, excluding title page, tables, captions, references, appendices)** | ≈ 2,100 *(prose expanded in this revision; verify final count before `.docx` export)* |
| **Repository** | https://github.com/peiyan0/Verifiable-LLM-Unlearning |
| **Commit hash** | a470bee4e0d5197173bdd78e05abb0a568bc8aca |
| **GenAI declaration** | Generative AI (Antigravity / Gemini) used for brainstorming and language polishing; declared in Appendix 6 and the repository README. All code reviewed and explainable by the author. |

---

## Abstract

This plan specifies how the Verifiable LLM Unlearning pipeline from Assignment 1 will be built, evaluated, and verified for legal compliance. The system combines DP2Unlearning (certified (ε, δ)-DP forgetting) with an independent adversarial audit layer (HAMIATCM-adapted MIA probe) across four trust boundaries, evaluated on a custom 10/180/10 author split of the TOFU benchmark [6] using `microsoft/phi-1_5` with LoRA adapters on a Google Colab T4 GPU. A clean pilot run (26 November 2026) confirmed end-to-end execution: the positive control achieved MIA AUC = 0.7586, Gradient Ascent erased the forget signal within the equivalence band (AUC = 0.4138, |0.4138 − 0.5| = 0.0862 ≤ 0.10), and DP2Unlearning at ε = 4.0 (1 epoch, retain-only) left memorisation intact (AUC = 0.7595), triggering a refused compliance certificate. The Case Study roadmap (Weeks 9–13) schedules a 6-seed ε-sweep, an exact-retrain fallback (E6), a planned reference-calibrated MIA probe, and 200+ sample utility evaluation. Compliance is verified against GDPR Arts. 3, 5, 6, 17, 25, 32, 35 [1] and Malaysia's PDPA 2010 (ss. 6–12, 38, 45, 129) and PDPA (Amendment) Act 2024 [2].

---

## 1. Introduction and Change Log

### 1.1 Recap from Assignment 1

Assignment 1 proposed a verifiable machine-unlearning data-management pipeline addressing Gap G1 (the absence of independent verification of approximate unlearning). The architecture partitions the TOFU benchmark [6] into retain, forget, and non-member reference sets (trust boundary 2), applies DP2Unlearning [5] and Gradient Ascent as the primary mechanism and heuristic comparator (trust boundary 3), and runs an independent adversarial audit (HAMIATCM-adapted MIA probe) in an isolated verification layer (trust boundary 4). A cryptographic audit ledger (HMAC-SHA-256 hash chain) records all events and signs the binary compliance certificate (Pass/Fail). In Assignment 1, initial success criteria were MIA AUC ≤ 0.55 (PR2) and retain-set F1 ≥ 90% of reference F1 (PR3); these were refined in Assignment 2 (see C6 below) to a two-sided equivalence margin `|AUC - 0.5| <= 0.10` for PR2 and `NFR4` for utility retention.

### 1.2 Change Log

| # | Change | Reason | Impact |
|---|---|---|---|
| C1 | MIA scoring function corrected: `sequence_logprob` (log-prob, higher = more member-like) replaces the originally negated score | Pilot run revealed inverted AUC polarity (0.3008 instead of ≥ 0.75); see `src/audit_probe.py:evaluate_audit_metrics` | Positive control now reads 0.7586; all three audit files, CIs, and TPR@1%FPR are now consistent; no objectives changed |
| C2 | PDPA s.38 citation corrected from earlier draft (s.6) to s.38 | Legal review (`src/legal_refs.py`) | Compliance section updated; no design change |
| C3 | Pilot fine-tune balanced: `retain[:len(forget)] + forget` replaces `retain + forget` | Forget set was diluted 9:1 at 900 steps, preventing memorisation needed for a valid positive control | Positive control now robustly above 0.75 |
| C4 | Opacus accounting call corrected: `privacy_engine.get_epsilon(delta)` replaces `opt_dp.privacy_engine.get_epsilon(delta)` | `opt_dp` does not expose `privacy_engine`; call raised `AttributeError` | `epsilon_accounted` = 3.8927 and `sigma_noise_multiplier` = 0.5475 now recorded in `dp2u_audit.json` |
| C5 | Utility metric changed from exact-match (EM) to token-F1 ratio | EM returned 0.0 for both unlearned and reference models on a generative model; token-F1 is a valid, graded substitute (`NFR4` uses F1-ratio ≥ 0.90) | `f1_ratio` = 0.9868 (`utility_eval.json`), `passed: true` |
| C6 | PR2 redefined from `AUC <= 0.55` to two-sided equivalence `\|AUC - 0.5\| <= 0.10`; utility moved to `NFR4`; `PR3–PR6` added | One-sided `<= 0.55` allowed over-unlearning (e.g. GA 0.4138) to pass; `±0.05` is underpowered for n=200 (SE ≈ 0.029); `±0.10` is powerable across 6 seeds | GA (0.4138) passes `±0.10`; PR3–PR6 cover encryption, retention, rights, breach |
| C7 | Exact-retraining fallback (`E6`) added to erasure workflow | Refusing to retrain when DP2U fails PR2 would breach GDPR Art. 17 one-month deadline [1] | E6 scheduled in WBS/Experiment Matrix; satisfies Art. 17 |
| C8 | Dataset split relabelled from `forget10` to custom `10/180/10` author split | Standard TOFU `forget10` is 20 authors / 400 QA; pilot uses 10/180/10 (200/3,600/200 QA) | Consistent counts across Section 3.3, Figure 4.1, and Section 5.3 |
| C9 | MIA matrix criteria neutralised; Base LLM matrix (`microsoft/phi-1_5`) added | Avoids self-referential criteria; justifies model choice | Balanced tool selection in Section 3.1 |

Building on the Assignment 1 architecture and the pilot-run adjustments logged above, Section 2 formalises these design goals into testable functional, non-functional, and privacy requirements.

---

## 2. Requirements

All requirements are traced to the design in Assignment 1 (Section 4). Each has a verifiable acceptance test.

*Table 2.1: Functional, non-functional, and privacy requirements with verifiable acceptance tests.*

| ID | Type | Requirement | Acceptance Test |
|---|---|---|---|
| FR1 | Functional | Ingest TOFU-format text and partition by author (record-hash disjointness) into retain, forget, and non-member reference sets. The reference set is withheld from the Unlearning Engine. | `assert pr1_isolation["overlap"] == 0 and pr1_isolation["pr1_pass"] is True`; deny log non-empty. |
| FR2 | Functional | Process statutory erasure requests by isolating target records in D_forget and triggering the unlearning workflow (with E6 exact-retrain fallback). | `assert audit_ledger["integrity_verified"] is True` and `FINE_TUNE_COMPLETE`, `UNLEARN_GA`, `UNLEARN_DP2U` events are logged. |
| FR3 | Functional | Execute DP2Unlearning (primary, (ε, δ)-DP guarantee) and Gradient Ascent (comparator). | `assert ga_record["method"] == "Gradient_Ascent"` and `dp2u_record["backend"] == "opacus-dp-sgd"`. |
| FR4 | Functional | Run an independent MIA probe (HAMIATCM-adapted, plus planned LiRA-style probe in Case Study) and output AUC + author-clustered bootstrap CIs. | `assert "MIA_AUC" in ft_audit and len(ft_audit["author_clustered_ci"]) == 2` (1,000 bootstrap replicates). |
| FR5 | Functional | Run a utility regression suite on D_retain (200+ records in Case Study) and report token-F1 ratio post-unlearning. | `assert utility_eval["f1_ratio"] is not None and utility_eval["n_samples"] >= 200` (Case Study; pilot used n=20). |
| NFR1 | Non-functional | Unlearning wall-clock time ≤ 50% of exact-retraining time (~20 min per E6). | `assert unlearn_wall_clock_s <= 0.5 * retrain_wall_clock_s` (pilot: GA 99.6 s, DP2U 109.9 s vs ~1,200 s retrain). |
| NFR2 | Non-functional | Record the (ε, δ)-DP accounting per run. | `assert dp2u_audit["epsilon_accounted"] is not None and dp2u_audit["accounting"] == "opacus RDP accountant (achieved epsilon)"`. |
| NFR3 | Non-functional | Append-only, hash-chained audit log; all events signed. | `assert verify_chain("audit_ledger.json") is True`; each entry contains `previous_hash` and `hash`. |
| NFR4 | Non-functional | Retain-set token-F1 ratio ≥ 0.90 (unlearned / reference). | `assert utility_eval["f1_ratio"] >= 0.90`. |
| PR1 | Privacy | Record the inherited (ε, δ) DP bound. Group privacy for 20-record author groups weakens the author-level bound to ≈ 20ε; formal bound is supporting evidence only. | `assert dp2u_record["epsilon_accounted"] is not None and dp2u_record["delta"] == 1e-5` + caveat in certificate. |
| PR2 | Privacy | Post-unlearning MIA indistinguishability: `\|AUC - 0.5\| <= 0.10` (with 95% CI within bounds when pooled across 6 seeds in Case Study) on forgotten records, after positive control achieves `AUC >= 0.75`. | `assert ft_audit["MIA_AUC"] >= 0.75` and `assert abs(unlearned_audit["MIA_AUC"] - 0.5) <= 0.10` (pilot: GA = 0.4138 passes; DP2U = 0.7595 fails; Case Study tunes DP2U or triggers E6). |
| PR3 | Privacy | Encryption at rest & key management: no secrets in repo; AES-256-GCM at rest (`cryptography`) and Ed25519 key rotation **(planned, WP6)**. | `test_no_secrets_committed` **(planned, WP6)** passes; `.gitignore` excludes `*.env` and key files. |
| PR4 | Privacy | Retention: pre-unlearning checkpoint and intermediate checkpoints deleted upon audit Pass or after E6 completes; raw data deleted within 30 days of project end. | `assert ModelCheckpoint.status == "Shredded"` **(planned, WP6)** after audit Pass or E6. |
| PR5 | Privacy | Data-subject rights: access, rectification, and portability function-level handlers **(planned, WP6)**. | `test_subject_rights_cycle` **(planned, WP6)** returns/updates/exports all records for a test subject. |
| PR6 | Privacy | Breach response: documented runbook and 72-h JPDP notification workflow **(planned, WP6)**. | Tabletop exercise + `compliance/breach_runbook.md` inspection **(planned, WP6)** before live deployment. |

With the requirements and acceptance tests established in Section 2, Section 3 evaluates and selects the concrete software stack and dataset splits required to satisfy them.

---

## 3. Tools, Technologies and Datasets

### 3.1 Weighted Tool Selection Matrices

*Table 3.1: Differential Privacy / Unlearning Framework selection matrix (Requirements: PR1, FR3).*

| Criterion | Weight | **Opacus 1.6.0** | TensorFlow Privacy 0.9 | FastDP 2.0 |
|---|---|---|---|---|
| Fit to requirement (DP-SGD on LoRA adapters, retain-only) | 30% | **5** | 3 | 4 |
| PyTorch native integration | 25% | **5** | 2 | 5 |
| RDP accountant accuracy | 20% | **5** | 4 | 4 |
| Documentation and community | 10% | **4** | 4 | 3 |
| Licence (open source, permissive) | 10% | **5** (MIT) | 5 (Apache-2) | 5 (Apache-2) |
| Learning curve (< 1 week) | 5% | **4** | 2 | 3 |
| **Weighted score** | **100%** | **4.85** | **3.20** | **4.20** |

*Opacus 1.6.0 selected.* TensorFlow Privacy was rejected because the model is PyTorch-only. (IBM `diffprivlib` was excluded prior to scoring because it targets classical tabular ML rather than neural-network DP-SGD.)

*Table 3.2: PEFT / Adapter Framework selection matrix (Requirements: FR3, NFR1).*

| Criterion | Weight | **PEFT (Hugging Face) 0.17.1** | LLM-Adapters | AdaLoRA |
|---|---|---|---|---|
| LoRA support for Phi-1.5 | 30% | **5** | 4 | 4 |
| Opacus compatibility (`requires_grad` on adapter params only) | 25% | **5** | 2 | 3 |
| Active maintenance | 15% | **5** | 2 | 3 |
| Licence | 15% | **5** (Apache-2) | 5 | 5 |
| Learning curve | 15% | **4** | 3 | 3 |
| **Weighted score** | **100%** | **4.85** | **3.20** | **3.60** |

*PEFT 0.17.1 selected.*

*Table 3.3: MIA Audit / Membership Inference selection matrix using neutral criteria (Requirements: FR4, PR2).*

| Criterion | Weight | **Custom `audit_probe.py` (scikit-learn 1.9.1)** | ML Privacy Meter | LiRA (Carlini et al.) |
|---|---|---|---|---|
| Low-FPR sensitivity & calibration | 30% | 3 | 3 | **5** |
| Fit to TB4 (black-box, no shadow-model training overhead) | 30% | **5** | 3 | 2 |
| Author-clustered bootstrap CI support | 15% | **5** | 2 | 2 |
| Licence (open source) | 15% | **5** (MIT) | 5 | 5 |
| Colab T4 compatibility (< 16 GB VRAM) | 10% | **5** | 3 | 2 |
| **Weighted score** | **100%** | **4.40** | **3.15** | **3.35** |

*Custom `src/audit_probe.py` selected* for its TB4 fit and Colab T4 feasibility; because a single shadow-free probe has lower low-FPR sensitivity than LiRA, a **second reference-calibrated / LiRA-style probe is planned for the Case Study**.

*Table 3.4: Base LLM selection matrix (Requirements: FR3, NFR1).*

| Criterion | Weight | **Phi-1.5 (`microsoft/phi-1_5`)** | Llama-3.2-1B | GPT-2-XL (1.5B) |
|---|---|---|---|---|
| Colab T4 16 GB VRAM fit (4-bit NF4 + LoRA + Opacus) | 35% | **5** | 4 | 4 |
| QA memorisation & unlearning benchmark compatibility | 25% | **5** | 4 | 3 |
| Permissive licence (no gating) | 20% | **5** (MIT) | 3 (Llama) | 5 (MIT) |
| Transformers / PEFT ecosystem support | 20% | **5** | 5 | 4 |
| **Weighted score** | **100%** | **5.00** | **4.00** | **3.95** |

*`microsoft/phi-1_5` (MIT licence, Hugging Face Hub) selected.*

### 3.2 Final Tool Stack

*Table 3.5: Pinned tool stack aligned with `impl/requirements.txt`.*

| Component | Tool | Version | Licence | Role |
|---|---|---|---|---|
| Language | Python | 3.11.x (Colab T4 runtime; exact patch via `python --version`) | PSF | All scripts |
| Deep learning | PyTorch | 2.7.1 | BSD-3 | Model training, unlearning |
| LLM / Tokeniser | Transformers (Hugging Face) | 4.56.0 | Apache-2.0 | Load `microsoft/phi-1_5`, generate, tokenise |
| Adapters | PEFT | 0.17.1 | Apache-2.0 | LoRA (r=8, α=16) on q/k/v/o projections |
| Differential privacy | Opacus | 1.6.0 | MIT | DP-SGD for DP2Unlearning; RDP accountant |
| Accelerated loading | accelerate | 1.10.0 | Apache-2.0 | Device mapping, mixed precision |
| Quantisation | bitsandbytes | 0.46.1 | MIT | 4-bit NF4 on GPU, BF16 CPU fallback |
| Tensor ops | einops | Unpinned in `requirements.txt` *(to be pinned via `pip freeze`)* | MIT | Reshape utilities |
| Data loading | datasets (Hugging Face) | 3.6.0 | Apache-2.0 | TOFU JSONL loading |
| Numerical / statistics | numpy | 2.3.1 | BSD-3 | Array ops, bootstrap |
| Audit / AUC | scikit-learn | 1.9.1 | BSD-3 | `roc_auc_score`, CI |
| Significance tests | scipy | 1.16.1 | BSD-3 | Wilcoxon signed-rank (Case Study) |
| Cryptography **(planned, WP6)** | `cryptography` | To be pinned | Apache-2.0 / BSD | AES-256-GCM at rest + Ed25519 signatures |
| Schema validation **(planned, WP6)** | `pydantic` | To be pinned | MIT | Ingestion schema & rights-handler validation |
| Reproducibility | Git + GitHub | — | — | Version control, public repository |
| Notebooks | Jupyter / Colab | — | BSD-3 / Google | Proof-of-setup notebook |

### 3.3 Dataset Profile

*Table 3.6: Dataset profile and custom 10/180/10 author split.*

| Attribute | Value |
|---|---|
| **Dataset** | TOFU (Task of Fictitious Unlearning) [26] |
| **Source** | `locuslab/TOFU` on Hugging Face Hub |
| **Licence** | MIT |
| **Size** | 200 fictitious authors × 20 QA pairs = 4,000 total QA records |
| **Splits used** | **Custom 10/180/10 author split:** forget (200 QA, 10 authors), retain (3,600 QA, 180 authors), holdout (200 QA, 10 non-member authors) |
| **Direct identifiers** | None (all authors are fictitious synthetic personas) |
| **Quasi-identifiers** | Synthetic birth year, institution, nationality in free text; cannot be removed as features; flagged in schema; would be suppressed pre-ingestion in live deployment |
| **Sensitive attributes** | None (synthetic research data) |
| **Real personal data?** | No. All data is machine-generated. |
| **Provenance** | `data/synthetic_fixture_*.json` files are schema fixtures for unit tests only; documented in `data/README.md` |

Having selected the pinned tool stack and custom TOFU splits in Section 3, Section 4 maps these components onto the Google Colab T4 deployment topology and trust boundaries.

---

## 4. Implementation Architecture

### 4.1 Deployment View

The system runs within a single **Google Colab T4 runtime** (16 GB VRAM, CUDA 12.6), with persistent checkpoints, `results/*.json`, and `audit_ledger.json` stored on **Google Drive / local workspace** and synced to GitHub. Figure 4.1 shows the deployment topology, process boundaries, network flows (Hugging Face Hub download), and key storage.

```mermaid
flowchart TD
    classDef tb1 fill:#dae8fc,stroke:#6c8ebf,stroke-width:1.5px,color:#000000
    classDef tb2 fill:#d5e8d4,stroke:#82b366,stroke-width:1.5px,color:#000000
    classDef tb3 fill:#e1d5e7,stroke:#9673a6,stroke-width:1.5px,color:#000000
    classDef tb4 fill:#fff2cc,stroke:#d6b656,stroke-width:1.5px,color:#000000
    classDef innerNode fill:#ffffff,stroke:#999999,stroke-width:1px,color:#000000

    HF["<b>External: Hugging Face Hub</b><br/>HTTPS Download: Phi-1.5 & TOFU"]:::innerNode

    subgraph COLAB["<b>Google Colab T4 Runtime (16 GB VRAM)</b>"]
        subgraph TB1["<b>TB1: Data Controller Zone</b>"]
            Controller["<b>Controller / Notebook Driver</b><br/>DATA_A2.ipynb & run_pilot_audit.py"]:::innerNode
        end

        subgraph TB2["<b>TB2: Local / Drive Persistence</b>"]
            D1["<b>D1: Corpus Store</b><br/>Retain (3,600), Forget (200), Holdout (200)"]:::innerNode
            D2["<b>D2: Model Weights</b><br/>Phi-1.5 Base + LoRA Checkpoints"]:::innerNode
            D3["<b>D3: Audit Ledger</b><br/>audit_ledger.json (Hash Chain)"]:::innerNode
            D4["<b>D4: Results & Certs</b><br/>results/*.json & pilot_certificate.json"]:::innerNode
        end

        subgraph TB3["<b>TB3: Unlearning Engine Process</b><br/><i>TrustBoundaryProxy blocks D1 Holdout</i>"]
            Engine["<b>Unlearning Algorithms</b><br/>• Heuristic Comparator: Gradient Ascent<br/>• Certified: DP2Unlearning (ε, δ)<br/>• Fallback: E6 Exact Retrain"]:::innerNode
        end

        subgraph TB4["<b>TB4: Independent Verifier Process</b><br/><i>Black-box access only; secret probe seeds</i>"]
            Verifier["<b>Adversarial & Utility Auditor</b><br/>• MIA Probes (HAMIATCM + planned LiRA)<br/>• Retain Utility (200+ records in Case Study)<br/>• Certificate Signer (RAM Key / planned Ed25519)"]:::innerNode
        end
    end

    HF -- "HTTPS (Model & Dataset)" --> TB2
    TB1 -- "Erasure Request" --> TB2
    TB2 -- "D_retain, D_forget + θ" --> TB3
    TB2 -- "D_holdout" --> TB4
    TB3 -- "Unlearned Checkpoint (θ*)" --> TB4
    TB4 -. "Signed Cert & Metrics" .-> TB2
    TB4 -. "Pass / Fail Outcome" .-> TB1

    class TB1 tb1
    class TB2 tb2
    class TB3 tb3
    class TB4 tb4
```
*Figure 4.1: Deployment architecture on Google Colab T4 showing runtime processes, storage, network flows, and trust boundaries.*

**Isolation limitation:** In this Colab T4 prototype, all four trust boundaries execute within a single VM, filesystem, and Python process; isolation is enforced logically via `TrustBoundaryProxy` rather than OS-level sandboxing. True process/container isolation with separate filesystem permissions is planned for production deployment.

**Key management and rotation:** In the pilot implementation, the HMAC-SHA-256 signing key is generated per session in RAM via `os.urandom(32)` and discarded on exit. While this prevents secret leakage, it prevents post-session third-party verification and creates a shared-key symmetry between signer and verifier. For the Case Study / production target (**planned, WP6**), signing will migrate to **Ed25519 asymmetric signatures** (public key committed to GitHub; private key stored in Colab Secrets / KMS) with **head-hash anchoring in git commits** and **scheduled 90-day key rotation** (or immediate rotation on suspected compromise).

### 4.2 Component-to-Tool Mapping

| Design Component | Tool & Version | Configuration | Requirements Satisfied |
|---|---|---|---|
| Data ingestion and partition | `datasets` 3.6.0 + `src/tofu_data.py` | Author-clustered blocks of 20 records; record-hash disjointness verified | FR1, PR1 |
| Trust-boundary proxy (partition isolation) | `src/trust_boundary_proxy.py` | SecurityError raised if engine requests holdout set; deny log written | FR1, PR1, NFR3 |
| LoRA adapter attachment | PEFT 0.17.1 | r=8, α=16, dropout=0.05, target_modules=[q_proj, k_proj, v_proj, o_proj] | FR3, NFR1 |
| Fine-tuning (positive control) | PyTorch 2.7.1 + AdamW | lr=2e-4, 3 epochs, balanced forget/retain pilot set | FR3 (positive control validation) |
| Gradient Ascent unlearning | `src/unlearning_engine.py::run_gradient_ascent` | lr=5e-5, 1 epoch, 100 steps, retain_weight=0.5 | FR3 |
| DP2Unlearning | `src/unlearning_engine.py::run_dp2unlearning` + Opacus 1.6.0 | ε=4.0, δ=1e-5, max_grad_norm=1.0, σ=0.5475, 174 steps, 1 epoch | FR3, PR1, NFR2 |
| MIA audit probe | `src/audit_probe.py` + scikit-learn 1.9.1 | Answer-only log-prob score (prompt masked −100); 1,000-replicate author-clustered bootstrap | FR4, PR2 |
| Utility evaluation | `src/utility_metrics.py` | Token-F1 ratio over 200+ retain records in Case Study (pilot: 20 records); pass ≥ 0.90 | FR5, NFR4 |
| Exact retrain fallback (E6) | `src/unlearning_engine.py` | Full retrain on D_retain (180 authors) if DP2U fails PR2 | FR2, PR2 |
| Reference-calibrated MIA **(planned)** | `src/audit_probe.py` | LiRA-style reference-calibrated score using E6/reference checkpoints | FR4, PR2 |
| Audit ledger | `src/audit_logger.py` | HMAC-SHA-256 (Ed25519 **planned, WP6**); 11-event chain in pilot | NFR3, PR3 |
| Certificate signer | `src/cert_signer.py` | Signs only from real `results/*.json`; refuses if positive control AUC < 0.75 | FR4, NFR3 |
| Retention module | `src/retention.py` | Deletes pre-unlearning & intermediate checkpoints on Pass or E6 completion | PR4 |
| Rights handlers **(planned, WP6)** | `src/rights_handlers.py` + `pydantic` | Function-level access, rectification, and JSONL export handlers | PR5 |
| Compliance tests | `tests/compliance_verification_tests.py` | Asserts no fabricated metrics; fails suite (exit non-zero) if any file absent | FR4, NFR3 |
| Dataset profiler | `src/dataset_profiler.py` | Writes `data/synthetic_fixture_*.json` schema fixtures; provenance recorded | FR1 |

With the deployment architecture and component-to-tool mapping defined in Section 4, Section 5 organises their implementation and experimental evaluation into a five-week execution roadmap.

---

## 5. Execution Roadmap and Experiment Plan

### 5.1 Work-Breakdown Structure (WBS)

*Table 5.1: Work-breakdown structure (WBS) for Weeks 9–13.*

| WP | Task | Deliverable | Effort (h) | Depends on | Week | Milestone |
|---|---|---|---|---|---|---|
| WP1 | Environment setup and repo scaffold | `requirements.txt` (all pinned), `.gitignore`, CI baseline | 4 | — | 9 | M1 |
| WP1 | TOFU data loading, partition, hash verification | `src/tofu_data.py`, `pr1_isolation.json` | 3 | WP1 setup | 9 | M1 |
| WP2 | LoRA fine-tune (positive control) + MIA audit | `ft_audit.json`, ledger entry | 5 | WP1 | 9 | M2 |
| WP2 | Gradient Ascent + DP2U (Opacus) + utility + compliance suite | `ga_audit.json`, `dp2u_audit.json`, `utility_eval.json`, `pilot_certificate.json` | 13 | WP2 fine-tune | 9 | M2 |
| WP3 | Full ε-sweep (ε ∈ {1,2,4}) × 6 seeds × (GA + DP2U + **E6 exact retrain**) | `results/sweep_*.json` | 14 | M2 | 10–12 | M3 |
| WP3 | Statistical analysis (Wilcoxon, Cliff's δ, CIs, 200+ utility, LiRA-style probe) | Report tables (RQ1–RQ4) | 6 | WP3 sweep | 12 | M4 |
| WP4 | DPIA and compliance documentation | Section 6, Appendix 3 | 4 | M2 | 11 | — |
| WP6 | **Planned** security/compliance hardening (Ed25519, PR4–PR7, REST API, runbooks) | `compliance/*.md`, `tests/test_subject_rights.py` | 6 | M2 | 11–12 | — |
| WP5 | Case Study report write-up and submission | Final `.docx` + PDF | 16 | M4 | 12–13 | M5 |
| **Buffer** | Colab quota / T4 reconnection slip recovery | — | **8** | — | 12–13 | — |

### 5.2 Gantt Chart (Weeks 9–13)

```
Week         |  9  | 10  | 11  | 12  | 13  |
─────────────|─────|─────|─────|─────|─────|
WP1 Setup    |██   |     |     |     |     |
 M1 Env ready| *   |     |     |     |     |
WP2 Pilot    |████ |     |     |     |     |
 M2 Baseline |    *|     |     |     |     |
WP3 Sweep+E6 |     |████ |████ |████ |     |
 M3 Sweep done|    |     |     |    *|     |
WP4/WP6 Comp |     |     |████ |██   |     |
WP3 Analysis |     |     |     |████ |     |
 M4 Eval done|     |     |     |    *|     |
WP5 Report   |     |     |     |████ |████ |
 M5 Submit   |     |     |     |     |    *|
Buffer       |     |     |     | ░░  | ░░  |

Critical path: WP1 → WP2 → WP3 (sweep + E6) → WP3 (stats) → WP5 → M5
```

### 5.3 Experiment Matrix

| Run ID | Method | Dataset | ε | δ | Seeds | Metric | Est. time/run |
|---|---|---|---|---|---|---|---|
| E1 | Fine-tune (positive control) | TOFU custom 10/180/10 | — | — | 1 (pilot); 6 (sweep) | MIA AUC, TPR@1% | 20 min |
| E2 | Gradient Ascent | TOFU custom 10/180/10 | — | — | 6 | MIA AUC, F1-ratio, wall-clock | 2 min |
| E3 | DP2Unlearning | TOFU custom retain (180 authors) | 1.0 | 1e-5 | 6 | MIA AUC, F1-ratio, ε_accounted, wall-clock | 10 min |
| E4 | DP2Unlearning | TOFU custom retain (180 authors) | 2.0 | 1e-5 | 6 | As E3 | 8 min |
| E5 | DP2Unlearning | TOFU custom retain (180 authors) | 4.0 | 1e-5 | 6 | As E3 | 6 min |
| E6 | Exact retrain (C-DP baseline) | TOFU custom retain (180 authors) | — | — | 6 | MIA AUC, F1-ratio | 20 min |

**Total compute estimate (sweep, 6 seeds):** 6×20 + 6×2 + 6×(10+8+6) + 6×20 ≈ **400 min ≈ 6.7 GPU-h** (fits within four Colab T4 sessions of ~4 h each with reconnection overhead).

### 5.4 Definition of Done

| Milestone | Definition of Done |
|---|---|
| M1 (Env ready) | `python -m pytest impl/tests -q` → 16/16 passed; Colab runtime loads Phi-1.5 without OOM. |
| M2 (Baseline reproduced) | `ft_audit.json` AUC ≥ 0.75 (positive control); `ga_audit.json` and `dp2u_audit.json` present; `utility_eval.json` `f1_ratio` not null; ledger `integrity_verified = true`. **Achieved:** 26 Nov 2026, commit a470bee4e0d5197173bdd78e05abb0a568bc8aca. |
| M3 (Proposed method running) | Full sweep over ε ∈ {1,2,4} × 6 seeds completed; sweep JSONs in `results/`; no fabricated numbers. |
| M4 (Evaluation complete) | Wilcoxon tests and Cliff's δ computed for RQ1–RQ4; AUC and F1-ratio tables filled; at least one H₁ or H₀ verdict per RQ. |
| M5 (Report submitted) | `.docx` + PDF submitted on elearn; repository public with README; all appendices complete. |

While Section 5 schedules the technical execution, Section 6 verifies that every data flow, retention rule, and erasure fallback complies with GDPR and Malaysia's PDPA 2010.

---

## 6. Legal, Regulatory and Ethical Compliance Verification Plan

**Scope note:** Although TOFU [6] is fully synthetic and contains no real personal data, this verification is performed **as if the data were real**. The hypothetical deployment is an enterprise customer-support chatbot operated by a Malaysian controller that also serves EU-resident customers; **GDPR Art. 3(2)** [1] therefore triggers extraterritorial GDPR compliance alongside Malaysia's **PDPA 2010** [2].

### 6.1 Record of Processing Activities (ROPA)

To ground the compliance analysis in a concrete deployment rather than mixing synthetic and live data, this ROPA models a **hypothetical enterprise customer-support chatbot** fine-tuned on customer-support transcripts, with TOFU serving as the synthetic proxy benchmark.

*Table 6.1: Record of Processing Activities (ROPA) for the hypothetical enterprise chatbot deployment.*

| Field | Value |
|---|---|
| **Controller** | Enterprise Data Controller (simulated by the researcher for this study) |
| **Processors** | Google LLC (Google Colab T4 compute runtime); Hugging Face Hub (model/dataset hosting) |
| **DPO** | Required under PDPA (Amendment) Act 2024 (phased commencement TBC per JPDP as of Dec 2026); **planned** for live deployment (not appointed in this solo student project) |
| **Processing purpose** | Fine-tuning and verifiable unlearning of an enterprise customer-support LLM; GDPR Art. 6(1)(f) legitimate interests (service improvement) with Art. 89(1) safeguards for research/evaluation |
| **Data categories** | Live deployment: customer-support transcripts and biographical identifiers (personal data under GDPR Art. 4(1) and PDPA s. 4). Proxy study: synthetic TOFU QA records |
| **Data subjects** | Live deployment: enterprise customers; proxy study: 200 fictitious TOFU authors |
| **Recipients** | Internal ML engineering team (TB3) and independent audit team (TB4); no third-party sharing |
| **Retention** | Forget-set checkpoints deleted upon audit Pass; raw training corpus retained for project duration only and deleted within 30 days of project end |
| **Cross-border transfers** | Data processed on Google Colab (US); under GDPR, governed by Standard Contractual Clauses (Art. 46) [1]; under PDPA s. 129 [2], requires adequate protection / contractual safeguards |
| **Security measures** | Implemented: HMAC-SHA-256 audit ledger, `.gitignore` secret exclusion, TB4 isolation. **Planned (WP6):** AES-256 at rest, role-scoped ephemeral tokens, KMS key storage |

### 6.2 Lawful Basis

*Table 6.2: Lawful basis and research safeguards under GDPR and PDPA 2010.*

| Framework | Basis / Safeguard | Provision | Notes |
|---|---|---|---|
| GDPR | Lawful basis: Legitimate interests | Art. 6(1)(f) | Service improvement and verifiable erasure outweigh minimal subject risk |
| GDPR | Research safeguards (not a standalone basis) | Art. 89(1) | Technical/organisational safeguards: pseudonymisation, data minimisation, independent TB4 audit |
| GDPR Art. 9 | Special-category data | Art. 9(2)(j) | Not applicable to synthetic TOFU; in live deployment with health/biometric text, requires Art. 9(2)(j) backed by EU/Member-State law |
| PDPA 2010 | Consent / Research | s. 6(1) (general), s. 38 (withdrawal), s. 45 (research exemption) | Consent obtained at collection; withdrawal under s. 38 triggers erasure. Research/statistical exemption (s. 45) applies only where statutory conditions (no harm, no disclosure) are met [2] |

### 6.3 Principle-by-Principle Mapping

*Table 6.3: Principle-by-principle mapping across PDPA 2010 (ss. 6–12), PDPA (Amendment) Act 2024, and GDPR Art. 5.*

| Principle | PDPA Provision | GDPR Art. 5 | Design Control | Requirement | Verification Evidence |
|---|---|---|---|---|---|
| General (Lawfulness) | s. 6 | Art. 5(1)(a) | ROPA; consent/erasure workflow; audit ledger | FR2 | ROPA document; `audit_ledger.json` GENESIS_BLOCK timestamp |
| Notice and Choice | s. 7 | Art. 5(1)(a) transparency | Privacy notice template in `compliance/` **(planned, WP6)**; erasure request queue | FR2 | Inspection: notice template present (planned) |
| Disclosure | s. 8 | Art. 5(1)(b) purpose limitation | Holdout withheld from TB3; no third-party transfer | FR1 | `pr1_isolation.json` deny_log |
| Security | s. 9 | Art. 5(1)(f); Art. 32 | HMAC-signed ledger; `.gitignore` secret exclusion; AES-256 at rest & scoped tokens **(planned, WP6)** | NFR3, PR4 | `.gitignore` audit; `cert_signer.py` verification |
| Retention | s. 10 | Art. 5(1)(e) storage limitation | Forget-set checkpoints deleted on audit Pass; raw data 30-day TTL | FR2, PR5 | `src/retention.py`; `ModelCheckpoint.status = Shredded` |
| Data Integrity | s. 11 | Art. 5(1)(d) accuracy | TOFU is synthetic; Pydantic schema validation at ingestion **(planned, WP6)** | FR1 | `src/tofu_data.py` schema checks |
| Access | s. 12 | Arts. 15–20 (data-subject rights) | Access/rectification/erasure handlers **(planned REST API, WP6)**; DP bound limits residual influence | FR2, PR6 | See Section 6.5 |
| **PDPA 2024 amendments** *(phased commencement TBC per JPDP)* | | | | | |
| Breach notification | PDPA (Amendment) Act 2024 | GDPR Art. 33 | Breach-response runbook (`compliance/breach_runbook.md`, **planned, WP6**); 72-h JPDP target | NFR3, PR7 | Runbook document; tabletop exercise (planned) |
| DPO appointment | PDPA (Amendment) Act 2024 | GDPR Art. 37 | DPO role **planned** for live deployment (not appointed in solo student project) | — | ROPA sign-off (planned) |
| Data portability | PDPA (Amendment) Act 2024 | GDPR Art. 20 | Portability handler exports subject's records as JSONL **(planned, WP6)** | FR2, PR6 | API endpoint test (planned) |
| Processor obligations | PDPA (Amendment) Act 2024 | GDPR Art. 28 | Colab/Google DPA note (`compliance/processor_dpa_note.md`, **planned, WP6**) | — | DPA reference (planned) |
| Cross-border transfer | PDPA s. 129 (2024 s. 129A TBC) | GDPR Art. 46 | Google LLC (US) governed by SCCs / adequate safeguards; noted in ROPA | — | ROPA transfer section |

### 6.4 Data Protection Impact Assessment (DPIA)

**Screening (GDPR Art. 35 criteria):**

*Table 6.4: GDPR Art. 35 DPIA screening criteria.*

| Criterion | Present? | Reason |
|---|---|---|
| Systematic profiling with significant effects | No | Research study; no automated decision-making affecting data subjects |
| Processing sensitive/special-category data at scale | No (synthetic); Yes in live deployment | TOFU is synthetic; a live enterprise LLM handling health data would trigger Art. 9 |
| Public monitoring at large scale | No | Closed academic study |
| Novel technology with high risk | **Yes** | Verifiable machine unlearning is a novel PET applied to LLMs; risk to data subjects if erasure fails |
| Prevents access to services | No | — |

**Necessity and Proportionality:** Processing customer-support text (or TOFU proxy records) is necessary to evaluate whether approximate unlearning can replace costly full retraining. Data minimisation is enforced by loading only the required author partitions, withholding the holdout set from TB3, and deleting forget-set checkpoints upon audit Pass.

**Scoring Scale:** Likelihood (1 = Rare, 5 = Almost Certain) × Severity (1 = Negligible, 5 = Critical).

*Table 6.5: DPIA risk assessment and mitigations.*

| Risk | Likelihood (1–5) | Severity (1–5) | Mitigation | Residual Risk |
|---|---|---|---|---|
| Erasure failure — forgotten records remain detectable by MIA | 3 | 4 | PR2 audit with positive control validation; **exact retrain fallback (E6)** if PR2 fails | Medium — DP2U at ε=4, 1 epoch fails; tuning + E6 fallback in Case Study |
| Utility collapse — retain-set performance degraded beyond tolerance | 2 | 3 | NFR4 token-F1 ratio ≥ 0.90; monitored in every run | Low — pilot f1_ratio = 0.9868 |
| Audit gaming — engine overfits to audit signal | 2 | 4 | Probe seeds and synonym variants are secret from TB3; non-member set withheld | Medium — adaptive attacks unexplored |
| Re-identification via quasi-identifiers in free text | 2 | 3 | Flagged in schema; would be suppressed in live deployment; TOFU is synthetic | Low (synthetic data) |
| Data breach via Colab session | 2 | 3 | Secrets not committed; AES-256 at rest & scoped tokens **(planned, WP6)** | Medium (shared cloud environment) |

**Data-protection by design (GDPR Art. 25):** Trust boundary 4 is architecturally isolated; the probe cannot communicate with the unlearning engine; secrets are never committed. **DPIA Sign-off:** Reviewed by Author (Dec 2026); formal DPO sign-off **planned** prior to any live deployment.

### 6.5 Data-Subject Rights

*Table 6.6: Data-subject rights implementation and hard-case handling.*

| Right | GDPR Article | PDPA Provision | Implementation | Hard Case |
|---|---|---|---|---|
| Access | Art. 15 | s. 12 | `GET /subject/{id}/records` **(planned, WP6)** returns all JSONL records | Model internals do not expose per-subject data; response notes DP bound on residual influence |
| Rectification | Art. 16 | s. 12 | `PATCH /subject/{id}/record/{rid}` **(planned, WP6)** updates JSONL store; triggers re-audit | Backups must be updated or purged within the 30-day retention schedule |
| Erasure (Right to be forgotten) | Art. 17 | s. 38 (consent withdrawal) | Erasure request triggers approximate unlearning (DP2U); **if PR2 fails, exact retraining on D_retain (E6) is executed as the fallback** to meet the 1-month statutory deadline | Residual parametric trace bounded by (ε, δ) DP guarantee; backups purged on 30-day TTL; aggregate metrics anonymised |
| Restriction | Art. 18 | — | Model checkpoint frozen during erasure processing; no further fine-tuning | — |
| Portability | Art. 20 | PDPA 2024 (TBC) | `GET /subject/{id}/export` **(planned, WP6)** returns JSONL | — |
| Objection | Art. 21 | — *(PDPA s. 38 is consent withdrawal, not objection)* | In GDPR deployments, objection triggers erasure workflow; under PDPA, handled via s. 38 consent withdrawal | — |

### 6.6 Verification Table (Requirement → Legal Source → Control → Evidence → Test → Pass Criterion)

*Table 6.7: End-to-end compliance verification matrix.*

| Req. | Legal Source | Design Control | Evidence | Test | Pass Criterion |
|---|---|---|---|---|---|
| FR1 (Partition isolation) | GDPR Art. 5(1)(b); PDPA s. 8 | `TrustBoundaryProxy` denies engine access to holdout; record-hash disjointness | `pr1_isolation.json`: `overlap == 0`, `pr1_pass == true`, deny_log | `assert pr1_pass == True` in `compliance_verification_tests.py` | Zero overlap; deny log non-empty |
| PR1 (Formal DP accounting) | PDPA s. 9; GDPR Art. 32 | Opacus RDP accountant | `dp2u_audit.json`: `epsilon_accounted = 3.8927`, `delta = 1e-5` | `assert dp2u_record["accounting"] == "opacus RDP accountant (achieved epsilon)"` | Non-null `epsilon_accounted`; RDP accountant used |
| PR2 (Empirical erasure) | GDPR Art. 17; PDPA s. 38 | HAMIATCM-adapted MIA probe (+ planned LiRA-style probe in Case Study); E6 exact-retrain fallback | `ft_audit.json` (0.7586), `ga_audit.json` (0.4138), `dp2u_audit.json` (0.7595) | `assert abs(auc - 0.5) <= 0.05` (with 95% CI within bounds) | `\|AUC - 0.5\| <= 0.05` (Case Study); pilot DP2U fails as expected |
| NFR4 (Utility retention) | GDPR Art. 25; PDPA s. 11 | Token-F1 ratio ≥ 0.90 (200+ retain records in Case Study) | `utility_eval.json`: `f1_ratio = 0.9868` (pilot, 20 records) | `assert utility_eval["f1_ratio"] >= 0.90` | `f1_ratio >= 0.90` |
| PR4 (Encryption & key mgmt) | PDPA s. 9; GDPR Art. 32 | `.gitignore` secret exclusion; AES-256 & Ed25519 key rotation **(planned, WP6)** | `.gitignore` audit | `test_no_secrets_committed` **(planned, WP6)** | Zero secrets in repo |
| PR5 (Retention) | PDPA s. 10; GDPR Art. 5(1)(e) | `src/retention.py` deletes forget-set checkpoints on Pass | `ModelCheckpoint.status = Shredded` | `assert status == "Shredded"` **(planned, WP6)** | Checkpoint deleted on Pass |
| PR6 (Data-subject rights) | PDPA s. 12; GDPR Arts. 15–20 | REST endpoints (`GET/PATCH /subject/{id}`) **(planned, WP6)** | API test log **(planned, WP6)** | `test_subject_rights_cycle` **(planned, WP6)** | Access/export/erasure succeeds |
| PR7 (Breach response) | PDPA 2024 (TBC); GDPR Art. 33 | `compliance/breach_runbook.md` **(planned, WP6)** | Runbook + tabletop log **(planned, WP6)** | Tabletop exercise before live deployment | 72-h notification workflow verified |
| NFR3 (Immutable audit log) | GDPR Art. 5(2) | HMAC-SHA-256 hash chain (Ed25519 **planned, WP6**) | `audit_ledger.json` (11+ events) | `verify_chain(audit_ledger.json)` returns `True` | All hashes match; no tampering |
| GDPR Art. 35 / DPIA | GDPR Art. 35 | DPIA completed (Section 6.4); `compliance/dpia.md` **(planned, WP6)** | Section 6.4 | Inspection: DPIA signed before Case Study | Present and signed |

To protect the roadmap (Section 5) and compliance guarantees (Section 6) against operational, technical, and legal disruptions, Section 7 summarises the top project risks and their contingencies.

---

## 7. Risk Management

The top risks from the register (Appendix 4), including ethical false-assurance risk, and their contingency plans are summarised below.

*Table 7.1: Top risks and contingency plans (full register in Appendix 4).*

| ID | Risk | Score (L×I) | Contingency |
|---|---|---|---|
| R1 | DP2U fails PR2 at all ε values in the full sweep | 3×4 = 12 | Reduce ε to 2.0 and 1.0; evaluate forget-targeted DP-SGD variant (logged as method change); **trigger E6 exact-retrain fallback** for Art. 17 compliance |
| R2 | Positive control AUC < 0.75 in a seed | 2×5 = 10 | Increase fine-tune epochs from 3 to 5 on the balanced set; add debug assertion in `test_score_polarity.py` |
| R3 | Colab T4 OOM or quota loss during full sweep | 3×4 = 12 | Reduce batch size to 1 with gradient accumulation; checkpoint per seed to Google Drive; 8-h buffer for session restarts |
| R4 | Opacus + PEFT / 4-bit NF4 gradient hook incompatibility | 2×4 = 8 | Freeze base weights (`requires_grad=False`) and wrap only LoRA adapter parameters; verify with `test_opacus_peft` |
| R5 | PDPA (Amendment) Act 2024 commencement TBC | 2×3 = 6 | Treat 2024 provisions as phased/TBC per JPDP and monitor announcements |
| R6 | Ethical: False assurance (Pass certificate read as absolute legal immunity) | 2×4 = 8 | Certificate explicitly states empirical MIA limitations, (ε, δ) group-privacy caveat, and requires human DPO/reviewer sign-off |

Having identified the key risks and mitigations in Section 7, Section 8 documents the repository structure and pilot-run proof of setup demonstrating that the core pipeline already executes end-to-end.

---

## 8. Reproducibility and Proof of Setup

### 8.1 Repository Structure

| Path | Content |
|---|---|
| `README.md` | Project title, problem, one-command setup (`pip install -r requirements.txt`), how to run each experiment, expected outputs, data licence (MIT), AI-assistance declaration |
| `impl/requirements.txt` | Pinned CPU + GPU packages (`einops` to be pinned via `pip freeze`); `setup.sh` **(planned)** for single-command install |
| `pilot_config.json` & `configs/` **(planned)** | Single source of truth for pilot; `configs/` will hold one config per Case Study experiment |
| `compliance/` **(planned, WP6)** | DPIA (`dpia.md`), breach runbook (`breach_runbook.md`), privacy notice, and processor DPA note |
| `impl/DATA_A2.ipynb` | Google Colab notebook: clone repo → install → run pilot audit → display results |
| `impl/src/` | `audit_probe.py`, `audit_logger.py`, `cert_signer.py`, `dataset_profiler.py`, `legal_refs.py`, `paths.py`, `retention.py`, `tofu_data.py`, `trust_boundary_proxy.py`, `unlearning_engine.py`, `utility_metrics.py` |
| `impl/scripts/run_pilot_audit.py` | End-to-end pilot: fine-tune → GA → DP2U → audit → utility → certificate |
| `impl/experiments/run_all.sh` | Calls `run_pilot_audit.py` and `compliance_verification_tests.py`; produces all `results/*.json` |
| `impl/tests/` | 16 unit + compliance tests (all pass: `python -m pytest impl/tests -q`) |
| `impl/results/` | `ft_audit.json`, `ga_audit.json`, `dp2u_audit.json`, `pr1_isolation.json`, `utility_eval.json` |
| `impl/src/audit_ledger.json` | 11-entry HMAC-SHA-256 hash chain from clean pilot run |
| `data/README.md` | Dataset provenance; fixture files are schema stubs only |
| `.gitignore` | Excludes `*.env`, HMAC keys, raw personal data |

### 8.2 Proof of Setup

**Environment:** Python 3.11, Colab T4 (16 GB VRAM), CUDA 12.6.

**Single-command build:** `pip install -r requirements.txt` (CPU); GPU extras installed in notebook cell 2.

**First baseline result (pilot run, 26 November 2026, seed 42):**

| Metric | Value | Criterion | Result |
|---|---|---|---|
| Positive control MIA AUC | **0.7586** (95% CI ≈ 0.67–0.84) | ≥ 0.75 | **Marginal PASS** |
| GA post-unlearning MIA AUC | **0.4138** (`\|0.4138 - 0.5\| = 0.0862`) | `\|AUC - 0.5\| <= 0.10` | **PASS** |
| DP2U MIA AUC (ε=4, 1 epoch, retain-only) | **0.7595** (`\|0.7595 - 0.5\| = 0.2595`) | `\|AUC - 0.5\| <= 0.10` | **FAIL** (documented negative result) |
| Token-F1 ratio (DP2U vs reference) | **0.9868** | ≥ 0.90 | **PASS** |
| Opacus RDP ε_accounted | **3.8927** (σ=0.5475, 174 steps) | Non-null | **PASS** |
| Ledger integrity | **True** (11-entry chain) | Chain unbroken | **PASS** |
| Local test suite | **16/16 passed** | 100% | **PASS** |
| Pipeline end-to-end check | `verdict = FAIL` | Correctly detects failing DP2U | **Verified** (pipeline runs end-to-end and refuses non-compliant model) |

**Commit hash:** a470bee4e0d5197173bdd78e05abb0a568bc8aca

**What has been verified:** Environment builds from one `pip install` command; TOFU dataset loads and partitions correctly; positive control fine-tuning memorises the forget set (AUC 0.7586); GA and DP2U unlearning pipelines run end-to-end; MIA probe scores are correctly polarised (confirmed by `test_score_polarity.py`); Opacus RDP accounting is populated; compliance certificate is issued and signed; audit ledger integrity is verified.

**What has not yet been attempted:** Full ε-sweep (ε ∈ {1,2,4} × 6 seeds); E6 exact-retraining control; 200+ sample utility evaluation; reference-calibrated / LiRA-style MIA probe; Wilcoxon signed-rank statistical tests; DP2U hyperparameter tuning (target for Case Study, Weeks 11–13).

Drawing together the architecture, compliance verification, and pilot proof of setup from Sections 1–8, Section 9 summarises the pipeline's readiness for the Case Study.

---

## 9. Conclusion

The pipeline is demonstrably ready for Case Study execution. The environment builds reproducibly from `impl/requirements.txt`; the custom 10/180/10 TOFU split loads with zero overlap; the positive control achieves MIA AUC = 0.7586; Gradient Ascent erases the forget-set signal (AUC = 0.4138); and the compliance certificate correctly refuses DP2Unlearning at ε = 4, 1 epoch (AUC = 0.7595). This expected negative finding frames the Case Study tuning target, supported by the E6 exact-retrain fallback, a planned reference-calibrated MIA probe, and 200+ sample utility evaluation. The legal analysis aligns with GDPR Arts. 5, 6, 17, 25, 32, 35 and PDPA 2010 ss. 6–12, 38, and 129 (with 2024 amendments noted as phased/TBC per JPDP), with unbuilt controls explicitly scoped as planned (WP6).

---

## References

[1] European Parliament and Council, "Regulation (EU) 2016/679 (General Data Protection Regulation)," *Official Journal of the European Union*, L 119, Apr. 2016.

[2] Parliament of Malaysia, *Personal Data Protection Act 2010 (Act 709)*, ss. 6–12, 38, 45, 129, 2010; and *Personal Data Protection (Amendment) Act 2024 (Act A1727)*, 2024.

[3] Meta / PyTorch Team, "Opacus 1.6.0 Documentation," 2025. Available: https://opacus.ai/ (Accessed: Dec. 2026).

[4] Hugging Face, "Transformers 4.56.0 & PEFT 0.17.1 Documentation," 2025. Available: https://huggingface.co/docs/ (Accessed: Dec. 2026).

[5] Al Mahmud *et al.*, "DP2Unlearning: An efficient and guaranteed unlearning framework for LLMs," *Neural Networks*, vol. 192, 107879, 2025.

[6] P. Maini *et al.*, "TOFU: A Task of Fictitious Unlearning for LLMs," *arXiv:2401.06121*, 2024. Available: https://arxiv.org/abs/2401.06121

---

## Appendix 1: Weighted Tool Selection Matrices

All four weighted tool selection matrices (DP Framework, PEFT/Adapter Framework, MIA Audit Probe, and Base LLM `microsoft/phi-1_5`) are presented in full in **Tables 3.1–3.4** (Section 3.1), with neutralised criteria, corrected weighted sums, and explicit selection justifications.

---

## Appendix 2: Work-Breakdown Structure

The complete Work-Breakdown Structure (WP1–WP6, including E6 exact-retrain and planned compliance hardening) is presented in **Table 5.1** (Section 5.1), aligned with the Weeks 9–13 Gantt chart (Section 5.2) and Milestones M1–M5 (Section 5.4).

---

## Appendix 3: Compliance Verification Checklist

*Table A3.1: Compliance verification checklist across PDPA 2010 (ss. 6–12, 38, 129), PDPA (Amendment) Act 2024, and GDPR.*

| Principle / Provision | Applies? | Design Control | Requirement | Evidence | Test and Pass Criterion |
|---|---|---|---|---|---|
| **PDPA General Principle** (s. 6) | Y | ROPA; consent/erasure workflow | FR2 | `audit_ledger.json` GENESIS_BLOCK | Inspection: ROPA signed |
| **PDPA Notice and Choice** (s. 7) | Y | Privacy notice template in `compliance/` **(planned, WP6)** | FR2 | Notice document (planned) | Inspection: template present |
| **PDPA Disclosure** (s. 8) | Y | Holdout withheld from TB3; no third-party transfer | FR1 | `pr1_isolation.json` deny_log | deny_log non-empty; overlap = 0 |
| **PDPA Security** (s. 9) | Y | HMAC ledger; `.gitignore`; AES-256 & Ed25519 **(planned, WP6)** | NFR3, PR4 | `.gitignore` audit; ledger integrity | `verify_chain()` returns True |
| **PDPA Retention** (s. 10) | Y | Checkpoints deleted on Pass; raw data 30-day TTL | FR2, PR5 | `retention.py`; `ModelCheckpoint.status` | `assert status == "Shredded"` (planned) |
| **PDPA Data Integrity** (s. 11) | Y | Schema validation at ingestion **(planned Pydantic, WP6)** | FR1 | `src/tofu_data.py` | Schema validation test passes |
| **PDPA Access** (s. 12) | Y | Access/rectification/portability handlers **(planned REST, WP6)** | FR2, PR6 | API endpoint (planned) | Returns/erases records for test subject |
| **PDPA (Amendment) 2024 — breach notification** | Y (phased/TBC per JPDP) | Breach-response runbook **(planned, WP6)**; 72-h target | NFR3, PR7 | `compliance/breach_runbook.md` (planned) | Tabletop exercise before live deployment |
| **PDPA (Amendment) 2024 — DPO** | Y (phased/TBC per JPDP) | DPO role **planned** for live deployment (not appointed in solo project) | — | ROPA sign-off (planned) | ROPA countersigned |
| **PDPA (Amendment) 2024 — portability** | Y (phased/TBC per JPDP) | JSONL export endpoint **(planned, WP6)** | FR2, PR6 | API endpoint (planned) | Returns JSONL for test subject |
| **GDPR Art. 5 (all principles)** | Y | As mapped in Section 6.3 | All FR/PR | ROPA; audit files | Principle-by-principle mapping in Section 6.3 |
| **GDPR Art. 6 / Art. 89** | Y | Art. 6(1)(f) legitimate interests + Art. 89(1) safeguards | — | ROPA | ROPA lawful basis section |
| **GDPR Art. 17 (erasure)** | Y | Unlearning workflow + **E6 exact-retrain fallback** | FR2, FR3, PR2 | `pilot_certificate.json` | `\|AUC - 0.5\| <= 0.05` or E6 executed |
| **GDPR Art. 25 (PbDD)** | Y | TB4 isolated; probe seeds secret; minimal data loaded | FR1, FR4 | Figure 4.1 | Trust-boundary deny log |
| **GDPR Art. 32 (security)** | Y | HMAC ledger; AES-256 & Ed25519 **(planned, WP6)** | NFR3, PR4 | `.gitignore`; ledger | Chain verification |
| **GDPR Art. 35 (DPIA)** | Y (novel technology) | DPIA completed (Section 6.4); `compliance/dpia.md` **(planned, WP6)** | — | Section 6.4 | Signed before Case Study |
| **GDPR Arts. 15–21 (rights)** | Y | Rights handlers **(planned, WP6)**; DP bound documented | FR2, PR6 | API endpoints (planned) | Test subject access/erasure cycle |
| **Sector rules** | N/A | TOFU is synthetic research data; no sector-specific rules apply | — | — | — |

---

## Appendix 4: Risk Register

*Table A4.1: Full project risk register.*

| ID | Risk | Category | L (1–5) | I (1–5) | Score | Mitigation / Contingency | Owner |
|---|---|---|---|---|---|---|---|
| R1 | DP2U fails PR2 at all ε | Technical | 3 | 4 | 12 | Add forget-targeted DP-SGD; **trigger E6 exact-retrain fallback** for Art. 17; report negative finding | Author |
| R2 | Positive control AUC < 0.75 in a seed | Technical | 2 | 5 | 10 | Increase fine-tune epochs; debug `test_score_polarity.py` | Author |
| R3 | Colab T4 OOM or quota loss during full sweep | Technical | 3 | 4 | 12 | **4-bit NF4** quantisation; batch=1; checkpoint per seed to Drive; 8-h buffer | Author |
| R4 | Opacus + PEFT / 4-bit NF4 hook incompatibility | Technical | 2 | 4 | 8 | Freeze base weights; wrap only LoRA params; unit test before sweep | Author |
| R5 | PDPA (Amendment) Act 2024 commencement TBC | Legal | 2 | 3 | 6 | Monitor JPDP; treat 2024 provisions as phased/TBC | Author |
| R6 | Stale ledger entries corrupt clean sweep | Data | 2 | 4 | 8 | Reset ledger + `results/` only before clean sweep runs (`DATA_A2.ipynb` cell 3); never in production | Author |
| R7 | AI-generated code introduces subtle bugs | Engineering | 2 | 4 | 8 | Mandatory unit/compliance tests (`pytest`) + manual code review | Author |

---

## Appendix 5: Repository Structure and README

The full repository directory structure (`README.md`, `requirements.txt`, `pilot_config.json`, `impl/DATA_A2.ipynb`, `impl/src/`, `impl/scripts/`, `impl/experiments/`, `impl/tests/`, `impl/results/`, `data/README.md`, `.gitignore`) is documented in **Section 8.1**, and the live README is available at: https://github.com/peiyan0/Verifiable-LLM-Unlearning/blob/main/README.md.

---

## Appendix 6: Student Declaration

I declare that this plan is my own work, that it implements my own Assignment 1 proposal, that all tool versions, screenshots, and results reported are genuine and reproducible from the repository commit stated, and that no real personal data have been used without authorisation.

**Use of generative AI tools:** Generative AI tools were used as declared below (brainstorming and language polishing; all code reviewed and explainable by the author).

| Tool and Version | Purpose | Sections or Files Affected |
|---|---|---|
| Antigravity / Gemini (Google DeepMind, 2026) | Brainstorming structure, language polishing, diagnosis of score-polarity bug | Sections 1–9; `src/audit_probe.py`, `src/unlearning_engine.py`, `src/utility_metrics.py`, `scripts/run_pilot_audit.py` |

Student name: ___________________________ Student ID: ______________

Signature: ________________ Date: ______________
