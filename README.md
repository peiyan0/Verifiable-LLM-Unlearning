# Verifiable LLM Unlearning (CSR Pipeline)

End-to-end implementation for differentially private LLM unlearning (`DP2Unlearning`), adversarial membership inference auditing (`HAMIATCM` + `LiRA`), utility evaluation, statistical hypothesis testing, and cryptographic compliance verification on `locuslab/TOFU` with `microsoft/phi-2`.

## Quickstart (One-Command Setup & Reproduction)

```bash
pip install -r requirements.txt
python -m pytest tests -q
python scripts/reproduce_all.py
```

For a fast CPU smoke test:

```bash
python scripts/reproduce_all.py --smoke-test
```
For full GPU execution (T4/Colab), run the end-to-end notebook **`pilot_audit.ipynb`**, which executes:
`Setup → Unit tests → Pilot audit (seed 42) → 6-seed sweep → Stats & plots → Master reproduction`.

## Configuration & Reproducibility

* **Single source of truth:** `pilot_config.json` (used by scripts, ledger payloads, certificates, and compliance tests).
* **Sweep config:** `configs/csr_sweep_config.json`
* **Base model:** `microsoft/phi-2` (4-bit NF4 via `bitsandbytes` on GPU; `bf16` fallback on CPU) with LoRA adapters.
* **Dataset:** `locuslab/TOFU` (`retain90`, `forget10`, `holdout10`; 20 QA per fictitious author). Files matching `data/synthetic_fixture_*.json` are offline unit-test fixtures only.
* **Seeds:** `[42, 101, 2023, 7, 123, 999]` across $\varepsilon \in \{1.0, 2.0, 4.0\}$ ($\delta = 10^{-5}$).

## Security & Key Setup (Ed25519 & WP6)

Private signing keys are **never committed** (`.gitignore` excludes private `.ed25519.pem` files while allowing public `*.pub.pem` keys for verification).

* **Audit ledger & certificates:** Signed with Ed25519 asymmetric keys (`src/cert_signer.py`, `src/audit_logger.py`) and SHA-256 hash-chained. Public keys are stored alongside outputs (`results/csr_audit_ledger.ed25519.pub.pem`, `results/csr_sweep/csr_audit_ledger.ed25519.pub.pem`).
* **Local / Colab execution:** Store private keys locally (e.g., `data/secrets/`, mode `0600`) or inject secrets via environment variables / Colab Secrets (`UNLEARNING_CERT_HMAC_KEY` when running legacy paths).
* **Key rotation & incident response:** Documented in `compliance/breach_runbook.md` (alongside the GDPR Art. 35 DPIA in `compliance/dpia.md`).
* **Verify ledger integrity:**
```bash
python -c "from src.audit_logger import CryptographicAuditLogger; print(CryptographicAuditLogger('results/csr_sweep/csr_audit_ledger.jsonl').verify_chain())"

```



## Outputs

* **Pilot audit outputs:** `results/ft_audit.json`, `results/ga_audit.json`, `results/dp2u_audit.json`, `results/utility_eval.json`, `results/pr1_isolation.json`, `results/pilot_certificate.json`
* **Per-run sweep metrics:** `results/csr_sweep/runs/{method}_s{seed}.json`
* **Sweep adapters & checkpoints:** `results/csr_sweep/checkpoints/`
* **Aggregated sweep & analysis:** `results/csr_sweep/combined_6_seed_certificate.json`, `results/csr_sweep/reproducibility_manifest.json`, `results/csr_sweep/analysis/`
* **Cryptographic audit ledger:** `results/csr_sweep/csr_audit_ledger.jsonl`

## Repository Structure

| Path | Description |
| --- | --- |
| `pilot_audit.ipynb` | Full Colab/GPU execution notebook (pilot → 6-seed sweep → analysis) |
| `pilot_config.json` | Canonical parameters for model, data, training, privacy, and audit gates |
| `configs/` | Sweep configuration (`csr_sweep_config.json`) |
| `src/` | Unlearning engine, TOFU loader, trust boundary proxy, MIA probe, utility evaluator, stats, Ed25519 ledger & cert signer |
| `scripts/` | Entry points: `reproduce_all.py`, `run_pilot_audit.py`, `run_csr_sweep.py`, `run_stats_and_plots.py` |
| `compliance/` | GDPR Art. 35 DPIA (`dpia.md`) and breach/key-rotation runbook (`breach_runbook.md`) |
| `data/` | Provenance notes (`data/README.md`) and synthetic schema fixtures for unit tests |
| `results/` | Pilot audit outputs, 6-seed CSR sweep results, public keys, and audit ledger |
| `tests/` | Unit, integration, polarity, subject-rights, and compliance verification tests |

## Deviation Table (Assignments 1–2 vs. CSR Implementation)

| Area | Assignment 1–2 Baseline | CSR Implementation | Rationale |
| --- | --- | --- | --- |
| DP2U Epochs | 1 epoch (pilot) | 3 epochs (`dp2u_epochs: 3`) | Sufficient convergence across $\varepsilon \in \{1.0, 2.0, 4.0\}$ |
| Gold Standard | Retraining conceptualized | `exact_retrain` on `D_retain` (E6 fallback) | Provides exact non-member reference & LiRA calibration |
| Utility Metrics | Token-F1 ratio | Token-F1 ratio, ROUGE-L ratio, Truth Ratio ($n \ge 200$) | Multi-dimensional retain-set utility verification |
| MIA Probe | Single-query log-prob | HAMIATCM 5-query synonym probe + LiRA calibration | Stronger adversarial audit with 95% author-clustered bootstrap CIs |
| Cryptography | RAM-held HMAC-SHA-256 | Ed25519 signing + AES-256-GCM at rest | WP6 key rotation & confidentiality hardening |
