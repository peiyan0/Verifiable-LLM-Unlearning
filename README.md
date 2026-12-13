# Verifiable LLM Unlearning (CSR Pipeline)

End-to-end implementation for differentially private LLM unlearning (`DP2Unlearning`), adversarial membership inference auditing (`HAMIATCM` + `LiRA`), utility evaluation, statistical hypothesis testing, and cryptographic compliance verification.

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

## Outputs
- Per-run sweep metrics: `results/sweep_seed_{seed}_{method}_{eps}.json`
- Aggregated sweep & analysis: `results/csr_sweep/csr_sweep_results.json`, `results/csr_sweep/analysis/`
- Publication figures: `results/figures/`
- Cryptographic audit ledger: `results/csr_sweep/csr_audit_ledger.jsonl`

## Deviation Table (Assignments 1–2 vs. CSR Implementation)

| Area | Assignment 1–2 Baseline | CSR Implementation | Rationale |
| --- | --- | --- | --- |
| DP2U Epochs | 1 epoch (pilot) | 3 epochs (`dp2u_epochs: 3`) | Sufficient convergence across $\varepsilon \in \{1.0, 2.0, 4.0\}$ |
| Gold Standard | Retraining conceptualized | `exact_retrain` on `D_retain` (E6 fallback) | Provides exact non-member reference & LiRA calibration |
| Utility Metrics | Token-F1 ratio | Token-F1 ratio, ROUGE-L ratio, Truth Ratio ($n \ge 200$) | Multi-dimensional retain-set utility verification |
| MIA Probe | Single-query log-prob | HAMIATCM 5-query synonym probe + LiRA calibration | Stronger adversarial audit with 95% author-clustered bootstrap CIs |
| Cryptography | RAM-held HMAC-SHA-256 | Ed25519 signing + AES-256-GCM at rest | WP6 key rotation & confidentiality hardening |
