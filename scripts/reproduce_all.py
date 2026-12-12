#!/usr/bin/env python3
"""End-to-End Reproducibility Orchestrator for CSR Unlearning & Compliance."""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit_logger import CryptographicAuditLogger


def _run_cmd(cmd: List[str], step_name: str) -> None:
    print(f"\n=== [{step_name}] Running: {' '.join(cmd)} ===")
    proc = subprocess.run(cmd, cwd=str(ROOT))
    if proc.returncode != 0:
        raise RuntimeError(f"Step '{step_name}' failed with exit code {proc.returncode}")


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser(description="Reproduce all CSR tests, sweep, stats, and compliance checks.")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast CPU smoke test with sshleifer/tiny-gpt2")
    parser.add_argument("--skip-sweep", action="store_true", help="Reuse existing sweep results for stats/plots")
    parser.add_argument("--device", type=str, default="auto", help="cuda | cpu | auto")
    args = parser.parse_args()

    # 1. Full unit + compliance test suite from repo root (with -p no:libtmux)
    _run_cmd(
        [sys.executable, "-m", "pytest", "tests", "-p", "no:libtmux", "-q"],
        "Pytest Verification Suite",
    )

    # 2. CSR Unlearning Sweep
    sweep_out = ROOT / "results" / ("csr_smoke" if args.smoke_test else "csr_sweep")
    ledger_path = sweep_out / "csr_audit_ledger.jsonl"

    if not args.skip_sweep:
        sweep_cmd = [
            sys.executable,
            "scripts/run_csr_sweep.py",
            "--output-dir",
            str(sweep_out),
            "--ledger",
            str(ledger_path),
            "--device",
            args.device,
        ]
        if args.smoke_test:
            sweep_cmd.extend(
                [
                    "--model-name",
                    "sshleifer/tiny-gpt2",
                    "--seeds",
                    "42",
                    "--epsilons",
                    "1.0",
                    "4.0",
                    "--max-samples",
                    "16",
                    "--epochs",
                    "1",
                    "--force",
                ]
            )
        _run_cmd(sweep_cmd, "CSR Unlearning Sweep")

    # 3. Statistical Analysis & Publication Plots
    analysis_out = sweep_out / "analysis"
    figures_out = ROOT / "results" / "figures"
    _run_cmd(
        [
            sys.executable,
            "scripts/run_stats_and_plots.py",
            "--results",
            str(sweep_out / "csr_sweep_results.json"),
            "--out-dir",
            str(analysis_out),
            "--figures-dir",
            str(figures_out),
        ],
        "Statistical Analysis & Plots",
    )

    # 4. Cryptographic Ledger & Ed25519 Signature Chain Verification
    logger = CryptographicAuditLogger(str(ledger_path))
    chain_report = logger.verify_chain()
    if not chain_report.get("valid", False):
        raise RuntimeError(f"Cryptographic ledger verification failed: {chain_report}")

    # 5. Emit Reproducibility Manifest
    tracked_files = [
        ROOT / "configs" / "csr_sweep_config.json",
        sweep_out / "csr_sweep_results.json",
        analysis_out / "csr_summary_table.csv",
        analysis_out / "csr_pairwise_wilcoxon_cliffs.json",
        ledger_path,
    ]
    manifest: Dict[str, Any] = {
        "mode": "smoke_test" if args.smoke_test else "full_csr_sweep",
        "ledger_verification": chain_report,
        "artifacts": {
            str(p.relative_to(ROOT)): _sha256_file(p) for p in tracked_files if p.exists()
        },
    }
    manifest_path = sweep_out / "reproducibility_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\n[Reproduce All] Complete. Manifest saved -> {manifest_path}")


if __name__ == "__main__":
    main()