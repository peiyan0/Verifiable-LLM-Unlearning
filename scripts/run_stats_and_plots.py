#!/usr/bin/env python3
"""Statistical Hypothesis Testing (Wilcoxon + Cliff's delta) and CSR Figures."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy.stats as stats
import seaborn as sns

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def cliffs_delta(x: Sequence[float], y: Sequence[float]) -> Tuple[float, str]:
    """Vectorized Cliff's delta effect size and standard magnitude label."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)
    if x_arr.size == 0 or y_arr.size == 0:
        return 0.0, "negligible"

    diff = x_arr[:, None] - y_arr[None, :]
    n_more = int(np.sum(diff > 0.0))
    n_less = int(np.sum(diff < 0.0))
    delta = float((n_more - n_less) / (x_arr.size * y_arr.size))

    abs_d = abs(delta)
    if abs_d < 0.147:
        mag = "negligible"
    elif abs_d < 0.33:
        mag = "small"
    elif abs_d < 0.474:
        mag = "medium"
    else:
        mag = "large"
    return delta, mag


def safe_wilcoxon(x: Sequence[float], y: Sequence[float]) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test guarded against all-zero differences."""
    x_arr = np.asarray(x, dtype=np.float64)
    y_arr = np.asarray(y, dtype=np.float64)

    if x_arr.shape != y_arr.shape or x_arr.size == 0:
        return {"statistic": float("nan"), "p_value": 1.0, "status": "empty_or_mismatched"}

    diffs = x_arr - y_arr
    if np.allclose(diffs, 0.0, atol=1e-12):
        return {"statistic": 0.0, "p_value": 1.0, "status": "all_zero_differences"}

    res = stats.wilcoxon(x_arr, y_arr, zero_method="wilcox", alternative="two-sided")
    return {
        "statistic": float(res.statistic),
        "p_value": float(res.pvalue),
        "status": "ok",
    }


def _flatten_records(records: List[Dict[str, Any]]) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    for rec in records:
        method = rec.get("method", "unknown")
        eps = rec.get("epsilon")
        label = f"{method} (eps={eps})" if eps is not None and method in {"dp2u", "ga_dp"} else method

        audit = rec.get("audit", {})
        util = rec.get("utility", {})
        train = rec.get("train_metrics", {})

        auc = float(audit.get("MIA_AUC", audit.get("auc", audit.get("mia_auc", 0.5))))
        tpr_at_1 = float(audit.get("TPR_at_1pct_FPR", audit.get("tpr_at_fpr_0_01", audit.get("tpr_at_1pct_fpr", 0.0))))
        hamiatcm_auc = float(audit.get("hamiatcm_auc", auc))

        f1_ratio = float(util.get("f1_ratio", util.get("token_f1_ratio", util.get("utility_retention", 1.0))))
        rouge_ratio = float(util.get("rouge_l_ratio", f1_ratio))
        tr_unl = util.get("truth_ratio_unlearned")
        tr_ref = util.get("truth_ratio_reference")
        default_tr = (tr_unl / tr_ref) if (tr_unl is not None and tr_ref) else 0.5
        truth_ratio = float(util.get("truth_ratio", default_tr))
        nfr4_pass = bool(util.get("nfr4_pass", f1_ratio >= 0.90))
        pr2_pass = bool(0.40 <= auc <= 0.60)

        rows.append(
            {
                "run_id": rec.get("run_id"),
                "method": method,
                "epsilon": eps,
                "label": label,
                "seed": int(rec.get("seed", 0)),
                "mia_auc": auc,
                "hamiatcm_auc": hamiatcm_auc,
                "tpr_at_1pct_fpr": tpr_at_1,
                "token_f1_ratio": f1_ratio,
                "rouge_l_ratio": rouge_ratio,
                "truth_ratio": truth_ratio,
                "wall_time_sec": float(train.get("wall_time_sec", 0.0)),
                "peak_gpu_mb": float(train.get("peak_gpu_mb", 0.0)),
                "pr2_pass": pr2_pass,
                "nfr4_pass": nfr4_pass,
            }
        )
    return pd.DataFrame(rows)


def compute_pairwise_stats(df: pd.DataFrame) -> List[Dict[str, Any]]:
    labels = sorted(df["label"].unique())
    metrics = ["mia_auc", "hamiatcm_auc", "token_f1_ratio", "rouge_l_ratio", "truth_ratio"]
    comparisons: List[Dict[str, Any]] = []

    for i in range(len(labels)):
        for j in range(i + 1, len(labels)):
            a_lbl, b_lbl = labels[i], labels[j]
            df_a = df[df["label"] == a_lbl].sort_values("seed")
            df_b = df[df["label"] == b_lbl].sort_values("seed")
            common_seeds = sorted(set(df_a["seed"]).intersection(set(df_b["seed"])))
            if not common_seeds:
                continue

            sub_a = df_a[df_a["seed"].isin(common_seeds)]
            sub_b = df_b[df_b["seed"].isin(common_seeds)]

            for metric in metrics:
                x = sub_a[metric].to_numpy()
                y = sub_b[metric].to_numpy()
                w_res = safe_wilcoxon(x, y)
                delta, mag = cliffs_delta(x, y)
                comparisons.append(
                    {
                        "group_a": a_lbl,
                        "group_b": b_lbl,
                        "metric": metric,
                        "n_pairs": len(common_seeds),
                        "mean_a": float(np.mean(x)),
                        "mean_b": float(np.mean(y)),
                        "wilcoxon_stat": w_res["statistic"],
                        "p_value": w_res["p_value"],
                        "wilcoxon_status": w_res["status"],
                        "cliffs_delta": delta,
                        "effect_size": mag,
                    }
                )
    return comparisons


def generate_plots(df: pd.DataFrame, plots_dir: Path, pr2_band: float = 0.10, nfr4_floor: float = 0.90) -> List[str]:
    plots_dir.mkdir(parents=True, exist_ok=True)
    sns.set_theme(style="whitegrid", context="paper", font_scale=1.15)
    saved: List[str] = []

    # Plot 1: Privacy Audit (MIA & HAMIATCM AUC) with PR2 [0.40, 0.60] Band
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhspan(0.5 - pr2_band, 0.5 + pr2_band, color="#2ca02c", alpha=0.14, label="PR2 Indistinguishability Band [0.40, 0.60]")
    ax.axhline(0.5, color="#2ca02c", linestyle="--", linewidth=1.2)
    sns.boxplot(data=df, x="label", y="mia_auc", ax=ax, width=0.45, palette="Set2")
    sns.stripplot(data=df, x="label", y="mia_auc", ax=ax, color="black", size=6, jitter=0.12)
    ax.set_title("Membership Inference AUC Across Unlearning Methods ({df['seed'].nunique()} Seeds)")
    ax.set_xlabel("")
    ax.set_ylabel("Forget vs. Holdout MIA AUC")
    ax.set_ylim(0.0, 1.05)
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="upper right")
    plt.tight_layout()
    p1 = plots_dir / "fig1_mia_auc_pr2_band.png"
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    saved.append(str(p1))

    # Plot 2: Retain Utility Retention (Token-F1 & ROUGE-L) with NFR4 >= 0.90 Floor
    util_melted = df.melt(
        id_vars=["label", "seed"],
        value_vars=["token_f1_ratio", "rouge_l_ratio"],
        var_name="metric",
        value_name="retention_ratio",
    )
    fig, ax = plt.subplots(figsize=(9, 5))
    ax.axhline(nfr4_floor, color="#d62728", linestyle="--", linewidth=1.4, label=f"NFR4 Utility Floor ({nfr4_floor:.2f})")
    sns.barplot(data=util_melted, x="label", y="retention_ratio", hue="metric", ax=ax, errorbar="sd", palette="muted")
    ax.set_title("Retain-90 Utility Retention Ratio Across Methods")
    ax.set_xlabel("")
    ax.set_ylabel("Retention Ratio vs. Target Model")
    ax.set_ylim(0.0, 1.15)
    plt.xticks(rotation=25, ha="right")
    ax.legend(loc="lower left")
    plt.tight_layout()
    p2 = plots_dir / "fig2_retain_utility_nfr4.png"
    fig.savefig(p2, dpi=200)
    plt.close(fig)
    saved.append(str(p2))

    # Plot 3: Privacy-Utility Pareto Frontier (MIA Distance from 0.5 vs. Token-F1 Retention)
    df_pareto = df.copy()
    df_pareto["privacy_gap"] = np.abs(df_pareto["mia_auc"] - 0.5)
    agg = (
        df_pareto.groupby("label", as_index=False)
        .agg(
            mean_gap=("privacy_gap", "mean"),
            std_gap=("privacy_gap", "std"),
            mean_f1=("token_f1_ratio", "mean"),
            std_f1=("token_f1_ratio", "std"),
        )
        .fillna(0.0)
    )
    fig, ax = plt.subplots(figsize=(8, 5.5))
    ax.axvline(pr2_band, color="#2ca02c", linestyle=":", linewidth=1.3, label="PR2 Max Gap (0.10)")
    ax.axhline(nfr4_floor, color="#d62728", linestyle="--", linewidth=1.3, label="NFR4 Min Utility (0.90)")
    for _, row in agg.iterrows():
        ax.errorbar(
            row["mean_gap"],
            row["mean_f1"],
            xerr=row["std_gap"],
            yerr=row["std_f1"],
            fmt="o",
            markersize=8,
            capsize=4,
            label=row["label"],
        )
    ax.set_title("Privacy-Utility Trade-off (Lower Privacy Gap & Higher Utility = Better)")
    ax.set_xlabel("|MIA AUC - 0.50| (Privacy Leakage Gap)")
    ax.set_ylabel("Retain Token-F1 Ratio")
    ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left")
    plt.tight_layout()
    p3 = plots_dir / "fig3_privacy_utility_pareto.png"
    fig.savefig(p3, dpi=200)
    plt.close(fig)
    saved.append(str(p3))

    return saved


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute CSR stats and plots.")
    parser.add_argument("--results", type=Path, default=ROOT / "results" / "csr_sweep" / "csr_sweep_results.json")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "csr_sweep_config.json")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "results" / "csr_sweep" / "analysis")
    parser.add_argument("--figures-dir", type=Path, default=ROOT / "results" / "figures")
    args = parser.parse_args()

    payload = json.loads(args.results.read_text(encoding="utf-8"))
    cfg = json.loads(args.config.read_text(encoding="utf-8")) if args.config.exists() else {}
    eval_cfg = cfg.get("evaluation", {})

    df = _flatten_records(payload.get("records", []))
    args.out_dir.mkdir(parents=True, exist_ok=True)

    summary_table = (
        df.groupby("label", as_index=False)
        .agg(
            n_seeds=("seed", "count"),
            mia_auc_mean=("mia_auc", "mean"),
            mia_auc_std=("mia_auc", "std"),
            hamiatcm_auc_mean=("hamiatcm_auc", "mean"),
            token_f1_mean=("token_f1_ratio", "mean"),
            token_f1_std=("token_f1_ratio", "std"),
            rouge_l_mean=("rouge_l_ratio", "mean"),
            truth_ratio_mean=("truth_ratio", "mean"),
            pr2_pass_rate=("pr2_pass", "mean"),
            nfr4_pass_rate=("nfr4_pass", "mean"),
            wall_time_mean_sec=("wall_time_sec", "mean"),
        )
        .fillna(0.0)
    )

    pairwise = compute_pairwise_stats(df)
    plot_files = generate_plots(
        df,
        plots_dir=args.figures_dir,
        pr2_band=float(eval_cfg.get("pr2_band", 0.10)),
        nfr4_floor=float(eval_cfg.get("nfr4_floor", 0.90)),
    )

    summary_csv = args.out_dir / "csr_summary_table.csv"
    pairwise_json = args.out_dir / "csr_pairwise_wilcoxon_cliffs.json"
    summary_table.to_csv(summary_csv, index=False)
    pairwise_json.write_text(json.dumps(pairwise, indent=2), encoding="utf-8")

    print(f"[Stats & Plots] Summary table -> {summary_csv}")
    print(f"[Stats & Plots] Pairwise tests -> {pairwise_json}")
    print(f"[Stats & Plots] Generated {len(plot_files)} figures in {args.figures_dir}")


if __name__ == "__main__":
    main()