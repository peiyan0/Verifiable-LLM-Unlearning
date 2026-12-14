#!/usr/bin/env python3
"""CSR Multi-Seed Differential Privacy Unlearning Sweep Runner."""

from __future__ import annotations

import argparse
import copy
import dataclasses
import inspect
import json
import sys
import time
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.audit_logger import CryptographicAuditLogger
from src.retention import shred_checkpoint
from src.audit_probe import compute_hamiatcm_scores, evaluate_audit_metrics
from src.tofu_data import build_dataloader, read_cache
from src.trust_boundary_proxy import TrustBoundaryProxy
from src.unlearning_engine import (
    attach_lora,
    run_dp2unlearning,
    run_exact_retrain,
    run_ga_dp,
    run_gradient_ascent,
    run_standard_finetune,
    set_all_seeds,
)
from src.utility_metrics import evaluate_retain_utility


def _resolve_device(requested: Optional[str] = None) -> str:
    if requested and requested != "auto":
        if requested == "cuda" and not torch.cuda.is_available():
            return "cpu"
        return requested
    return "cuda" if torch.cuda.is_available() else "cpu"


def _invoke_with_signature(fn: Callable[..., Any], **candidate_kwargs: Any) -> Any:
    """Call an engine/probe helper passing only parameters accepted by its signature."""
    sig = inspect.signature(fn)
    params = sig.parameters
    accepts_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values())
    if accepts_var_kw:
        return fn(**candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return fn(**filtered)


def _extract_model_and_metrics(result: Any, fallback_model: Any) -> tuple[Any, Dict[str, Any]]:
    model = fallback_model
    metrics_obj = result
    if isinstance(result, tuple) and len(result) == 2:
        model, metrics_obj = result
    elif hasattr(result, "model") and getattr(result, "model") is not None:
        model = getattr(result, "model")

    if dataclasses.is_dataclass(metrics_obj):
        metrics_dict = dataclasses.asdict(metrics_obj)
    elif isinstance(metrics_obj, dict):
        metrics_dict = dict(metrics_obj)
    else:
        metrics_dict = {
            k: v
            for k, v in vars(metrics_obj).items()
            if not k.startswith("_") and k != "model"
        } if hasattr(metrics_obj, "__dict__") else {"raw_result": str(metrics_obj)}

    metrics_dict.pop("model", None)
    return model, metrics_dict


def _load_base_model(model_name: str, lora_cfg: Dict[str, Any], device: str) -> Any:
    dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
    model = AutoModelForCausalLM.from_pretrained(
        model_name, torch_dtype=dtype, low_cpu_mem_usage=True
    )
    model = _invoke_with_signature(
        attach_lora,
        base_model=model,
        model=model,
        lora_cfg=lora_cfg,
        r=lora_cfg.get("r", 8),
        lora_r=lora_cfg.get("r", 8),
        alpha=lora_cfg.get("alpha", 16),
        lora_alpha=lora_cfg.get("alpha", 16),
        dropout=lora_cfg.get("dropout", 0.05),
        lora_dropout=lora_cfg.get("dropout", 0.05),
        target_modules=lora_cfg.get("target_modules"),
    )
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    return model.to(device)


def _verify_pr1_boundary(logger: CryptographicAuditLogger) -> Dict[str, Any]:
    proxy = TrustBoundaryProxy("engine")
    role = getattr(proxy, "role", "engine")
    status = {"role": role, "pr1_isolated": role == "engine"}
    if hasattr(proxy, "verify_isolation"):
        status["verified"] = bool(proxy.verify_isolation())
    logger.log_event("pr1_trust_boundary_check", status)
    return status


def _evaluate_model(
    model: Any,
    tokenizer: Any,
    forget_split: List[Dict[str, Any]],
    retain_split: List[Dict[str, Any]],
    holdout_split: List[Dict[str, Any]],
    eval_cfg: Dict[str, Any],
    device: str,
    ref_member_scores: Optional[List[float]] = None,
) -> tuple[Dict[str, Any], Dict[str, Any]]:
    model.eval()
    model.to(device)

    n_util = int(eval_cfg.get("utility_sample_size", 200))
    n_boot = int(eval_cfg.get("bootstrap_replicates", 200))
    n_queries = int(eval_cfg.get("hamiatcm_queries", 2))
    pr2_band = float(eval_cfg.get("pr2_band", 0.10))
    nfr4_floor = float(eval_cfg.get("nfr4_floor", 0.90))

    audit_res = _invoke_with_signature(
        evaluate_audit_metrics,
        target_model=model,
        model=model,
        tokenizer=tokenizer,
        forget_records=forget_split,
        holdout_records=holdout_split,
        forget_data=forget_split,
        forget_split=forget_split,
        nonmember_data=holdout_split,
        holdout_split=holdout_split,
        retain_data=retain_split,
        num_synonyms=n_queries,
        n_queries=n_queries,
        n_bootstrap=n_boot,
        n_boot=n_boot,
        pr2_band=pr2_band,
        ref_member_scores=ref_member_scores,
        device=device,
    )

    if not isinstance(audit_res, dict):
        audit_res = dataclasses.asdict(audit_res) if dataclasses.is_dataclass(audit_res) else dict(vars(audit_res))

    if "hamiatcm_scores" not in audit_res:
        h_scores = _invoke_with_signature(
            compute_hamiatcm_scores,
            model=model,
            tokenizer=tokenizer,
            records=forget_split[: min(len(forget_split), n_util)],
            data=forget_split[: min(len(forget_split), n_util)],
            num_synonyms=n_queries,
            device=device,
        )
        if isinstance(h_scores, (list, tuple)):
            audit_res["hamiatcm_scores"] = [float(x) for x in h_scores]

    util_res = _invoke_with_signature(
        evaluate_retain_utility,
        unlearned_model=model,
        reference_model=model,
        model=model,
        tokenizer=tokenizer,
        retain_records=retain_split[:n_util],
        retain_data=retain_split[:n_util],
        retain_split=retain_split[:n_util],
        max_samples=n_util,
        n_samples=n_util,
        nfr4_floor=nfr4_floor,
        device=device,
    )

    if not isinstance(util_res, dict):
        util_res = dataclasses.asdict(util_res) if dataclasses.is_dataclass(util_res) else dict(vars(util_res))

    return audit_res, util_res


def _run_or_load_experiment(
    run_id: str,
    method: str,
    seed: int,
    epsilon: Optional[float],
    delta: float,
    output_dir: Path,
    train_fn: Callable[[], tuple[Any, Dict[str, Any]]],
    tokenizer: Any,
    forget_split: List[Dict[str, Any]],
    retain_split: List[Dict[str, Any]],
    holdout_split: List[Dict[str, Any]],
    eval_cfg: Dict[str, Any],
    device: str,
    logger: CryptographicAuditLogger,
    force: bool = False,
    keep_model_in_memory: bool = False,
    ref_member_scores: Optional[List[float]] = None,
) -> tuple[Dict[str, Any], Optional[Any]]:
    """Run or resume a single (method, seed, epsilon) cell without skipping audit/utility."""
    run_file = output_dir / "runs" / f"{run_id}.json"
    ckpt_dir = output_dir / "checkpoints" / run_id
    run_file.parent.mkdir(parents=True, exist_ok=True)

    record: Dict[str, Any] = {}
    if run_file.exists() and not force:
        record = json.loads(run_file.read_text(encoding="utf-8"))

    has_train = "train_metrics" in record
    has_eval = "audit" in record and "utility" in record

    if has_train and has_eval and not keep_model_in_memory:
        logger.log_event(
            "csr_run_resumed",
            {"run_id": run_id, "method": method, "seed": seed, "epsilon": epsilon},
        )
        return record, None

    set_all_seeds(seed)
    model = None

    if has_train and ckpt_dir.exists() and not force:
        dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(
            str(ckpt_dir), torch_dtype=dtype, low_cpu_mem_usage=True
        ).to(device)
        train_metrics = record["train_metrics"]
    else:
        if device == "cuda":
            torch.cuda.reset_peak_memory_stats()
        t0 = time.perf_counter()
        model, train_metrics = train_fn()
        train_metrics.setdefault("wall_time_sec", round(time.perf_counter() - t0, 4))
        if device == "cuda":
            train_metrics.setdefault(
                "peak_gpu_memory_mb",
                round(torch.cuda.max_memory_allocated() / (1024 ** 2), 2),
            )
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        try:
            model.save_pretrained(str(ckpt_dir))
        except Exception as exc:
            train_metrics["checkpoint_warning"] = str(exc)

    if not has_eval or force:
        audit_res, util_res = _evaluate_model(
            model=model,
            tokenizer=tokenizer,
            forget_split=forget_split,
            retain_split=retain_split,
            holdout_split=holdout_split,
            eval_cfg=eval_cfg,
            device=device,
            ref_member_scores=ref_member_scores,
        )
    else:
        audit_res = record["audit"]
        util_res = record["utility"]

    record = {
        "run_id": run_id,
        "method": method,
        "seed": seed,
        "epsilon": epsilon,
        "delta": delta,
        "device": device,
        "train_metrics": train_metrics,
        "audit": audit_res,
        "utility": util_res,
    }
    run_file.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    pr2_band = float(eval_cfg.get("pr2_band", 0.10))
    auc_val = audit_res.get("auc")
    pr2_pass = auc_val is not None and abs(float(auc_val) - 0.5) <= pr2_band
    if method == "exact_retrain" or (pr2_pass and bool(util_res.get("nfr4_pass"))):
        shred_info = shred_checkpoint(ckpt_dir)
        record["ModelCheckpoint"] = shred_info
        run_file.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")
    eps_tag = f"eps{epsilon}" if epsilon is not None else "na"
    sweep_json = ROOT / "results" / f"sweep_seed_{seed}_{method}_{eps_tag}.json"
    sweep_json.parent.mkdir(parents=True, exist_ok=True)
    sweep_json.write_text(json.dumps(record, indent=2, default=str), encoding="utf-8")

    logger.log_event(
        "csr_run_completed",
        {
            "run_id": run_id,
            "method": method,
            "seed": seed,
            "epsilon": epsilon,
            "auc": audit_res.get("auc"),
            "nfr4_pass": util_res.get("nfr4_pass"),
        },
    )

    if not keep_model_in_memory:
        del model
        if device == "cuda":
            torch.cuda.empty_cache()
        return record, None

    return record, model


def main() -> None:
    parser = argparse.ArgumentParser(description="Run CSR Differential Privacy Unlearning Sweep.")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "csr_sweep_config.json")
    parser.add_argument("--output-dir", "--output_dir", dest="output_dir", type=Path, default=ROOT / "results" / "csr_sweep")
    parser.add_argument("--ledger", type=Path, default=ROOT / "results" / "csr_audit_ledger.jsonl")
    parser.add_argument("--model-name", type=str, default=None, help="Override base model (e.g. sshleifer/tiny-gpt2)")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Override seed list")
    parser.add_argument("--epsilons", type=float, nargs="+", default=None, help="Override DP2U epsilon grid")
    parser.add_argument("--max-samples", type=int, default=None, help="Cap split sizes for fast smoke tests")
    parser.add_argument("--epochs", type=int, default=None, help="Override unlearning epochs")
    parser.add_argument("--device", type=str, default="auto", help="cuda | cpu | auto")
    parser.add_argument("--force", action="store_true", help="Re-run even if outputs already exist")
    args = parser.parse_args()

    cfg = json.loads(args.config.read_text(encoding="utf-8"))
    device = _resolve_device(args.device)

    model_name = args.model_name or cfg.get("model_name", "microsoft/phi-2")
    seeds: List[int] = args.seeds or cfg.get("seeds", [42, 101, 202, 303, 404, 505])
    epsilons: List[float] = args.epsilons or cfg.get("epsilons", [1.0, 2.0, 4.0])
    delta: float = float(cfg.get("delta", 1e-5))
    lora_cfg: Dict[str, Any] = cfg.get("lora", {"r": 8, "alpha": 16})
    dp2u_epochs: int = int(args.epochs or cfg.get("dp2u_epochs", 3))
    ga_dp_eps: float = float(cfg.get("ga_dp_epsilon", 4.0))
    batch_size: int = int(cfg.get("batch_size", 8))
    max_length: int = int(cfg.get("max_length", 256))
    lr: float = float(cfg.get("learning_rate", 2e-4))
    eval_cfg: Dict[str, Any] = copy.deepcopy(cfg.get("evaluation", {}))

    if args.max_samples:
        eval_cfg["utility_sample_size"] = min(eval_cfg.get("utility_sample_size", 200), args.max_samples)
        eval_cfg["bootstrap_replicates"] = min(eval_cfg.get("bootstrap_replicates", 1000), 50)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    logger = CryptographicAuditLogger(str(args.ledger))

    logger.log_event(
        "csr_sweep_started",
        {"model_name": model_name, "seeds": seeds, "epsilons": epsilons, "device": device},
    )
    _verify_pr1_boundary(logger)

    splits, _ = read_cache()
    forget_split = list(splits["forget10"])
    retain_split = list(splits["retain90"])
    holdout_split = list(splits["holdout10"])

    if args.max_samples:
        forget_split = forget_split[: args.max_samples]
        retain_split = retain_split[: args.max_samples]
        holdout_split = holdout_split[: args.max_samples]

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    all_records: List[Dict[str, Any]] = []
    dp2u_eps4_by_seed: Dict[int, Dict[str, Any]] = {}

    for seed in seeds:
        set_all_seeds(seed)
        forget_loader = build_dataloader(
            forget_split, tokenizer, batch_size=batch_size, max_length=max_length, shuffle=True, seed=seed
        )
        retain_loader = build_dataloader(
            retain_split, tokenizer, batch_size=batch_size, max_length=max_length, shuffle=True, seed=seed
        )
        full_loader = build_dataloader(
            forget_split + retain_split,
            tokenizer,
            batch_size=batch_size,
            max_length=max_length,
            shuffle=True,
            seed=seed,
        )

        # 1. Standard Finetune (Target / Pre-unlearning baseline)
        def _train_std() -> tuple[Any, Dict[str, Any]]:
            m = _load_base_model(model_name, lora_cfg, device)
            res = _invoke_with_signature(
                run_standard_finetune,
                model=m,
                train_loader=full_loader,
                dataloader=full_loader,
                epochs=dp2u_epochs,
                lr=lr,
                learning_rate=lr,
                device=device,
                seed=seed,
            )
            return _extract_model_and_metrics(res, m)

        std_rec, trained_std_model = _run_or_load_experiment(
            run_id=f"standard_finetune_s{seed}",
            method="standard_finetune",
            seed=seed,
            epsilon=None,
            delta=delta,
            output_dir=args.output_dir,
            train_fn=_train_std,
            tokenizer=tokenizer,
            forget_split=forget_split,
            retain_split=retain_split,
            holdout_split=holdout_split,
            eval_cfg=eval_cfg,
            device=device,
            logger=logger,
            force=args.force,
            keep_model_in_memory=False,
        )
        all_records.append(std_rec)
        std_ckpt = args.output_dir / "checkpoints" / f"standard_finetune_s{seed}"

        def _clone_std_model() -> Any:
            if trained_std_model is not None:
                return copy.deepcopy(trained_std_model).to(device)
            if std_ckpt.exists():
                from peft import PeftModel
                dtype = torch.float16 if str(device).startswith("cuda") else torch.float32
                base = AutoModelForCausalLM.from_pretrained(
                    model_name, torch_dtype=dtype, low_cpu_mem_usage=True
                )
                m = PeftModel.from_pretrained(base, str(std_ckpt), is_trainable=True)
                if hasattr(m, "gradient_checkpointing_enable"):
                    m.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
                if hasattr(m, "enable_input_require_grads"):
                    m.enable_input_require_grads()
                return m.to(device)
            return _load_base_model(model_name, lora_cfg, device)

        # 2. Exact Retrain (E6 Gold Standard on Retain90 only)
        def _train_exact() -> tuple[Any, Dict[str, Any]]:
            m = _load_base_model(model_name, lora_cfg, device)
            res = _invoke_with_signature(
                run_exact_retrain,
                fresh_lora_model=m,
                model=m,
                retain_loader=retain_loader,
                train_loader=retain_loader,
                epochs=dp2u_epochs,
                lr=lr,
                learning_rate=lr,
                device=device,
                seed=seed,
            )
            return _extract_model_and_metrics(res, m)

        exact_rec, _ = _run_or_load_experiment(
            run_id=f"exact_retrain_s{seed}",
            method="exact_retrain",
            seed=seed,
            epsilon=0.0,
            delta=delta,
            output_dir=args.output_dir,
            train_fn=_train_exact,
            tokenizer=tokenizer,
            forget_split=forget_split,
            retain_split=retain_split,
            holdout_split=holdout_split,
            eval_cfg=eval_cfg,
            device=device,
            logger=logger,
            force=args.force,
        )
        all_records.append(exact_rec)
        exact_ref_scores = exact_rec.get("audit", {}).get("hamiatcm_scores")

        # 3. Unconstrained Gradient Ascent (GA)
        def _train_ga() -> tuple[Any, Dict[str, Any]]:
            m = _clone_std_model()
            res = _invoke_with_signature(
                run_gradient_ascent,
                model=m,
                forget_loader=forget_loader,
                retain_loader=retain_loader,
                epochs=dp2u_epochs,
                lr=lr,
                learning_rate=lr,
                device=device,
                seed=seed,
            )
            return _extract_model_and_metrics(res, m)

        ga_rec, _ = _run_or_load_experiment(
            run_id=f"gradient_ascent_s{seed}",
            method="gradient_ascent",
            seed=seed,
            epsilon=None,
            delta=delta,
            output_dir=args.output_dir,
            train_fn=_train_ga,
            tokenizer=tokenizer,
            forget_split=forget_split,
            retain_split=retain_split,
            holdout_split=holdout_split,
            eval_cfg=eval_cfg,
            device=device,
            logger=logger,
            force=args.force,
            ref_member_scores=exact_ref_scores,
        )
        all_records.append(ga_rec)

        # 4. GA-DP Baseline (epsilon = 4.0)
        def _train_ga_dp() -> tuple[Any, Dict[str, Any]]:
            m = _clone_std_model()
            res = _invoke_with_signature(
                run_ga_dp,
                dp_base_model=m,
                model=m,
                forget_loader=forget_loader,
                retain_loader=retain_loader,
                epsilon=ga_dp_eps,
                target_epsilon=ga_dp_eps,
                delta=delta,
                target_delta=delta,
                epochs=dp2u_epochs,
                lr=lr,
                learning_rate=lr,
                device=device,
                seed=seed,
            )
            return _extract_model_and_metrics(res, m)

        ga_dp_rec, _ = _run_or_load_experiment(
            run_id=f"ga_dp_eps{ga_dp_eps}_s{seed}",
            method="ga_dp",
            seed=seed,
            epsilon=ga_dp_eps,
            delta=delta,
            output_dir=args.output_dir,
            train_fn=_train_ga_dp,
            tokenizer=tokenizer,
            forget_split=forget_split,
            retain_split=retain_split,
            holdout_split=holdout_split,
            eval_cfg=eval_cfg,
            device=device,
            logger=logger,
            force=args.force,
            ref_member_scores=exact_ref_scores,
        )
        all_records.append(ga_dp_rec)

        # 5. DP2U across epsilon in {1.0, 2.0, 4.0} (never skips audit/utility on eps=4.0)
        for eps in epsilons:
            eps_val = float(eps)

            def _train_dp2u(target_eps: float = eps_val) -> tuple[Any, Dict[str, Any]]:
                m = _clone_std_model()
                res = _invoke_with_signature(
                    run_dp2unlearning,
                    model=m,
                    forget_loader=forget_loader,
                    retain_loader=retain_loader,
                    epsilon=target_eps,
                    target_epsilon=target_eps,
                    delta=delta,
                    target_delta=delta,
                    epochs=dp2u_epochs,
                    lr=lr,
                    learning_rate=lr,
                    device=device,
                    seed=seed,
                )
                return _extract_model_and_metrics(res, m)

            dp2u_rec, _ = _run_or_load_experiment(
                run_id=f"dp2u_eps{eps_val}_s{seed}",
                method="dp2u",
                seed=seed,
                epsilon=eps_val,
                delta=delta,
                output_dir=args.output_dir,
                train_fn=_train_dp2u,
                tokenizer=tokenizer,
                forget_split=forget_split,
                retain_split=retain_split,
                holdout_split=holdout_split,
                eval_cfg=eval_cfg,
                device=device,
                logger=logger,
                force=args.force,
                ref_member_scores=exact_ref_scores,
            )
            all_records.append(dp2u_rec)

            if abs(eps_val - 4.0) < 1e-9:
                dp2u_eps4_by_seed[seed] = dp2u_rec

        if trained_std_model is not None:
            del trained_std_model
            if device == "cuda":
                torch.cuda.empty_cache()

    summary = {
        "model_name": model_name,
        "device": device,
        "seeds": seeds,
        "epsilons": epsilons,
        "delta": delta,
        "total_runs": len(all_records),
        "dp2u_eps4_captured_seeds": sorted(dp2u_eps4_by_seed.keys()),
        "records": all_records,
    }
    summary_path = args.output_dir / "csr_sweep_results.json"
    summary_path.write_text(json.dumps(summary, indent=2, default=str), encoding="utf-8")

    logger.log_event(
        "csr_sweep_finished",
        {
            "total_runs": len(all_records),
            "dp2u_eps4_captured_seeds": sorted(dp2u_eps4_by_seed.keys()),
            "summary_path": str(summary_path),
        },
    )
    print(f"[CSR Sweep] Completed {len(all_records)} runs -> {summary_path}")


if __name__ == "__main__":
    main()