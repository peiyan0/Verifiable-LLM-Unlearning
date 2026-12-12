"""Independent membership-inference audit probe (FR4, TB4 trust boundary).

Real code paths only: scores come from model forward passes supplied by the
caller; no random distributions are generated here (ds.md F1/F4).

Implements ds.md A6: confidence intervals use an **author-clustered** bootstrap
(resample authors, not records), matching Proposal Sec. 5.4.

CSR additions (Phases 3-4, E5, E7):
* HAMIATCM-adapted 5-query synonym-substitution probe (deterministic, WordNet-based).
* LiRA-style reference-calibrated MIA using the E6 exact-retrain checkpoint scores.
* TPR@1%FPR reporting and 1,000-replicate author-clustered 95% bootstrap CIs.

Score polarity is preserved from the verified Assignment-2 implementation:
answer-only log-probability with prompt tokens masked to -100, HIGHER = more
member-like (regression-tested in ``tests/test_score_polarity.py``).
"""
from __future__ import annotations

import random
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve

try:  # package import (tests/scripts) or flat execution (Colab `%%writefile` cells)
    from .paths import save_json
except ImportError:  # pragma: no cover
    from paths import save_json  # type: ignore


# ------------------------------------------------------------------ HAMIATCM
def _ensure_wordnet():
    import nltk
    from nltk.corpus import wordnet

    try:
        wordnet.synsets("book")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)


def generate_synonym_paraphrases(text: str, n_queries: int = 5, seed: int = 42) -> List[str]:
    """HAMIATCM-adapted 5-query deterministic synonym substitution (query 0 = original)."""
    import nltk
    from nltk.corpus import wordnet

    _ensure_wordnet()
    rng = random.Random(seed)
    queries = [text]
    words = text.split()

    for _ in range(n_queries - 1):
        new_words = list(words)
        candidates = [i for i, w in enumerate(words) if len(w) > 4 and w.isalpha()]
        rng.shuffle(candidates)
        replaced = 0
        for idx in candidates:
            syns = wordnet.synsets(words[idx])
            lemmas = [
                l.name().replace("_", " ")
                for s in syns for l in s.lemmas()
                if l.name().lower() != words[idx].lower() and "_" not in l.name()
            ]
            if lemmas:
                new_words[idx] = rng.choice(lemmas)
                replaced += 1
            if replaced >= 2:
                break
        queries.append(" ".join(new_words))
    return queries


# ------------------------------------------------------------- log-probing
def sequence_logprob(model, tokenizer, question: str, answer: str, max_len: int = 256,
                     device: Optional[str] = None) -> float:
    """Answer-only mean log-probability of ``answer`` given ``question``.

    Prompt tokens are masked with label -100 so this is directly comparable to
    ``utility_evaluator.compute_record_loss`` (ds.md F9/C5).
    Higher = more "member-like" (verified polarity, tests/test_score_polarity.py).
    """
    import torch
    import torch.nn.functional as F

    prompt = f"Question: {question}\nAnswer: "
    full_text = prompt + answer

    dev = device if device is not None else next(model.parameters()).device
    prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
    enc = tokenizer(full_text, return_tensors="pt", truncation=True, max_length=max_len)

    input_ids = enc["input_ids"].to(dev)
    attention_mask = enc.get("attention_mask", torch.ones_like(input_ids)).to(dev)
    labels = input_ids.clone()
    prompt_len = min(len(prompt_ids), labels.shape[1] - 1)
    labels[:, :prompt_len] = -100

    with torch.no_grad():
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits

    shift_logits = logits[:, :-1, :].contiguous()
    shift_labels = labels[:, 1:].contiguous()

    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    mask = shift_labels != -100
    if int(mask.sum()) == 0:
        return -10.0

    token_lp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    return float(token_lp[mask].mean().item())


def compute_hamiatcm_scores(
    model,
    tokenizer,
    records: List[Dict[str, str]],
    n_queries: int = 5,
    seed: int = 42,
    device: Optional[str] = None,
) -> np.ndarray:
    """Averages answer-only log-prob across 5 synonym-substituted queries per QA record."""
    model.eval()
    scores = []
    for idx, rec in enumerate(records):
        q_variants = generate_synonym_paraphrases(rec["question"], n_queries=n_queries,
                                                  seed=seed + idx)
        lp_vals = [sequence_logprob(model, tokenizer, qv, rec["answer"], device=device)
                   for qv in q_variants]
        scores.append(float(np.mean(lp_vals)))
    return np.asarray(scores, dtype=np.float64)


# ------------------------------------------------------------ attack metrics
def compute_tpr_at_fpr(y_true: np.ndarray, y_score: np.ndarray, target_fpr: float = 0.01) -> float:
    """TPR of a member-vs-nonmember attack at a fixed FPR set on non-members."""
    fpr, tpr, _ = roc_curve(y_true, y_score)
    idx = np.where(fpr <= target_fpr)[0]
    return float(tpr[idx[-1]]) if len(idx) > 0 else 0.0


def author_clustered_bootstrap(
    member_scores: np.ndarray,
    nonmember_scores: np.ndarray,
    records_per_author: int = 20,
    n_replicates: int = 1000,
    seed: int = 42,
) -> Dict[str, Tuple[float, float]]:
    """Author-clustered 95% bootstrap CIs for MIA AUC and TPR@1%FPR.

    Resamples whole author blocks (TOFU emits exactly ``records_per_author`` QA
    pairs per fictitious author), never individual records — ds.md A6.
    """
    rng = np.random.default_rng(seed)
    member_scores = np.asarray(member_scores, dtype=np.float64)
    nonmember_scores = np.asarray(nonmember_scores, dtype=np.float64)
    n_mem_authors = len(member_scores) // records_per_author
    n_non_authors = len(nonmember_scores) // records_per_author
    if n_mem_authors < 1 or n_non_authors < 1:
        raise ValueError("Not enough records for author-clustered bootstrap")

    mem_blocks = member_scores[: n_mem_authors * records_per_author].reshape(n_mem_authors, records_per_author)
    non_blocks = nonmember_scores[: n_non_authors * records_per_author].reshape(n_non_authors, records_per_author)

    aucs, tprs = [], []
    for _ in range(n_replicates):
        m_idx = rng.integers(0, n_mem_authors, size=n_mem_authors)
        n_idx = rng.integers(0, n_non_authors, size=n_non_authors)
        m_s = mem_blocks[m_idx].ravel()
        n_s = non_blocks[n_idx].ravel()
        y_true = np.concatenate([np.ones_like(m_s), np.zeros_like(n_s)])
        y_score = np.concatenate([m_s, n_s])
        if len(np.unique(y_score)) < 2:
            continue
        aucs.append(roc_auc_score(y_true, y_score))
        tprs.append(compute_tpr_at_fpr(y_true, y_score, 0.01))

    return {
        "auc_ci95": (round(float(np.percentile(aucs, 2.5)), 4), round(float(np.percentile(aucs, 97.5)), 4)),
        "tpr_1fpr_ci95": (round(float(np.percentile(tprs, 2.5)), 4), round(float(np.percentile(tprs, 97.5)), 4)),
    }


# ------------------------------------------------------- CSR evaluation API
def evaluate_audit_metrics(
    target_model,
    tokenizer,
    forget_records: List[Dict[str, str]],
    holdout_records: List[Dict[str, str]],
    ref_member_scores: Optional[np.ndarray] = None,
    ref_nonmember_scores: Optional[np.ndarray] = None,
    n_queries: int = 5,
    n_replicates: int = 1000,
    seed: int = 42,
    device: Optional[str] = None,
    score_fn=None,
    records_per_author: int = 20,
    n_boot: Optional[int] = None,
) -> Dict[str, Any]:
    """Runs HAMIATCM 5-query MIA and (when E6 reference scores are supplied) LiRA-style calibrated MIA.

    ``score_fn(model, tokenizer, row) -> float`` overrides the HAMIATCM scorer
    (used by the offline regression tests); when omitted the 5-query
    synonym-substitution probe is used.  ``n_boot`` is accepted as an alias of
    ``n_replicates`` for backward compatibility with the A2 pilot scripts/tests.
    """
    n_replicates = n_boot or n_replicates

    # Group rows by author cluster so both the block-based (CSR) bootstrap and
    # the legacy dict-keyed (A2) bootstrap see the true clustering.
    def _cluster_key(i, r):
        ac = r.get("author_cluster")
        if isinstance(ac, str) and "#" in ac:
            try:  # tofu_data emits "<split>#block<k>"; blocks hold exactly 20 rows
                return int(int(ac.rsplit("#block", 1)[1]) * records_per_author)
            except ValueError:
                pass
        return i * records_per_author

    if score_fn is not None:
        mem_scores = np.asarray([score_fn(target_model, tokenizer, r) for r in forget_records],
                                dtype=np.float64)
        non_scores = np.asarray([score_fn(target_model, tokenizer, r) for r in holdout_records],
                                dtype=np.float64)
    else:
        mem_scores = compute_hamiatcm_scores(target_model, tokenizer, forget_records,
                                             n_queries, seed, device)
        non_scores = compute_hamiatcm_scores(target_model, tokenizer, holdout_records,
                                             n_queries, seed + 10000, device)

    y_true = np.concatenate([np.ones_like(mem_scores), np.zeros_like(non_scores)])
    y_score = np.concatenate([mem_scores, non_scores])

    auc = float(roc_auc_score(y_true, y_score))
    tpr_1 = compute_tpr_at_fpr(y_true, y_score, 0.01)

    # Author-grouped dicts for the legacy A2 bootstrap / downstream consumers.
    f_by_a: Dict[Any, List[float]] = {}
    n_by_a: Dict[Any, List[float]] = {}
    for i, r in enumerate(forget_records):
        f_by_a.setdefault(_cluster_key(i, r), []).append(float(mem_scores[i]))
    for i, r in enumerate(holdout_records):
        n_by_a.setdefault(_cluster_key(i, r), []).append(float(non_scores[i]))
    try:
        legacy_boot = author_cluster_bootstrap(f_by_a, n_by_a, n_boot=n_replicates, seed=seed)
    except ValueError:
        legacy_boot = None

    # Block-based CSR bootstrap (falls back to the author-clustered dict form
    # when the score vectors are too short to fill whole author blocks).
    if len(mem_scores) >= records_per_author and len(non_scores) >= records_per_author:
        cis = author_clustered_bootstrap(mem_scores, non_scores, records_per_author,
                                         n_replicates, seed)
    elif legacy_boot is not None:
        cis = {
            "auc_ci95": (round(legacy_boot["ci_lower"], 4), round(legacy_boot["ci_upper"], 4)),
            "tpr_1fpr_ci95": (0.0, 1.0),
        }
    else:
        raise ValueError("Not enough records for any author-clustered bootstrap")

    result = {
        "MIA_AUC": round(auc, 4),
        "abs_auc_dev": round(abs(auc - 0.5), 4),
        "pr2_pass": bool(abs(auc - 0.5) <= 0.10),
        "TPR_at_1pct_FPR": round(tpr_1, 4),
        # CSR raw-score CIs (pair form) plus legacy dict form so both the A2
        # compliance tests and Phase-4 consumers keep working.
        "author_clustered_ci": list(cis["auc_ci95"]),
        "author_clustered_ci_pair": list(cis["auc_ci95"]),
        "tpr_1fpr_ci95": list(cis["tpr_1fpr_ci95"]),
        "raw_member_scores": mem_scores.tolist(),
        "raw_nonmember_scores": non_scores.tolist(),
        "scoring": ("HAMIATCM 5-query synonym-substitution, answer-only log-prob "
                    "(prompt masked with -100, higher = more member-like)"),
    }
    if legacy_boot is not None:
        result["author_clustered_bootstrap"] = legacy_boot
        result["author_clustered_ci"] = legacy_boot

    # LiRA-style reference calibration: s_cal(x) = log p_target(x) - log p_ref(x)
    if ref_member_scores is not None and ref_nonmember_scores is not None:
        cal_mem = mem_scores - np.asarray(ref_member_scores, dtype=np.float64)
        cal_non = non_scores - np.asarray(ref_nonmember_scores, dtype=np.float64)
        cal_score = np.concatenate([cal_mem, cal_non])
        cal_auc = float(roc_auc_score(y_true, cal_score))
        cal_tpr = compute_tpr_at_fpr(y_true, cal_score, 0.01)
        cal_cis = author_clustered_bootstrap(cal_mem, cal_non, records_per_author, n_replicates, seed)
        result["lira_calibrated"] = {
            "MIA_AUC": round(cal_auc, 4),
            "abs_auc_dev": round(abs(cal_auc - 0.5), 4),
            "pr2_pass": bool(abs(cal_auc - 0.5) <= 0.10),
            "TPR_at_1pct_FPR": round(cal_tpr, 4),
            "author_clustered_ci": list(cal_cis["auc_ci95"]),
            "tpr_1fpr_ci95": list(cal_cis["tpr_1fpr_ci95"]),
        }

    return result


# ------------------------------------------- legacy A2 helpers (kept for pilot)
def mia_scores_to_arrays(score_pairs):
    """score_pairs: iterable of (label, score) with label 1 = forget(member)."""
    y = np.array([p[0] for p in score_pairs], dtype=int)
    s = np.array([p[1] for p in score_pairs], dtype=float)
    return y, s


def auc_forget_vs_nonmember(forget_scores, nonmember_scores) -> dict:
    """AUC where the positive class is 'forget record'. Chance level = 0.5."""
    y = np.r_[np.ones(len(forget_scores)), np.zeros(len(nonmember_scores))]
    s = np.r_[np.asarray(forget_scores, dtype=float), np.asarray(nonmember_scores, dtype=float)]
    if len(np.unique(y)) < 2:
        raise ValueError("Both forget and non-member samples are required")
    return {"MIA_AUC": float(roc_auc_score(y, s)), "n_forget": int(len(forget_scores)),
            "n_nonmember": int(len(nonmember_scores))}


def tpr_at_fpr(forget_scores, nonmember_scores, target_fpr: float = 0.01) -> float:
    """TPR of a member-vs-nonmember attack at a fixed FPR set on non-members."""
    f = np.asarray(forget_scores, dtype=float)
    h = np.asarray(nonmember_scores, dtype=float)
    thr = float(np.quantile(h, 1.0 - target_fpr))
    return float((f >= thr).mean())


def author_cluster_bootstrap(forget_by_author, nonmember_by_author, n_boot: int = 1000,
                             seed: int = 42, alpha: float = 0.05) -> dict:
    """95% CI for MIA AUC by resampling AUTHORS with replacement (ds.md A6).

    Parameters map author_id -> array of scores. The effective sample size is the
    number of authors per side, which is what the proposal's Sec. 5.4 requires.
    """
    rng = np.random.default_rng(seed)
    fa, ha = list(forget_by_author.keys()), list(nonmember_by_author.keys())
    if not fa or not ha:
        raise ValueError("Empty author groups - cannot bootstrap")
    aucs = []
    for _ in range(n_boot):
        fs_idx = rng.choice(fa, size=len(fa), replace=True)
        hs_idx = rng.choice(ha, size=len(ha), replace=True)
        fs = np.concatenate([np.asarray(forget_by_author[a], dtype=float) for a in fs_idx])
        hs = np.concatenate([np.asarray(nonmember_by_author[a], dtype=float) for a in hs_idx])
        try:
            aucs.append(roc_auc_score(np.r_[np.ones(len(fs)), np.zeros(len(hs))], np.r_[fs, hs]))
        except ValueError:
            continue
    if len(aucs) < max(50, n_boot // 10):
        raise ValueError("Too few valid bootstrap replicates to report a CI")
    lo, hi = np.percentile(aucs, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return {
        "bootstrap_method": "author-clustered (resample authors with replacement)",
        "n_authors_forget": len(fa),
        "n_authors_nonmember": len(ha),
        "n_replicates_used": len(aucs),
        "auc_mean": float(np.mean(aucs)),
        "ci_lower": float(lo),
        "ci_upper": float(hi),
        "alpha": alpha,
    }


def write_audit_result(name: str, metrics: dict, extra: dict | None = None) -> str:
    payload = dict(extra or {})
    payload.update(metrics)
    p = save_json(name, payload)
    return str(p)
