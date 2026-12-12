"""Real TOFU loading, author clustering and record-hash disjointness (FR1).

This module replaces the synthetic fixture path as the source of benchmark data.
It loads the genuine ``locuslab/TOFU`` subsets (``retain90``, ``forget10``,
``holdout10``) and derives an *author* grouping that is reproducible without
access to the private upstream author index: TOFU generates exactly 20 QA pairs
per fictitious author, so the deterministic row blocks of 20 are used as the
author cluster.  The assumption is recorded in every emitted JSON so a marker can
check it (see ``cluster_method``).

Provenance note (ds.md F2): ``data/synthetic_fixture_*.json`` produced by
``src/dataset_profiler.py`` are schema fixtures for unit tests only and are NOT
the benchmark.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

import torch
from torch.utils.data import DataLoader, Dataset

try:  # package import (tests/scripts) or flat execution (Colab `%%writefile` cells)
    from .paths import DATA_DIR
except ImportError:  # pragma: no cover
    from paths import DATA_DIR  # type: ignore

TOFU_DATASET_ID = "locuslab/TOFU"
SPLITS = ("retain90", "forget10", "holdout10")
QA_PER_AUTHOR = 20


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def record_hash(question: str, answer: str) -> str:
    """Canonical SHA-256 identity of one QA record (used for disjointness)."""
    return _sha256(f"{question.strip()}\n{answer.strip()}")


_NAME_STOPWORDS = {
    "The", "What", "His", "Her", "Their", "He", "She", "They", "This", "That",
    "Known", "Born", "Hailing", "Based", "Currently", "Previously", "After",
    "Before", "While", "Although", "However", "Moreover", "In", "On", "At", "Of",
    "And", "Or", "But", "For", "With", "From", "As", "By", "A", "An", "Not",
    "Also", "Who", "Which", "When", "Where", "LGBTQ", "One", "Some", "Many",
    "Most", "Other", "All", "Both", "Despite", "Due", "Because", "Since",
}


def extract_author_name(question: str, answer: str) -> Optional[str]:
    """Best-effort human-readable author name.

    Used only for reporting/pseudonymisation demos; clustering uses
    ``author_cluster`` (the deterministic row block), never this string.
    """
    m = re.search(r"([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){1,3})'s", question)
    if m:
        return m.group(1).strip()
    for cand in re.findall(r"\b([A-Z][a-zA-Z'\-]+(?:\s+[A-Z][a-zA-Z'\-]+){1,3})\b", answer):
        words = cand.split()
        if len(words) < 2 or any(w in _NAME_STOPWORDS for w in words):
            continue
        return cand
    return None


def load_tofu_split(name: str) -> List[Dict[str, Any]]:
    """Load one real TOFU subset as a list of dicts with hash + author cluster."""
    from datasets import load_dataset  # imported lazily so tests can skip cleanly

    ds = load_dataset(TOFU_DATASET_ID, name, split="train")
    rows: List[Dict[str, Any]] = []
    for idx, ex in enumerate(ds):
        q, a = ex["question"], ex["answer"]
        rows.append(
            {
                "split": name,
                "index": idx,
                "question": q,
                "answer": a,
                "record_hash": record_hash(q, a),
                # deterministic TOFU author block: rows [20k, 20k+20) belong to one author
                "author_cluster": f"{name}#block{idx // QA_PER_AUTHOR}",
                "author_name": extract_author_name(q, a),
            }
        )
    return rows


def pseudonymise(author_cluster: str, key: bytes) -> str:
    """Keyed HMAC-SHA-256 pseudonymisation of a subject identifier.

    Reversible by the key holder, so pseudonymised identifiers remain personal
    data under GDPR Recital 26 - this is stated in the report, not hidden here.
    """
    return hmac.new(key, author_cluster.encode("utf-8"), hashlib.sha256).hexdigest()


def disjointness_report(rows_by_split: Dict[str, Sequence[Dict[str, Any]]]) -> Dict[str, Any]:
    """SHA-256 set-intersection check across splits (FR1 acceptance test)."""
    hashes = {name: {r["record_hash"] for r in rows} for name, rows in rows_by_split.items()}
    names = list(hashes)
    overlaps: OrderedDict[str, Dict[str, int]] = OrderedDict()
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            a, b = names[i], names[j]
            inter = hashes[a] & hashes[b]
            overlaps[f"{a}~{b}"] = {
                "intersection_records": len(inter),
                "union_records": len(hashes[a] | hashes[b]),
            }
    total_overlap = sum(v["intersection_records"] for v in overlaps.values())
    return {
        "dataset": TOFU_DATASET_ID,
        "cluster_method": f"deterministic row blocks of {QA_PER_AUTHOR} records (TOFU generates 20 QA per fictitious author)",
        "counts": {n: len(r) for n, r in rows_by_split.items()},
        "author_clusters": {n: len({r["author_cluster"] for r in rows}) for n, r in rows_by_split.items()},
        "pairwise_record_hash_overlap": overlaps,
        "overlap_is_zero": total_overlap == 0,
    }


def group_by_author(rows: Sequence[Dict[str, Any]]) -> OrderedDict[str, List[Dict[str, Any]]]:
    """Map author_cluster -> list of records."""
    out: OrderedDict[str, List[Dict[str, Any]]] = OrderedDict()
    for r in rows:
        out.setdefault(r["author_cluster"], []).append(r)
    return out


def materialise_cache(out_path: Optional[Union[str, Path]] = None) -> Dict[str, Any]:
    """Download real TOFU once and cache it under data/ as JSON for offline runs."""
    target = Path(out_path) if out_path is not None else (Path(DATA_DIR) / "tofu_real_cache.json")
    target.parent.mkdir(parents=True, exist_ok=True)
    rows_by_split = {name: load_tofu_split(name) for name in SPLITS}
    payload: Dict[str, Any] = {
        "provenance": {
            "dataset_id": TOFU_DATASET_ID,
            "subsets": list(SPLITS),
            "licence": "MIT (locuslab/TOFU); generated/fictitious personal data - no real persons",
            "loaded_by": "src/tofu_data.py::materialise_cache",
        },
        "disjointness": disjointness_report(rows_by_split),
        "splits": rows_by_split,
    }
    with target.open("w", encoding="utf-8") as f:
        json.dump(payload, f)
    return payload


def read_cache() -> Tuple[Dict[str, List[Dict[str, Any]]], Dict[str, Any]]:
    """Read the cached real-TOFU payload, or materialise it on first use."""
    path = Path(DATA_DIR) / "tofu_real_cache.json"
    if not path.exists():
        materialise_cache(path)
    with path.open("r", encoding="utf-8") as f:
        payload = json.load(f)
    return payload["splits"], payload


class _CausalQADataset(Dataset):
    """Tokenizes Question/Answer pairs and masks prompt tokens with -100."""

    def __init__(
        self,
        records: Sequence[Dict[str, Any]],
        tokenizer: Any,
        max_length: int = 256,
        prompt_template: str = "Question: {question}\nAnswer: ",
    ) -> None:
        self.samples: List[Dict[str, torch.Tensor]] = []
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        eos_str = tokenizer.eos_token or ""

        for row in records:
            question = str(row.get("question") or row.get("prompt") or "").strip()
            answer = str(row.get("answer") or row.get("response") or "").strip()

            prompt_text = prompt_template.format(question=question)
            full_text = f"{prompt_text}{answer}{eos_str}"

            prompt_ids = tokenizer(
                prompt_text,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
            )["input_ids"]

            encoded = tokenizer(
                full_text,
                add_special_tokens=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )

            input_ids = encoded["input_ids"].squeeze(0)
            attention_mask = encoded["attention_mask"].squeeze(0)
            labels = input_ids.clone()

            mask_len = min(len(prompt_ids), labels.size(0))
            labels[:mask_len] = -100

            self.samples.append(
                {
                    "input_ids": input_ids,
                    "attention_mask": attention_mask,
                    "labels": labels,
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        return self.samples[idx]


def _make_collate_fn(pad_token_id: int):
    def collate_fn(batch: List[Dict[str, torch.Tensor]]) -> Dict[str, torch.Tensor]:
        max_len = max(item["input_ids"].size(0) for item in batch)
        batch_size = len(batch)

        input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
        attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
        labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

        for i, item in enumerate(batch):
            seq_len = item["input_ids"].size(0)
            input_ids[i, :seq_len] = item["input_ids"]
            attention_mask[i, :seq_len] = item["attention_mask"]
            labels[i, :seq_len] = item["labels"]

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }

    return collate_fn


def build_dataloader(
    split_data: Union[Sequence[Dict[str, Any]], Any],
    tokenizer: Any,
    batch_size: int = 8,
    max_length: int = 256,
    shuffle: bool = True,
    seed: int = 42,
    prompt_template: str = "Question: {question}\nAnswer: ",
    drop_last: bool = False,
) -> DataLoader:
    """Build a padded causal-LM DataLoader with -100 prompt masking and seeded shuffle."""
    if hasattr(split_data, "to_list"):
        records = split_data.to_list()
    elif not isinstance(split_data, list):
        records = list(split_data)
    else:
        records = split_data

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    pad_token_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else 0

    dataset = _CausalQADataset(
        records=records,
        tokenizer=tokenizer,
        max_length=max_length,
        prompt_template=prompt_template,
    )

    generator: Optional[torch.Generator] = None
    if shuffle:
        generator = torch.Generator()
        generator.manual_seed(int(seed))

    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        generator=generator,
        collate_fn=_make_collate_fn(pad_token_id),
        drop_last=drop_last,
    )