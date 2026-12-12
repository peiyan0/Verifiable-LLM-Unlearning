"""Integration tests for CSR dataloader, vectorized stats, and WP6 Ed25519 compliance."""

from pathlib import Path
from transformers import AutoTokenizer

from scripts.run_stats_and_plots import cliffs_delta, safe_wilcoxon
from src.audit_logger import CryptographicAuditLogger
from src.cert_signer import Ed25519CertificateSigner, verify_certificate
from src.rights_handlers import DataSubjectRightsHandler, RightsRequest
from src.tofu_data import build_dataloader


def test_build_dataloader_masks_prompt_with_minus_100():
    tok = AutoTokenizer.from_pretrained("sshleifer/tiny-gpt2")
    records = [
        {"question": "Who wrote Solar Wind?", "answer": "Elena Vance."},
        {"question": "Where was Kai born?", "answer": "Reykjavik."},
    ]
    loader = build_dataloader(records, tok, batch_size=2, max_length=64, shuffle=True, seed=42)
    batch = next(iter(loader))
    assert set(batch.keys()) == {"input_ids", "attention_mask", "labels"}
    assert batch["input_ids"].shape[0] == 2
    assert (batch["labels"] == -100).any()
    assert (batch["labels"] != -100).any()


def test_vectorized_cliffs_delta_and_zero_diff_wilcoxon():
    d_large, mag = cliffs_delta([0.9, 0.95, 0.92], [0.5, 0.52, 0.48])
    assert d_large == 1.0
    assert mag == "large"

    w_zero = safe_wilcoxon([0.5, 0.5, 0.5], [0.5, 0.5, 0.5])
    assert w_zero["p_value"] == 1.0
    assert w_zero["status"] == "all_zero_differences"


def test_wp6_ed25519_ledger_certs_and_erasure_workflow(tmp_path: Path):
    ledger_path = tmp_path / "wp6_ledger.jsonl"
    key_path = tmp_path / "issuer.ed25519.pem"

    logger = CryptographicAuditLogger(ledger_path)
    signer = Ed25519CertificateSigner(key_path=key_path)
    handler = DataSubjectRightsHandler(audit_logger=logger, cert_signer=signer)

    req = RightsRequest(
        request_id="REQ-2026-001",
        subject_id="author-42",
        right_type="erasure",
        target_records=[{"question": "Q1", "answer": "A1"}],
    )
    outcome = handler.handle_erasure_request(req)
    assert outcome.status == "fulfilled"
    assert outcome.within_sla is True
    assert outcome.certificate is not None
    assert verify_certificate(outcome.certificate, public_key=signer.public_key) is True

    chain = logger.verify_chain()
    assert chain["valid"] is True
    assert chain["entries_checked"] == 1