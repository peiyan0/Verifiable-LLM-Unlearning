"""Tamper-Evident Hash-Chained & Ed25519-Signed Audit Ledger (WP6)."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

from src.cert_signer import (
    canonical_json_bytes,
    load_or_create_ed25519_keypair,
    public_key_from_b64,
    public_key_to_b64,
)

GENESIS_HASH = "0" * 64


class CryptographicAuditLogger:
    """Append-only JSONL ledger protected by SHA-256 hash chaining + Ed25519 signatures."""

    def __init__(
        self,
        log_filepath: Union[str, Path] = Path("src/audit_ledger.jsonl"),
        private_key: Optional[Ed25519PrivateKey] = None,
        key_path: Optional[Union[str, Path]] = None,
    ) -> None:
        self.log_filepath = Path(log_filepath)
        self.log_filepath.parent.mkdir(parents=True, exist_ok=True)

        if private_key is not None:
            self.private_key = private_key
            self.public_key = private_key.public_key()
        else:
            default_key_path = key_path or self.log_filepath.with_suffix(".ed25519.pem")
            self.private_key, self.public_key = load_or_create_ed25519_keypair(default_key_path)

        self._seq, self._prev_hash = self._recover_tail_state()

    def _recover_tail_state(self) -> tuple[int, str]:
        if not self.log_filepath.exists():
            return 0, GENESIS_HASH
        lines = [
            ln.strip()
            for ln in self.log_filepath.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        if not lines:
            return 0, GENESIS_HASH
        last = json.loads(lines[-1])
        return int(last.get("seq", len(lines))), str(last.get("entry_hash", GENESIS_HASH))

    def log_event(self, event_type: str, payload: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
        self._seq += 1
        core = {
            "seq": self._seq,
            "timestamp_utc": datetime.now(timezone.utc).isoformat(),
            "event_type": str(event_type),
            "payload": payload or {},
            "prev_hash": self._prev_hash,
        }
        entry_hash = hashlib.sha256(canonical_json_bytes(core)).hexdigest()
        sig_bytes = self.private_key.sign(entry_hash.encode("utf-8"))

        record = {
            **core,
            "entry_hash": entry_hash,
            "signature_alg": "Ed25519",
            "public_key_b64": public_key_to_b64(self.public_key),
            "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
        }

        with self.log_filepath.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True, ensure_ascii=False, default=str) + "\n")

        self._prev_hash = entry_hash
        return record

    def verify_chain(self, expected_public_key: Optional[Ed25519PublicKey] = None) -> Dict[str, Any]:
        """Verify SHA-256 hash links and Ed25519 signatures across all log entries."""
        if not self.log_filepath.exists():
            return {"valid": True, "entries_checked": 0, "reason": "empty_ledger"}

        lines = [
            ln.strip()
            for ln in self.log_filepath.read_text(encoding="utf-8").splitlines()
            if ln.strip()
        ]
        expected_prev = GENESIS_HASH

        for idx, line in enumerate(lines, start=1):
            try:
                rec = json.loads(line)
                if rec.get("prev_hash") != expected_prev:
                    return {
                        "valid": False,
                        "entries_checked": idx,
                        "reason": f"broken_prev_hash_at_seq_{idx}",
                    }

                core = {
                    "seq": rec["seq"],
                    "timestamp_utc": rec["timestamp_utc"],
                    "event_type": rec["event_type"],
                    "payload": rec["payload"],
                    "prev_hash": rec["prev_hash"],
                }
                recomputed_hash = hashlib.sha256(canonical_json_bytes(core)).hexdigest()
                if rec.get("entry_hash") != recomputed_hash:
                    return {
                        "valid": False,
                        "entries_checked": idx,
                        "reason": f"hash_mismatch_at_seq_{idx}",
                    }

                if rec.get("signature_alg") == "Ed25519":
                    pub = expected_public_key or public_key_from_b64(rec["public_key_b64"])
                    sig = base64.b64decode(rec["signature_b64"].encode("ascii"))
                    pub.verify(sig, recomputed_hash.encode("utf-8"))

                expected_prev = recomputed_hash
            except (KeyError, ValueError, InvalidSignature, json.JSONDecodeError) as exc:
                return {
                    "valid": False,
                    "entries_checked": idx,
                    "reason": f"verification_error_at_seq_{idx}: {exc}",
                }

        return {"valid": True, "entries_checked": len(lines), "head_hash": expected_prev}

    def verify_ledger_integrity(self) -> tuple[bool, str]:
        """Backward-compatible tuple wrapper around verify_chain()."""
        report = self.verify_chain()
        if report.get("valid"):
            return True, f"Ledger integrity verified successfully ({report.get('entries_checked', 0)} entries)."
        return False, str(report.get("reason", "Integrity check failed."))