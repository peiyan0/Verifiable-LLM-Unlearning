"""Ed25519 Cryptographic Certificate Signer for Verifiable Unlearning (WP6)."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

from cryptography.exceptions import InvalidSignature
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric.ed25519 import (
    Ed25519PrivateKey,
    Ed25519PublicKey,
)

try:
    from . import legal_refs as L
except ImportError:
    import legal_refs as L  # type: ignore

try:
    from .paths import DATA_DIR, RESULTS_DIR, save_json
except ImportError:
    from paths import DATA_DIR, RESULTS_DIR, save_json  # type: ignore

ALGORITHM = "Ed25519"
KEY_ENV = "UNLEARNING_CERT_ED25519_PRIV_PEM"
DEV_KEY_FILE = Path(DATA_DIR) / "secrets" / "cert_ed25519_priv.pem"


def canonical_json_bytes(payload: Dict[str, Any]) -> bytes:
    """Deterministic RFC-8785-style canonical UTF-8 JSON encoding."""
    return json.dumps(
        payload,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    ).encode("utf-8")


def generate_ed25519_keypair() -> Tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    priv = Ed25519PrivateKey.generate()
    return priv, priv.public_key()


def private_key_to_pem(private_key: Ed25519PrivateKey) -> bytes:
    return private_key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )


def public_key_to_pem(public_key: Ed25519PublicKey) -> bytes:
    return public_key.public_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PublicFormat.SubjectPublicKeyInfo,
    )


def public_key_to_b64(public_key: Ed25519PublicKey) -> str:
    raw = public_key.public_bytes(
        encoding=serialization.Encoding.Raw,
        format=serialization.PublicFormat.Raw,
    )
    return base64.b64encode(raw).decode("ascii")


def public_key_from_b64(b64_str: str) -> Ed25519PublicKey:
    raw = base64.b64decode(b64_str.encode("ascii"))
    return Ed25519PublicKey.from_public_bytes(raw)


def load_or_create_ed25519_keypair(
    private_key_path: Optional[Union[str, Path]] = None,
) -> Tuple[Ed25519PrivateKey, Ed25519PublicKey]:
    env_pem = os.environ.get(KEY_ENV)
    if env_pem:
        pem_bytes = env_pem.replace("\\n", "\n").encode("utf-8")
        loaded = serialization.load_pem_private_key(pem_bytes, password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise TypeError(f"Expected Ed25519PrivateKey in {KEY_ENV}, got {type(loaded).__name__}")
        return loaded, loaded.public_key()

    path = Path(private_key_path) if private_key_path is not None else DEV_KEY_FILE
    if path.exists():
        loaded = serialization.load_pem_private_key(path.read_bytes(), password=None)
        if not isinstance(loaded, Ed25519PrivateKey):
            raise TypeError(f"Expected Ed25519PrivateKey in {path}, got {type(loaded).__name__}")
        return loaded, loaded.public_key()

    path.parent.mkdir(parents=True, exist_ok=True)
    priv, pub = generate_ed25519_keypair()
    path.write_bytes(private_key_to_pem(priv))
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass
    pub_path = path.with_suffix(".pub.pem")
    pub_path.write_bytes(public_key_to_pem(pub))
    return priv, pub


class Ed25519CertificateSigner:
    """Issues and verifies Ed25519-signed unlearning compliance certificates."""

    ALGORITHM = ALGORITHM

    def __init__(
        self,
        private_key: Optional[Ed25519PrivateKey] = None,
        public_key: Optional[Ed25519PublicKey] = None,
        key_path: Optional[Union[str, Path]] = None,
    ) -> None:
        if private_key is not None:
            self.private_key: Optional[Ed25519PrivateKey] = private_key
            self.public_key: Ed25519PublicKey = public_key or private_key.public_key()
        elif public_key is not None:
            self.private_key = None
            self.public_key = public_key
        else:
            self.private_key, self.public_key = load_or_create_ed25519_keypair(key_path)

    def sign_certificate(
        self,
        claims: Dict[str, Any],
        issuer: str = "csr-unlearning-authority",
    ) -> Dict[str, Any]:
        if self.private_key is None:
            raise ValueError("Cannot sign certificate without an Ed25519 private key.")

        body = {
            "cert_version": "2.0-ed25519",
            "issuer": issuer,
            "issued_at_utc": datetime.now(timezone.utc).isoformat(),
            "claims": claims,
        }
        msg = canonical_json_bytes(body)
        payload_sha256 = hashlib.sha256(msg).hexdigest()
        sig_bytes = self.private_key.sign(msg)

        return {
            **body,
            "payload_sha256": payload_sha256,
            "signature": {
                "algorithm": self.ALGORITHM,
                "public_key_b64": public_key_to_b64(self.public_key),
                "signature_b64": base64.b64encode(sig_bytes).decode("ascii"),
            },
        }

    def verify_certificate(
        self,
        certificate: Dict[str, Any],
        expected_public_key: Optional[Ed25519PublicKey] = None,
    ) -> bool:
        sig_block = certificate.get("signature")
        if not isinstance(sig_block, dict):
            return False
        if sig_block.get("algorithm") != self.ALGORITHM:
            return False

        try:
            embedded_pub = public_key_from_b64(sig_block["public_key_b64"])
            pub_key = expected_public_key or self.public_key or embedded_pub
            if (
                expected_public_key is not None
                and public_key_to_b64(expected_public_key) != sig_block["public_key_b64"]
            ):
                return False

            body = {
                k: v
                for k, v in certificate.items()
                if k not in {"payload_sha256", "signature"}
            }
            msg = canonical_json_bytes(body)
            if certificate.get("payload_sha256") != hashlib.sha256(msg).hexdigest():
                return False

            sig_bytes = base64.b64decode(sig_block["signature_b64"].encode("ascii"))
            pub_key.verify(sig_bytes, msg)
            return True
        except (KeyError, ValueError, InvalidSignature):
            return False


CertificateSigner = Ed25519CertificateSigner


def sign_certificate(
    claims: Dict[str, Any],
    private_key: Optional[Ed25519PrivateKey] = None,
    key_path: Optional[Union[str, Path]] = None,
) -> Dict[str, Any]:
    signer = Ed25519CertificateSigner(private_key=private_key, key_path=key_path)
    return signer.sign_certificate(claims)


def verify_certificate(
    certificate: Dict[str, Any],
    public_key: Optional[Ed25519PublicKey] = None,
) -> bool:
    try:
        sig_pub = public_key or public_key_from_b64(certificate["signature"]["public_key_b64"])
        signer = Ed25519CertificateSigner(public_key=sig_pub)
        return signer.verify_certificate(certificate, expected_public_key=public_key)
    except Exception:
        return False


def build_certificate(
    real_metrics: Dict[str, Any],
    private_key: Optional[Ed25519PrivateKey] = None,
    key_path: Optional[Union[str, Path]] = None,
    certificate_prefix: str = "CERT-ERASURE",
) -> Dict[str, Any]:
    """Assemble an Ed25519-signed certificate ONLY from real metrics produced by real runs."""
    pc = real_metrics["positive_control"]["MIA_AUC"]
    pc_thresh = real_metrics.get("positive_control_threshold", 0.75)
    if pc < pc_thresh:
        raise AssertionError(
            f"Positive control AUC {pc:.4f} < {pc_thresh:.2f} - audit probe is not proven to detect "
            "membership, so no PASS can be certified."
        )

    dp = real_metrics["dp2u_audit"]
    auc_lim = real_metrics.get("mia_auc_limit", 0.55)
    tpr_lim = real_metrics.get("tpr_at_1pct_fpr_limit", 0.05)
    pr2_pass = dp["MIA_AUC"] <= auc_lim and dp["TPR_at_1pct_FPR"] <= tpr_lim
    util = real_metrics.get("utility", {})
    util_thresh = real_metrics.get("utility_retention_threshold", 0.90)
    pr3_pass = util.get("f1_ratio", 0.0) >= util_thresh

    now = datetime.now(timezone.utc)
    claims = {
        "certificate_id": f"{certificate_prefix}-{now.strftime('%Y%m%dT%H%M%SZ')}",
        "timestamp_utc": now.isoformat(),
        "legal_authority_frameworks": getattr(L, "FRAMEWORKS", ["GDPR", "PDPA"]),
        "evidence_policy": (
            "Every metric below is read from results/*.json written by a real run; "
            "no simulated or hard-coded score distribution is used."
        ),
        "positive_control": real_metrics["positive_control"],
        "controls": [
            {
                "id": "PR1",
                "legal": "GDPR Art. 25; PDPA s. 9",
                "control": "TB4 auditor/engine separation",
                "evidence": "results/pr1_isolation.json",
                "test": "overlap == 0",
                "measured": real_metrics.get("pr1_overlap"),
                "pass_criterion": "overlap == 0",
                "passed": bool(real_metrics.get("pr1_pass")),
            },
            {
                "id": "PR2",
                "legal": "GDPR Art. 17; GDPR Art. 32; PDPA s. 9",
                "control": "empirical MIA leakage bound",
                "evidence": "results/dp2u_audit.json",
                "test": f"AUC <= {auc_lim} and TPR@1%FPR <= {tpr_lim}",
                "measured": {
                    "MIA_AUC": dp["MIA_AUC"],
                    "TPR_at_1pct_FPR": dp["TPR_at_1pct_FPR"],
                    "author_clustered_ci": dp.get("author_clustered_ci"),
                },
                "pass_criterion": f"AUC <= {auc_lim} and TPR@1%FPR <= {tpr_lim}",
                "passed": bool(pr2_pass),
            },
            {
                "id": "PR3",
                "legal": "GDPR Art. 5(1)(d); PDPA s. 17",
                "control": "retain-set utility retention",
                "evidence": "results/utility_eval.json",
                "test": f"F1 >= {int(util_thresh * 100)}% of exact-retraining F1",
                "measured": util,
                "pass_criterion": f"f1_ratio >= {util_thresh:.2f}",
                "passed": bool(pr3_pass),
            },
        ],
        "ga_reference": real_metrics.get("ga_audit"),
        "verdict": "PASS" if (real_metrics.get("pr1_pass") and pr2_pass and pr3_pass) else "FAIL",
    }
    return sign_certificate(claims, private_key=private_key, key_path=key_path)


def write_signed_certificate(cert: Dict[str, Any], name: str) -> str:
    p = save_json(name, cert)
    return str(p)