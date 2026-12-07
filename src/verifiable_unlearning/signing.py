"""Optional Ed25519 signing of evaluation reports and chain heads (Q2 plan E8).

Not wired into the runtime: it lets an evaluator sign a report so a reviewer can check who
produced it, and lets an operator publish the audit-chain head (for example in a public git
commit) as an external anchor. It proves origin and integrity of the signed bytes only; it
does not validate the measurements, nor the signer's identity beyond the public key supplied.
"""
from __future__ import annotations

import base64
import json
from hashlib import sha256
from typing import Any


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False).encode("utf-8")


def generate_keypair() -> tuple[bytes, bytes]:
    """Return (private_key_raw, public_key_raw), 32 bytes each."""
    from cryptography.hazmat.primitives import serialization
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    key = Ed25519PrivateKey.generate()
    raw = serialization.Encoding.Raw, serialization.PrivateFormat.Raw, serialization.NoEncryption()
    pub = serialization.Encoding.Raw, serialization.PublicFormat.Raw
    return key.private_bytes(*raw), key.public_key().public_bytes(*pub)


def sign_report(report: dict[str, Any], private_key: bytes) -> dict[str, Any]:
    """Return a signature envelope bound to the SHA-256 of the canonical report."""
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
    from cryptography.hazmat.primitives import serialization
    key = Ed25519PrivateKey.from_private_bytes(private_key)
    pub = key.public_key().public_bytes(serialization.Encoding.Raw, serialization.PublicFormat.Raw)
    digest = sha256(_canonical(report)).hexdigest()
    return {"algorithm": "ed25519", "report_sha256": digest,
            "public_key": base64.b64encode(pub).decode(), "signature": base64.b64encode(key.sign(digest.encode())).decode()}


def verify_report(report: dict[str, Any], envelope: dict[str, Any], trusted_public_key: bytes) -> bool:
    """True only if the report matches the signed digest and the signature verifies under the trusted key."""
    from cryptography.exceptions import InvalidSignature
    from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PublicKey
    try:
        if envelope.get("algorithm") != "ed25519" or base64.b64decode(envelope["public_key"]) != trusted_public_key:
            return False
        digest = sha256(_canonical(report)).hexdigest()
        if digest != envelope["report_sha256"]:
            return False
        Ed25519PublicKey.from_public_bytes(trusted_public_key).verify(base64.b64decode(envelope["signature"]), digest.encode())
        return True
    except (InvalidSignature, KeyError, ValueError, TypeError):
        return False


def chain_head_anchor(events: list[dict[str, Any]]) -> str:
    """One text line to publish (e.g. commit to a public repository) as an external anchor of the chain head."""
    if not events:
        raise ValueError("Chain is empty")
    return f"audit-chain-head length={len(events)} hash={events[-1]['hash']}"
