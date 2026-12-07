import copy

import pytest

pytest.importorskip("cryptography")

from verifiable_unlearning.signing import chain_head_anchor, generate_keypair, sign_report, verify_report

REPORT = {"candidate_id": "c1", "delta_sha256": "a" * 64, "level": "PARTIAL", "flags": {"retention": True}}


def test_signed_report_verifies_and_any_change_fails():
    private, public = generate_keypair()
    envelope = sign_report(REPORT, private)
    assert verify_report(REPORT, envelope, public)
    changed = copy.deepcopy(REPORT); changed["flags"]["retention"] = False
    assert not verify_report(changed, envelope, public)
    forged = dict(envelope, signature=envelope["signature"][:-4] + "AAAA")
    assert not verify_report(REPORT, forged, public)


def test_wrong_signer_is_rejected():
    private, _ = generate_keypair(); _, other_public = generate_keypair()
    assert not verify_report(REPORT, sign_report(REPORT, private), other_public)


def test_chain_head_anchor_line():
    assert chain_head_anchor([{"hash": "f" * 64}]) == "audit-chain-head length=1 hash=" + "f" * 64
    with pytest.raises(ValueError):
        chain_head_anchor([])
