"""
SYS-021 Cross-Node Golden Bell Receipt Parity & $OSIRIS_HOME/.quarantine Staging Tests.

Verifies:
  1. Golden Bell fixture (`seed=42`, `shots=1024`, `{"00": 494, "11": 530}`) RFC 8785 JCS
     canonical digest parity (`output_sha256` and `receipt_sha256`).
  2. Cross-node staging into `$OSIRIS_HOME/.quarantine` (`stage_and_inspect_quarantine_tree`)
     admits the clean SYS-021 parity receipt (`authority_granted=False`) while rejecting all
     credential files (`apikey.json`, `apikey - Copy.json`, `apikey (1) - Copy.json`, `.env`,
     `*.pem`, `*.key`) and deprecated `qnexus` Python imports without storing secret blobs.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import rfc8785

from dnalang.quarantine import (
    inspect_quarantine_payload,
    osiris_home,
    stage_and_inspect_quarantine_tree,
)

GOLDEN_OUTPUT_SHA256 = "75aaceb741ced419dcf46139e6147fac764a2967c36a8b8e31a6b19562af4293"
GOLDEN_RECEIPT_SHA256 = "6b51f3e2762fab660f9ffa34af7b8d1117445ef216552dde595ca594e09628b9"


def _golden_bell_receipt_preimage() -> dict:
    output_digest = {
        "counts": {"00": 494, "11": 530},
        "entropy_bits": 0.9991,
        "parity_expectation": 1.0,
        "probabilities": {"00": 0.482422, "11": 0.517578},
    }
    out_sha = hashlib.sha256(rfc8785.dumps(output_digest)).hexdigest()
    assert out_sha == GOLDEN_OUTPUT_SHA256
    return {
        "schema_version": "osiris.evidence-receipt.v2",
        "canonicalization": "RFC-8785-JCS",
        "evidence_class": "SIMULATED",
        "scientific_validity": "NOT_ESTABLISHED_BY_RECEIPT",
        "created_at": "2026-11-30T00:00:00.000Z",
        "executor": {
            "engine": "dna-lang-ts-statevector",
            "version": "1.0.0",
            "execution_mode": "web-worker-ts",
            "hardware": False,
            "prng": "mulberry32-v1",
        },
        "source_sha256": "9f9c2d93bdcdab0e8532a1021992d0d98d13ea950f2b909a4951e3670c646151",
        "qasm_sha256": "d968a17773b836bfcab2ce5eebf273c94697438547217c362f734c9c94bb0ffa",
        "compiler_passes": [
            {
                "name": "lower-to-openqasm3",
                "order": 0,
                "input_sha256": "9f9c2d93bdcdab0e8532a1021992d0d98d13ea950f2b909a4951e3670c646151",
                "output_sha256": "d968a17773b836bfcab2ce5eebf273c94697438547217c362f734c9c94bb0ffa",
                "equivalence_status": "IDENTITY",
            }
        ],
        "execution_parameters": {
            "num_qubits": 2,
            "shots": 1024,
            "seed": 42,
            "noise": {"depolarizing": 0, "dephasing": 0, "readout": 0},
        },
        "output_digest": output_digest,
        "output_sha256": out_sha,
        "legacy_v1_output_sha256": "bb6158efeec83f680a220036ff9fb59b889e6172094854f5951c65ea4474f5e1",
        "legacy_v1_receipt_sha256": "174437a509c496cc80541f1e99b5413cf19e4717abc8bd0dbe907ab0ec57ec9f",
    }


def test_sys021_golden_bell_jcs_parity_and_quarantine_staging(tmp_path: Path) -> None:
    fake_osiris_home = tmp_path / "osiris_home"
    q_root = osiris_home({"OSIRIS_HOME": str(fake_osiris_home)}) / ".quarantine"
    inbox_clean = tmp_path / "alpha_sync_clean"
    inbox_clean.mkdir(parents=True)

    preimage = _golden_bell_receipt_preimage()
    rcpt_sha = hashlib.sha256(rfc8785.dumps(preimage)).hexdigest()
    assert rcpt_sha == GOLDEN_RECEIPT_SHA256

    full_rcpt = {
        **preimage,
        "receipt_id": f"osiris-rcpt-v2-{rcpt_sha[:16]}",
        "receipt_sha256": rcpt_sha,
    }
    rcpt_bytes = rfc8785.dumps(full_rcpt)
    (inbox_clean / "sys021_bell_golden_receipt.json").write_bytes(rcpt_bytes)

    rep_clean = stage_and_inspect_quarantine_tree(inbox_clean, quarantine_root=q_root)
    assert rep_clean.admissible is True
    assert rep_clean.authority_granted is False
    assert rep_clean.staged_count == 1
    assert rep_clean.rejected_count == 0
    expected_blob = q_root / "blobs" / hashlib.sha256(rcpt_bytes).hexdigest()
    assert expected_blob.is_file()

    # Adversarial inbox containing credential filenames and deprecated qnexus import
    inbox_dirty = tmp_path / "alpha_sync_dirty"
    inbox_dirty.mkdir(parents=True)
    for secret_name in (
        "apikey.json",
        "apikey - Copy.json",
        "apikey (1) - Copy.json",
        ".env",
        ".env.production",
        "alpha_identity.pem",
        "alpha_identity.key",
    ):
        (inbox_dirty / secret_name).write_text("placeholder-never-read\n", encoding="utf-8")

    q_root_dirty = tmp_path / "osiris_home_dirty" / ".quarantine"
    rep_dirty = stage_and_inspect_quarantine_tree(inbox_dirty, quarantine_root=q_root_dirty)
    assert rep_dirty.admissible is False
    assert rep_dirty.rejected_count == 7
    # Secret files must NEVER be copied into .quarantine/blobs/
    blobs_dir = q_root_dirty / "blobs"
    assert not blobs_dir.exists() or list(blobs_dir.iterdir()) == []

    # Deprecated qnexus Python import rejected by AST firewall
    bad_py = inspect_quarantine_payload(b"import qnexus\n", source_label="legacy_runner.py")
    assert bad_py.admissible is False
    assert any("SYS025_DEPRECATED_DEPENDENCY" in v for v in bad_py.violations)
