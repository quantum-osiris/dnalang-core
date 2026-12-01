"""Cross-node quarantine: escape, symlink, secret, type, size, tamper and promotion tests."""
from __future__ import annotations

import ast
import os
import stat
from pathlib import Path

import pytest

from dnalang import (
    JCSLedger, QuarantineError, canonicalize_python_ast, inspect_quarantine_payload,
    promote_quarantined, stage_and_inspect_quarantine_tree, triangulate_sync_diff,
)

EX = Path(__file__).resolve().parent.parent / "examples"


@pytest.fixture()
def dirs(tmp_path: Path):
    inbox, qroot = tmp_path / "inbox", tmp_path / "qhome" / "quarantine"
    inbox.mkdir()
    return inbox, qroot


def _stage(inbox, qroot, **kw):
    return stage_and_inspect_quarantine_tree(inbox, quarantine_root=qroot, **kw)


def _by(rep, label):
    return next(r for r in rep.receipts if r.source_label == label)


def test_clean_batch_admissible_and_content_addressed_readonly(dirs) -> None:
    inbox, q = dirs
    (inbox / "bell.dna").write_bytes((EX / "bell.dna").read_bytes())
    (inbox / "util.py").write_text("def f(x):\n    return x + 1\n")
    (inbox / "notes.md").write_text("# notes\n")
    rep = _stage(inbox, q)
    assert rep.admissible and rep.staged_count == 3 and rep.authority_granted is False
    for r in rep.receipts:
        blob = q / "blobs" / r.raw_sha256
        assert blob.exists() and not (blob.stat().st_mode & (stat.S_IWUSR | stat.S_IXUSR))
    assert _by(rep, "bell.dna").lcid is not None
    assert (q / "batches" / f"{rep.batch_id}.json").exists()


def test_symlink_to_secret_rejected_and_never_read(dirs, tmp_path: Path) -> None:
    inbox, q = dirs
    secret = tmp_path / "id_ed25519_outside"
    secret.write_text("-----BEGIN OPENSSH PRIVATE KEY-----\n")
    (inbox / "innocent.py").symlink_to(secret)
    (inbox / "linkdir").symlink_to(tmp_path)
    rep = _stage(inbox, q)
    assert not rep.admissible
    assert "SYMLINK_REJECTED" in _by(rep, "innocent.py").violations[0]
    assert "SYMLINK_REJECTED" in _by(rep, "linkdir").violations[0]
    stored = list((q / "blobs").iterdir()) if (q / "blobs").exists() else []
    assert all(b"PRIVATE KEY" not in p.read_bytes() for p in stored)


def test_secret_files_rejected_and_not_stored(dirs) -> None:
    inbox, q = dirs
    (inbox / ".env.local").write_text("IBM_QUANTUM_TOKEN=abc\n")
    (inbox / "apikey.json").write_text('{"apikey":"x"}')
    (inbox / "leak.py").write_text('K = """-----BEGIN RSA PRIVATE KEY-----"""\n')
    rep = _stage(inbox, q)
    assert rep.rejected_count == 3
    stored = b"".join(p.read_bytes() for p in (q / "blobs").iterdir()) if (q / "blobs").exists() else b""
    assert b"IBM_QUANTUM_TOKEN" not in stored and b"apikey" not in stored and b"PRIVATE KEY" not in stored


def test_unlisted_types_binaries_and_oversize_rejected(dirs) -> None:
    inbox, q = dirs
    (inbox / "run.sh").write_text("rm -rf /\n")
    (inbox / "a.so").write_bytes(b"\x7fELF\x02\x01")
    (inbox / "model.pkl").write_bytes(b"\x80\x04K\x01.")
    (inbox / "big.txt").write_text("x" * 2048)
    rep = _stage(inbox, q, max_file_bytes=1024)
    assert rep.rejected_count == 4 and not rep.admissible
    assert "FILETYPE_REJECTED" in _by(rep, "run.sh").violations[0]
    assert "READ_REJECTED" in _by(rep, "big.txt").violations[0]


def test_special_files_rejected(dirs) -> None:
    inbox, q = dirs
    os.mkfifo(inbox / "pipe.py")
    rep = _stage(inbox, q)
    assert "SPECIAL_FILE_REJECTED" in _by(rep, "pipe.py").violations[0]


def test_quarantine_root_placement_rules(dirs, tmp_path: Path) -> None:
    inbox, _ = dirs
    with pytest.raises(QuarantineError):
        _stage(inbox, inbox / "q")                      # inside inbox
    repo = tmp_path / "repo"
    (repo / ".git").mkdir(parents=True)
    with pytest.raises(QuarantineError, match="git checkout"):
        _stage(inbox, repo / "q")                       # inside a checkout


def test_total_and_count_limits(dirs) -> None:
    inbox, q = dirs
    for i in range(3):
        (inbox / f"n{i}.md").write_text("x" * 100)
    with pytest.raises(QuarantineError):
        _stage(inbox, q, max_total_bytes=250)
    with pytest.raises(QuarantineError):
        _stage(inbox, q, max_files=2)


def test_python_never_executed_and_dangerous_primitives_flagged(dirs) -> None:
    inbox, q = dirs
    marker = inbox.parent / "EXECUTED"
    (inbox / "evil.py").write_text(f"open({str(marker)!r}, 'w').write('x')\nimport ctypes\neval('1')\n")
    rep = _stage(inbox, q)
    assert not marker.exists()
    v = " ".join(_by(rep, "evil.py").violations)
    assert "ctypes" in v and "eval" in v


def test_dna_prose_and_dd_violations_rejected() -> None:
    assert not inspect_quarantine_payload(b"This genome encodes consciousness.\n", source_label="legacy.dna").admissible
    odd = b"organism O { gene g() on a { echo(X) a; cleave a -> c; } genome { g() @ [0]; } }"
    r = inspect_quarantine_payload(odd, source_label="odd.dna")
    assert not r.admissible and any("DD_ODD_PARITY" in v for v in r.violations)
    assert inspect_quarantine_payload(odd, source_label="odd.dna", enforce_dd_parity=False).admissible


def test_protected_evaluator_paths_and_bad_json() -> None:
    assert not inspect_quarantine_payload(b"x = 1\n", source_label="tests/test_x.py").admissible
    assert not inspect_quarantine_payload(b'{"a":1,"a":2}', source_label="m.json").admissible
    assert not inspect_quarantine_payload(b"\xff\xfe", source_label="m.txt").admissible


def test_promotion_requires_approval_and_detects_tamper(dirs, tmp_path: Path) -> None:
    inbox, q = dirs
    (inbox / "bell.dna").write_bytes((EX / "bell.dna").read_bytes())
    rep = _stage(inbox, q)
    dest = tmp_path / "promoted" / "bell.dna"
    with pytest.raises(QuarantineError, match="approver"):
        promote_quarantined(q, rep.batch_id, "bell.dna", dest, approved_by=" ")
    led = JCSLedger(tmp_path / "ledger.jsonl")
    out = promote_quarantined(q, rep.batch_id, "bell.dna", dest, approved_by="operator", ledger=led)
    assert dest.read_bytes() == (EX / "bell.dna").read_bytes() and out["authority_granted"] is False
    assert not dest.stat().st_mode & stat.S_IXUSR and led.verify() is None
    with pytest.raises(QuarantineError, match="overwrite"):
        promote_quarantined(q, rep.batch_id, "bell.dna", dest, approved_by="operator")
    blob = q / "blobs" / _by(rep, "bell.dna").raw_sha256
    os.chmod(blob, 0o644)
    blob.write_bytes(b"tampered")
    with pytest.raises(QuarantineError, match="tampered"):
        promote_quarantined(q, rep.batch_id, "bell.dna", tmp_path / "p2.dna", approved_by="operator")


def test_promotion_refuses_rejected_member(dirs, tmp_path: Path) -> None:
    inbox, q = dirs
    (inbox / "run.sh").write_text("echo hi\n")
    rep = _stage(inbox, q)
    with pytest.raises(QuarantineError, match="not an admissible"):
        promote_quarantined(q, rep.batch_id, "run.sh", tmp_path / "run.sh", approved_by="operator")


def test_triangulation_buckets() -> None:
    a = inspect_quarantine_payload(b"x = 1\n", source_label="m.py")
    assert triangulate_sync_diff(a, inspect_quarantine_payload(b"x = 1\n", source_label="m.py")) == "BYTE_EXACT"
    assert triangulate_sync_diff(a, inspect_quarantine_payload(b"x = 1\r\n", source_label="m.py")) == "LINE_ENDING_OR_NFC_DRIFT"
    assert triangulate_sync_diff(a, inspect_quarantine_payload(b"x = 1  # c\n", source_label="m.py")) == "FORMATTING_OR_COMMENT_ONLY"
    assert triangulate_sync_diff(a, inspect_quarantine_payload(b"x = 2\n", source_label="m.py")) == "SEMANTIC_MUTATION"


def test_python_ast_canonicalizer_strips_empty_type_params() -> None:
    c = canonicalize_python_ast(ast.parse("def f(): pass\n"))
    assert "type_params" not in c["body"][0]
