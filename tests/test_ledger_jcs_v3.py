"""SYS-021 ledger: v3 (RFC 8785) records without disturbing v1/v2 hash preimages."""
from __future__ import annotations

import hashlib
import json
import multiprocessing as mp
from pathlib import Path

import pytest

from dnalang import (
    JCS_VERSION, Checkpoint, JCSLedger, Ledger, LedgerIntegrityError,
    UnsupportedVersionError, append_receipt, append_versioned,
)
from dnalang.ledger import GENESIS


def _legacy_line(prev: str, body: dict) -> str:
    """Independent re-implementation of the historical v1/v2 writer format."""
    canon = lambda d: json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)  # noqa: E731
    h = hashlib.sha256((prev + canon(body)).encode()).hexdigest()
    return canon({"prev": prev, **body, "hash": h}), h


def test_historical_v2_float_record_still_verifies(tmp_path: Path) -> None:
    """Regression for the rejected proposal: JCS-for-all-v>=2 breaks real ibm.py result records."""
    p = tmp_path / "l.jsonl"
    line, h = _legacy_line(GENESIS, {"ts": "2026-11-30T00:00:00Z", "kind": "result", "v": 2,
                                     "job_id": "dc6opmuq4uuc73abuvdg", "qpu_seconds": 5.0, "tiny": 1e-07})
    p.write_text(line + "\n")
    assert Ledger(p).verify() is None
    assert JCSLedger(p).verify() is None
    # and the proposal really would have broken it: JCS text differs from the legacy preimage
    from dnalang.ledger_version import jcs_canon
    body = {k: v for k, v in json.loads(line).items() if k not in ("prev", "hash")}
    assert hashlib.sha256((GENESIS + jcs_canon(body)).encode()).hexdigest() != h


def test_mixed_v1_v2_v3_chain_and_base_reader_compat(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    base = Ledger(p)
    base.append("legacy", {"x": 1.5})                       # v1
    append_versioned(base, "submit-intent", {"usage": 2.0})  # v2 via base writer
    led = JCSLedger(p)
    append_versioned(led, "v2-by-jcs-ledger", {"f": 3.0})   # v2 written by JCSLedger keeps legacy preimage
    e3 = append_versioned(led, "LCID_COMPUTED", {"authority_granted": False, "lcid": "ab" * 32, "w": 4.0, "t": 1e-7},
                          version=JCS_VERSION)
    assert e3["v"] == 3
    assert led.verify() is None
    # A pre-v3 reader still verifies every v1/v2 record. On a v3 record whose number text differs
    # between serializers (1e-7 vs 1e-07) it fails closed; float-free v3 records are byte-identical
    # under both serializers, and semantic readers reject v3 via check_version() regardless.
    assert Ledger(p).verify() == "entry 3: hash mismatch"
    lines = p.read_text().splitlines()
    assert '"f":3.0' in lines[2]           # v2 keeps the legacy float text
    assert '"w":4' in lines[3] and '"w":4.0' not in lines[3] and '"t":1e-7' in lines[3]   # v3 is RFC 8785


def test_v3_requires_jcs_ledger(tmp_path: Path) -> None:
    with pytest.raises(UnsupportedVersionError):
        append_versioned(Ledger(tmp_path / "l"), "k", {"a": 1}, version=3)
    with pytest.raises(TypeError):
        append_receipt(Ledger(tmp_path / "l"), "k", {"authority_granted": False})


def test_receipt_must_not_grant_authority(tmp_path: Path) -> None:
    led = JCSLedger(tmp_path / "l")
    for bad in ({"authority_granted": True}, {}):
        with pytest.raises(ValueError):
            append_receipt(led, "EXECUTION_AUTHORIZED", bad)


@pytest.mark.parametrize("mutate,expect", [
    (lambda ls: ls[:1] + ls[2:], "prev-hash mismatch"),                       # removed
    (lambda ls: [ls[1], ls[0]] + ls[2:], "prev-hash mismatch"),               # reordered
    (lambda ls: [ls[0].replace('"n":0', '"n":9')] + ls[1:], "hash mismatch"),  # altered
    (lambda ls: ls + ['{"prev":"x","v":99,"hash":"y"}'], "unsupported"),     # unknown version
    (lambda ls: [ls[0][:-1] + ',"n":0}'] + ls[1:], "duplicate"),             # duplicate key smuggling
])
def test_tamper_detection(tmp_path: Path, mutate, expect: str) -> None:
    p = tmp_path / "l.jsonl"
    led = JCSLedger(p)
    for i in range(3):
        append_receipt(led, "LCID_COMPUTED", {"authority_granted": False, "n": i})
    lines = p.read_text().splitlines()
    p.write_text("\n".join(mutate(lines)) + "\n")
    msg = JCSLedger(p).verify()
    assert msg is not None and expect in msg


def test_torn_tail_detected_and_append_refused(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = JCSLedger(p)
    append_receipt(led, "A", {"authority_granted": False})
    with p.open("a") as f:
        f.write('{"prev":"abc","kind":"B"')          # crash mid-write
    assert "incomplete terminal write" in led.verify()
    with pytest.raises(LedgerIntegrityError):
        append_receipt(led, "C", {"authority_granted": False})


def test_checkpoint_detects_truncation_and_replacement(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    led = JCSLedger(p)
    for i in range(4):
        append_receipt(led, "X", {"authority_granted": False, "i": i})
    cp = led.head()
    assert cp.count == 4 and led.verify(checkpoint=cp) is None
    lines = p.read_text().splitlines()
    p.write_text("\n".join(lines[:2]) + "\n")       # truncation: chain alone still verifies
    assert led.verify() is None
    assert "fewer than anchored" in led.verify(checkpoint=cp)
    p.unlink()
    for i in range(4):                               # wholesale replacement with a valid chain
        append_receipt(JCSLedger(p), "X", {"authority_granted": False, "i": i + 100})
    assert "does not match anchored checkpoint" in JCSLedger(p).verify(checkpoint=cp)
    assert JCSLedger(p).verify(checkpoint=Checkpoint(0, GENESIS)) is None


def _worker(path: str, k: int) -> None:
    led = JCSLedger(Path(path))
    for i in range(10):
        append_receipt(led, "W", {"authority_granted": False, "k": k, "i": i})


def test_concurrent_appenders_keep_chain_valid(tmp_path: Path) -> None:
    p = tmp_path / "l.jsonl"
    JCSLedger(p)
    ctx = mp.get_context("fork")
    procs = [ctx.Process(target=_worker, args=(str(p), k)) for k in range(4)]
    for pr in procs:
        pr.start()
    for pr in procs:
        pr.join(60)
    assert all(pr.exitcode == 0 for pr in procs)
    assert JCSLedger(p).verify() is None
    assert JCSLedger(p).head().count == 40
