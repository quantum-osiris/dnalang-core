"""Payload-level schema versioning (b') for DNA-Lang append-only hash-chained ledgers.

Version contract (normative; see docs/SYS-021-LCID-PCID.md):

- v1 (legacy): no "v" key. Hash preimage = `ledger._canon(body)` (Python json.dumps,
  sort_keys, ensure_ascii=False). `entry_version()` returns 1 without mutating the record.
- v2: `"v": 2` inside the hashed body, *same* legacy `_canon` preimage. Written today by
  `backends/ibm.py` and `evolve/lineage.py`. Its preimage MUST NOT change: legacy `_canon`
  and RFC 8785 disagree on ordinary values (`5.0` -> "5.0" vs "5"; `1e-07` vs "1e-7";
  key order by code point vs UTF-16 code unit), so re-verifying v2 with JCS would break
  real historical records.
- v3: `"v": 3` inside the hashed body, preimage = RFC 8785 JCS (`rfc8785.dumps`). The
  serializer is bound by the version number, which is itself inside the hash preimage, so a
  record cannot be re-interpreted under the other serializer. v3 is only writable through
  `JCSLedger`; readers that predate v3 reject it via `UnsupportedVersionError` (fail closed).

`Ledger.verify()` (dnalang/ledger.py) and the bytes `Ledger.append()` writes are unchanged. `JCSLedger.verify()` is a
superset: identical results on v1/v2-only ledgers, plus v3 support, strict parsing (duplicate
keys rejected everywhere; NaN/Infinity rejected in v3), torn-tail detection, and optional
checkpoint anchoring. A hash chain alone cannot detect truncation of trailing records or
wholesale replacement; `head()` produces a checkpoint that must be anchored elsewhere
(signed, or recorded in an independent system) for those guarantees.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from dataclasses import asdict, is_dataclass
from typing import Any, Dict, Iterator, Mapping, NamedTuple, Optional, Union

from .ledger import GENESIS, Ledger, LedgerIntegrityError, append_lock, write_record
from .ledger import _canon as _legacy_canon

LEGACY_VERSION = 1
CURRENT_VERSION = 2          # default for append_versioned(); unchanged so existing writers are unaffected
JCS_VERSION = 3              # RFC 8785 preimage
SUPPORTED_VERSIONS = (LEGACY_VERSION, CURRENT_VERSION, JCS_VERSION)


class UnsupportedVersionError(ValueError):
    """Semantic rejection of a ledger entry's payload schema version."""

    def __init__(self, version: Any):
        self.version = version
        super().__init__(f"unsupported ledger payload version {version!r} (supported: {SUPPORTED_VERSIONS})")


def check_version(v: Any) -> int:
    """Strictly validate an explicit version value: booleans, strings, null,
    floats, and unsupported integers are all rejected with UnsupportedVersionError."""
    if isinstance(v, bool) or not isinstance(v, int) or v not in SUPPORTED_VERSIONS:
        raise UnsupportedVersionError(v)
    return v


def entry_version(entry: Dict[str, Any]) -> int:
    """Payload schema version of a ledger entry. Missing 'v' is legacy v1; no
    default is inserted into the persisted record or its hash preimage."""
    if "v" not in entry:
        return LEGACY_VERSION
    return check_version(entry["v"])


def jcs_canon(d: Mapping[str, Any]) -> str:
    """RFC 8785 canonical form via the pinned `rfc8785` library (no local serializer)."""
    import rfc8785

    return rfc8785.dumps(dict(d)).decode("utf-8")


def _serializer_for(body: Mapping[str, Any]):
    """Select the preimage serializer from the *hashed* version field."""
    v = entry_version(dict(body))
    return jcs_canon if v == JCS_VERSION else _legacy_canon


def _reject_duplicate_keys(pairs):
    out: Dict[str, Any] = {}
    for k, v in pairs:
        if k in out:
            raise LedgerIntegrityError(f"duplicate JSON object key {k!r}")
        out[k] = v
    return out


def _reject_constant(name: str):
    raise LedgerIntegrityError(f"non-finite JSON constant {name} not permitted in v3 records")


def strict_loads(line: str, *, allow_nonfinite: bool = True) -> Dict[str, Any]:
    """Parse one JSONL record rejecting duplicate keys (and, optionally, NaN/Infinity)."""
    kw: Dict[str, Any] = {"object_pairs_hook": _reject_duplicate_keys}
    if not allow_nonfinite:
        kw["parse_constant"] = _reject_constant
    obj = json.loads(line, **kw)
    if not isinstance(obj, dict):
        raise LedgerIntegrityError("ledger record is not a JSON object")
    return obj


class Checkpoint(NamedTuple):
    count: int
    head_hash: str


class JCSLedger(Ledger):
    """Append-only hash-chained ledger: legacy preimage for v1/v2, RFC 8785 for v3.

    Appends take an exclusive `flock` on the ledger and then the append lock that `Ledger.append`
    takes, so both classes can write to one file. They refuse to extend a torn (newline-less) tail
    or a chain that does not verify, write with `O_APPEND`, and `fsync` before returning.
    """

    def _raw_lines(self) -> Iterator[tuple]:
        data = self.path.read_bytes()
        if not data:
            return
        lines = data.split(b"\n")
        torn = lines[-1] != b""
        complete = lines[:-1]
        for i, raw in enumerate(complete):
            if raw.strip():
                yield i, raw.decode("utf-8"), False
        if torn:
            yield len(complete), lines[-1].decode("utf-8", errors="replace"), True

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        for _, line, torn in self._raw_lines():
            if torn:
                raise LedgerIntegrityError("incomplete terminal write (no trailing newline)")
            yield strict_loads(line)

    def append(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        import fcntl

        fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT, 0o644)
        try:
            fcntl.flock(fd, fcntl.LOCK_EX)
            with append_lock(self.path):
                bad = self.verify()
                if bad is not None:
                    raise LedgerIntegrityError(f"refusing to append to an unverifiable ledger: {bad}")
                entry = {"prev": self._last_hash(), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                         "kind": kind, **payload}
                body = {k: v for k, v in entry.items() if k != "prev"}
                ser = _serializer_for(body)
                entry["hash"] = hashlib.sha256((entry["prev"] + ser(body)).encode("utf-8")).hexdigest()
                write_record(fd, (ser(entry) + "\n").encode("utf-8"))
                return entry
        finally:
            os.close(fd)  # closing releases the flock

    def head(self) -> Checkpoint:
        """(record count, last hash) — anchor this externally to detect truncation/replacement."""
        n, last = 0, GENESIS
        for e in self:
            n, last = n + 1, e["hash"]
        return Checkpoint(n, last)

    def verify(self, *, checkpoint: Optional[Checkpoint] = None) -> Optional[str]:
        """None if intact, else a message naming the first bad entry.

        With `checkpoint`, also require that the record at index `count-1` carries
        `head_hash` (detects truncation below, or replacement of, an anchored prefix).
        """
        prev = GENESIS
        n = 0
        anchor_ok = checkpoint is None or checkpoint.count == 0
        for i, line, torn in self._raw_lines():
            if torn:
                return f"entry {i}: incomplete terminal write"
            try:
                e = strict_loads(line)
                body = {k: v for k, v in e.items() if k not in ("prev", "hash")}
                v = entry_version(body)
                if v == JCS_VERSION:
                    strict_loads(line, allow_nonfinite=False)
                want = hashlib.sha256((prev + _serializer_for(body)(body)).encode("utf-8")).hexdigest()
            except UnsupportedVersionError as exc:
                return f"entry {i}: {exc}"
            except (LedgerIntegrityError, ValueError, TypeError) as exc:
                return f"entry {i}: malformed record ({exc})"
            if e.get("prev") != prev:
                return f"entry {i}: prev-hash mismatch"
            if e.get("hash") != want:
                return f"entry {i}: hash mismatch"
            prev = e["hash"]
            n += 1
            if checkpoint is not None and n == checkpoint.count:
                if prev != checkpoint.head_hash:
                    return f"entry {i}: does not match anchored checkpoint"
                anchor_ok = True
        if not anchor_ok:
            return f"ledger has {n} records, fewer than anchored checkpoint count {checkpoint.count}"
        return None


def append_versioned(
    ledger: Ledger,
    kind: str,
    payload: Dict[str, Any],
    *,
    version: int = CURRENT_VERSION,
) -> Dict[str, Any]:
    """Append a payload-versioned entry (`"v": version` inside the hashed body)."""
    if "v" in payload:
        v = check_version(payload["v"])
        body = dict(payload)
        body["v"] = v
    else:
        v = check_version(version)
        body = {"v": version, **payload}
    if v == JCS_VERSION and not isinstance(ledger, JCSLedger):
        raise UnsupportedVersionError(f"{v} (v3 records require JCSLedger; base Ledger would write a legacy preimage)")
    return ledger.append(kind, body)


def append_receipt(
    ledger: "JCSLedger",
    kind: str,
    receipt: Union[Mapping[str, Any], Any],
) -> Dict[str, Any]:
    """Append an LCID/PCID/quarantine receipt as a v3 (RFC 8785) record.

    Receipts are verification evidence, never authority: `authority_granted` must be False.
    """
    if not isinstance(ledger, JCSLedger):
        raise TypeError("receipts are v3 records and require a JCSLedger")
    if is_dataclass(receipt) and not isinstance(receipt, type):
        data: Dict[str, Any] = asdict(receipt)
    elif isinstance(receipt, Mapping):
        data = dict(receipt)
    else:
        raise TypeError(f"receipt must be a dataclass instance or mapping, got {type(receipt).__name__}")
    if data.get("authority_granted") is not False:
        raise ValueError("SYS-023 violation: verification receipts must carry authority_granted=False")
    if "v" in data:
        raise ValueError("receipt must not carry its own 'v' field")
    jcs_canon(data)  # fail before touching the file if not JCS-serializable
    return append_versioned(ledger, kind, data, version=JCS_VERSION)
