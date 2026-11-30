"""Payload-level schema versioning (b') for DNA-Lang append-only hash-chained ledgers.

- Legacy v1 records have no "v" key; `entry_version()` returns `LEGACY_VERSION` (1)
  without mutating the persisted entry or its hash preimage.
- Modern v2 records include `"v": 2` inside the hashed payload body via `append_versioned()`,
  so `"v"` is cryptographically bound by `SHA256(prev || _canon(body))`.
- `Ledger.verify()` remains a pure cryptographic chain integrity check, whereas semantic
  consumers call `entry_version()` / `check_version()` and reject unknown or non-integer
  versions with `UnsupportedVersionError`.
"""
from __future__ import annotations

from typing import Any, Dict

from .ledger import Ledger

LEGACY_VERSION = 1
CURRENT_VERSION = 2
SUPPORTED_VERSIONS = (LEGACY_VERSION, CURRENT_VERSION)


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
        check_version(version)
        body = {"v": version, **payload}
    return ledger.append(kind, body)
