from pathlib import Path
import json
import pytest

from dnalang import (
    CURRENT_VERSION,
    LEGACY_VERSION,
    SUPPORTED_VERSIONS,
    Ledger,
    UnsupportedVersionError,
    append_versioned,
    check_version,
    entry_version,
)
from dnalang.evolve import lineage


def test_ledger_v1_v2_coexistence_and_hash_authentication(tmp_path: Path) -> None:
    path = tmp_path / "ledger.jsonl"
    led = Ledger(path)

    # 1. Legacy v1 entry (no "v" field)
    e1 = led.append("legacy-event", {"alpha": 1})
    assert "v" not in e1
    assert entry_version(e1) == LEGACY_VERSION == 1

    # 2. Modern v2 entry via append_versioned ("v": 2 inside hashed body)
    e2 = append_versioned(led, "v2-event", {"beta": 2})
    assert e2["v"] == CURRENT_VERSION == 2
    assert entry_version(e2) == CURRENT_VERSION == 2

    # 3. Chain verifies across mixed v1 -> v2 entries
    assert led.verify() is None

    # 4. Tampering with "v" inside the persisted JSONL breaks cryptographic verification
    lines = path.read_text().splitlines()
    tampered_obj = json.loads(lines[1])
    tampered_obj["v"] = 1
    tampered_path = tmp_path / "tampered.jsonl"
    tampered_path.write_text(lines[0] + "\n" + json.dumps(tampered_obj, sort_keys=True, separators=(",", ":")) + "\n")
    assert Ledger(tampered_path).verify() == "entry 1: hash mismatch"


def test_unsupported_version_verifies_cryptographically_but_fails_semantically(tmp_path: Path) -> None:
    path = tmp_path / "future.jsonl"
    led = Ledger(path)
    append_versioned(led, "v2-event", {"ok": True})
    # Write a future v=99 entry directly through low-level append
    led.append(lineage.KIND, {"v": 99, "run": "r1", "generation": 0, "candidates": []})

    # Cryptographic hash chain remains intact
    assert led.verify() is None

    # Semantic readers reject v=99 with UnsupportedVersionError
    with pytest.raises(UnsupportedVersionError) as exc_info:
        lineage.entries(led, "r1")
    assert exc_info.value.version == 99

    with pytest.raises(UnsupportedVersionError):
        lineage.claim(led, "r1")

    for bad in (0, 4, -1, True, False, "2", None, 2.0, {}, []):
        with pytest.raises(UnsupportedVersionError):
            check_version(bad)
    assert SUPPORTED_VERSIONS == (1, 2, 3)   # v3 = RFC 8785 preimage (docs/SYS-021-LCID-PCID.md)
