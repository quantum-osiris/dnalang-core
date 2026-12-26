"""Offline discovery and byte-level verification for the prospective circuit set."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import rfc8785

LIBRARY = Path(__file__).resolve().parents[1]
MANIFEST_SHA256 = "8e4dd097ba9d365585c7df0ef209c42c5c588e2ed55d43e37eb42c5744f4cc7b"


def _bound_file(library: Path, relative: str, digest: str) -> bytes:
    # Paths come exclusively from a digest-pinned index, never from a query.
    path = library / relative
    if path.resolve() != path or not path.is_file():
        raise ValueError(f"missing or redirected research file: {relative}")
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch: {relative}")
    return data


def _recompile(row: dict, source: bytes, ir: bytes, qasm: bytes) -> None:
    from dnalang import check, lcid_of, lower, parse

    org = parse(source.decode("utf-8"))
    diag = check(org)
    if (
        org.name != row["id"]
        or org.lang_version != "0.5"
        or not org.genome
        or not diag.ok()
        or diag.warnings
    ):
        raise ValueError(f"invalid strict circuit: {row['id']}")
    circuit = lower(org).validate()
    if (
        lcid_of(org)[0] != row["lcid"]
        or circuit.canonical().encode() != ir
        or circuit.to_qasm3().encode() != qasm
    ):
        raise ValueError(f"compiler output changed: {row['id']}")


def catalog(*, verify: bool = False, library: Path = LIBRARY) -> dict:
    """Read the pinned catalog, checking every file before exposing any rows.

    verify=True also runs the local compiler. No backend, job or ledger actions.
    """
    library = library.resolve()
    raw = _bound_file(library, "prospective/manifest.json", MANIFEST_SHA256)
    index = json.loads(raw)
    if rfc8785.dumps(index) != raw:
        raise ValueError("manifest is not canonical")
    for kind in ("plan", "build", "verification"):
        _bound_file(library, index[kind + "_path"], index[kind + "_sha256"])
    files = set()
    for row in index["cases"]:
        source = _bound_file(library, row["path"], row["source_sha256"])
        ir = _bound_file(library, row["ir_path"], row["ir_sha256"])
        qasm = _bound_file(library, row["qasm_path"], row["qasm_sha256"])
        files.update((row["path"], row["ir_path"], row["qasm_path"]))
        if verify:
            _recompile(row, source, ir, qasm)
    actual = {
        p.relative_to(library).as_posix()
        for p in (library / "prospective").rglob("*")
        if p.name.endswith((".dna", ".ir.json", ".qasm"))
    }
    if actual != files:
        raise ValueError("unlisted or missing circuit artifacts")
    return index
