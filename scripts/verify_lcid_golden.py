#!/usr/bin/env python3
"""Recompute example LCIDs on this substrate and compare with tests/fixtures/lcid_golden.json.

Needs only CPython >= 3.10 and `rfc8785` (no qiskit/numpy). Prints one JSON line; exit 0 iff
every LCID matches. Run from the dnalang-core root (or pass it as argv[1]).
"""
import json
import platform
import sys
from pathlib import Path

root = Path(sys.argv[1] if len(sys.argv) > 1 else ".").resolve()
sys.path.insert(0, str(root))
import importlib.metadata as md  # noqa: E402

from dnalang import lcid_of, parse  # noqa: E402
from dnalang.substrate import probe_node_substrate  # noqa: E402

golden = json.loads((root / "tests/fixtures/lcid_golden.json").read_text())
got = {n: lcid_of(parse((root / "examples" / n).read_text()))[0] for n in golden["lcids"]}
ctx = probe_node_substrate()
out = {"node_id": ctx.node_id, "machine": platform.machine(), "python": platform.python_version(),
       "rfc8785": md.version("rfc8785"), "match": got == golden["lcids"],
       "mismatches": {n: got[n] for n in got if got[n] != golden["lcids"][n]}}
print(json.dumps(out, sort_keys=True))
sys.exit(0 if out["match"] else 1)
