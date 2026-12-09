"""S117 WP-03: the compiler core runs with numpy, scipy, qiskit, sympy and networkx unimportable.

Each check runs in a fresh interpreter (`-I`) whose first meta-path finder refuses those packages. That is how CI,
which has them installed, can show the core never reaches for them. docs/LIGHTWEIGHT_CORE.md records a real
isolated install, with only rfc8785 present, as separate evidence.
"""
from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
BLOCKED = ("numpy", "scipy", "qiskit", "qiskit_aer", "qiskit_ibm_runtime", "sympy", "networkx")

PRELUDE = textwrap.dedent(f"""
    import importlib.abc, sys
    BLOCKED = {BLOCKED!r}
    class Refuse(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name.split(".")[0] in BLOCKED:
                raise ModuleNotFoundError(f"No module named {{name!r}} (blocked by test)", name=name)
            return None
    sys.meta_path.insert(0, Refuse())
    for m in [m for m in sys.modules if m.split(".")[0] in BLOCKED]:
        del sys.modules[m]
    sys.path.insert(0, sys.argv[1])
""")


def _run(body: str, *args: str) -> subprocess.CompletedProcess:
    return subprocess.run([sys.executable, "-I", "-c", PRELUDE + textwrap.dedent(body), str(REPO), *args],
                          capture_output=True, text=True, timeout=300, cwd=str(REPO))


def test_core_compiles_and_identifies_without_heavy_dependencies(tmp_path):
    r = _run(f"""
        import json
        from pathlib import Path
        import dnalang
        from dnalang import Ledger, check, lower, parse
        from dnalang import placement as P
        from dnalang.lcid import CalibrationSnapshot, compute_and_verify_lcid, lower_and_verify_pcid
        out = {{}}
        for p in sorted(Path("examples").glob("*.dna")):
            org = parse(p.read_text(encoding="utf-8"))
            check(org)
            circ = lower(org)
            qasm = circ.to_qasm3()
            lcid = compute_and_verify_lcid(org)
            _, rec = lower_and_verify_pcid(org)
            out[p.name] = {{"qasm_lines": qasm.count("\\n"), "lcid": lcid.lcid, "pcid": rec.pcid}}
        cap = {{"schema": P.CAPABILITY_SCHEMA, "backend": "toy3", "n_qubits": 3, "coupling": [[0, 1], [1, 2]],
                "native_gates": ["cx", "h"]}}
        fresh = {{"schema": P.CALIBRATION_SCHEMA, "backend": "toy3", "captured_at": "2026-12-08T23:00:00Z",
                  "properties_updated_at": "2026-12-08T22:30:00Z",
                  "two_qubit_error": [[0, 1, 0.001], [1, 2, 0.02]],
                  "readout_error": [[q, 0.01] for q in range(3)], "sx_error": [[q, 0.0003] for q in range(3)]}}
        d = P.select_placement(capability=cap, interaction=[(0, 1)], n_logical=2, strategy="fresh_calibration",
                               decision_time="2026-12-09T00:00:00Z", fresh=fresh, enable=True)
        bell = parse(Path("examples/bell.dna").read_text(encoding="utf-8"))
        _, v2 = lower_and_verify_pcid(bell, backend_name="toy3", placement_decision=d,
                                      calibration=CalibrationSnapshot("a" * 64, "2026-12-08T23:00:00Z"))
        out["pcid_v2_schema"] = v2.pcid_schema
        led = Ledger(r"{tmp_path / 'ledger.jsonl'}")
        heavy = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
        print(json.dumps({{"examples": out, "heavy": heavy}}))
    """)
    assert r.returncode == 0, r.stderr[-2000:]
    res = json.loads(r.stdout.strip().splitlines()[-1])
    assert res["heavy"] == []
    assert len(res["examples"]) == 1 + len(list((REPO / "examples").glob("*.dna"))) and res["examples"]["pcid_v2_schema"] == "osiris.dnalang.pcid.v2"
    golden = json.loads((REPO / "tests" / "fixtures" / "pcid_v1_golden.json").read_text(encoding="utf-8"))
    bell = next(c for c in golden["cases"].values() if c["example"] == "bell.dna" and not c["kwargs"])
    assert res["examples"]["bell.dna"]["pcid"] == bell["pcid"], "the light core must emit the same identity"


@pytest.mark.parametrize("argv", [["parse"], ["check"], ["lower"], ["qasm"], ["ir"], ["lcid"], ["pcid"]])
def test_core_cli_commands_without_heavy_dependencies(argv):
    r = _run("""
        from dnalang.cli import main
        rc = main(sys.argv[2:])
        heavy = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
        assert heavy == [], heavy
        sys.exit(rc or 0)
    """, *argv, "examples/bell.dna")
    assert r.returncode == 0, (argv, r.stderr[-1500:])


def test_simulation_names_its_extra_instead_of_a_traceback():
    r = _run("""
        from dnalang.cli import main
        sys.exit(main(["run", "examples/bell.dna"]))
    """)
    assert r.returncode == 1
    assert "pip install 'dnalang[sim]'" in r.stderr and "Traceback" not in r.stderr, r.stderr[-1500:]


def test_base_dependencies_are_the_light_core():
    text = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    line = next(ln for ln in text.splitlines() if ln.startswith("dependencies = "))
    assert json.loads(line.split("=", 1)[1]) == ["rfc8785>=0.1.4"]


def test_exact_roundtrip_needs_only_the_qasm3_extra():
    """`qasm3_roundtrip`, including its seeded random programs, runs with openqasm3 and no heavy package."""
    pytest.importorskip("openqasm3")
    r = _run("""
        from dnalang.qasm3_roundtrip import run
        rep = run(40, seed=20261209)
        heavy = sorted(m for m in sys.modules if m.split(".")[0] in BLOCKED)
        assert rep["failures"] == 0 and rep["programs"] == 40 and heavy == [], (rep, heavy)
    """)
    assert r.returncode == 0, r.stderr[-1500:]
