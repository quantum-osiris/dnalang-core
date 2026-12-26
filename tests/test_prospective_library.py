"""Pin the prospective release independently of the legacy 141-circuit suite."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys

import pytest
import rfc8785

from dnalang import check, lcid_of, lower, parse

LIB = Path(__file__).resolve().parents[1] / "research_library"
FOLDER = LIB / "prospective"
INDEX = json.loads((FOLDER / "manifest.json").read_bytes())
BUILD = json.loads((FOLDER / "build.json").read_bytes())
IDEAL = json.loads((FOLDER / "verification.json").read_bytes())


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _ids():
    p4 = {f"P4_a{i:02d}_{basis}" for i in range(41) for basis in "XY"}
    p5 = {f"P5_{arm}_{t}" for arm in ("idle", "sync", "stag") for t in (8, 16, 32)}
    p6 = {f"P6_{state}_{b}" for state in ("zero", "one", "minus", "plus") for b in ("0", "Z")}
    return p4 | p5 | p6 | {f"P6_plus_{k}" for k in range(1, 18)}


def _discover(*args, cwd=LIB.parent):
    return subprocess.run(
        [sys.executable, "-B", "-m", "research_library.prospective", *args],
        cwd=cwd,
        capture_output=True,
        text=True,
        timeout=30,
    )


def test_prospective_inventory_and_origin():
    raw = (FOLDER / "manifest.json").read_bytes()
    assert _sha(raw) == "8e4dd097ba9d365585c7df0ef209c42c5c588e2ed55d43e37eb42c5744f4cc7b"
    assert raw == rfc8785.dumps(INDEX)
    assert INDEX["schema"] == "dna-research/prospective-v1"
    assert INDEX["compiler_revision"] == BUILD["pin"] == "65a5e5a007220a8487790ec35a6f55fa21a47919"
    assert INDEX["compiler_tree"] == BUILD["tree"] == "545f920b57d8152de0baced35c48d63a393d5735"
    assert INDEX["execution_class"] == "IDEAL_SIMULATION"
    assert INDEX["hardware"] == IDEAL["hardware"] == "NOT_RUN"
    assert INDEX["pulse_scheduler"] == IDEAL["pulse_scheduler"] == "NOT_RUN"
    for key in ("plan", "verification", "build"):
        assert _sha((LIB / INDEX[key + "_path"]).read_bytes()) == INDEX[key + "_sha256"]
    assert INDEX["plan_sha256"] == BUILD["plan"]
    assert sorted(_ids()) == [row["id"] for row in INDEX["cases"]]
    assert _ids() == set(BUILD["cases"]) == set(IDEAL["cases"])
    assert Counter(row["program"] for row in INDEX["cases"]) == {"P4": 82, "P5": 9, "P6": 25}
    assert len({row["source_sha256"] for row in INDEX["cases"]}) == 116
    assert IDEAL["tolerance"] == 1e-9
    assert sorted(BUILD["schedule"]) == ["P4", "P5", "P6_A", "P6_B"]
    for arm, blocks in BUILD["schedule"].items():
        required = sorted(name for name in _ids() if name.startswith(arm[:2]))
        assert len(blocks) == 24 and all(sorted(block) == required for block in blocks)


def test_prospective_discovery():
    run = _discover("--verify", "--program", "P6")
    assert run.returncode == 0, run.stderr
    reply = json.loads(run.stdout)
    assert reply["hashes_checked"] == reply["recompiled"] == 116
    assert len(reply["cases"]) == 25 and all(row["program"] == "P6" for row in reply["cases"])
    assert reply["hardware"] == "NOT_RUN"
    assert _discover("--case", "../P4").returncode != 0


@pytest.mark.parametrize(
    "target",
    [
        "manifest.json",
        "P4/P4_a00_X.dna",
        "P5/P5_sync_8.qasm",
        "P6/P6_plus_1.ir.json",
        "verification.json",
        "extra.dna",
    ],
)
def test_prospective_rejects_drift_even_when_filter_hides_it(tmp_path, target):
    copy = tmp_path / "research_library" / "prospective"
    shutil.copytree(FOLDER, copy)
    with (copy / target).open("ab") as f:
        f.write(b"\n")
    run = _discover("--case", "P4_a20_Y", cwd=tmp_path)
    assert run.returncode != 0 and not run.stdout
    assert ("unlisted" if target == "extra.dna" else "SHA-256 mismatch") in run.stderr


def _timing(ops, mode, time_us):
    """Logical zero-width pulse times. No physical scheduler is assumed."""
    total_ns = time_us * 1000
    for wire in range(8):
        elapsed = 0
        pulses = []
        for op in ops:
            if op.qubits != (wire,):
                continue
            if op.name == "delay":
                assert op.duration_exact_s > 0
                elapsed += op.duration_exact_s * 10**9
            if op.name in ("x", "y"):
                pulses.append((op.name, elapsed))
        assert elapsed == total_ns
        shift = 0 if mode == "sync" else 2 * (wire % 2) - 1
        expected = [
            (axis, (4 * j + 2 + shift) * total_ns // 32) for j, axis in enumerate("xyxyxyxy")
        ]
        assert pulses == ([] if mode == "idle" else expected)


@pytest.mark.parametrize("row", INDEX["cases"], ids=lambda row: row["id"])
def test_prospective_exact_lowering_and_controls(row):
    name = row["id"]
    group, arm, setting = name.split("_")
    assert row["program"] == group
    files = {}
    for key, suffix in [("source", "dna"), ("ir", "ir.json"), ("qasm", "qasm")]:
        path = row["path" if key == "source" else key + "_path"]
        assert path == f"prospective/{group}/{name}.{suffix}"
        files[key] = (LIB / path).read_bytes()
        assert _sha(files[key]) == row[key + "_sha256"] == BUILD["cases"][name]["files"][suffix]
    org = parse(files["source"].decode())
    diag = check(org)
    assert org.name == name and org.lang_version == "0.5" and org.genome
    assert diag.ok() and not diag.warnings
    ir = lower(org).validate()
    assert ir.canonical().encode() == files["ir"]
    assert ir.to_qasm3().encode() == files["qasm"]
    assert lcid_of(org)[0] == row["lcid"]
    n = {"P4": 2, "P5": 8, "P6": 18}[group]
    assert ir.n_qubits == ir.n_cbits == row["qubits"] == row["cbits"] == n
    writes = [[op.qubits[0], op.cbit] for op in ir.ops if op.name == "measure"]
    assert writes == row["measurement_q_to_c"] == [[i, i] for i in range(n)]
    assert ir.count("cx") == row["cx"] == BUILD["cases"][name]["cx"]
    assert ir.depth() == row["depth_ir"] == BUILD["cases"][name]["depth_ir"]
    for branch in ("raw", "opt1"):
        prior = IDEAL["cases"][name][branch]
        assert 0 <= prior["tvd"] <= 1e-9 and 0 <= prior["abs_infidelity"] <= 1e-9
    if group == "P4":
        theta = math.radians(51.843 + (int(arm[1:]) - 20) / 2)
        rz = [op.params[0] for op in ir.ops if op.name == "rz"]
        assert rz == pytest.approx(
            [theta, -theta] + ([-math.pi / 2] * 2 if setting == "Y" else []), abs=1e-13, rel=0
        )
        assert [
            (op.qubits, op.duration_exact_s * 10**6) for op in ir.ops if op.name == "delay"
        ] == [((0,), 8), ((1,), 8)]
        assert ir.count("cx") == 1
    elif group == "P5":
        assert ir.count("cx") == 0
        _timing(ir.ops, arm, int(setting))
    else:
        assert ir.count("cx") == (17 if arm in ("plus", "minus") else 0)
        assert ir.count("x") == (18 if arm == "one" else 0)
        assert ir.count("z") == int(arm == "minus")
        assert ir.count("h") == int(arm in ("plus", "minus")) + 18 * (setting != "Z")
        expected = [] if setting in ("Z", "0") else [-math.pi * int(setting) / 18] * 18
        assert [op.params[0] for op in ir.ops if op.name == "rz"] == pytest.approx(
            expected, abs=1e-13, rel=0
        )
