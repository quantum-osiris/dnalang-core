"""Regression tests for Phase B fix #6: optional extras fail closed with clear
ImportError messages naming the pip extra, only when invoked.

rfc8785 stays the single required core dependency; importing `dnalang` never
requires qiskit/sympy/pennylane. Missing extras must produce actionable
messages (pip install 'dnalang-core[<extra>]') instead of bare
ModuleNotFoundError, and only at the invocation site.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_require_returns_module_when_available():
    from dnalang.optional_deps import require
    import json as _json  # stdlib stand-in for an installed module
    assert require("json", "dev") is _json


def test_require_raises_clear_error_naming_extra():
    from dnalang.optional_deps import require
    with pytest.raises(ImportError) as excinfo:
        require("definitely_not_a_real_module_xyz", "sim")
    msg = str(excinfo.value)
    assert "definitely_not_a_real_module_xyz" in msg
    assert "pip install 'dnalang[sim]'" in msg


def test_importing_dnalang_needs_no_optional_extras():
    """Core import must work with every optional extra blocked."""
    code = (
        "import sys\n"
        "for m in ('qiskit', 'qiskit_aer', 'qiskit_ibm_runtime', 'sympy', 'pennylane'):\n"
        "    sys.modules[m] = None\n"
        "import dnalang\n"
        "print('CORE_IMPORT_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CORE_IMPORT_OK" in proc.stdout


def test_aer_backend_fail_closed_with_clear_message_when_extra_missing():
    code = (
        "import sys\n"
        "sys.modules['qiskit'] = None\n"
        "sys.modules['qiskit.transpiler'] = None\n"
        "sys.modules['qiskit_aer'] = None\n"
        "from dnalang.backends import aer\n"
        "try:\n"
        "    aer.run([], shots=1)\n"
        "    print('NO_RAISE')\n"
        "except ImportError as e:\n"
        "    msg = str(e)\n"
        "    assert 'pip install' in msg and 'dnalang[' in msg, msg\n"
        "    print('CLEAR_ERROR_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAR_ERROR_OK" in proc.stdout
    assert "NO_RAISE" not in proc.stdout


def test_ibm_backend_fail_closed_with_clear_message_when_extra_missing():
    code = (
        "import sys\n"
        "sys.modules['qiskit_ibm_runtime'] = None\n"
        "from dnalang.backends import ibm\n"
        "try:\n"
        "    ibm.service()\n"
        "    print('NO_RAISE')\n"
        "except ImportError as e:\n"
        "    msg = str(e)\n"
        "    assert \"dnalang[ibm]\" in msg, msg\n"
        "    print('CLEAR_ERROR_OK')\n"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True,
        cwd=REPO_ROOT, timeout=120,
    )
    assert proc.returncode == 0, proc.stderr
    assert "CLEAR_ERROR_OK" in proc.stdout
    assert "NO_RAISE" not in proc.stdout


def test_rfc8785_remains_required_core_dependency():
    """rfc8785 is the single hard dependency; lcid must import it at module level."""
    import dnalang.lcid as lcid
    import rfc8785  # noqa: F401 - must be importable in the core env
    assert hasattr(lcid, "rfc8785")
