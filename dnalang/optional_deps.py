"""Clear fail-closed errors for optional extras (Phase B fix #6).

``rfc8785`` remains the single required core dependency (see pyproject.toml).
Optional extras (qiskit, qiskit-aer, qiskit-ibm-runtime, sympy, qasm3, ...)
are imported lazily at their invocation sites; this helper converts a missing
extra into a clear ImportError naming the pip extra, instead of a bare
ModuleNotFoundError. Import errors surface only when the target operation is
actually invoked — importing :mod:`dnalang` never requires the extras.
"""

from __future__ import annotations

import importlib
from types import ModuleType


def require(module: str, extra: str) -> ModuleType:
    """Import an optional dependency or raise a clear, actionable error.

    Raises ModuleNotFoundError (an ImportError subclass) carrying ``name`` so
    the CLI's existing handler in ``dnalang.cli.main`` can present its clean
    ``pip install 'dnalang[<extra>]'`` message without a traceback; library
    callers still receive a clear ImportError at the invocation site only.

    Parameters
    ----------
    module:
        Importable module path, e.g. ``"qiskit_aer"``.
    extra:
        pip extra name from pyproject.toml, e.g. ``"sim"``.
    """
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        raise ModuleNotFoundError(
            f"optional dependency {module!r} is required for this operation but is not "
            f"installed; install it with: pip install 'dnalang[{extra}]'",
            name=module,
        ) from exc
