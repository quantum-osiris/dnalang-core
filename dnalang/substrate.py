"""Execution-substrate identification (ACC-01): Termux => NODE_ALPHA_EDGE, never bare aarch64.

Substrate identity is recorded in receipts for provenance only. It is never part of an
LCID/PCID preimage: the same logical circuit must hash identically on every substrate.
"""
from __future__ import annotations

import os
import platform
from dataclasses import dataclass
from typing import Mapping, Optional


@dataclass(frozen=True)
class NodeSubstrateContext:
    node_id: str
    arch: str
    is_termux: bool


def probe_node_substrate(env: Optional[Mapping[str, str]] = None) -> NodeSubstrateContext:
    environ = os.environ if env is None else env
    is_termux = bool(environ.get("TERMUX_VERSION")) or ("com.termux" in environ.get("PREFIX", ""))
    return NodeSubstrateContext(
        node_id="NODE_ALPHA_EDGE" if is_termux else "NODE_BETA_WORKSTATION",
        arch=(platform.machine() or "unknown").lower(),
        is_termux=is_termux,
    )
