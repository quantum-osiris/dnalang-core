"""Cross-node quarantine: content-addressed staging, static inspection, explicit promotion.

Threat model and limits (see docs/SYS-021-LCID-PCID.md §Quarantine):

* Inbound files from Node Alpha <-> Node Beta sync land in an inbox, then are staged into a
  content-addressed, read-only quarantine under OSIRIS_HOME (default ~/.osiris). The
  quarantine root may not live inside a git checkout or inside the inbox.
* Staging never follows symlinks (rejected, not copied), rejects special files, enforces
  per-file / total / count limits, reads each file once through O_NOFOLLOW and stores exactly
  the bytes it inspected (no TOCTOU re-read), and never stores secret-looking files.
* Only allow-listed types are admissible. `.py` is inspected with a bounded `ast.parse`
  (never imported or executed); `.dna` must parse, pass semantic checks, project to an
  LCID and pass the DD-parity policy (prose-only legacy `.dna` therefore fails).
* Static inspection is a validation step, not a sandbox. Admissibility grants no authority.
* Promotion out of quarantine requires an explicit approver string, re-verifies the blob
  hash, never overwrites, and is atomic.
"""
from __future__ import annotations

import ast
import hashlib
import json
import math
import os
import re
import stat
import unicodedata
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import rfc8785

from .lcid import JCS_SAFE_INT_MAX, LCIDCanonicalizationError, compute_and_verify_lcid
from .lexer import LexError
from .parser import ParseError, parse
from .sema import SemaError

MAX_FILE_BYTES = 2 * 1024 * 1024
MAX_TOTAL_BYTES = 64 * 1024 * 1024
MAX_FILES = 2000
MAX_PY_AST_NODES = 200_000

INSPECTED_SUFFIXES = {".py": "python", ".dna": "dna"}
INERT_TEXT_SUFFIXES = {".md", ".txt", ".json", ".csv", ".toml", ".yaml", ".yml"}
SECRET_NAME_RE = re.compile(
    r"(?i)(^\.env($|\.)|^id_(rsa|dsa|ecdsa|ed25519)|\.(pem|key|p12|pfx|kdbx|keystore|jks)$"
    r"|^apikey.*\.json$|^credentials.*\.json$|^\.netrc$|^\.pgpass$|^\.npmrc$|^\.pypirc$|^\.bash_history$)"
)
SECRET_CONTENT_RE = re.compile(r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----|\bAKIA[0-9A-Z]{16}\b|\bgh[pousr]_[A-Za-z0-9]{36,}\b")


def osiris_home(env: Optional[Mapping[str, str]] = None) -> Path:
    environ = os.environ if env is None else env
    return Path(environ.get("OSIRIS_HOME") or (Path.home() / ".osiris"))


BINARY_CONTAINER_MAGICS: Tuple[Tuple[bytes, str], ...] = (
    (b"\x7fELF", "ELF"),
    (b"DNAPACK", "DNAPACK"),
    (b"MZ\x90\x00", "PE_COFF"),
    (b"\xfe\xed\xfa\xce", "MACHO_32"),
    (b"\xce\xfa\xed\xfe", "MACHO_32_LE"),
    (b"\xfe\xed\xfa\xcf", "MACHO_64"),
    (b"\xcf\xfa\xed\xfe", "MACHO_64_LE"),
)

_HEX_DIGEST_RE = re.compile(r"^(?:sha256:)?[0-9a-fA-F]{32,128}$")
_PROTECTED_EVALUATOR_RE = re.compile(
    r"(?:^|/)(?:tests|governance)(?:/|$)|(?:^|/)(?:stat_gate\.py|GEMINI\.md)$"
)



def shannon_entropy_bits(data: str) -> float:
    """Compute character-level Shannon entropy H(X) in bits/char."""
    if not data:
        return 0.0
    counts: Dict[str, int] = {}
    for ch in data:
        counts[ch] = counts.get(ch, 0) + 1
    length = len(data)
    return -sum((c / length) * math.log2(c / length) for c in counts.values())



class CrossNodeASTFirewall(ast.NodeVisitor):
    """Deterministic `SYS-025` + `Gate 1` + `CIL L2` static Python AST auditor."""

    FORBIDDEN_CALLS: frozenset[str] = frozenset({
        "eval",
        "exec",
        "compile",
        "__import__",
        "system",
        "popen",
        "dlopen",
    })
    FORBIDDEN_MODULES: frozenset[str] = frozenset({"ctypes", "pty"})
    DEPRECATED_SDK_MODULES: frozenset[str] = frozenset({"qnexus"})
    SUSPICIOUS_CRED_NAMES: frozenset[str] = frozenset({
        "api_key",
        "apikey",
        "secret",
        "token",
        "password",
        "private_key",
        "bearer",
        "osiris_pg_url",
    })
    HARDCODED_PATH_RE = re.compile(
        r"(?:^~/fold/|/sdcard/Download/|/data/data/com\.termux/|/home/enki/|^/root/"
        r"|apikey[^/]*\.json|(?:^|/)\.env(?:\.[A-Za-z0-9_.-]+)?$|(?:^|/)\.bash_history$)"
    )
    LEGACY_CRYPTO_RE = re.compile(r"(?:\bssh-rsa\b|\bPKCS1v15\b|BEGIN\s+RSA\s+PRIVATE\s+KEY)")

    def __init__(self) -> None:
        self.violations: List[str] = []
        self.node_depths: List[int] = []
        self.literal_entropies: List[float] = []
        self._depth = 0

    def generic_visit(self, node: ast.AST) -> None:
        self.node_depths.append(self._depth)
        self._depth += 1
        super().generic_visit(node)
        self._depth -= 1

    def visit_Import(self, node: ast.Import) -> None:
        for alias in node.names:
            root_mod = alias.name.split(".")[0]
            if root_mod in self.FORBIDDEN_MODULES:
                self.violations.append(
                    f"L{node.lineno}: [FORBIDDEN_AST_PRIMITIVE] Blocked import '{alias.name}'"
                )
            elif root_mod in self.DEPRECATED_SDK_MODULES:
                self.violations.append(
                    f"L{node.lineno}: [SYS025_DEPRECATED_DEPENDENCY] Deprecated import '{alias.name}'; migrate to bluequbit"
                )
        self.generic_visit(node)

    def visit_ImportFrom(self, node: ast.ImportFrom) -> None:
        if node.module:
            root_mod = node.module.split(".")[0]
            if root_mod in self.FORBIDDEN_MODULES:
                self.violations.append(
                    f"L{node.lineno}: [FORBIDDEN_AST_PRIMITIVE] Blocked import from '{node.module}'"
                )
            elif root_mod in self.DEPRECATED_SDK_MODULES:
                self.violations.append(
                    f"L{node.lineno}: [SYS025_DEPRECATED_DEPENDENCY] Deprecated import from '{node.module}'; migrate to bluequbit"
                )
        for alias in node.names:
            if alias.name == "PKCS1v15":
                self.violations.append(
                    f"L{node.lineno}: [SYS025_LEGACY_CRYPTO] Legacy RSA PKCS1v15 primitive prohibited"
                )
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:
        func_name: Optional[str] = None
        if isinstance(node.func, ast.Name):
            func_name = node.func.id
        elif isinstance(node.func, ast.Attribute):
            func_name = node.func.attr
        if func_name in self.FORBIDDEN_CALLS:
            self.violations.append(
                f"L{node.lineno}: [FORBIDDEN_AST_PRIMITIVE] Blocked call '{func_name}()'"
            )
        elif func_name == "PKCS1v15":
            self.violations.append(
                f"L{node.lineno}: [SYS025_LEGACY_CRYPTO] Legacy RSA PKCS1v15 call prohibited"
            )
        if func_name in ("Popen", "run", "call", "check_call", "check_output"):
            for kw in node.keywords:
                if kw.arg == "shell" and isinstance(kw.value, ast.Constant) and kw.value.value is True:
                    self.violations.append(
                        f"L{node.lineno}: [FORBIDDEN_AST_PRIMITIVE] Subprocess '{func_name}(..., shell=True)' prohibited"
                    )
        self.generic_visit(node)

    def _check_secret_target(self, lineno: int, target_name: str, val: str) -> None:
        t_low = target_name.lower()
        if any(k in t_low for k in self.SUSPICIOUS_CRED_NAMES) and len(val) >= 12 and not _HEX_DIGEST_RE.match(val):
            self.violations.append(
                f"L{lineno}: [GATE1_CREDENTIAL_VIOLATION] Literal secret assigned to '{target_name}'"
            )

    def visit_Assign(self, node: ast.Assign) -> None:
        if isinstance(node.value, ast.Constant) and isinstance(node.value.value, str):
            val = node.value.value
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self._check_secret_target(node.lineno, target.id, val)
        self.generic_visit(node)

    def visit_AnnAssign(self, node: ast.AnnAssign) -> None:
        if (
            isinstance(node.target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and isinstance(node.value.value, str)
        ):
            self._check_secret_target(node.lineno, node.target.id, node.value.value)
        self.generic_visit(node)

    def visit_Constant(self, node: ast.Constant) -> None:
        if isinstance(node.value, str) and node.value:
            val = node.value
            ent = shannon_entropy_bits(val)
            self.literal_entropies.append(ent)
            if self.HARDCODED_PATH_RE.search(val):
                self.violations.append(
                    f"L{node.lineno}: [CIL_L2_PATH_VIOLATION] Hardcoded substrate or secret path '{val}'"
                )
            if self.LEGACY_CRYPTO_RE.search(val):
                self.violations.append(
                    f"L{node.lineno}: [SYS025_LEGACY_CRYPTO] Legacy RSA/PKCS1 literal detected"
                )
            if (
                len(val) >= 24
                and " " not in val
                and "/" not in val
                and not _HEX_DIGEST_RE.match(val)
                and ent >= 4.3
            ):
                self.violations.append(
                    f"L{node.lineno}: [GATE1_ENTROPY_VIOLATION] High-entropy secret literal ({ent:.2f} bits/char)"
                )
        self.generic_visit(node)


def canonicalize_python_ast(node: Any) -> Any:
    """Project Python `ast.AST` into a Python 3.10-3.14 version-neutral, float-free tree."""
    if isinstance(node, ast.AST):
        fields: Dict[str, Any] = {"_type": node.__class__.__name__}
        for field_name in sorted(node._fields):
            if field_name == "ctx":
                continue
            val = getattr(node, field_name)
            # Python 3.12+ added `type_params=[]` to FunctionDef/AsyncFunctionDef/ClassDef;
            # omit when empty so Python 3.11 and 3.12-3.14 emit identical canonical JCS trees.
            if field_name == "type_params" and isinstance(val, list) and len(val) == 0:
                continue
            fields[field_name] = canonicalize_python_ast(val)
        return fields
    if isinstance(node, list):
        return [canonicalize_python_ast(item) for item in node]
    if isinstance(node, bytes):
        return {"_bytes_hex": node.hex()}
    if isinstance(node, bool) or node is None:
        return node
    if isinstance(node, int):
        if abs(node) <= JCS_SAFE_INT_MAX:
            return node
        return {"_bigint": str(node)}
    if isinstance(node, float):
        if not math.isfinite(node):
            return {"_nonfinite_float": str(node)}
        if node == 0.0:
            return {"_float": "0"}
        return {"_float": repr(node)}
    if isinstance(node, complex):
        r = "0" if node.real == 0.0 else repr(node.real)
        im = "0" if node.imag == 0.0 else repr(node.imag)
        return {"_complex": [r, im]}
    if isinstance(node, str):
        return unicodedata.normalize("NFC", node)
    return str(node)


@dataclass(frozen=True)
class QuarantineASTReceipt:
    admissible: bool
    authority_granted: bool
    source_kind: str               # python | dna | text | rejected
    source_label: str
    raw_sha256: Optional[str]
    normalized_source_sha256: Optional[str]
    canonical_ast_sha256: Optional[str]
    lcid: Optional[str]
    violations: Tuple[str, ...]


def _detect_binary_container(raw_bytes: bytes) -> Optional[str]:
    for magic, label in BINARY_CONTAINER_MAGICS:
        if raw_bytes.startswith(magic):
            return label
    if b"\x00" in raw_bytes:
        return "NUL_BINARY_BLOB"
    return None


def _reject(label: str, kind: str, raw_sha: Optional[str], *violations: str, norm: Optional[str] = None) -> QuarantineASTReceipt:
    return QuarantineASTReceipt(False, False, kind, label, raw_sha, norm, None, None, tuple(violations))


def inspect_quarantine_payload(
    raw_bytes: bytes,
    *,
    source_label: str = "<quarantine>",
    allow_evaluator_paths: bool = False,
    enforce_dd_parity: bool = True,
    feature_version: Optional[Tuple[int, int]] = None,
) -> QuarantineASTReceipt:
    """Statically inspect one inbound file. Never imports or executes it."""
    label = unicodedata.normalize("NFC", source_label).replace("\\", "/")
    name = label.rsplit("/", 1)[-1]
    suffix = ("." + name.rsplit(".", 1)[-1].lower()) if "." in name else ""
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()

    if SECRET_NAME_RE.search(name):
        return _reject(label, "rejected", raw_sha, f"[SECRET_FILE_REJECTED] '{name}' matches a secret-file pattern")
    container = _detect_binary_container(raw_bytes)
    if container is not None:
        return _reject(label, "rejected", raw_sha, f"[CONTAINER_VIOLATION] binary {container} content prohibited")
    kind = INSPECTED_SUFFIXES.get(suffix) or ("text" if suffix in INERT_TEXT_SUFFIXES else None)
    if kind is None:
        return _reject(label, "rejected", raw_sha, f"[FILETYPE_REJECTED] suffix '{suffix or '<none>'}' not allow-listed")
    try:
        decoded = raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        return _reject(label, kind, raw_sha, f"[UTF8_DECODE_VIOLATION] invalid UTF-8 at byte {exc.start}")

    text = unicodedata.normalize("NFC", decoded).replace("\r\n", "\n").replace("\r", "\n")
    norm_sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    pre: List[str] = []
    if SECRET_CONTENT_RE.search(text):
        pre.append("[SECRET_CONTENT_REJECTED] private key or provider token pattern in content")
    if not allow_evaluator_paths and _PROTECTED_EVALUATOR_RE.search(label):
        pre.append(f"[EVALUATOR_INTEGRITY] protected evaluator/governance path '{label}'")

    if kind == "text":
        if suffix == ".json":
            try:
                from .ledger_version import _reject_duplicate_keys
                json.loads(text, object_pairs_hook=_reject_duplicate_keys)
            except ValueError as exc:
                pre.append(f"[JSON_REJECTED] {exc}")
        return QuarantineASTReceipt(not pre, False, "text", label, raw_sha, norm_sha, None, None, tuple(pre))

    if kind == "dna":
        try:
            rec = compute_and_verify_lcid(parse(text), source_bytes=raw_bytes, enforce_dd_parity=enforce_dd_parity)
        except (LexError, ParseError, SemaError, LCIDCanonicalizationError, ValueError, RecursionError) as exc:
            return _reject(label, "dna", raw_sha, *pre, f"[DNA_REJECTED] {exc}", norm=norm_sha)
        violations = tuple(pre + list(rec.dd_violations if enforce_dd_parity else ()))
        return QuarantineASTReceipt(not violations and rec.verified, False, "dna", label, raw_sha, norm_sha,
                                    None, rec.lcid, violations)

    kw: Dict[str, Any] = {"filename": label}
    if feature_version is not None:
        kw["feature_version"] = feature_version
    try:
        tree = ast.parse(text, **kw)
    except (SyntaxError, ValueError, RecursionError, MemoryError) as exc:
        return _reject(label, "python", raw_sha, *pre, f"[SYNTAX_REJECTED] {exc}", norm=norm_sha)
    n_nodes = sum(1 for _ in ast.walk(tree))
    if n_nodes > MAX_PY_AST_NODES:
        return _reject(label, "python", raw_sha, *pre, f"[AST_TOO_LARGE] {n_nodes} nodes", norm=norm_sha)
    fw = CrossNodeASTFirewall()
    try:
        fw.visit(tree)
        canon_sha = hashlib.sha256(rfc8785.dumps(canonicalize_python_ast(tree))).hexdigest()
    except RecursionError:
        return _reject(label, "python", raw_sha, *pre, "[AST_TOO_DEEP]", norm=norm_sha)
    violations = tuple(pre + fw.violations)
    return QuarantineASTReceipt(not violations, False, "python", label, raw_sha, norm_sha, canon_sha, None, violations)


def triangulate_sync_diff(local: QuarantineASTReceipt, incoming: QuarantineASTReceipt) -> str:
    """Classify a cross-node difference: byte-exact, normalization drift, formatting-only, or semantic."""
    if not local.admissible or not incoming.admissible:
        return "QUARANTINE_REJECTED"
    if local.raw_sha256 == incoming.raw_sha256:
        return "BYTE_EXACT"
    if local.normalized_source_sha256 and local.normalized_source_sha256 == incoming.normalized_source_sha256:
        return "LINE_ENDING_OR_NFC_DRIFT"
    for f in ("canonical_ast_sha256", "lcid"):
        a, b = getattr(local, f), getattr(incoming, f)
        if a is not None and a == b:
            return "FORMATTING_OR_COMMENT_ONLY"
    return "SEMANTIC_MUTATION"


# --------------------------------------------------------------------------- staging
class QuarantineError(RuntimeError):
    pass


@dataclass(frozen=True)
class QuarantineBatchReport:
    admissible: bool
    authority_granted: bool
    batch_id: str
    quarantine_root: str
    staged_count: int
    rejected_count: int
    receipts: Tuple[QuarantineASTReceipt, ...]


def _inside(child: Path, parent: Path) -> bool:
    try:
        child.relative_to(parent)
        return True
    except ValueError:
        return False


def _in_git_checkout(p: Path) -> bool:
    return any((d / ".git").exists() for d in [p, *p.parents])


def _atomic_write_readonly(dest: Path, data: bytes, mode: int = 0o444) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.parent / f".tmp-{os.getpid()}-{dest.name}"
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_EXCL | getattr(os, "O_NOFOLLOW", 0), 0o600)
    try:
        os.write(fd, data)
        os.fsync(fd)
    finally:
        os.close(fd)
    os.chmod(tmp, mode)
    os.replace(tmp, dest)


def _read_regular_nofollow(path: Path, limit: int) -> bytes:
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0))
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise QuarantineError("not a regular file")
        if st.st_size > limit:
            raise QuarantineError(f"size {st.st_size} exceeds limit {limit}")
        chunks, total = [], 0
        while True:
            b = os.read(fd, 65536)
            if not b:
                break
            total += len(b)
            if total > limit:
                raise QuarantineError(f"grew beyond limit {limit} while reading")
            chunks.append(b)
        return b"".join(chunks)
    finally:
        os.close(fd)


def stage_and_inspect_quarantine_tree(
    incoming_dir: Path,
    *,
    quarantine_root: Optional[Path] = None,
    ledger: Any = None,
    allow_evaluator_paths: bool = False,
    enforce_dd_parity: bool = True,
    max_file_bytes: int = MAX_FILE_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    max_files: int = MAX_FILES,
) -> QuarantineBatchReport:
    """Stage every entry under `incoming_dir` into the content-addressed quarantine.

    Every directory entry is accounted for: unsupported, oversized, symlinked, special or
    secret files appear as rejected receipts, so a batch is admissible only if all are.
    """
    src = Path(os.path.realpath(incoming_dir))
    if not src.is_dir():
        raise FileNotFoundError(f"incoming directory not found: {incoming_dir}")
    q_root = Path(os.path.realpath(quarantine_root or (osiris_home() / "quarantine")))
    if _inside(q_root, src) or _inside(src, q_root):
        raise QuarantineError("quarantine root and inbox must not contain each other")
    if _in_git_checkout(q_root):
        raise QuarantineError(f"quarantine root {q_root} is inside a git checkout")

    receipts: List[QuarantineASTReceipt] = []
    total = 0
    for dirpath, dirnames, filenames in os.walk(src, followlinks=False):
        dp = Path(dirpath)
        for d in sorted(dirnames):
            if (dp / d).is_symlink():
                receipts.append(_reject((dp / d).relative_to(src).as_posix(), "rejected", None, "[SYMLINK_REJECTED] directory symlink"))
        dirnames[:] = sorted(d for d in dirnames if not (dp / d).is_symlink() and d != ".git")
        for fn in sorted(filenames):
            p = dp / fn
            rel = p.relative_to(src).as_posix()
            if len(receipts) >= max_files:
                raise QuarantineError(f"file count exceeds limit {max_files}")
            st = os.lstat(p)
            if stat.S_ISLNK(st.st_mode):
                receipts.append(_reject(rel, "rejected", None, "[SYMLINK_REJECTED] symlinks are never followed"))
                continue
            if not stat.S_ISREG(st.st_mode):
                receipts.append(_reject(rel, "rejected", None, "[SPECIAL_FILE_REJECTED]"))
                continue
            if SECRET_NAME_RE.search(fn):
                receipts.append(_reject(rel, "rejected", None, f"[SECRET_FILE_REJECTED] '{fn}' not read or stored"))
                continue
            try:
                raw = _read_regular_nofollow(p, max_file_bytes)
            except (QuarantineError, OSError) as exc:
                receipts.append(_reject(rel, "rejected", None, f"[READ_REJECTED] {exc}"))
                continue
            total += len(raw)
            if total > max_total_bytes:
                raise QuarantineError(f"batch exceeds transfer limit {max_total_bytes} bytes")
            rec = inspect_quarantine_payload(raw, source_label=rel, allow_evaluator_paths=allow_evaluator_paths,
                                             enforce_dd_parity=enforce_dd_parity)
            if not any(v.startswith(("[SECRET_", "[CONTAINER_")) for v in rec.violations):
                blob = q_root / "blobs" / rec.raw_sha256
                if not blob.exists():
                    _atomic_write_readonly(blob, raw)
            receipts.append(rec)

    receipts.sort(key=lambda r: r.source_label)
    body = [asdict(r) for r in receipts]
    batch_id = hashlib.sha256(rfc8785.dumps(body)).hexdigest()
    rejected = sum(1 for r in receipts if not r.admissible)
    report = QuarantineBatchReport(rejected == 0 and bool(receipts), False, batch_id, str(q_root),
                                   len(receipts), rejected, tuple(receipts))
    manifest = q_root / "batches" / f"{batch_id}.json"
    if not manifest.exists():
        _atomic_write_readonly(manifest, rfc8785.dumps(asdict(report)))
    if ledger is not None:
        from .ledger_version import append_receipt
        append_receipt(ledger, "ARTIFACT_QUARANTINED", {
            "authority_granted": False, "batch_id": batch_id, "admissible": report.admissible,
            "staged_count": report.staged_count, "rejected_count": rejected})
    return report


def promote_quarantined(
    quarantine_root: Path,
    batch_id: str,
    source_label: str,
    dest: Path,
    *,
    approved_by: str,
    ledger: Any = None,
) -> Dict[str, Any]:
    """Copy one admissible, quarantined file to `dest` after explicit approval.

    Re-verifies the batch manifest and the blob hash; never overwrites; atomic; non-executable.
    """
    if not approved_by or not approved_by.strip():
        raise QuarantineError("promotion requires an explicit approver")
    q_root = Path(os.path.realpath(quarantine_root))
    manifest_path = q_root / "batches" / f"{batch_id}.json"
    raw_manifest = manifest_path.read_bytes()
    if hashlib.sha256(rfc8785.dumps(json.loads(raw_manifest)["receipts"])).hexdigest() != batch_id:
        raise QuarantineError("batch manifest does not match its batch_id")
    rec = next((r for r in json.loads(raw_manifest)["receipts"] if r["source_label"] == source_label), None)
    if rec is None or not rec["admissible"]:
        raise QuarantineError(f"'{source_label}' is not an admissible member of batch {batch_id}")
    data = (q_root / "blobs" / rec["raw_sha256"]).read_bytes()
    if hashlib.sha256(data).hexdigest() != rec["raw_sha256"]:
        raise QuarantineError("quarantined blob hash mismatch (tampered)")
    dest = Path(dest)
    if dest.exists() or dest.is_symlink():
        raise QuarantineError(f"refusing to overwrite existing {dest}")
    _atomic_write_readonly(dest, data, 0o644)
    out = {"approved_by": approved_by.strip(), "authority_granted": False, "batch_id": batch_id,
           "dest": str(dest), "raw_sha256": rec["raw_sha256"], "source_label": source_label}
    if ledger is not None:
        from .ledger_version import append_receipt
        append_receipt(ledger, "ARTIFACT_PROMOTED", out)
    return out
