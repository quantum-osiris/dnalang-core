"""Append-only, hash-chained run ledger (JSONL).

Each entry: {"prev": <hash>, "ts": ..., ...payload..., "hash": SHA256(prev || canonical(payload))}.
Tamper-evidence rests on SHA-256 collision resistance and nothing else. `verify()`
re-derives every hash. Entries are written *before* a job is submitted (write-ahead)
and completed by a second entry when results arrive, so an abandoned job still
leaves a trace.

Several processes may append to one ledger. Reading the chain's head and writing the entry
that extends it happen under one exclusive lock, so two writers can never extend the same
head. The lock is on a file of its own, `<ledger>.append.lock`, and not on the ledger:
osiris-cli's genome ledger already holds a lock on the ledger and on `<ledger>.lock` when it
calls `append`, and taking either again from here would wait forever. The lock file is empty
and is never deleted. The lock is advisory: it does not cover writers that bypass this
module, or file systems without working locks (some network mounts).

This file uses only the standard library, because osiris-cli loads it by path.
"""
from __future__ import annotations

import hashlib
import json
import os
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, Optional

GENESIS = "0" * 64


def _canon(d: Dict[str, Any]) -> str:
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class LedgerIntegrityError(ValueError):
    """Raised when a ledger cannot be safely appended to (torn tail, corrupt record)."""


try:
    from fcntl import LOCK_EX, flock

    def _lock(fd: int) -> None:
        flock(fd, LOCK_EX)                      # released when the descriptor is closed
except ImportError:                             # Windows; not exercised by the test suite
    import errno
    import msvcrt

    def _lock(fd: int) -> None:
        while True:
            try:
                return msvcrt.locking(fd, msvcrt.LK_LOCK, 1)
            except OSError as e:                # LK_LOCK gives up after ten one-second tries
                if e.errno not in (errno.EDEADLOCK, errno.EACCES):
                    raise


@contextmanager
def append_lock(path: Path) -> Iterator[None]:
    """Hold the inter-process append lock of the ledger at `path` (one lock, whatever symlink led there)."""
    fd = os.open(f"{os.path.realpath(path)}.append.lock", os.O_RDWR | os.O_CREAT, 0o666)
    try:
        _lock(fd)
        yield
    finally:
        os.close(fd)


def write_record(fd: int, line: bytes) -> None:
    """Write one whole record and wait until it is on disk. A record that could not be written
    whole is taken back out, so a full disk does not leave a torn tail."""
    start = os.fstat(fd).st_size
    try:
        done = 0
        while done < len(line):
            done += os.write(fd, line[done:])
        os.fsync(fd)
    except OSError:
        os.ftruncate(fd, start)
        raise


class Ledger:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.path.touch()

    def _last_hash(self) -> str:
        last = GENESIS
        for e in self:
            last = e["hash"]
        return last

    def __iter__(self) -> Iterator[Dict[str, Any]]:
        with self.path.open(encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    yield json.loads(line)

    def append(self, kind: str, payload: Dict[str, Any]) -> Dict[str, Any]:
        """Extend the chain by one entry. Safe against other processes and threads doing the same."""
        with append_lock(self.path):
            self._refuse_torn_tail()
            entry = {"prev": self._last_hash(), "ts": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                     "kind": kind, **payload}
            entry["hash"] = hashlib.sha256((entry["prev"] + _canon({k: v for k, v in entry.items() if k != "prev"})).encode()).hexdigest()
            fd = os.open(self.path, os.O_WRONLY | os.O_APPEND | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o666)
            try:
                write_record(fd, (_canon(entry) + "\n").encode("utf-8"))
            finally:
                os.close(fd)
        return entry

    def _refuse_torn_tail(self) -> None:
        """An interrupted write leaves a last line without its newline; appending would glue the
        next record onto it and lose both."""
        with self.path.open("rb") as f:
            if f.seek(0, os.SEEK_END):
                f.seek(-1, os.SEEK_END)
                if f.read(1) != b"\n":
                    raise LedgerIntegrityError(f"refusing to append to {self.path}: incomplete terminal write "
                                               "(no trailing newline)")

    def verify(self) -> Optional[str]:
        """Return None if the chain is intact, else a message naming the first bad entry."""
        prev = GENESIS
        for i, e in enumerate(self):
            body = {k: v for k, v in e.items() if k not in ("prev", "hash")}
            want = hashlib.sha256((prev + _canon(body)).encode()).hexdigest()
            if e.get("prev") != prev:
                return f"entry {i}: prev-hash mismatch"
            if e.get("hash") != want:
                return f"entry {i}: hash mismatch"
            prev = e["hash"]
        return None
