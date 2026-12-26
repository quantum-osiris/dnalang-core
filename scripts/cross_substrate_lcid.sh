#!/usr/bin/env bash
# Cross-substrate LCID check: Node Beta (this machine) vs Node Alpha (Termux over ADB-forwarded SSH).
#
# One-time on the phone (Termux):   pkg install -y python openssh && pip install rfc8785 && sshd
#   (Termux sshd listens on 8022; key auth via ~/.ssh/authorized_keys. Host keys stay verified:
#    this script never disables StrictHostKeyChecking.)
# Usage: scripts/cross_substrate_lcid.sh [ssh-user]
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
ADB="${ADB:-$(command -v adb || command -v adb.exe)}"
PORT="${ALPHA_LOCAL_PORT:-8022}"
USER_AT="${1:+$1@}"
PY="${PY:-python3}"

echo "== Node Beta"; "$PY" "$ROOT/scripts/verify_lcid_golden.py" "$ROOT"

"$ADB" get-state >/dev/null                        # fails if no device
"$ADB" forward "tcp:$PORT" tcp:8022
SSH=(ssh -p "$PORT" -o BatchMode=yes -o ConnectTimeout=10 "${USER_AT}127.0.0.1")
STAGE="osiris-lcid-check-$(git -C "$ROOT" rev-parse --short HEAD)"
tar -C "$ROOT" -czf - dnalang examples tests/fixtures/lcid_golden.json scripts/verify_lcid_golden.py \
  | "${SSH[@]}" "rm -rf ~/$STAGE && mkdir -p ~/$STAGE && tar -xzf - -C ~/$STAGE"
echo "== Node Alpha"; "${SSH[@]}" "cd ~/$STAGE && python3 scripts/verify_lcid_golden.py ."
"$ADB" forward --remove "tcp:$PORT"
