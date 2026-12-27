#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# setup-ubuntu.sh -- prepare a Linux host (tested on Ubuntu 24.04 minimal) to
# run the codegen loop (`bot.py loop --use-codegen`).
#
# The codegen path executes LLM-written strategy code, so it requires OS-level
# isolation. This repo's portable, dependency-light choice is Bubblewrap
# (`SANDBOX_CMD=bwrap`): no extra daemon, works on any modern Linux, and the
# built-in profile gives a minimal read-only filesystem + isolated tmpfs + no
# network (`--unshare-all`).
#
# Usage:   sudo bash deploy/setup-ubuntu.sh
# Re-runnable (idempotent). Run from the repository root.
# ---------------------------------------------------------------------------
set -euo pipefail

REPO_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_DIR"

log() { printf '\n\033[1;34m[setup]\033[0m %s\n' "$*"; }
warn() { printf '\n\033[1;33m[setup]\033[0m %s\n' "$*"; }

SUDO=""
if [[ "${EUID}" -ne 0 ]]; then
    if command -v sudo >/dev/null 2>&1; then SUDO="sudo"; else
        warn "Not root and sudo is unavailable; apt/sysctl steps may fail."
    fi
fi

# 1) System packages -------------------------------------------------------
if command -v apt-get >/dev/null 2>&1; then
    log "Installing system packages (bubblewrap, python venv, build tools)..."
    $SUDO apt-get update -y
    $SUDO apt-get install -y --no-install-recommends \
        bubblewrap python3 python3-venv python3-dev build-essential ca-certificates git
else
    warn "apt-get not found. Install 'bubblewrap' and python3-venv with your package manager, then re-run."
fi

# 2) Unprivileged user namespaces -----------------------------------------
# bwrap's --unshare-all needs an unprivileged user namespace. Ubuntu 23.10+/24.04
# block this by default via AppArmor (kernel.apparmor_restrict_unprivileged_userns=1).
# On a dedicated research box, re-enable it (persisted across reboots).
USERNS_KEY="kernel.apparmor_restrict_unprivileged_userns"
if [[ -e "/proc/sys/${USERNS_KEY//./\/}" ]]; then
    current="$(cat "/proc/sys/${USERNS_KEY//./\/}" 2>/dev/null || echo "?")"
    if [[ "$current" != "0" ]]; then
        log "Enabling unprivileged user namespaces for bwrap (${USERNS_KEY}=0)..."
        echo "${USERNS_KEY}=0" | $SUDO tee /etc/sysctl.d/99-tradingbot-userns.conf >/dev/null
        $SUDO sysctl --system >/dev/null || $SUDO sysctl -w "${USERNS_KEY}=0" || true
    fi
fi
# Some kernels also gate userns behind this older toggle.
if [[ -e /proc/sys/kernel/unprivileged_userns_clone ]]; then
    if [[ "$(cat /proc/sys/kernel/unprivileged_userns_clone)" != "1" ]]; then
        echo "kernel.unprivileged_userns_clone=1" | $SUDO tee -a /etc/sysctl.d/99-tradingbot-userns.conf >/dev/null
        $SUDO sysctl -w kernel.unprivileged_userns_clone=1 || true
    fi
fi

# 3) Python virtualenv + dependencies -------------------------------------
if [[ ! -d .venv ]]; then
    log "Creating .venv ..."
    python3 -m venv .venv
fi
log "Installing Python requirements ..."
./.venv/bin/python -m pip install --upgrade pip
./.venv/bin/python -m pip install -r requirements.txt

# 4) .env: select the bwrap sandbox ---------------------------------------
if [[ ! -f .env ]]; then
    log "Creating .env from .env.example (fill in your Gemini keys)."
    cp .env.example .env
fi
if grep -qE '^[[:space:]]*SANDBOX_CMD[[:space:]]*=' .env; then
    sed -i -E 's|^[[:space:]]*SANDBOX_CMD[[:space:]]*=.*|SANDBOX_CMD=bwrap|' .env
else
    printf '\nSANDBOX_CMD=bwrap\n' >> .env
fi
log "Set SANDBOX_CMD=bwrap in .env"

# 5) Smoke-test the sandbox -----------------------------------------------
log "Probing the bwrap sandbox profile ..."
if ! ./.venv/bin/python - <<'PY'
import sys
from sandbox.runner import bwrap_selftest, run_strategy
ok, msg = bwrap_selftest()
print(f"  bwrap self-test: {'OK' if ok else 'FAIL'} -- {msg}")
if not ok:
    sys.exit(1)

# End-to-end: a trivial strategy must execute inside the sandbox.
import os, tempfile
import numpy as np, pandas as pd
idx = pd.date_range("2020-01-01", periods=200, freq="D")
df = pd.DataFrame({
    "Open": np.linspace(100, 120, 200),
    "High": np.linspace(101, 121, 200),
    "Low": np.linspace(99, 119, 200),
    "Close": np.linspace(100, 120, 200),
    "Volume": np.full(200, 1_000),
}, index=idx)
code = (
    "from backtesting import Strategy\n"
    "class Strategy_impl(Strategy):\n"
    "    def init(self):\n        pass\n"
    "    def next(self):\n"
    "        if not self.position:\n            self.buy()\n"
)
with tempfile.TemporaryDirectory() as d:
    p = os.path.join(d, "data.csv")
    df.to_csv(p)
    res = run_strategy(code, p)
print(f"  sandboxed backtest: {res if 'error' in res else 'OK (metrics returned)'}")
sys.exit(0 if "error" not in res else 2)
PY
then
    warn "Sandbox smoke test FAILED. Codegen will refuse to run until this passes."
    warn "If it is the userns error, reboot (or re-run) so the sysctl takes effect."
    exit 1
fi

log "Done. Codegen sandbox is ready. Verify the full stack with:"
echo "    ./.venv/bin/python doctor.py"
echo "    ./.venv/bin/python bot.py loop --use-codegen --symbols SPY QQQ --minutes 60"
