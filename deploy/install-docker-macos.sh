#!/usr/bin/env bash
# One-shot Docker setup for the codegen sandbox on macOS (Apple Silicon/Intel).
#
# Why a script you run (instead of the agent doing it): installing Homebrew and
# starting a container runtime need YOUR admin password, which a coding agent
# cannot type for you. Run this once; it is idempotent and safe to re-run.
#
# It uses colima (a headless Docker daemon) rather than Docker Desktop, because
# the research loop runs unattended and does not need the Desktop GUI. If you'd
# rather use Docker Desktop, install it from https://www.docker.com/ and skip
# straight to deploy/build-sandbox-image.sh.
set -euo pipefail

cd "$(dirname "$0")/.."

# 1. Homebrew (prompts for your password on first install).
if ! command -v brew >/dev/null 2>&1; then
  echo "[install-docker] Installing Homebrew (you'll be prompted for your password)…"
  /bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
fi
# Make brew available in this shell (Apple Silicon vs Intel prefixes).
if [ -x /opt/homebrew/bin/brew ]; then eval "$(/opt/homebrew/bin/brew shellenv)"
elif [ -x /usr/local/bin/brew ]; then eval "$(/usr/local/bin/brew shellenv)"
fi

# 2. colima + docker CLI + buildx.
echo "[install-docker] Installing colima, docker, docker-buildx…"
brew install colima docker docker-buildx

# 3. Start the headless daemon (give the sandbox builds some headroom).
if ! docker info >/dev/null 2>&1; then
  echo "[install-docker] Starting colima…"
  colima start --cpu 4 --memory 6
fi

# 4. Build the codegen sandbox image.
echo "[install-docker] Building the sandbox image…"
./deploy/build-sandbox-image.sh

echo
echo "[install-docker] Done. Verify with:  docker run --rm tradingbot-sandbox:latest python -c 'print(1)'"
echo "[install-docker] Then start the loop:  ./start-loop.sh"
