#!/usr/bin/env bash
# launchd entry point for the Alpha Forge dashboard (com.alphaforge.dashboard).
# Serves the production Next.js build on localhost:PORT from the machine that
# holds results.db. launchd runs with a bare PATH, so set it explicitly here.
# Started/kept-alive by ~/Library/LaunchAgents/com.alphaforge.dashboard.plist.
set -euo pipefail

export PATH="${HOME}/.local/node/bin:/opt/homebrew/bin:/usr/local/bin:/usr/bin:/bin:/usr/sbin:/sbin"
# Absolute dashboard dir: this wrapper is installed to a non-TCC location
# (~/Library/Application Support), so it cannot derive the repo path from $0;
# install-services.sh writes the real path here.
DASHBOARD_DIR="${DASHBOARD_DIR:-__DASHBOARD_DIR__}"
cd "$DASHBOARD_DIR"
PORT="${PORT:-3000}"

# A production build must exist (next start refuses to run without .next). Build
# on first boot or after a clean; normal restarts skip straight to serving.
if [ ! -d .next ]; then
  echo "[dashboard-service] no .next build found — building…"
  npm run build
fi

echo "[dashboard-service] serving production build on http://localhost:${PORT}"
exec ./node_modules/.bin/next start -p "$PORT"
