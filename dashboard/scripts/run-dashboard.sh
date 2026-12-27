#!/usr/bin/env bash
# Build and serve the dashboard on localhost:3000 from the machine that holds
# results.db. The Python research loop keeps writing results.db here; this server
# reads it and every API route is no-cache, so the data is always live. Pair this
# with scripts/cloudflare-tunnel.sh to expose it publicly through Cloudflare.
set -euo pipefail

cd "$(dirname "$0")/.."   # dashboard/
PORT="${PORT:-3000}"

if [ ! -d node_modules ]; then
  echo "[run-dashboard] installing deps (incl. native better-sqlite3)…"
  npm install
fi

echo "[run-dashboard] building…"
npm run build

echo "[run-dashboard] serving http://localhost:${PORT}  (Ctrl-C to stop)"
PORT="$PORT" npm run start -- -p "$PORT"
