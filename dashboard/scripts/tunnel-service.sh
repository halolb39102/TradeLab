#!/usr/bin/env bash
# launchd entry point for the Cloudflare named tunnel (com.alphaforge.tunnel).
# Runs the pre-created named tunnel, which reads ~/.cloudflared/config.yml and
# proxies your public hostname (e.g. https://dash.yourdomain.com) to the local
# dashboard on localhost:3000. On a real Cloudflare zone the edge streams SSE
# correctly, so the live layer is instant (unlike the throwaway quick tunnel).
#
# Prereq: run scripts/setup-public-dashboard.sh once (does the browser login,
# creates the tunnel, routes DNS, and writes ~/.cloudflared/config.yml).
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/bin:/bin"
TUNNEL_NAME="${TUNNEL_NAME:-alpha-forge}"

if [ ! -f "${HOME}/.cloudflared/config.yml" ]; then
  # A clean exit, not a failure: the plist restarts only on failure, so a
  # missing config stops the service instead of crash-looping into the log.
  echo "[tunnel-service] ~/.cloudflared/config.yml missing — run scripts/setup-public-dashboard.sh first." >&2
  exit 0
fi

echo "[tunnel-service] running named tunnel '${TUNNEL_NAME}'"
exec cloudflared tunnel run "$TUNNEL_NAME"
