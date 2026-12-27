#!/usr/bin/env bash
# Expose the locally-running dashboard (localhost:3000) to the public internet
# through a Cloudflare Tunnel, so a website on your Cloudflare domain serves the
# live data coming straight from this MacBook. The dashboard's API routes are all
# no-cache and the UI re-fetches every 30s, so public values stay in sync with
# the local research loop.
#
# Two modes:
#   QUICK  (default)  no domain needed; prints an https://<random>.trycloudflare.com URL
#   NAMED             stable custom hostname; requires a Cloudflare domain + named tunnel
#
# Prereqs:
#   brew install cloudflared        # macOS
#   ./scripts/run-dashboard.sh      # in another terminal, serving localhost:3000
#
# Usage:
#   ./scripts/cloudflare-tunnel.sh                 # quick tunnel
#   TUNNEL_NAME=alpha-forge ./scripts/cloudflare-tunnel.sh   # named tunnel (see config example)
set -euo pipefail

PORT="${PORT:-3000}"
URL="http://localhost:${PORT}"

if ! command -v cloudflared >/dev/null 2>&1; then
  echo "cloudflared not found. Install it first:  brew install cloudflared" >&2
  exit 1
fi

# Wait until the local dashboard answers, so the tunnel doesn't 502 on startup.
echo "[tunnel] waiting for ${URL} to come up…"
for _ in $(seq 1 30); do
  if curl -fsS "${URL}/api/overview" >/dev/null 2>&1; then break; fi
  sleep 1
done

if [ -n "${TUNNEL_NAME:-}" ]; then
  echo "[tunnel] running NAMED tunnel '${TUNNEL_NAME}' (uses ~/.cloudflared/${TUNNEL_NAME} config)…"
  exec cloudflared tunnel run "${TUNNEL_NAME}"
else
  echo "[tunnel] running QUICK tunnel -> ${URL}"
  echo "[tunnel] copy the printed https://<random>.trycloudflare.com URL below:"
  exec cloudflared tunnel --url "${URL}"
fi
