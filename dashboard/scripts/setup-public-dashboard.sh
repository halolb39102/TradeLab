#!/usr/bin/env bash
# One-shot setup for a STABLE, public, always-on Alpha Forge dashboard on your
# own Cloudflare domain. Run this once (it needs a browser for the Cloudflare
# login). Everything after the login is automated:
#
#   1. cloudflared login           (browser — pick your Cloudflare zone)
#   2. create the named tunnel     (idempotent)
#   3. route your hostname's DNS    -> the tunnel
#   4. write ~/.cloudflared/config.yml  (ingress -> localhost:3000)
#   5. install + load the launchd services (dashboard + tunnel), so both
#      auto-start on login and restart on crash.
#
# Usage:
#   ./scripts/setup-public-dashboard.sh dash.yourdomain.com
#   HOSTNAME=dash.yourdomain.com TUNNEL_NAME=alpha-forge ./scripts/setup-public-dashboard.sh
set -euo pipefail

DASHBOARD_DIR="$(cd "$(dirname "$0")/.." && pwd)"
TUNNEL_NAME="${TUNNEL_NAME:-alpha-forge}"
HOSTNAME_ARG="${1:-${HOSTNAME:-}}"
CFG_DIR="${HOME}/.cloudflared"
LA_DIR="${HOME}/Library/LaunchAgents"

command -v cloudflared >/dev/null 2>&1 || { echo "cloudflared not installed. Run: brew install cloudflared" >&2; exit 1; }

if [ -z "$HOSTNAME_ARG" ]; then
  read -r -p "Public hostname to serve the dashboard on (e.g. dash.yourdomain.com): " HOSTNAME_ARG
fi
[ -n "$HOSTNAME_ARG" ] || { echo "A hostname is required." >&2; exit 1; }

# 1. Authenticate (opens a browser). Skips if a cert already exists.
if [ ! -f "${CFG_DIR}/cert.pem" ]; then
  echo "==> Logging in to Cloudflare (a browser window will open)…"
  cloudflared tunnel login
else
  echo "==> Already logged in (${CFG_DIR}/cert.pem present)."
fi

# 2. Create the tunnel (idempotent) and resolve its UUID.
if cloudflared tunnel list 2>/dev/null | awk '{print $2}' | grep -qx "$TUNNEL_NAME"; then
  echo "==> Tunnel '${TUNNEL_NAME}' already exists."
else
  echo "==> Creating tunnel '${TUNNEL_NAME}'…"
  cloudflared tunnel create "$TUNNEL_NAME"
fi
UUID="$(cloudflared tunnel list 2>/dev/null | awk -v n="$TUNNEL_NAME" '$2==n{print $1}' | head -1)"
[ -n "$UUID" ] || { echo "Could not resolve tunnel UUID for '${TUNNEL_NAME}'." >&2; exit 1; }
CREDS="${CFG_DIR}/${UUID}.json"
echo "    tunnel UUID: ${UUID}"

# 3. Route the hostname's DNS at the tunnel (idempotent-ish; ignore 'already exists').
echo "==> Routing DNS ${HOSTNAME_ARG} -> ${TUNNEL_NAME}…"
cloudflared tunnel route dns "$TUNNEL_NAME" "$HOSTNAME_ARG" || true

# 4. Write ~/.cloudflared/config.yml.
echo "==> Writing ${CFG_DIR}/config.yml"
cat > "${CFG_DIR}/config.yml" <<YAML
tunnel: ${UUID}
credentials-file: ${CREDS}

ingress:
  - hostname: ${HOSTNAME_ARG}
    service: http://localhost:3000
  # Catch-all: anything else returns 404.
  - service: http_status:404
YAML

# 5. Install + (re)load the launchd services (config.yml now exists, so the
#    tunnel service loads too). Delegates to install-services.sh.
echo "==> Installing launchd services…"
"${DASHBOARD_DIR}/scripts/install-services.sh"

cat <<DONE

✅ Done. The dashboard is now a stable, always-on public site:

     https://${HOSTNAME_ARG}

  • Backend + strategy testing stay entirely on this Mac.
  • Dashboard + tunnel auto-start on login and restart on crash (launchd).
  • Real-time is instant over SSE on your Cloudflare zone; a 10s poll backs it up.

  If a throwaway quick tunnel is still running from earlier, stop it:
     pkill -f "cloudflared tunnel --url"

  Service controls:
     launchctl list | grep alphaforge
     launchctl unload ~/Library/LaunchAgents/com.alphaforge.tunnel.plist     # stop tunnel
     tail -f ${DASHBOARD_DIR}/logs/{dashboard,tunnel}.log
DONE
