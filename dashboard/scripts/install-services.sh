#!/usr/bin/env bash
# Install the Alpha Forge dashboard + Cloudflare tunnel as login-persistent
# launchd services (auto-start on login, restart on crash).
#
# Because this repo lives under ~/Desktop — a TCC-protected location that the
# launchd context cannot read — the wrappers and logs are installed OFF the
# Desktop, and the dashboard's node binary needs a one-time Full Disk Access
# grant (printed at the end). The tunnel needs no such grant (localhost only).
#
# Run standalone to (re)install both services, or let setup-public-dashboard.sh
# call it after provisioning the named tunnel.
set -euo pipefail

REPO_DASHBOARD="$(cd "$(dirname "$0")/.." && pwd)"
BIN_DIR="${HOME}/Library/Application Support/alphaforge/bin"
LOG_DIR="${HOME}/Library/Logs/alphaforge"
LA_DIR="${HOME}/Library/LaunchAgents"
NODE_BIN="$(command -v node || echo "${HOME}/.local/node/bin/node")"

mkdir -p "$BIN_DIR" "$LOG_DIR" "$LA_DIR"

# launchd does not expand ~ or $HOME, so fill in the real paths at install time.
install_plist() { sed "s|__HOME__|${HOME}|g" "${REPO_DASHBOARD}/launchd/$1.plist" > "${LA_DIR}/$1.plist"; }

echo "==> Installing wrappers to: $BIN_DIR"
sed "s|__DASHBOARD_DIR__|${REPO_DASHBOARD}|g" "${REPO_DASHBOARD}/scripts/dashboard-service.sh" > "${BIN_DIR}/dashboard-service.sh"
cp "${REPO_DASHBOARD}/scripts/tunnel-service.sh"    "${BIN_DIR}/tunnel-service.sh"
chmod +x "${BIN_DIR}"/*.sh

reload() {
  local label="$1"
  launchctl unload "${LA_DIR}/${label}.plist" 2>/dev/null || true
  launchctl load  "${LA_DIR}/${label}.plist"
}

echo "==> Installing + loading dashboard service…"
install_plist com.alphaforge.dashboard
reload com.alphaforge.dashboard

# The named tunnel needs ~/.cloudflared/config.yml (setup-public-dashboard.sh
# writes it). launchd auto-loads EVERY plist in ~/Library/LaunchAgents at login,
# so the plist itself is only installed once that config exists -- copying it
# unconditionally made the wrapper exit at every login and KeepAlive restart it
# forever (a crash loop that filled tunnel.log).
if [ -f "${HOME}/.cloudflared/config.yml" ]; then
  echo "==> Installing + loading tunnel service…"
  install_plist com.alphaforge.tunnel
  reload com.alphaforge.tunnel
else
  echo "==> Skipping tunnel service (run setup-public-dashboard.sh first)."
  launchctl unload "${LA_DIR}/com.alphaforge.tunnel.plist" 2>/dev/null || true
  rm -f "${LA_DIR}/com.alphaforge.tunnel.plist"
fi

REAL_NODE="$(readlink -f "$NODE_BIN" 2>/dev/null || echo "$NODE_BIN")"
cat <<DONE

──────────────────────────────────────────────────────────────────────────────
 ONE-TIME manual step — grant the dashboard's Node Full Disk Access
──────────────────────────────────────────────────────────────────────────────
 The repo is under ~/Desktop, which macOS shields from launchd. The dashboard's
 node process must read results.db / .next there, so grant it Full Disk Access:

   1. System Settings → Privacy & Security → Full Disk Access
   2. Click "+", press Cmd+Shift+G, paste this path, and add it:
        ${REAL_NODE}
   3. Toggle it ON, then reload the dashboard service:
        launchctl kickstart -k gui/$(id -u)/com.alphaforge.dashboard

 Until then the dashboard runs fine from a Terminal (npm run start) but its
 launchd service will fail with EPERM. The tunnel service needs no grant.

 Status / logs:
   launchctl list | grep alphaforge
   tail -f ${LOG_DIR}/dashboard.log ${LOG_DIR}/tunnel.log
──────────────────────────────────────────────────────────────────────────────
DONE
