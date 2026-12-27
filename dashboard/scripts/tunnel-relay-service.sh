#!/usr/bin/env bash
# launchd entry point for the "quick tunnel + Workers relay" mode
# (com.alphaforge.tunnel-relay). This is the FREE, no-domain path to a stable
# public dashboard URL:
#
#   1. Wait for the local dashboard (localhost:3000) to answer.
#   2. Start a Cloudflare quick tunnel -> localhost:3000. It prints a fresh
#      https://<random>.trycloudflare.com URL (changes every process start).
#   3. Publish that URL into Workers KV so the stable front-door Worker
#      (cloudflare-worker/worker.js) proxies to wherever the tunnel is now.
#   4. Stay attached to cloudflared; if it dies, this wrapper exits and launchd
#      (KeepAlive) restarts it, which re-captures + re-publishes the new URL.
#
# Config comes from an OFF-repo env file (secrets never touch the repo):
#   ~/Library/Application Support/alphaforge/worker-tunnel.env
# with: CF_API_TOKEN, CF_ACCOUNT_ID, KV_NAMESPACE_ID  (KV_KEY optional).
# scripts/setup-worker-tunnel.sh writes that file.
set -euo pipefail

export PATH="/opt/homebrew/bin:/usr/bin:/bin"
PORT="${PORT:-3000}"
URL="http://localhost:${PORT}"
KV_KEY="${KV_KEY:-origin_url}"

CFG="${HOME}/Library/Application Support/alphaforge/worker-tunnel.env"
if [ ! -f "$CFG" ]; then
  echo "[tunnel-relay] missing $CFG — run scripts/setup-worker-tunnel.sh first." >&2
  exit 1
fi
# shellcheck disable=SC1090
source "$CFG"

: "${CF_API_TOKEN:?CF_API_TOKEN missing in worker-tunnel.env}"
: "${CF_ACCOUNT_ID:?CF_ACCOUNT_ID missing in worker-tunnel.env}"
: "${KV_NAMESPACE_ID:?KV_NAMESPACE_ID missing in worker-tunnel.env}"

publish_origin() {
  local origin="$1"
  # Plain-text value PUT into KV: .../values/<key>
  local api="https://api.cloudflare.com/client/v4/accounts/${CF_ACCOUNT_ID}/storage/kv/namespaces/${KV_NAMESPACE_ID}/values/${KV_KEY}"
  local attempt
  for attempt in 1 2 3; do
    if curl -fsS -X PUT "$api" \
        -H "Authorization: Bearer ${CF_API_TOKEN}" \
        -H "Content-Type: text/plain" \
        --data "$origin" >/dev/null 2>&1; then
      echo "[tunnel-relay] published origin -> KV[$KV_KEY] = $origin"
      return 0
    fi
    echo "[tunnel-relay] publish attempt ${attempt}/3 failed; retrying…" >&2
    sleep 2
  done
  echo "[tunnel-relay] WARNING: failed to publish origin to KV after 3 attempts" >&2
  return 1
}

# 1. Wait for the local dashboard so the tunnel doesn't 502 on startup.
echo "[tunnel-relay] waiting for ${URL} to come up…"
for _ in $(seq 1 30); do
  curl -fsS "${URL}/api/overview" >/dev/null 2>&1 && break
  sleep 1
done

# 2. Start cloudflared quick tunnel, logging to a temp file we can scrape.
LOG="$(mktemp -t alphaforge-tunnel)"
CF_PID=""
# Tear down our cloudflared child whenever this wrapper exits — a crash, a
# recycle, or launchd stopping/kickstarting us (SIGTERM). Without this the child
# is orphaned on every restart and piles up as stale tunnels fighting for :3000.
cleanup() {
  [ -n "$CF_PID" ] && kill "$CF_PID" 2>/dev/null || true
  rm -f "$LOG"
}
trap cleanup EXIT
trap 'exit 0' TERM INT
echo "[tunnel-relay] starting quick tunnel -> ${URL}"
cloudflared tunnel --url "${URL}" --no-autoupdate > "$LOG" 2>&1 &
CF_PID=$!

# 3. Scrape the printed trycloudflare URL and publish it.
ORIGIN=""
for _ in $(seq 1 40); do
  ORIGIN="$(grep -Eo 'https://[a-z0-9-]+\.trycloudflare\.com' "$LOG" | head -1 || true)"
  [ -n "$ORIGIN" ] && break
  # Bail early if cloudflared already died.
  kill -0 "$CF_PID" 2>/dev/null || break
  sleep 1
done

if [ -n "$ORIGIN" ]; then
  publish_origin "$ORIGIN"
else
  echo "[tunnel-relay] ERROR: never saw a trycloudflare URL; cloudflared log:" >&2
  cat "$LOG" >&2 || true
fi

# 4. Health-monitored attach. A bare `wait` only reacts when cloudflared
#    *exits*, but a quick tunnel can go "dead while alive": cloudflared keeps
#    running yet Cloudflare deregisters the ephemeral hostname, so KV keeps
#    pointing at an unreachable origin and the public URL shows "backend off"
#    even though the Mac + dashboard are up. So actively poll the PUBLIC tunnel
#    hostname and recycle cloudflared (-> launchd restarts this wrapper -> fresh
#    URL + republish) the moment it stops answering.
#
#    Tell two failure shapes apart so we do NOT thrash on a merely-offline
#    backend (that is the Worker's job to surface, not ours to fix):
#      • tunnel dead  -> curl gets no HTTP response at all (000) or the edge
#                        returns 530 ("connector down"/"origin DNS error").
#                        => recycle for a fresh tunnel.
#      • backend down -> the tunnel is fine; cloudflared answers 502/503/504.
#                        => leave it; the Worker renders the backend-off page.
CHECK_INTERVAL="${TUNNEL_CHECK_INTERVAL:-30}"   # seconds between health probes
FAIL_LIMIT="${TUNNEL_FAIL_LIMIT:-3}"            # consecutive failures before recycle
REPUBLISH_EVERY="${TUNNEL_REPUBLISH_EVERY:-20}" # healthy cycles between KV re-asserts
fails=0
cycles=0
echo "[tunnel-relay] monitoring ${ORIGIN} every ${CHECK_INTERVAL}s (recycle after ${FAIL_LIMIT} misses)"
while kill -0 "$CF_PID" 2>/dev/null; do
  sleep "$CHECK_INTERVAL"
  code="$(curl -s -o /dev/null -w '%{http_code}' --max-time 10 "${ORIGIN}/api/status" 2>/dev/null)" || true
  [ -n "$code" ] || code="000"
  case "$code" in
    000|530)
      fails=$((fails + 1))
      echo "[tunnel-relay] tunnel unreachable (code=${code}) ${fails}/${FAIL_LIMIT}" >&2
      if [ "$fails" -ge "$FAIL_LIMIT" ]; then
        echo "[tunnel-relay] tunnel dead; recycling cloudflared for a fresh URL." >&2
        kill "$CF_PID" 2>/dev/null || true
        break
      fi
      ;;
    *)
      # Any real HTTP response means the tunnel edge is alive (a 502/503/504 just
      # means the local dashboard is down — the Worker handles that). Reset the
      # streak and periodically re-assert KV so external drift / a failed initial
      # publish self-heals without waiting for a tunnel restart.
      fails=0
      cycles=$((cycles + 1))
      if [ "$((cycles % REPUBLISH_EVERY))" -eq 0 ]; then
        publish_origin "$ORIGIN" || true
      fi
      ;;
  esac
done

# cloudflared exited (crashed, or we recycled it above). Reap it and return so
# launchd KeepAlive relaunches this wrapper -> new tunnel -> republish to KV.
wait "$CF_PID" 2>/dev/null || true
echo "[tunnel-relay] cloudflared exited; launchd will restart the relay." >&2
