// Cloudflare Worker reverse-proxy — the PERMANENT public front door for the
// Alpha Forge dashboard, on a free, never-changing https://<name>.<you>.workers.dev
// URL. It has no origin of its own; it forwards every request to whatever
// Cloudflare quick tunnel is currently exposing this Mac's localhost:3000.
//
// Why this exists: a quick tunnel (https://<random>.trycloudflare.com) is free
// and needs no domain, but its hostname changes on every restart. So on each
// tunnel start, scripts/tunnel-relay-service.sh writes the *current* tunnel URL
// into a Workers KV key; this Worker reads that key and proxies to it. Net
// effect: the workers.dev URL is stable forever while the tunnel churns behind
// it, and a tunnel crash self-heals (launchd restarts it -> KV updates -> this
// Worker follows).
//
// Bindings (see wrangler.toml):
//   TUNNEL_KV   — KV namespace holding the current origin under ORIGIN_KEY.
const ORIGIN_KEY = "origin_url";

// Cache the KV lookup at the edge so we don't pay a KV read per request. The
// origin only changes when the tunnel restarts (rare), so a short TTL is fine;
// it bounds how long a stale origin can linger after a tunnel flip.
const ORIGIN_CACHE_TTL = 30;

// How often the "backend is turned off" page re-checks for the backend coming
// back. The worker has no origin of its own, so recovery is client-driven: the
// page reloads on this cadence and, once the Mac + tunnel are back, the reload
// proxies through normally. Keep it modest so a long outage isn't a reload storm.
const OFFLINE_RETRY_SECONDS = 20;

// A friendly, self-contained page shown whenever the backend (the Mac + its
// quick tunnel) is unreachable — instead of leaking Cloudflare's raw 5xx error
// page or a hard failure. Any request that reaches here means "backend off",
// so this fully replaces whatever upstream/edge error triggered it. Returned
// as 200 so every browser/tool renders the body cleanly rather than treating
// it as a site outage; the message itself makes the offline state clear.
function backendOffResponse() {
  const html = `<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<meta http-equiv="refresh" content="${OFFLINE_RETRY_SECONDS}" />
<title>Backend is turned off — Trading Lab Dashboard</title>
<style>
  :root { color-scheme: light dark; }
  * { box-sizing: border-box; }
  body {
    margin: 0; min-height: 100vh; display: flex; align-items: center; justify-content: center;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    background: #f6f7f9; color: #1c2430; padding: 24px;
  }
  .card {
    max-width: 520px; width: 100%; text-align: center;
    background: #ffffff; border: 1px solid #e3e7ec; border-radius: 16px;
    padding: 40px 32px; box-shadow: 0 8px 30px rgba(20, 30, 45, 0.08);
  }
  .dot {
    width: 12px; height: 12px; border-radius: 50%; background: #e0a11b;
    display: inline-block; margin-right: 8px; vertical-align: middle;
    animation: pulse 1.6s ease-in-out infinite;
  }
  @keyframes pulse { 0%,100% { opacity: 1; } 50% { opacity: 0.35; } }
  h1 { font-size: 1.4rem; margin: 0 0 12px; letter-spacing: -0.01em; }
  p { margin: 0 0 10px; line-height: 1.55; color: #55606d; font-size: 0.98rem; }
  .muted { font-size: 0.82rem; color: #8a94a1; margin-top: 22px; }
  @media (prefers-color-scheme: dark) {
    body { background: #0f141a; color: #e8ecf1; }
    .card { background: #161d26; border-color: #263140; box-shadow: 0 8px 30px rgba(0,0,0,0.4); }
    p { color: #aab4c0; }
    .muted { color: #6b7684; }
  }
</style>
</head>
<body>
  <div class="card">
    <h1><span class="dot"></span>Backend is turned off</h1>
    <p>The Trading Lab dashboard's data source is currently offline, so live data can't be loaded right now.</p>
    <p>This page will reconnect on its own once the backend is running again.</p>
    <p class="muted">Checking again every ${OFFLINE_RETRY_SECONDS} seconds…</p>
  </div>
</body>
</html>`;
  return new Response(html, {
    status: 200,
    headers: {
      "content-type": "text/html; charset=utf-8",
      "cache-control": "no-store",
      "retry-after": String(OFFLINE_RETRY_SECONDS),
      "x-alpha-forge-proxy": "workers.dev-offline",
    },
  });
}

export default {
  async fetch(request, env) {
    const origin = await env.TUNNEL_KV.get(ORIGIN_KEY, { cacheTtl: ORIGIN_CACHE_TTL });
    // No origin published yet (tunnel/relay not running) => backend is off.
    if (!origin) {
      return backendOffResponse();
    }

    let target;
    try {
      target = new URL(origin);
    } catch {
      // A stored value we can't parse is not something a viewer can act on;
      // treat it as the backend being unavailable rather than a raw 502.
      return backendOffResponse();
    }

    // Preserve path + query; swap only the scheme/host onto the tunnel origin.
    const incoming = new URL(request.url);
    const upstream = new URL(incoming.pathname + incoming.search, target);

    // Rebuild the request against the tunnel. The trycloudflare edge routes by
    // Host, so Host MUST be the tunnel host, not the workers.dev host.
    const headers = new Headers(request.headers);
    headers.set("Host", target.host);
    // Let the app build correct absolute links / know it's behind a proxy.
    headers.set("X-Forwarded-Host", incoming.host);
    headers.set("X-Forwarded-Proto", incoming.protocol.replace(":", ""));

    const init = {
      method: request.method,
      headers,
      body:
        request.method === "GET" || request.method === "HEAD" ? undefined : request.body,
      redirect: "manual",
    };

    try {
      // Returning the fetched Response streams the body straight through —
      // including the dashboard's text/event-stream SSE at /api/stream.
      const resp = await fetch(upstream.toString(), init);

      // Decide "backend is off" from the upstream status so viewers never see a
      // raw gateway error page. Two distinct shapes both mean "off":
      //   • Dead quick tunnel — fetch() does NOT throw; the trycloudflare edge is
      //     still up and answers with its own 530 (error 1016 "Origin DNS error"
      //     once the hostname stops resolving, or 1033 when the connector is
      //     down).
      //   • Tunnel alive but the Mac's dashboard (localhost:3000) is down —
      //     cloudflared returns a 502/503/504 Bad-Gateway from the connector.
      // In every one of these the data source is effectively offline, so show
      // the friendly offline page instead of streaming the upstream error. App
      // errors (500) and normal 4xx are passed through untouched.
      if (
        resp.status === 530 ||
        resp.status === 502 ||
        resp.status === 503 ||
        resp.status === 504
      ) {
        return backendOffResponse();
      }

      // Strip hop-by-hop caching the edge might otherwise apply to SSE/APIs.
      const out = new Response(resp.body, resp);
      out.headers.set("X-Alpha-Forge-Proxy", "workers.dev");
      return out;
    } catch (err) {
      // Genuine network failure reaching the tunnel origin => backend is off.
      return backendOffResponse();
    }
  },
};
