# Free, stable, no-domain public dashboard (Cloudflare Workers + quick tunnel)

A **permanent** public URL for the dashboard —
`https://trading-lab-dashboard.<your-subdomain>.workers.dev` — with **no domain
purchase and no browser login**. Only a Cloudflare API token.

## How it works

```
viewer ──► https://trading-lab-dashboard.<you>.workers.dev   (PERMANENT, free)
                    │  worker.js reverse-proxy
                    ▼  reads current origin from Workers KV (key: origin_url)
           https://<random>.trycloudflare.com                (changes on restart)
                    │  cloudflared quick tunnel
                    ▼
           localhost:3000  (Next.js dashboard on this Mac)
```

The `workers.dev` hostname never changes. The quick-tunnel hostname *does* change
every restart, so on each start `scripts/tunnel-relay-service.sh` scrapes the new
tunnel URL and writes it into Workers KV; the Worker reads that key and proxies
there. A tunnel crash self-heals: launchd restarts the relay, which re-publishes
the new URL.

## One-time setup

1. Create a Cloudflare API token — <https://dash.cloudflare.com/profile/api-tokens>,
   **"Edit Cloudflare Workers"** template (grants Workers Scripts + Workers KV +
   account read). If you've never deployed a Worker, also set your `workers.dev`
   subdomain once under **Workers & Pages** in the dashboard.
2. Run the headless setup from the `dashboard/` dir:
   ```bash
   CF_API_TOKEN=xxxxxxxx ./scripts/setup-worker-tunnel.sh
   ```
   It resolves your account, creates the KV namespace, injects ids into
   `wrangler.toml`, deploys the Worker, writes the off-repo secrets file
   (`~/Library/Application Support/alphaforge/worker-tunnel.env`), and installs +
   loads the launchd relay service. It prints your permanent URL at the end.

## Tradeoff vs. the named-tunnel path

SSE is buffered by the quick-tunnel edge, so live updates arrive via the
dashboard's ~10s poll rather than instant push. For instant SSE, use the
named-tunnel path (`scripts/setup-public-dashboard.sh`) with your own domain.
Pick **one** tunnel service — `com.alphaforge.tunnel` (named) **or**
`com.alphaforge.tunnel-relay` (this) — not both.

## Controls

```bash
launchctl list | grep alphaforge
tail -f ~/Library/Logs/alphaforge/tunnel-relay.log
launchctl unload ~/Library/LaunchAgents/com.alphaforge.tunnel-relay.plist   # stop
```
