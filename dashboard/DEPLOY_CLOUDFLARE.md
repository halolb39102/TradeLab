# Connecting the dashboard to Cloudflare

This guide is for the developer wiring the **Alpha Forge dashboard** up to
Cloudflare. Read it top to bottom — it explains *why* the approach is what it is,
then gives copy-paste steps.

> **Just want a temporary public link?** Run `python start_dashboard.py --share` from
> the project folder. It works on Windows, macOS and Linux and sets a password for you.
> The rest of this guide covers a permanent address; its always-on scripts are for macOS.

## TL;DR

Run the dashboard as a normal Node server on the machine that has `results.db`,
then put a **Cloudflare Tunnel** in front of it. No code changes, no database
migration, HTTPS for free, and the public URL never exposes the box's IP.

```
Python research loop ──► results.db ──► Next.js dashboard (Node, localhost:3000)
                                                  │
                                          cloudflared tunnel
                                                  │
                                   https://dash.yourdomain.com  (public, TLS)
```

The UI re-fetches every API route every **10 seconds** (and instantly over SSE on
each backend write), and every route is `force-dynamic` + `Cache-Control: no-store`,
so the public site always reflects the live data on this MacBook.
Tune the poll with `NEXT_PUBLIC_DASHBOARD_POLL_MS` (0 disables it and relies on
SSE alone).

## Production, always-on, stable URL (recommended) — macOS launchd + named tunnel

The fastest-path quick tunnel below is great for a throwaway preview, but for a
real public site (**stable URL, survives reboots, instant SSE**) use a *named*
tunnel on your own Cloudflare domain plus the launchd services. One script does
the whole thing after a browser login:

```bash
brew install cloudflared
./scripts/setup-public-dashboard.sh dash.yourdomain.com
```

It logs in to Cloudflare (browser), creates the `alpha-forge` tunnel, routes the
hostname's DNS, writes `~/.cloudflared/config.yml`, and installs two launchd
services (dashboard + tunnel) that auto-start on login and restart on crash.
`scripts/install-services.sh` installs/reloads just the services on its own.

### ⚠️ macOS gotcha: this repo lives under `~/Desktop` (TCC-protected)

launchd runs services in a sandbox that **cannot read `~/Desktop`** (you'll see
`Operation not permitted` / `EPERM`). Two consequences, both handled by the
scripts:

- **Wrappers and logs are installed OFF the Desktop** — to
  `~/Library/Application Support/alphaforge/bin` and `~/Library/Logs/alphaforge`.
  (Putting a launchd `StandardOutPath` or `WorkingDirectory` on the Desktop fails
  the whole job with `EX_CONFIG`/78.)
- **The dashboard's `node` needs a one-time Full Disk Access grant** so it can
  read `results.db` / `.next` on the Desktop. System Settings → Privacy &
  Security → Full Disk Access → add the node binary
  (`setup-public-dashboard.sh` prints the exact path), toggle on, then
  `launchctl kickstart -k gui/$(id -u)/com.alphaforge.dashboard`.
  The **tunnel** service needs no grant (it only reaches `localhost` +
  `~/.cloudflared`).

The clean long-term fix, if you prefer to skip Full Disk Access entirely, is to
move the repo out of `~/Desktop` (e.g. `~/tradingbot`) and update the absolute
paths in `launchd/*.plist` and `scripts/*-service.sh`.

### Real-time (SSE) note

The live push is Server-Sent Events (`/api/stream`). The throwaway
`*.trycloudflare.com` **quick tunnel buffers SSE** — events don't arrive live, so
behind it "real-time" degrades to the 10 s poll. A **named tunnel on a real
Cloudflare zone streams SSE correctly** (instant). Two fixes make this robust on
every path: the stream route sends a 2 KB flush preamble and keeps its
`Cache-Control: no-transform` (so proxies don't gzip-buffer it — `next.config.mjs`
excludes `/api/stream` from its blanket cache header for exactly this reason).

### Fastest path — two scripts

```bash
# Terminal 1 — build + serve the dashboard on localhost:3000 (where results.db lives)
./scripts/run-dashboard.sh

# Terminal 2 — expose it through Cloudflare (quick tunnel, no domain needed)
brew install cloudflared
./scripts/cloudflare-tunnel.sh          # prints an https://<random>.trycloudflare.com URL
```

For a stable custom hostname, copy `cloudflared.config.example.yml` to
`~/.cloudflared/config.yml`, fill in the UUID/hostname, then
`TUNNEL_NAME=alpha-forge ./scripts/cloudflare-tunnel.sh`. The manual long-form
steps are below.

## Why a Tunnel and NOT Cloudflare Pages / Workers

The dashboard reads the research store with **`better-sqlite3`**, a *native*
Node addon, and it reads a **local file** (`results.db`) that the Python loop
writes. Cloudflare Pages/Workers run on the V8 `workerd` runtime, which has **no
native modules and no local filesystem**. So a straight "deploy to Pages" will
fail at the data layer.

A Cloudflare Tunnel sidesteps all of that: the app keeps running where the data
lives (your server/VM/Mac), and Cloudflare just proxies traffic to it. This is
the least-effort, least-surprising path.

> If you ever truly need it serverless on Workers, that's a bigger project:
> migrate `results.db` to **Cloudflare D1** and have the Python loop push rows to
> D1. The data access is already isolated in [`lib/db.ts`](lib/db.ts), so that
> file is the single seam you'd reimplement. Not required for this task.

## Prerequisites

- Node 18+ on the host (for `next build` / `next start` and `better-sqlite3`).
- A Cloudflare account. A custom domain on Cloudflare is needed only for a
  *named* tunnel (step 3b); the *quick* tunnel (3a) needs no domain.
- `cloudflared` installed:
  - macOS: `brew install cloudflared`
  - Linux: see https://pkg.cloudflare.com/ (apt/yum repo) or download the binary.

## 1. Build and run the dashboard

```bash
cd dashboard
npm install          # installs deps incl. the native better-sqlite3
npm run build
npm run start        # serves http://localhost:3000  (production server)
```

Confirm it works locally before tunneling:

```bash
curl -s http://localhost:3000/api/overview | head -c 200
```

## 2. Configure environment (recommended before going public)

Copy the example and edit:

```bash
cp .env.local.example .env.local
```

At minimum, **set Basic Auth** so the public URL isn't wide open:

```ini
DASHBOARD_BASIC_AUTH_USER=alice
DASHBOARD_BASIC_AUTH_PASS=<a long random password>
```

Auth is enforced by [`middleware.ts`](middleware.ts) and is **off until both
vars are set**, so local use is unaffected. Other optional vars
(`DASHBOARD_DB` and telemetry display caps) are documented in `.env.local.example`.

Restart `npm run start` after changing `.env.local`.

## 3. Put a Cloudflare Tunnel in front

### 3a. Quick tunnel (fastest — throwaway URL, no domain, no login)

Useful for a short-lived private preview:

```bash
cloudflared tunnel --url http://localhost:3000
```

It prints a `https://<random>.trycloudflare.com` URL that proxies to your local
server. The URL changes every run and isn't meant for permanent use.

### 3b. Named tunnel (stable URL on your own domain — recommended for real use)

```bash
cloudflared tunnel login                       # opens browser, pick your domain
cloudflared tunnel create alpha-forge          # creates tunnel + credentials file
cloudflared tunnel route dns alpha-forge dash.yourdomain.com
```

Create `~/.cloudflared/config.yml`:

```yaml
tunnel: alpha-forge
credentials-file: /home/<you>/.cloudflared/<TUNNEL-UUID>.json

ingress:
  - hostname: dash.yourdomain.com
    service: http://localhost:3000
  - service: http_status:404
```

Run it:

```bash
cloudflared tunnel run alpha-forge
```

Now `https://dash.yourdomain.com` serves the dashboard over Cloudflare's edge
(automatic TLS).

## 4. Keep both processes running (production)

Two long-lived processes: the Next.js server and `cloudflared`. Use whatever the
host already uses (systemd, pm2, Docker, `screen`). Minimal systemd example:

```ini
# /etc/systemd/system/alpha-forge-dashboard.service
[Unit]
Description=Alpha Forge dashboard
After=network.target

[Service]
WorkingDirectory=/path/to/tradingbot/dashboard
ExecStart=/usr/bin/npm run start
EnvironmentFile=/path/to/tradingbot/dashboard/.env.local
Restart=always

[Install]
WantedBy=multi-user.target
```

Install `cloudflared` as a service with `sudo cloudflared service install`
(named-tunnel mode), then `systemctl enable --now` both units.

## 5. Hardening on the Cloudflare side (optional but easy)

Since traffic flows through Cloudflare, you can layer their controls on top of
the Basic Auth above — all from the dashboard, no code:

- **Cloudflare Access** (Zero Trust): require Google/email login instead of (or
  in addition to) Basic Auth. This is the cleaner long-term auth story.
- **WAF / rate limiting**: throttle the public endpoint.
- **Geo / IP rules**: restrict who can reach it.

## Checklist for the other agent

- [ ] `npm run build && npm run start` works locally, `/api/overview` returns JSON.
- [ ] `.env.local` created; Basic Auth set (or Cloudflare Access planned).
- [ ] `results.db` path correct (`DASHBOARD_DB` if not at repo root).
- [ ] Tunnel reaches the app (quick tunnel URL or `dash.yourdomain.com` loads).
- [ ] Both `npm run start` and `cloudflared` run as restart-on-boot services.
- [ ] Hitting the public URL prompts for credentials (auth is live).
