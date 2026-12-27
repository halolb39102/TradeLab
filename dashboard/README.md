# Strategy Research Monitor

A read-only local dashboard for the strategy-testing runtime. It displays only
records from `results.db`; there is no generated demo dataset and no trading or
order-submission UI.

## Run

From the project folder, on Windows, macOS or Linux:

```bash
python start_dashboard.py
```

This installs, builds and serves the dashboard, and rebuilds it when its source
changes. To work on the dashboard itself with live reload, use the dev server:

```bash
cd dashboard
npm ci
npm run dev
```

Open <http://localhost:3000>. The database defaults to `../results.db`.

The dashboard shows a non-blocking `BACKEND NOT RUNNING` notice until a
monitored Python command is started. All stored-result pages remain fully
available while research is paused. For example:

```bash
python bot.py loop --use-codegen --max-docs 8 --symbols SPY QQQ IWM TLT GLD
```

`/api/status` is checked once per minute so the page can discover a new backend
run. All result endpoints also poll at most once per minute, and stop polling
while the backend is idle.

## Data shown

- Exact run, pass, reject, failure, iteration, symbol, and token counts.
- Real host/PID heartbeat and independent Workflow A/B live stage rails.
- The active/next article cache: four exclusive articles for A and four for B.
- Latest aggregate asset-batch result for each strategy, including asset class,
  batch members, average OOS/holdout metrics, tested-asset buy-and-hold return,
  separate SPY comparison, explicit Alpha Gate status, completed iterations,
  and the last cycle.
- Click-through strategy details with the stored IS/OOS/holdout breakdown for
  every asset in the winning batch and direct links back to source articles.
- A separate profitable-strategy archive containing positive-OOS results and
  research links without exposing generated code.
- Expandable Gate 1/2/3 disclosures, normalized strategy-versus-SPY charts,
  recalculated drawdown curves, and click-to-explain financial metric labels.
- Search on article cache, accepted/rejected strategies, and both failure feeds,
  plus an architecture page documenting the live runtime contracts.
- All ten agents' total tokens, rolling TPM/RPM, Pacific-day RPD, average
  response time, last response duration, and last-call timestamp.

No missing data is replaced with sample values. Empty tables render as zero or
an empty state.

Run the dashboard on the same local or cloud host as `results.db`, or point
`DASHBOARD_DB` at a mounted copy. Browser activity never makes the backend look
active; only the Python heartbeat does.

## Configuration

Create `dashboard/.env.local` when needed:

- `DASHBOARD_DB` — SQLite path; defaults to `../results.db`.
- `DASHBOARD_BASIC_AUTH_USER` and `DASHBOARD_BASIC_AUTH_PASS` — set both before
  exposing the dashboard beyond localhost. Use HTTPS.
Telemetry gauges use the runtime contract, metered per (key, model): Flash-Lite
15 RPM / 500 RPD and Flash 5 RPM / 20 RPD, all at 250k TPM. The Research Agent
card always shows every configured URL-finding and source-summary model, even
before a rung records usage.

See [DEPLOY_CLOUDFLARE.md](DEPLOY_CLOUDFLARE.md) for remote access.
