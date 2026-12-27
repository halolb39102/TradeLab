# TradeLab

[![CI](https://github.com/halolb39102/TradeLab/actions/workflows/ci.yml/badge.svg)](https://github.com/halolb39102/TradeLab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](LICENSE)

**TradeLab reads trading strategies people publish online, turns them into code,
and tests whether they would have worked on market data they were never tuned on.**

Most strategies shared online come with a chart of big profits. Often the rules
were adjusted until they fit the past, and they fail on new data. TradeLab treats
each claim as a hypothesis and puts it through the same series of checks. Every
attempt is recorded, including the failures, and a local dashboard shows where
and why each one stopped.

> TradeLab is research and education software. It never places trades, and nothing
> it reports is financial advice.

[![TradeLab dashboard overview](docs/dashboard.png)](docs/demo.mp4)

**[Watch the 35-second demo](docs/demo.mp4)**

- [How it works](#how-it-works)
- [Results so far](#results-so-far)
- [Quick start](#quick-start) (no API keys needed)
- [Run the full AI pipeline](#run-the-full-ai-pipeline)
- [Dashboard](#dashboard)
- [Command reference](#command-reference)
- [Troubleshooting](#troubleshooting)

## How it works

```mermaid
flowchart LR
    A[Find articles<br/>web search + quality filter] --> B[Extract rules<br/>Research Agent]
    B --> C[Write and improve code<br/>4 Builder agents]
    C --> D[Backtest<br/>in a sandbox]
    D --> C
    D --> E[Final gates]
    E --> F[(SQLite + Excel)]
    F --> G[Dashboard]
```

1. **Find.** Web search looks for strategy articles and papers. Videos, paywalled
   pages, affiliate pages and near-duplicates are filtered out.
2. **Extract.** A Gemini Research Agent turns an article into exact rules: entry,
   exit, stop-loss and profit target.
3. **Build.** Four Gemini Builder agents (Architect, Debugger, Tuner, Optimizer)
   write the strategy in Python and revise it over up to three cycles.
4. **Test.** Each version is backtested on daily candles across a group of stocks,
   ETFs, futures, crypto pairs or forex pairs, with commission charged.
5. **Judge.** Fixed rules in code decide what passes. The AI never grades its own work.

### How it guards against lucky results

Price history is split in time order, so a strategy is always judged on data that
comes after the data it was tuned on:

| Slice | Share | Used for |
|---|---|---|
| In-sample | 50% | Tuning parameters |
| Out-of-sample | 30% | Choosing between versions |
| Holdout | 20% | One final confirmation |
| Lockbox | Newest 6 months, set aside before the split | Last check, after everything else |

A strategy has to pass every stage in order:

| Stage | When | What it needs |
|---|---|---|
| Gate 1: viability | After 4 iterations | Reasonable in-sample results |
| Gate 2: alpha | After 8 iterations | Positive out-of-sample return, Sharpe ≥ 0.5, more than 60% of assets profitable, and a better return or Sharpe than buying and holding the same assets |
| Final gate | After 12 iterations | At least 30 out-of-sample trades, drawdown better than −25%, trades in both bull and bear markets, then walk-forward, robustness, holdout and lockbox checks |

The robustness stage (parameter stability, higher costs, 10,000-path Monte Carlo
and statistical overfitting tests) is advisory by default. Use
`--robustness-mode enforce` to make it a hard requirement.

[`SYSTEM_GUIDE.md`](SYSTEM_GUIDE.md) documents every metric, gate and known limitation.

## Results so far

From October 16 to November 23, 2026, TradeLab tested **783 strategies** built from
published articles:

| Outcome | Strategies |
|---|---:|
| Stopped at Gate 1 | 461 |
| Stopped at Gate 2 | 314 |
| Failed in the final gate | 7 |
| **Passed every required gate** | **1** |

The one that passed still failed two advisory overfitting checks (deflated Sharpe
ratio and probability of backtest overfitting). When hundreds of ideas are tested,
one can pass by chance, so it is a candidate for more study and not a proven
strategy.

## Quick start

TradeLab runs on **Windows, macOS and Linux**. You need
[Python 3.10 or newer](https://www.python.org/downloads/) and
[Git](https://git-scm.com/downloads). This first run uses made-up price data, so it
needs no API keys and no Docker.

**macOS / Linux**

```bash
git clone https://github.com/halolb39102/TradeLab.git
cd TradeLab
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python bot.py cycle --offline --symbols SPY QQQ
```

**Windows (PowerShell)**

```powershell
git clone https://github.com/halolb39102/TradeLab.git
cd TradeLab
py -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python bot.py cycle --offline --symbols SPY QQQ
```

It takes about a minute. It tests a few built-in strategy templates, saves the runs to `results.db` and
`results.xlsx`, and prints a shortlist. The shortlist is often empty, because most
strategies fail. To test the same templates on real prices, drop `--offline`:

```bash
python bot.py cycle --symbols SPY QQQ
```

## Run the full AI pipeline

This mode finds articles and has Gemini write strategy code. Run these commands
from the project folder with the virtual environment active.

**1. Install Docker.** AI-written code only runs inside an isolated container with no
network access. Install [Docker Desktop](https://docs.docker.com/get-docker/) and
start it. On Linux you can use Bubblewrap instead: run
`sudo bash deploy/setup-ubuntu.sh` and set `SANDBOX_CMD=bwrap` in step 3.

**2. Get API keys.**

| Key | Where | How many |
|---|---|---|
| Gemini | [Google AI Studio](https://aistudio.google.com/apikey) | 10: two parallel workflows, each with one Research Agent and four Builders |
| Tavily (web search) | [tavily.com](https://tavily.com) | 1 |

Gemini counts quota per Google Cloud project, so keys from the same project share
one allowance.

**3. Add the keys.** Copy the example file and fill in the blank `GEMINI_..._KEY...`
and `TAVILY_API_KEY` lines. Git ignores `.env`; never commit it.

```bash
cp .env.example .env        # macOS / Linux
```

```powershell
Copy-Item .env.example .env  # Windows
```

**4. Build the sandbox image, then check the setup.**

```bash
python deploy/build_sandbox_image.py
python bot.py doctor
```

`doctor` lists anything that is missing. Add `--online` to test the keys as well.

**5. Start the loop.**

```bash
python start_loop.py
```

It runs until you press Ctrl-C. To let it finish the current cycle first, run
`python bot.py terminate` in another terminal.

## Dashboard

The dashboard is a read-only website that runs on your computer and shows live
progress, every strategy, and the reason each one was rejected. Install
[Node.js 22 or newer](https://nodejs.org/), then run this from the project folder:

```bash
python start_dashboard.py
```

The first run installs and builds the dashboard, which takes a minute or two. It then
opens in your browser at <http://localhost:3000>. It reads `results.db` from the
project folder and stays empty until you have run something, such as the offline test
in [Quick start](#quick-start). Press Ctrl-C to stop it.

To show it to someone else, install
[cloudflared](https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/)
and add `--share`:

```bash
python start_dashboard.py --share
```

This prints a temporary public link with a username and password. The link works
while the command is running and changes each time. For a permanent address, see
[`dashboard/DEPLOY_CLOUDFLARE.md`](dashboard/DEPLOY_CLOUDFLARE.md).

## Command reference

| Command | What it does |
|---|---|
| `python bot.py cycle --offline` | Test built-in templates on synthetic data |
| `python bot.py cycle --symbols SPY QQQ` | Test built-in templates on real prices |
| `python bot.py learn` | Find articles and test them with safe templates, with no AI-written code |
| `python start_loop.py` | Run the full AI pipeline continuously |
| `python start_dashboard.py` | Open the dashboard (`--share` adds a public link) |
| `python bot.py select --limit 20` | Show the current shortlist |
| `python bot.py gates` | Show how many strategies passed each check |
| `python bot.py robustness --run-id 123` | Re-run the robustness analysis for one result |
| `python bot.py terminate` | Stop a running loop after its current cycle |
| `python bot.py doctor` | Check packages, keys and the sandbox |

Add `--help` to any `bot.py` command for its options. All other settings are
documented in [`.env.example`](.env.example).

## Safety

- **No trading.** There is no code for placing orders.
- **Isolated AI code.** Generated strategies cannot use the network or read your
  files or API keys. Without a configured sandbox, the AI pipeline refuses to start.
- **Local data.** Results stay on your computer. Article text and strategy details
  are sent to Gemini, and search queries to Tavily.

## Project layout

| Path | Purpose |
|---|---|
| `bot.py`, `start_loop.py`, `start_dashboard.py` | Command line, pipeline launcher and dashboard launcher |
| `orchestrator.py`, `run_loop.py` | Schedule the two parallel workflows |
| `web_search.py`, `article_search.py`, `article_quality.py` | Find and filter articles |
| `research_agent.py`, `llm.py`, `ratelimit.py` | Gemini calls, model fallback and quotas |
| `builder_agent.py`, `strategy_templates.py` | Template-based testing |
| `codegen_builder.py`, `sandbox/` | AI-written strategies and their isolation |
| `robustness.py`, `selection.py`, `store.py` | Robustness checks, ranking and storage |
| `dashboard/` | Next.js dashboard |
| `mlbot/` | Separate machine-learning experiment for futures |
| `deploy/` | Sandbox image, Linux setup and a systemd service |

To run TradeLab on a Linux server, start from
[`deploy/tradingbot.service`](deploy/tradingbot.service) and change the user and paths.

## Troubleshooting

| Problem | Fix |
|---|---|
| PowerShell will not run `Activate.ps1` | Run `Set-ExecutionPolicy -Scope Process RemoteSigned`, then activate again |
| "docker daemon is not reachable" | Start Docker Desktop and wait until it says it is running |
| "sandbox image not found" | Run `python deploy/build_sandbox_image.py` |
| The sandbox cannot open its files (Linux with Docker) | Set `SANDBOX_TMPDIR` in `.env` to a folder Docker can access |
| The loop finds no articles | Check `TAVILY_API_KEY`. Searches are capped at 33 per day (`TAVILY_DAILY_CAP`) |
| The dashboard is empty | It needs a `results.db` in the project folder. Run a test first, or pass `--db path/to/results.db` |
| Gemini 429 errors | The free quota is used up. TradeLab tries other models; daily quotas reset at midnight Pacific |

## Contributing

Issues and pull requests are welcome. Before opening one, run:

```bash
python -m pytest -q
cd dashboard && npm run lint && npm run build
```

CI runs the tests on Windows, macOS and Linux. Any change to `sandbox/` must keep the
sandbox-escape tests passing.

## License

[MIT](LICENSE)
