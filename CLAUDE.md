# CLAUDE.md — guardrails for coding-agent sessions

See `AGENTS.md` (canonical guardrails) and `README.md` (architecture). This file
adds the rules specific to the merged repo.

## What this repo is
A self-improving trading-strategy research system with **two parallel Gemini
workflows** that feed one OOS-gated store/selection, plus a separate supervised
ML bot under `mlbot/`:
- **Template builder (DEFAULT, `builder_agent.py`)** — safe fixed-template
  parameter search with no model-written code execution.
- **Codegen builder (`codegen_builder.py`, `--use-codegen`)** — an explicit
  opt-in path that requires `SANDBOX_CMD` OS-level isolation.

## Hard rules
- Fitness = OUT-OF-SAMPLE. Accept a trial/rewrite ONLY if OOS Sharpe improves AND
  (IS_sharpe − OOS_sharpe) < 0.75 AND oos_trades ≥ 30. Holdout is touched once.
  For a batch, the 30 is the TOTAL across the batch (`runs.oos_total_trades`,
  `codegen_builder._gate_trades`); `runs.oos_trades` is the per-asset average
  and is display-only. Holding every asset to 30 froze acceptance (2026-10-24).
- Every scored window but IS (OOS, walk-forward folds, holdout, lockbox) gets a
  warmup prefix of the bars before it plus `eval_start`, so indicators start warm.
- The primary benchmark is buy-and-hold of the same assets (not the S&P 500,
  which is a secondary reference only). `builder_agent.beats_benchmark` is
  return OR Sharpe; the benchmark Sharpe must use the strategy Sharpe's own
  definition (backtesting.py `compute_stats` for codegen).
- **Daily candles only.** Every strategy trades, and every backtest runs, on
  1-day bars (`builder_agent.STRATEGY_TIMEFRAME`). Research forces
  `timeframe=1d` and keeps the article's own cadence in `source_timeframe`;
  `--interval` values other than `1d` are ignored.
- **Cycles are earned.** A codegen build runs up to 3 cycles of Builders 1-4
  (12 iterations). A strategy enters Cycle 2 only if it passes Gate 1 (IS
  viability) at the end of Cycle 1, and Cycle 3 only if it passes Gate 2 (OOS
  alpha gate) at the end of Cycle 2; a failure ends the build there (4 or 8
  trial records) and `_finalize_batch_results` records the rejection. Only a
  strategy that finishes Cycle 3 reaches the final gate: viability + alpha
  re-checked, then the OOS risk filters + Bull/Bear coverage (`risk_filters`),
  then walk-forward, robustness, holdout, global lockbox, in that order. (Per-
  pass incumbent acceptance above is selection, not a gate.)
- **Paper trading is removed** (2026-10-24; recoverable from git at 39618a5).
  There is no paper/forward-trading code, CLI, dashboard page or launchd service.
- ALL LLM-written strategy code runs ONLY inside `sandbox/runner.py` (rlimits,
  timeout, no file writes, import denylist). Never exec it in-process.
- Strategy contract: a class `Strategy_impl` subclassing `backtesting.Strategy`.
- Codegen REQUIRES `SANDBOX_CMD` plus Workflow A/B Gemini keys:
  `GEMINI_RESEARCH_AGENT_API_KEYA/B` and
  `GEMINI_BUILDER_AGENT_API_KEY1A/B` through
  `GEMINI_BUILDER_AGENT_API_KEY4A/B`. Builder 1 is architect, Builder 2 is
  debugger, Builder 3 is tuner, Builder 4 is optimizer. Builder 3, against a
  runnable incumbent, does BOTH a free deterministic in-sample sandbox sweep AND
  a Gemini code edit (on the key3 slot) each pass, then keeps whichever candidate
  is stronger on OOS fitness; only one trial record is appended so the
  12-iteration contract is preserved. With no incumbent to sweep it falls back to
  a plain Gemini edit. NOTE: the key3 slot is now in use every tuner pass, so
  grounded article search NO LONGER borrows it -- and grounded search is now
  opt-in anyway (`GROUNDED_SEARCH=1`); when enabled it is bucketed on the
  RESEARCH key (`GEMINI_RESEARCH_AGENT_API_KEYA/B`). Use
  `--use-templates` for offline. Tests inject a `transport=` (not a scaffold).
- Selection is risk-first: expectancy/drawdown/Sharpe/trade-count/degradation
  over raw win rate. Every backtest pays commission.
- `codegen_builder.evaluate` MUST return the same result dict shape as
  `builder_agent.evaluate` so `store.log_run`/`selection.pick_best` stay untouched.
- **Thin supply is never fatal.** A cache fill that claims fewer than
  `STRATEGIES_PER_WORKFLOW` articles stores a SHORT batch rather than discarding
  strategies already paid for; only a fill that claims nothing fails. Likewise a
  single bad spec (index page, malformed JSON) falls back to a curated spec for
  that slot instead of voiding the batch.

## Keeping research ahead of the builders
Research takes ~1-2 minutes per 4-strategy batch no matter how fast builders
are, so the pipeline is tuned so a faster builder never waits on it:
- `STRATEGY_CACHE_LOW_WATER` (default 2) — refill starts when the cache is down
  to this many unbuilt strategies, not when the last one starts. Raise it as
  builders get faster; `1` is the old last-strategy-only behaviour.
- `STRATEGY_CACHE_DEPTH` (default 2) — unbuilt batches a lane may hold. Only one
  ever FILLS at a time, whatever the depth: two concurrent fills in a lane would
  double-spend research LLM calls and claim articles the lane may never reach.
- `LANE_IDLE_BACKOFF_SECONDS` (default 30, doubling to
  `LANE_IDLE_BACKOFF_MAX_SECONDS`, default 600) — a lane with nothing cached and
  no claimable article waits before its next research attempt. Without it a
  starved lane spun at ~27 failed fills/second.
- `FRONTIER_TARGET_PENDING` / `WEB_SEARCH_CALLS_PER_FILL` — how deep the standing
  candidate buffer is and how wide each pass fans out.
Research summarization is NOT the ceiling: its ladder is ~1060 requests/day per
research key (20 RPD each on the three Flash rungs, 500 each on the two
Flash-Lite rungs) at 4 strategies per request. Doc supply is the ceiling, which
is why the levers above are all on the discovery side.

## Layout notes (deviations)
- ML bot is namespaced in `mlbot/` to avoid colliding with the research system's
  top-level `bot.py`/`strategy.py`/`data.py`.
- Selection is `selection.py` (main's), not a `select/` package (that name shadows
  stdlib `select` and breaks subprocess).
- Shared Gemini client is `llm.py`.
- Dashboard look is specified in `dashboard/DESIGN.md`; tokens (interface and
  chart colors) live in `dashboard/lib/theme.ts` and feed Tailwind. Keep chart
  gain/loss blue vs red (green/red fails the colorblind check), keep strategy
  lists as tables, and render unmeasured values as "—", never `0.00`.
- `article_search.py` is the search-first discovery frontier (query grid ->
  producers -> `frontier`/`frontier_yield` tables -> existing `source_scanner`
  gates), primary supply for `_scan_new_source_docs`. Set `SEARCH_FRONTIER=0` to
  roll back to the legacy site-crawl path; tests default it off (see
  `conftest.py`) to stay network-free.
- **Tavily is the only ACTIVE web search method** (`TAVILY_ONLY=1`, default).
  `web_search.search_tavily` (needs `TAVILY_API_KEY`, capped by
  `TAVILY_DAILY_CAP`, default 33/UTC day, counted in `results.db`
  `provider_daily_usage` so both lanes and every restart share one cap) is the
  sole provider; the keyless
  backends, feed polling, sitemap/link-graph harvesting, GitHub repo search,
  grounded search, Gemini source discovery and the legacy site crawl are all
  kept in the code but never run, and frontier rows they queued earlier are
  parked (not drained). Background frontier supply defaults off under it.
  `TAVILY_ONLY=0` restores everything below. Tests default it off and strip
  the key (`conftest.py`); `tests/test_tavily.py` opts in.
- **URL finding is keyless** (legacy, inactive while `TAVILY_ONLY=1`). `web_discovery.py` (engine) + `web_search.py`
  (backends) + `article_quality.py` (ranking/filtering) replaced grounded Gemini
  search as the PRIMARY producer. Backends: DuckDuckGo HTML, Mojeek, optional
  SearXNG (`SEARX_URL`), OpenAlex, arXiv q-fin, Hacker News, and RSS/Atom feeds.
  No key, no daily model quota, no midnight-Pacific stall. Producer choice is
  Thompson-sampled per provider off `frontier_yield` (10% uniform exploration
  floor); each provider gets the grid query trimmed to the term count it can
  actually answer (`web_search.shape_query` — Mojeek and arXiv return ZERO
  results for the full grid string, and HN indexes titles only so it gets TWO
  terms). `WEB_DISCOVERY=0` rolls it back; tests default it off in `conftest.py`.
- **A pass fans out.** `web_discovery.run_pass` assigns one provider per query
  (best Beta draw first, no provider twice) and runs the searches concurrently:
  the 5-20s pacing is per-provider, so it costs nothing across different ones.
  Ranking and queueing stay on the calling thread — the frontier has a single
  writer. `WEB_SEARCH_CALLS_PER_FILL` (default 4) is the fan-out width.
- **The frontier is a buffer, not a just-in-time fetch.**
  `article_search.start_background_supply` tops it up to
  `FRONTIER_TARGET_PENDING` (24) off the critical path after every fill, so a
  fill normally drains a deep frontier instead of paying for search pacing
  itself. `FRONTIER_BACKGROUND_SUPPLY=0` disables it; tests default it off
  (the thread outlives its caller, so it cannot honour an injected session).
- **Search backends fail silently unless made to fail loudly.** A throttled SERP
  answers 200 OK with a captcha page that parses to zero results — booked as a
  successful empty search, so the breaker never trips and the bandit never
  learns. `web_search._reject_challenge` turns that into the error it is, and a
  429 parks the provider for an hour on the FIRST response instead of spending
  three strikes proving it.
- `produce_grounded` still exists but is OFF unless `GROUNDED_SEARCH=1`. The
  research key is now spent on summarization only.
- Quality is two-stage: `article_quality.prefilter` scores a candidate from
  URL/title/snippet + domain reputation + a learned naive-Bayes token model
  BEFORE any fetch (frontier drains best-first via `frontier.score`), and
  `article_quality.content_report` scores the fetched page and hard-rejects
  video/vlog pages, paywall stubs, affiliate funnels, spun copy and
  simhash near-duplicates. `ARTICLE_QUALITY_GATE=0` / `ARTICLE_QUALITY_MIN` /
  `PREFILTER_MIN_SCORE` tune it. The learned model is trained online from the
  gate's own decisions — no labelling, no LLM.
- Discovery memory lives in `domain_reputation`, `feed_state` and `doc_simhash`.
  `web_discovery.maintain()` (self-throttled, 6h) folds `runs.source_url` alpha-
  gate outcomes into per-domain reputation, subscribes to proven domains' feeds,
  and mutes domains that never produce. `robots.txt` is honoured
  (`RESPECT_ROBOTS=0` to disable).

## Stack / compat
Python 3.10+; google-genai (Gemini), backtesting.py >=0.6 (codegen sandbox),
yfinance, ccxt, alpaca-py, apscheduler, scikit-learn (mlbot). **The whole stack
runs on numpy >= 2 / pandas >= 2** (see requirements.txt): the original
`pandas-ta` (which forced numpy<2) was pulled from PyPI, and its drop-in
replacement `pandas-ta-classic` *requires* numpy>=2. The sandbox aliases
`pandas_ta_classic` onto the `pandas_ta` import name so strategies that
`import pandas_ta` keep working. Cloud libs stay optional.

**Windows, macOS and Linux are all supported** and CI runs on all three. Never use
`os.kill(pid, 0)` as a liveness probe (it terminates the process on Windows; use
`store._pid_alive`), pass `encoding="utf-8"` to text I/O, and take the Gemini
budget lock only through `ratelimit._budget_lock`.

## Model routing (llm.py)
**Research Agent** (both the source-summary ladder and, when `GROUNDED_SEARCH=1`,
the URL ladder) falls back `gemini-3.8-flash` → `gemini-3.7-flash` →
`gemini-3.6-flash` → `gemini-3.5-flash` → `gemini-3.5-flash-lite` →
`gemini-3-flash-preview` → `gemini-3.1-flash-lite` (terminal), all on the same
Research Agent key. Flash rungs are 5 RPM / 250k TPM / 20 RPD, Flash-Lite rungs
15 RPM / 250k TPM / 500 RPD (`ratelimit.model_limits`, matched by model name).
Override with `GEMINI_RESEARCH_SUMMARY_MODELS` / `GEMINI_RESEARCH_URL_MODELS`.

**Builders 1-4** use the SAME 7-rung chain (3.8 → 3.7 → 3.6 → 3.5 Flash →
3.5 Flash-Lite → 3 Flash → 3.1 Flash-Lite) on each builder's own Gemini key;
`GEMINI_BUILDER_MODEL` / `GEMINI_BUILDER_FALLBACK_MODELS` override the head and
the rest. **Every model chain is Gemini-only** -- no other model family is
wired in anywhere.

`GEMINI_MODEL_LIGHT` and per-role `GEMINI_MODEL_<ROLE>` overrides remain
available; `GEMINI_FALLBACK_MODELS` now only affects non-builder, non-research
roles. Passing `GEMINI_MODEL` explicitly (what the loop's `--model` flag does) is
"standard mode": role-aware head plus the role's ladder; only a *different*
explicit `model=` is a hard pin with no fallback.

**Grounding with Google Search is metered PROJECT-WIDE, not per model.** A 429 on
a grounded call is the search-grounding budget, not a model outage — verified
live: a plain-text call on `gemini-3.6-flash` succeeds while a grounded call on
the SAME key and model 429s in ~140ms. So `generate_grounded` stops the URL
ladder at the first 429 (no other rung can serve it today) and deliberately does
NOT `_mark_unavailable` the model — `_unavailable_models` is shared with the text
path, so marking it there would blacklist the Research Agent's summarization
ladder for a model that still works fine for text. Only genuine per-model faults
(404/503) ladder and mark. `article_search.produce_grounded` then parks grounded
discovery until midnight Pacific after that single wasted request. This is
mostly historical now: grounded discovery is opt-in (`GROUNDED_SEARCH=1`) and
keyless discovery carries URL finding, so the project-wide grounding budget is
no longer on the critical path for supply.

**Rate limits are metered PER (key, model)** and reset at midnight Pacific
(`ratelimit.model_limits`): Flash-Lite 15 RPM / 500 RPD and Flash 5 RPM /
20 RPD, with 250k TPM for every model. GitHub is the last-resort URL producer
after both URL-model rungs are unavailable; it does not summarize source text.
Each `(key, model)` gets its own bucket, so a builder's spent 3.6-flash budget
ladders to a fresh 3.5-flash budget, then flash-lite, on the same key. A
daily-budget exhaustion is converted to a model-unavailable signal so the
ladder advances. A 429/404 ladders immediately (no same-model retry); a 503
"high demand" gets bounded same-model retries first. Either way the dead model
is remembered per-workflow so the rest of the strategy skips it, and
`reset_model_fallback()` clears that at each strategy boundary. Two verdicts
outlive the boundary: a 429 naming the PER-DAY quota marks that (key, model)
bucket spent until midnight Pacific in the shared limiter
(`ratelimit.mark_daily_exhausted`; quota is per project, so the local count can
trail it), and a 503 that outlasts its retries parks the model for
`GEMINI_OVERLOAD_PARK_SECONDS` (default 1800). Over one day the top four rungs
failed ~240 calls being rediscovered per strategy. Keep the ladder
shallow: every speculative rung costs a daily request + a pacing wait.

## Commands
- Setup: `python -m venv .venv && pip install -r requirements.txt`
- Test:  `pytest -q`  (MUST include the passing sandbox-escape test)
- Template cycle:             `python bot.py cycle --symbols SPY QQQ`
- Offline template cycle:     `python bot.py cycle --offline`
- Isolated codegen cycle:     `python bot.py cycle --use-codegen --symbols SPY QQQ`
- Full pipeline launcher:     `python start_loop.py` (any OS; `start-loop.sh` wraps it)
- Dashboard:                  `python start_dashboard.py` (any OS; `--share` = public link)
- Sandbox image:              `python deploy/build_sandbox_image.py`
- ML bot: `python -m mlbot.bot --symbol ES=F --no-tune`

## Workflow
Keep secrets in `.env` (gitignored); never print keys. After each change run
pytest + a smoke run and report what passed.
