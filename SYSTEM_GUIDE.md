# Trading Research System: Complete Guide and Honest Robustness Assessment

## Executive verdict

This system is genuinely useful for **automated strategy research, comparative
backtesting, weak-strategy rejection, and auditability**. It is substantially more robust than a typical hobby backtester
because it combines chronological validation, holding-period purge gaps, an
untouched per-run holdout, a separately reserved global out-of-time lockbox,
transaction costs, cross-asset testing, walk-forward replay, parameter
stability, execution stress, statistical-confidence tests, Monte Carlo risk
estimation, pessimistic ambiguous-bar fills, mandatory Bull/Bear trade coverage,
and complete persistence.

It is **not proof that a strategy will be profitable**, and it should not yet be
treated as an autonomous capital-allocation system. A passing result means:

> The strategy survived this system's historical evidence and configured risk
> assumptions better than the rejected alternatives.

It does not mean:

> The strategy is certain—or even highly likely—to earn the same return in the
> future.

The appropriate current use is research. Real-money use should come only after
forward (paper) results, broker-specific execution validation, portfolio-level
risk controls, and human approval. Paper trading was removed from this repo on
2026-10-24 (recoverable from git history at commit 39618a5); forward testing is
not currently part of the system.

## What the system does

The runtime:

1. Scans public strategy-research sources.
2. Uses Gemini to extract a mechanical strategy specification.
3. Assigns the strategy to a homogeneous asset class and an immutable asset batch
   chosen from what the source named (see Cross-asset batches).
4. Builds either an audited template candidate or isolated generated code.
5. Tests candidates chronologically on IS and OOS data.
6. Uses OOS—not IS—as the candidate-improvement signal.
7. Applies finalist-only robustness analysis.
8. Touches the per-run holdout only after pre-holdout analysis completes.
9. Runs a frozen survivor once on the separately reserved global lockbox.
10. Stores every run and bounded attempt in SQLite and `results.xlsx`.
11. Exposes the evidence through the read-only dashboard.

The system does not submit orders of any kind: there is no broker, live, or
paper execution path.

## Core architecture

```text
Public article
    ↓
Mechanical research specification
    ↓
Immutable asset-class batch
    ↓
Reserve newest 6 calendar months as Global Lockbox
    ↓
Builder candidates and bounded changes
    ↓
50% IS → holding-period purge → 30% OOS validation
    ↓
Existing Alpha/OOS gate
    ↓
Finalist robustness analysis
    ├─ walk-forward replay
    ├─ parameter-neighborhood stability
    ├─ cost, spread, and delay stress
    ├─ PSR / DSR / PBO
    └─ 10,000-path Monte Carlo
    ↓
holding-period purge → 20% one-time per-run holdout
    ↓
Frozen strategy + parameters
    ↓
holding-period purge → one-time Global Lockbox
    ↓
SQLite + XLSX + dashboard + shortlist
```

### Why OOS is called validation

The builder compares alternatives on the 30% OOS window. Once a window is used
to choose between alternatives, it is no longer a perfectly untouched test
set; it is a **validation set**. The final 20% holdout is a confirmation set
within an individual run. The global lockbox is the strongest out-of-time test
in the current pipeline because it is removed before those three windows exist.

Neither holdout can tune parameters or rescue a failed strategy. The global
lockbox is never returned to Gemini, reflection, parameter search, Monte Carlo
calibration, or robustness threshold selection.

### Component map

The easiest way to understand the repository is to follow ownership:

| Component | Responsibility |
|---|---|
| `bot.py` | Parses commands, loads environment configuration, and dispatches work |
| `source_scanner.py`, `source_discovery.py`, `article_search.py` | Finds, fetches, deduplicates, and queues public research documents |
| `web_search.py`, `web_discovery.py`, `article_quality.py` | Keyless (no API key) URL discovery: search/scholarly/feed backends, candidate ranking, quality and vlog/spam filtering, per-domain reputation |
| `research_agent.py`, `handoff.py` | Converts article text into a mechanical strategy specification |
| `market_universe.py`, `data.py` | Chooses code-owned asset batches and loads/cache-tags OHLCV data |
| `triage.py` | Cheaply rejects specifications that cannot produce useful signals |
| `strategy_templates.py`, `strategy.py`, `builder_agent.py` | Audited template definitions, conservative execution, and bounded tuning |
| `codegen.py`, `reflect.py`, `codegen_builder.py` | Optional generated strategy creation, critique, and three-cycle evaluation |
| `sandbox/runner.py` | Executes generated code in a restricted child and serializes trusted evidence |
| `market_regime.py` | Builds the completed-200-day line and Bull/Bear trade classification |
| `financial_metrics.py` | Shared return, risk, trade, benchmark, confidence, and mood metrics |
| `robustness.py` | Walk-forward, stability, stress, PBO, Monte Carlo, and final verdict |
| `harness.py`, `parallel.py` | Parallel per-asset evaluation with safe sequential fallback |
| `store_schema.py`, `store.py` | Additive SQLite schema, logging, re-analysis, and Excel export |
| `selection.py` | Final risk-first shortlist filtering and ranking |
| `runtime_status.py`, `scheduler.py` | Process heartbeats, wake/terminate requests, and loop timing |
| `dashboard/` | Read-only Next.js view of SQLite evidence and runtime state |
| `mlbot/` | Separate supervised-ML experiment; not part of the main article/builder pipeline |

### High-signal research discovery

The research supply now has an additional high-signal focus; it is not locked
to a fixed website list. The search frontier still contains the original broad
grid of more than 600 strategy/instrument/query combinations, with extra
sampling weight for general research themes such as:

- Market microstructure, order flow, price impact, liquidity, and execution
- Econometric time series, cointegration, mean reversion, regime switching,
  forecasting, change points, and bootstrap methodology
- Cross-sectional factors, momentum, value, quality, low volatility, carry,
  trend following, anomaly replication, and factor timing
- Portfolio formation, risk parity, Kelly sizing, allocation constraints, and
  systematic macro construction
- Volatility forecasting, tail risk, drawdown control, and stress methods
- Machine learning for financial sequences when the research includes strict
  out-of-sample and transaction-cost evidence

Academic preprint networks, quantitative-finance/statistics categories,
economics working-paper feeds, central-bank/exchange research, and institutional
quant desks are preferred discovery contexts. SSRN/FEN, targeted arXiv
quantitative-finance categories, RePEc econometric reports, Man, AQR, and Robeco
are broad seeds and quality examples—not an allowlist. Keyless web discovery and
the dynamic discovered-source pool may add any safe public source that meets the
content gates.

**Tavily is the only active search provider** (`TAVILY_ONLY=1`, the default).
It is billed per call, so `TAVILY_DAILY_CAP` (default 33/UTC day) is enforced
from a count persisted in `results.db` (`provider_daily_usage`): both workflow
processes share it and a loop restart does not reset it. A lane that finds no
cached strategies and claims no new article backs off exponentially before its
next research attempt (`LANE_IDLE_BACKOFF_SECONDS`, default 30s, capped at
`LANE_IDLE_BACKOFF_MAX_SECONDS`, default 10 min) instead of re-entering search
in a tight loop. The keyless pool below is kept in the code but inactive while
`TAVILY_ONLY=1`.

With `TAVILY_ONLY=0`, URL discovery needs no API key. `web_discovery.py` samples a search
backend (DuckDuckGo, Mojeek, an optional SearXNG instance, OpenAlex, the arXiv
q-fin API, Hacker News) in proportion to how often that backend's URLs have
survived the gates, polls RSS/Atom subscriptions with conditional GETs, and
scores every candidate before it is fetched. What survives is judged again after
the fetch: pages built around an embedded video, paywall stubs, affiliate
funnels, keyword-stuffed rewrites and near-duplicates of articles already
consumed are rejected outright, and what remains is ranked on rule specificity,
empirical evidence, code, and data specificity. Domains are remembered — how
often their pages clear the gates, and whether strategies written from them later
cleared the alpha gate — so good sources get subscribed to and unproductive ones
are muted for a month.

Academic abstracts are handled differently from ordinary trading blogs because
they rarely contain literal “buy when / sell when” prose. A recognized research
paper can pass through either an empirical path or a theoretical path.

The empirical path requires:

1. A relevant quantitative-finance, econometric, execution, portfolio, or risk
   topic.
2. An implementable predictor, ranking, threshold, portfolio-formation,
   rebalance, execution, or risk concept.
3. Empirical, simulation, sample, backtest, or out-of-sample evidence.

The theoretical path requires:

1. A relevant quantitative-finance or transferable time-series/statistical
   topic.
2. A genuine theoretical method such as a financial equilibrium/mechanism,
   stochastic or optimal control, dynamic programming, optimization, change
   points, sequential detection, signal processing, or forecasting theory.
3. A plausible financial-market or time-series application. Unrelated abstract
   mathematics still does not enter the strategy hopper.

For theory, the Research Agent may derive one falsifiable trading hypothesis and
map it conservatively to the closest bounded template. It must mark every
derived signal, threshold, market, direction, and trade-management choice as
`inferred:`; `source_evidence` must say that the source did not test the trading
rule. When the theory names no market, the spec stays asset-agnostic and lets the
code-owned universe choose the test batch. Generic economics, vague AI claims,
market outlooks, product pages, and theory with no plausible market/time-series
application remain rejected.

This expands idea generation, not evidence. A theory-derived strategy receives
no credibility bonus and must pass exactly the same OOS, cross-asset, robustness,
ordinary-holdout, and Global Lockbox gates as an empirical strategy.

Fallback is automatic. The focused queries coexist with the existing query
grid and are yield-weighted down when they add documents that do not survive.
If the search frontier is empty, quota-limited, malformed, or unavailable, the
orchestrator falls through to the rotating source crawler. That pool contains
the academic/institutional seeds, all original strategy sites, and dynamically
discovered sources; a complete rotation can therefore continue into the old
system when the new sources are blocked or exhausted. Setting
`SEARCH_FRONTIER=0` is the explicit rollback switch for using only the rotating
crawler.

### One complete research cycle

At a high level, a cycle behaves as follows:

1. The focused search frontier looks for high-signal quantitative research; if
   it cannot supply usable documents, the original rotating crawler takes over.
2. The research layer claims a unique document and extracts one testable spec.
3. Code—not the model—assigns the allowed asset class and batch.
4. Data is loaded, provenance is recorded, and the entire chronological frame
   receives its causal 200-day regime line.
5. The newest six calendar months are removed into the global lockbox. The
   remaining research frame is split with holding-period purge gaps.
6. The template or codegen builder evaluates candidate logic on IS and OOS.
7. A changed candidate is accepted only from OOS evidence; IS quality alone
   cannot promote it.
8. The selected OOS candidate must pass ordinary risk checks, its underlying
   benchmark, and the mandatory Bull/Bear coverage rule (at least one OOS exit
   in each mood). Profitability within each mood remains visible evidence, not
   an independent approval gate.
9. Only a finalist receives the expensive robustness battery.
10. The frozen finalist is run once on the per-run holdout. A failure stops it.
11. Only a holdout survivor is run once on the global lockbox. Its code and
    parameters remain frozen; failure prevents approval.
12. The parent process writes the aggregate run, attempts, assets, robustness
    evidence, trades, failures, and telemetry to SQLite, exports Excel, and
    refreshes the shortlist consumed by the dashboard.

## Builder paths

### Audited bounded templates

This is the default and safest path. Gemini supplies a specification, but the
runtime maps it into known strategy families and bounded numeric parameters.
The engine controls signals, sizing, costs, stops, targets, and execution.

Advantages:

- Small, auditable search space
- Predictable execution behavior
- Direct access to complete equity and trade records
- Lower security risk
- Easier reproducibility

Tradeoff: it cannot express every strategy described in an article.

### Generated strategy code

This path is optional and must be requested with `--use-codegen`. Generated code
runs in a child process and production use requires `SANDBOX_CMD`.

The trusted runner:

- Restricts CPU, memory, and output size
- Blocks dangerous imports and process/network gateways
- Uses Bubblewrap or Docker for production-grade filesystem/network isolation
- Receives one data slice at a time
- Returns bounded metrics, equity evidence, and normalized trades

Python cannot safely sandbox hostile Python code through import filtering alone.
For that reason, generated-code production runs fail closed without the
configured OS-level sandbox.

#### Three cycles aligned to the big gates

The codegen workflow is twelve iterations: three cycles of four builders
(Builder 1 Architect → 2 Debugger → 3 Tuner → 4 Optimizer). Each cycle now has an
explicit purpose tied to the "big gate" that immediately follows it, and the
reviser prompt (`reflect.py`) states that purpose to every builder:

- **Cycle 1 — Foundational Edge → Gate 1 · Viability** (checked after iteration 4).
  The goal is a *complete, layered* strategy that already earns money
  out-of-sample: positive OOS return, OOS Sharpe ≥ 0.5, and roughly 30 OOS
  trades across the batch. "It compiles and runs" is no longer the Cycle-1
  target — a real, defensible edge is. A strategy enters Cycle 2 only if Gate 1
  holds (IS Sharpe ≥ 0, drawdown no worse than −50%, ≥ 10 IS trades per asset).
- **Cycle 2 — Strategic Metrics → Gate 2 · Alpha Gate** (checked after iteration 8).
  The foundation already trades; this cycle raises the *quality* of the edge —
  push OOS Sharpe up, hold IS→OOS Sharpe decay below 0.75, and beat buy-and-hold
  of the same assets (a higher return, or a higher Sharpe when the benchmark's
  is positive). Prefer edits that make entries more selective over edits that
  trade more. A strategy enters Cycle 3 only if Gate 2 holds.
- **Cycle 3 — Fine-Tuning to Pass Every Gate → Gate 3 · final acceptance.**
  Close the last remaining gates — drawdown better than −25%, positive
  expectancy, bull *and* bear regime coverage, and beating the benchmark — and
  make the edge hold up across the walk-forward folds. The final gate then runs,
  cheapest first: viability + alpha re-checked → OOS risk filters and regime
  coverage → walk-forward → robustness → holdout → global lockbox. The risk
  filters come before the holdout, so the holdout is only ever spent on a
  strategy that could actually be kept.

This aligns *cycle intent* with the gate ladder. The hard gate thresholds
themselves (viability, alpha gate, walk-forward, holdout, lockbox) are unchanged;
what changed is that each cycle's edits are now aimed squarely at the gate it
must clear next.

#### The OOS gate ladder — every edit clears the next two small gates

Each optimizing reviser pass is shown an ordered scoreboard of the
builder-controllable OOS "small gates," in the exact pipeline order the dashboard
selection funnel reports (`dashboard/lib/db.ts`), with pass/fail on the current
best candidate:

1. Positive OOS return → 2. OOS Sharpe ≥ 0.5 → 3. Drawdown better than −25% →
4. ≥ 30 OOS trades across the batch → 5. IS→OOS Sharpe decay < 0.75 →
6. Positive expectancy → 7. Bull + bear regime coverage → 8. Beats its
buy-and-hold benchmark.

The prompt then names the next one or two *unmet* rungs and instructs the builder
that this pass must either move one of them from unmet to met or measurably
improve OOS Sharpe/return — an edit that does neither is disallowed. A gate whose
metric is unavailable is skipped rather than shown as a false pass, and the ladder
is suppressed entirely on crash-repair passes (where the only job is to make the
code run again).

#### Code-complexity floor — no bare single-signal drafts

Strategies that cleared the gates were often trivially simple (≈20 lines, a lone
crossover). The architect prompt (`codegen.py`) now requires the *first draft* to
be a **complete, layered system**, faithful to the source idea: (1) a primary
entry signal, (2) at least one independent confirmation, (3) a market-regime/trend
context filter, and (4) structured volatility-based risk. The worked few-shot
(`GOLDEN_EXAMPLE`) demonstrates all four layers, and revisers are permitted to add
a whole structural layer as a single bounded delta when a strategy is too thin.
The numeric-literal guardrails are unchanged: builders never hand-tune inline
numbers; any new threshold is added as a class attribute with a `param_ranges`
entry, and the local sandbox — not the model — sweeps it.

#### Gate-throughput optimizations (trade floor, benchmark, frontier)

A funnel diagnosis found the wall was **OOS Sharpe ≥ 0.5** entangled with the
trade-count and beats-market gates: strategies bifurcated into *frequent-but-low-
Sharpe* (~0.33 Sharpe, 44–55 trades) and *rare-but-high-Sharpe* (0.8 Sharpe, 4
trades), and none hit the sweet spot. Six coordinated changes target that:

- **Trade-floor alignment (objective ↔ gate).** Every ranking objective —
  `builder_agent.accept_candidate`/`_score_candidate`, `codegen_builder._oos_fitness`/
  `_score`, and the sandbox IS sweep in `sandbox/runner.py` — now applies a shared
  `trade_floor_penalty`: a candidate below the OOS trade floor is pushed *down*
  (unshippable), and the old flat ">40 trades" penalty (which double-counted
  commission and fought the gate) is gone. `accept_candidate` will also replace a
  trade-starved high-Sharpe incumbent with a floor-clearing lower-Sharpe candidate
  instead of locking onto the unshippable one.
- **Permissive layering.** The architect/reviser prompts now require layers to
  *combine permissively* — one **recurring** trigger, a regime filter used as a
  **directional bias** (not a veto), and one **light** confirmation — so depth
  sharpens quality without starving the trade count. The reviser flips its priority
  to *adding* qualifying entries whenever a strategy is at or below the trade floor.
- **Risk-adjusted "beats market".** `beats_market` is now return-OR-risk-adjusted:
  a strategy beats its benchmark if it made more money **or** delivered a higher
  Sharpe than buy-and-hold, so a lower-exposure long-only strategy isn't auto-failed
  against a raging bull it can't out-return. Falls back to raw-return when the
  benchmark Sharpe is unavailable; `BEATS_MARKET_LEGACY=1` restores the old
  raw-only rule. `market_sharpe` is now persisted on the `runs` row.
- **Mean-reversion steering.** Discovery applies a mild family prior
  (`MEAN_REVERSION_FAMILY_PRIOR`, default 1.6) toward higher-frequency, many-small-
  win families that clear the trade gate and beat a bull benchmark on risk-adjusted
  terms more readily — a nudge only; yield-weighting still lets any family win.
- **Sweep quality.** The sandbox IS sweep grid cap rose from 32 to 48 combinations
  for finer tuning resolution.
- **Telemetry.** `bot.py gates` prints the gate funnel, the trade↔Sharpe frontier
  (floor-clearing count, best Sharpe among them, sweet-spot vs. trade-starved), and
  the nearest near-miss (the run that got furthest and by how much it missed its next
  gate), backed by the tested `gate_telemetry.py` module.

The Sharpe ≥ 0.5 bar itself is unchanged — near-misses (0.489, 0.53) prove it is
reachable; the fixes are about letting strategies clear it *and* the trade/benchmark
gates at the same time.

## Data and validation model

### Chronological split

- First, reserve the newest six calendar months as the global lockbox.
- Of the older research frame, the first 50% is in-sample development evidence.
- After a purge gap, the next region is OOS validation and fitness.
- After another purge gap, the final region is the per-run confirmation holdout.

Data is never randomly shuffled for the primary backtest. Financial time order
matters, so future bars must not train or tune earlier decisions.

Every scored window except IS (OOS, each walk-forward fold, the holdout and
the lockbox) is backtested on a slice that prepends up to 250 bars of the
history immediately before it, so indicators are warm at the window's first
bar; `eval_start` then scopes every reported metric and trade back to the
window. The prefix is already-seen data (the IS tail or earlier) and only
primes indicators. Before 2026-10-24 OOS and the folds ran cold, which left a
200-bar trend filter unable to trade for most of a short OOS window.

### Holding-period purge and embargo

Every transition into validation data skips `purge_bars`, conservatively derived
from the strategy's maximum holding period. Template searches use the largest
`max_hold` value in the audited candidate grid. Otherwise the article's
`holding_period_days` is converted to bars using the observed median bars per
calendar day. If neither is usable, the engine defaults to one bar.

The purge applies to IS→OOS, OOS→per-run holdout, every walk-forward train→test
boundary, and the beginning of the global lockbox. Purged bars are excluded
from scoring. If a gap would empty a split, evaluation fails with a clear
“load more history or reduce holding period” error rather than shrinking the
embargo silently.

Independent segment backtests already prevented an open IS position from being
carried mechanically into OOS. The new gap adds the stronger statistical
protection: observations adjacent to a boundary cannot share a maximum holding
window with the validation region. This reduces boundary leakage and “ghost
alpha” without shuffling time.

### Global out-of-time lockbox

`GLOBAL_LOCKBOX_MONTHS=6` is the rolling default. For a genuine research
campaign, set `GLOBAL_LOCKBOX_START=YYYY-MM-DD` (or
`--global-lockbox-start`) once before running the campaign and do not move it
after observing any outcome. In a multi-asset batch, one common cutoff based on
the latest batch timestamp is used for every asset.

The lockbox is stored outside the IS/OOS/holdout slice directories. Generated
strategy sandboxes still receive only one mounted slice. No lockbox sandbox run
occurs until the selected logic and parameters have cleared OOS, walk-forward,
the configured robustness gate, and the ordinary holdout.

The mandatory lockbox confirmation requires at least one closed trade, positive
return, and maximum drawdown better than −25%. Failure or unavailable evidence
blocks approval in **off, shadow, and enforce** modes. This is intentionally
stricter than the advisory robustness matrix: “shadow” does not mean the final
out-of-time test may be ignored.

Batch confirmation also fails closed if any configured asset cannot return its
holdout or lockbox evidence; a profitable subset cannot hide a sandbox/data
failure on the rest of the immutable batch.

### Cross-asset batches

One strategy is tested across a code-owned, homogeneous asset-class batch
chosen from what the source named (`market_universe.research_batch`): the
source's own in-class tickers plus two class peers (`asset_scope=specific`),
the full class universe (`class`), or a small in-class sampler for a source
that names no market (`any`). The batch is frozen before the builders run and
Gemini cannot change it afterwards.

Batch metrics are mostly simple per-asset means. Win rate and expectancy are
trade-weighted. The displayed trade count (`runs.oos_trades`) is the per-asset
average; the trade-count gates (acceptance, the keep filter, the shortlist)
judge the batch TOTAL (`runs.oos_total_trades`) against 30, because each
asset's lookback is sized so its OOS window holds only about 30 holding
periods. Bull/Bear
return is also a per-asset average (see the market-mood section) so it reconciles
with the headline return. Per-asset rows remain available so one strong symbol
cannot remain hidden behind an average.

The generated-code archive gate additionally requires a strict majority of
assets to be profitable OOS.

### Benchmarks

The primary benchmark is each instrument's passive buy-and-hold over the same
dates. This makes comparisons meaningful for crypto, futures, bonds, gold,
stocks, and ETFs without forcing every market to compete only with SPY. A
strategy beats it with a higher return, or a higher Sharpe when the benchmark's
Sharpe is positive (`builder_agent.beats_benchmark`, both builders). The
benchmark Sharpe is computed with the same definition as the strategy Sharpe it
is compared with: backtesting.py's `compute_stats` for generated code, the
engine's own formula for templates.

SPY remains a secondary reference when its exact-window data is available.
Older rows and some template-only results may not have a secondary SPY series;
the dashboard must show that as unavailable rather than inventing a value.

The annual risk-free rate is configurable through `RISK_FREE_RATE` and defaults
to zero for backward compatibility.

### Bull/Bear market-mood evidence

Every newly evaluated data frame receives a causal market-regime line before it
is divided into IS, OOS, and holdout. The label is deliberately simple:

```text
exit fill price >= completed 200-day average → Bull
exit fill price <  completed 200-day average → Bear
fewer than 200 completed daily closes       → Unknown
```

“Completed” matters. The line used on a bar contains no closing price from the
future:

- On daily data, the line is the average of the preceding 200 completed bars.
- On intraday data, closes are first reduced to daily closes. Every intraday
  bar uses the line available from the prior completed day. Two hundred hourly
  bars are therefore not mistaken for 200 days.
- Classification compares the actual simulated exit fill—not merely the bar's
  closing price—with that known line.

Each standardized trade stores `Bull`, `Bear`, or `Unknown`. OOS metrics then
aggregate trade count, net P&L, and percentage returns for Bull and Bear trades
separately. Raw P&L remains in SQLite for audit and metric reconciliation, but
the dashboard shows **Bull return %** and **Bear return %** because the separate
per-asset virtual account principals make an unlabeled dollar value ambiguous.

Bull/Bear return is reported on the same per-asset-average basis as the headline
return, not as a double-counted cross-asset percent sum. Each asset in a batch
backtests its own account. Averaging per asset keeps the regime returns on one
comparable scale; the asset view also shows each symbol's return and regime
trade count so the aggregate cannot conceal where the evidence came from.

The mandatory rule for a new shortlist candidate is:

- At least one closed Bull trade
- At least one closed Bear trade

Missing regime evidence is not a pass. For example, a strategy tested only in a
long bull period, a strategy with no Bear exits, or a legacy row with no tags is
not selectable. This rule is part of ordinary OOS selection in every robustness
mode; shadow mode does not waive it. The robustness matrix repeats the rule so
the reason is visible alongside the other finalist checks. A negative Bull or
Bear return does **not** by itself reject the strategy if the overall OOS return,
Sharpe, trade-count, benchmark, lockbox, and configured robustness gates pass.
The per-mood returns remain important review evidence rather than a hidden hard
constraint.

This protects against the simple “everything rose in 2021” failure mode, but it
does not prove robustness to every market state. A 200-day binary label does not
separate high/low volatility, sideways markets, crashes, inflation shocks, or
liquidity crises.

## Financial metrics

The shared analytics layer calculates finite-safe metrics from the equity curve
and standardized closed trades.

### Return and growth

| Metric | Meaning |
|---|---|
| Total return | Percentage change in account equity |
| CAGR | Compounded annual growth rate |
| Excess return | Strategy return minus its primary benchmark |
| Return on exposure | Return normalized by time in the market |

### Risk-adjusted performance

| Metric | Meaning |
|---|---|
| Sharpe | Excess return per unit of total volatility |
| Sortino | Excess return per unit of downside volatility |
| Calmar | CAGR divided by maximum drawdown |
| Information ratio | Active return relative to benchmark tracking error |
| Recovery factor | Total return divided by maximum drawdown |

No ratio should be read alone. A high Sharpe based on few observations or a
short favorable regime can still be unreliable.

### Drawdown and tail risk

| Metric | Meaning |
|---|---|
| Maximum drawdown | Worst historical peak-to-trough equity decline |
| Drawdown duration | Time spent below the previous equity peak |
| Ulcer index | Combined depth and persistence of drawdowns |
| VaR 95% | Fifth-percentile periodic return threshold |
| CVaR 95% | Average periodic return within the worst 5% |
| Skew | Asymmetry of periodic returns |
| Excess kurtosis | Fat-tail behavior relative to a normal distribution |

CVaR is more informative than VaR about the severity of bad outcomes, but both
remain historical estimates rather than maximum possible losses.

### Trade quality

| Metric | Meaning |
|---|---|
| Win rate | Percentage of closed trades that made money |
| Expectancy | Average percentage outcome per trade |
| Profit factor | Gross profits divided by gross losses |
| Payoff ratio | Average winner divided by average loser |
| Longest losing streak | Worst consecutive sequence of non-winning trades |
| Average duration | Mean bars held per closed trade |

Win rate is never treated as sufficient evidence. A strategy can win frequently
and still lose money through rare, very large losses.

### Market relationship and implementation

| Metric | Meaning |
|---|---|
| Alpha and beta | Return not explained by, and sensitivity to, the benchmark |
| Correlation | Directional relationship with the benchmark |
| Tracking error | Volatility of strategy-minus-benchmark returns |
| Exposure | Approximate fraction of bars with open positions |
| Turnover | Traded notional relative to initial equity |
| Estimated capacity | 1% of the 20th-percentile historical dollar volume |

Capacity is deliberately conservative but crude. It is not an order-book,
market-impact, borrow-availability, or futures open-interest model.

## Finalist robustness analysis

Expensive tests run only after a strategy clears the ordinary OOS finalist gate.
They do not feed results back into Gemini or parameter optimization.

### Walk-forward replay

The finished strategy and fixed parameters are replayed across rolling,
chronological test folds inside the non-holdout region. Each test fold begins
only after the same holding-period embargo used by the main split.

Pass condition:

- A strict majority of folds has positive return
- Median fold return is positive

Walk-forward analysis tests consistency across time. It does not guarantee the
future will resemble any historical fold.

### Parameter-neighborhood stability

Numeric parameters are tested at approximately:

- −20%
- −10%
- Selected value
- +10%
- +20%

The search respects integer types, positive bounds, and a maximum of 25 points.
Source-fixed `reward_risk` is not perturbed.

Pass condition:

- At least 70% of tested neighbors are profitable
- Median neighbor Sharpe is at least 0.5
- Worst neighbor drawdown remains better than −25%

This rejects isolated parameter needles and favors broad performance plateaus.

### Cost and execution stress

Finalists are replayed under:

- Base costs
- 2× costs
- 3× costs
- One additional execution bar
- Adverse spread assumptions
- A bounded search for break-even cost

Default adverse spread assumptions are 10 bps for stocks/ETFs, 5 bps for
futures/forex, and 25 bps for crypto.

The system also counts observed gap-through-stop exits. The template engine
uses conservative stop-gap pricing.

Pass conditions used in enforce mode:

- Positive return and expectancy at 2× cost
- Positive return under the one-extra-execution-bar stress

### Exact order-execution rules

The two engines have different implementations but share the following
conservative contract:

1. A signal observed after a bar cannot fill earlier in that same bar.
2. A normal order fills through the broker on a later bar and pays the configured
   commission plus spread/slippage assumptions.
3. The one-extra-bar stress queues generated-strategy `buy()`, `sell()`, and
   `self.position.close()` calls through the same delayed path.
4. A delayed `position.close(portion)` preserves the requested portion and is
   released to the same broker used by delayed buy/sell orders. It therefore
   receives the same broker pricing, commission, and spread penalties.
5. Pending orders that cannot be reached before the data ends do not receive an
   invented fill.

The generated runner implements `self.position` as a trusted proxy during delay
stress. Attribute reads and truth testing still reach the real position, but
`close()` adds a close request to the same deterministic queue as `buy()` and
`sell()`. On its due strategy bar the request becomes a broker order; it fills
when the broker next processes orders, exactly like the standard delayed calls.

OHLC bars reveal only open, high, low, and close, not the path between them. If
a long trade has a stop at 95 and a target at 105 while one candle reports
`Low=94` and `High=106`, both fills are mathematically possible. Both engines
now resolve this ambiguity pessimistically:

```text
stop reachable?       → fill stop first
else target reachable? → fill target
```

The template engine checks the stop branch before the target branch. The
generated-code runner explicitly prioritizes contingent stop orders before
take-profit orders in the trusted broker. This applies to every ambiguous bar,
not only to one particular strategy. Gap-through-stop handling uses the worse
available open/stop price rather than granting the original stop when the
market opened beyond it.

### Probabilistic Sharpe Ratio

PSR estimates the probability that the observed Sharpe exceeds a chosen
benchmark after accounting for track length, skew, and kurtosis. It is computed
on the per-period (unannualized) Sharpe over the number of return periods, as
the formula requires; feeding it the annualized Sharpe (fixed 2026-10-24) put
PSR near 1.0 for almost any positive Sharpe.

Current enforce threshold: at least 95%.

### Deflated Sharpe Ratio

DSR penalizes Sharpe for non-normal returns and multiple configurations tried.
Its hurdle is the expected best Sharpe of the effective number of zero-skill
trials, scaled by the Sharpe estimator's standard error so it is in per-period
units like the Sharpe it is compared with.
The raw attempt count is retained, but the DSR penalty now uses an effective
independent-trial count calculated from the periodic OOS return streams:

```text
N_effective = 1 + (N_raw - 1) × (1 - average pairwise correlation)
```

This distinguishes data dredging from small parameter nudges. Twelve identical
return streams have correlation 1 and count as one effective trial. Twelve
uncorrelated streams have correlation 0 and retain the full count of twelve. At
average correlation 0.90, twelve attempts count as approximately 2.1 effective
trials.

The calculation is deterministic and bounded between 1 and the raw count.
Negative average correlation is treated as zero rather than allowing an
effective count above the number actually tried. Missing, too-short, constant,
or otherwise unmeasurable pairs also contribute zero correlation. Therefore,
missing evidence cannot make the multiple-testing penalty more lenient.

The robustness evidence and dashboard retain the raw count, valid return-stream
count, number of measured correlation pairs, average correlation, and effective
count. Stored re-analysis reuses the original effective count because transient
candidate return matrices are intentionally not persisted; legacy rows without
that evidence conservatively fall back to the raw count.

Current enforce threshold: at least 95%.

### Probability of Backtest Overfitting

PBO uses combinatorially symmetric cross-validation over available candidate
return series. It asks how often the configuration selected in one subset ranks
poorly in the complement.

Current enforce threshold: at most 20%.

PBO is marked unavailable when there are not enough complete candidate return
series or observations. Enforce mode fails closed when required evidence is
unavailable.

### Monte Carlo analysis

The default analysis uses 10,000 deterministic paths. Its random seed is derived
from stable strategy/run identifiers, so repeated analysis is reproducible.

Two ideas are represented:

- Moving-block bootstrap of periodic equity returns, preserving local clusters
- Trade bootstrap for expected losing-streak behavior

The block length is:

```text
max(5, round(sqrt(number_of_observations)))
```

Reported outputs include:

- Median, 5th-percentile, and 95th-percentile terminal return
- Median and adverse simulated maximum drawdown
- Probability of finishing with a loss
- Probability of drawdown worse than 25%
- Probability of a 50% drawdown, labeled ruin
- Expected longest losing streak
- Indicative safe risk per trade
- Return and drawdown histogram bins for the dashboard

Enforce thresholds:

- Probability of loss no greater than 30%
- Probability of drawdown worse than 25% no greater than 5%
- Probability of 50% ruin no greater than 1%

Monte Carlo does not create unprecedented crises, exchange failures, permanent
structural breaks, or new correlations. It rearranges and resamples historical
evidence. Its tails are only as realistic as the underlying history.

## Gate modes

### Off

```bash
--robustness-mode off
```

The expensive finalist analysis is skipped. This mode is intended for quick
diagnostics, not strategy approval.

### Shadow—the default

```bash
--robustness-mode shadow
```

Every available test is calculated and displayed, but the new aggregate
robustness verdict does not change the existing shortlist decision. This allows
thresholds and false-rejection rates to be observed before enforcement.

### Enforce

```bash
--robustness-mode enforce
```

All required evidence becomes part of approval. Missing evidence fails closed.
The final holdout must also have:

- At least one closed trade
- Positive return
- Maximum drawdown better than −25%

A failed holdout cannot be rescued by earlier OOS or Monte Carlo results.

The global lockbox is a separate mandatory final gate in every mode. It has the
same three confirmation requirements and is evaluated only after the ordinary
holdout passes. Robustness `off` disables expensive robustness calculations; it
does not disable chronological confirmation or allow lockbox failures through.

Enable enforcement only after enough new finalists have run in shadow mode to
show that the thresholds behave sensibly for each asset class and timeframe.

## Persistence and audit trail

`results.db` is the source of truth. Existing databases migrate additively.
Historical rows remain present and receive `analysis_status=not_evaluated`
until they are rebuilt with the required evidence.

Important tables include:

| Table | Contents |
|---|---|
| `runs` | One aggregate result per completed strategy evaluation |
| `builder_iterations` | Every bounded builder attempt and rejection |
| `run_asset_results` | Final IS/OOS/holdout/global-lockbox result by asset |
| `robustness_results` | Verdict, confidence, PBO, Monte Carlo, and stress summaries |
| `run_metric_sets` | Metrics by split and stress scenario |
| `walk_forward_results` | Individual fold evidence |
| `parameter_stability_results` | Parameter-neighborhood evidence |
| `monte_carlo_bins` | Return and drawdown histogram bins |
| `run_equity_points` | Extrema-preserving chart series, capped at 1,500 points |
| `run_trades` | Standardized finalist trades, including `market_mood` |

`results.xlsx` contains corresponding operator-friendly sheets. Empty evidence
sheets are still created so downstream spreadsheet tooling sees a stable
workbook contract.

The `runs` and `run_asset_results` rows also contain OOS Bull/Bear trade counts,
P&L (retained for audit), returns, unknown-label counts, the applied purge-bar
count, lockbox boundary/status/pass, summary metrics, and JSON evidence. New
run rows persist `backtest_start` and `backtest_end`, the exact common data span
actually loaded for the immutable asset batch; legacy rows display that span as
unavailable instead of guessing it from first and last trades. Schema
changes are nullable/additive: opening an older database creates the new columns
without deleting old rows. The additive `ALTER TABLE … ADD COLUMN` migration is
also concurrency-safe — parallel loop workflows and pool workers can race the
same check-then-add on first connect after a schema bump, and a concurrent
migration winning first (a "duplicate column name" error) is treated as a
harmless no-op rather than crashing the worker. Old rows remain `not_evaluated` and their missing
regime evidence defaults to a non-pass rather than being reconstructed from
data the system no longer possesses.

Legacy rows likewise receive `global_lockbox_status=not_evaluated` and a null
pass value. They remain browsable but cannot appear in the winner shortlist
until rebuilt; zero-valued old holdout columns are never reinterpreted as
lockbox evidence.

## Dashboard interpretation

The dashboard's visual rules (system fonts, warm neutral palette, one accent,
tables for strategy lists, the validated chart palette) are written down in
[`dashboard/DESIGN.md`](dashboard/DESIGN.md), with the tokens in
`dashboard/lib/theme.ts`. Charts encode gain and loss as blue and red rather
than green and red: measured with the dataviz validator, green/red bars
collapse to ΔE 4.1 under deuteranopia, while blue/red separate at ΔE 23.8.
Values that were never measured render as "—" or "not run", never as `0.00`.

Open a strategy to access:

### Overview

- Gate verdict: "Accepted: cleared every gate", or "Rejected" with the named
  gate and its reason. The check list covers the batch return and Sharpe
  floors, more than 5 OOS trades per asset, at least 30 OOS trades across the
  batch, the buy-and-hold test (stating whether it was won on return or on
  Sharpe), bull and bear coverage, and Cycle 3 completion.
- Bull/Bear coverage marker with separate trade counts and percentage returns
- A **Trade timing** panel: bar timeframe backtested, typical hold (from the
  source article or the template default), average trade duration in
  human-readable units computed from the stored trade log, and the backtest
  window with total history length
- Shadow/enforce status
- Applied holding-period purge in bars
- Global-lockbox date range, return, Sharpe, drawdown, trades, and pass/fail
- Complete robustness check matrix
- CAGR, Sortino, Calmar, profit factor, CVaR, Ulcer index, exposure, and
  information ratio

### Performance

- Strategy equity (solid blue)
- Buy-and-hold of the tested assets (dashed orange)
- SPY secondary reference when available (dotted aqua)
- A legend with each line's end-of-window return, so no reading depends on color
- Drawdown series from the running equity peak

### Risk

- Monte Carlo loss, drawdown, and ruin probabilities
- Terminal-return distribution
- Maximum-drawdown distribution
- Expected losing streak and indicative safe risk

### Robustness

- PSR, DSR, and inverse-PBO confidence
- Raw versus correlation-adjusted effective DSR trials
- Walk-forward fold returns
- Cost and execution-stress returns
- Parameter-neighborhood results
- Break-even cost multiplier

### Trades

- Closed-trade return distribution
- Entry, exit (both shown as compact formatted timestamps), a dedicated trade
  **Duration** column, Bull/Bear/Unknown mood, return, bars held, and exit reason

### Assets

- IS/OOS/holdout breakdown by symbol
- Underlying and SPY comparisons
- Per-asset Bull/Bear percentage returns and trade counts
- Risk and confidence measures

Legacy rows display “Not evaluated—rebuild required” rather than showing zeros
as if the new analysis had run.

### Rejections, failures, article cache, and live workflows

The dashboard deliberately separates two different classes of non-success:

- **Rejected** means the strategy code ran and produced financial evidence, but
  a named gate rejected it. Each table row shows the rejection gate and reason,
  the cycle reached, stored backtest data span, IS/OOS/holdout trade counts
  ("not run" for a holdout only finalists reach), OOS return and Sharpe, and
  Bull/Bear returns ("no trades" when a regime saw none).
- **Failures** means the pipeline could not produce valid comparable financial
  evidence. Failures are categorized as LLM syntax/code-generation, data source,
  input validation, or runtime errors. The failed stage, source article, plain-
  language origin/explanation, and collapsible raw diagnostic are shown together.
  A financial-gate row is labeled separately so it is never presented as bad
  model-written syntax.

The Article Cache includes active, ready, and recent completed batches. Entries
whose one-time build finished display a green **Built** chip. Overview and
Pipeline workflow cards link directly to the stored article URL for the strategy
being built or queued.

Click **Show build evidence** on a workflow card to see its real
runtime stage, heartbeat age, and per-agent call, token, response-time, and status
telemetry. The stage timeline and Builder 1–4 iteration indicator are derived
from persisted heartbeat detail. After each completed builder sandbox test, the
runtime overwrites one compact `workflow_live_snapshots` row for that lane. The
inspector can therefore show the current winning generated code and hash, the
latest hypothesis, IS/OOS metrics, all 12 compact iteration outcomes, and a real
OOS chart from the median-return asset in the tested batch. The curve is
normalized to percentage gain so it does not imply an unstated principal.

This observability path is deliberately bounded: it writes only at meaningful
builder/gate boundaries, never per bar or per Monte Carlo path; each workflow has
exactly one overwrite-only row; code previews are capped at 60,000 characters;
iteration history at 12 rows; and equity at 200 points (the publisher normally
emits at most 160). Monte Carlo probabilities, histogram bins, stress tests, and
robustness checks appear only if the finalist analysis genuinely ran. Setting
`DASHBOARD_EXPOSE_GENERATED_CODE=0` hides source while retaining metrics/charts.
Collapsed workflow cards receive metadata only; the larger evidence payload is
lazy-loaded from `/api/workflows/{A|B}/live` when an inspector is opened.
Completed run evidence continues to use the normal durable run tables; the live
snapshot is an operator preview, not a second research archive.

## Public dashboard deployment

The dashboard can be exposed publicly while the backend, `results.db`, and all
strategy testing stay on the local machine. Full instructions live in
`dashboard/DEPLOY_CLOUDFLARE.md`; the summary:

- **Serving.** A production Next.js build (`next start`, not dev) is served on
  `localhost:3000` and a Cloudflare Tunnel proxies it to a public hostname. The
  page stays read-only; the tunnel only forwards HTTP to localhost.
- **Stale builds.** The service serves the last `next build`; a source change
  only appears after `npm run build` and a restart of the dashboard service (it
  rebuilds by itself only when `.next` is missing).
- **Two tunnel modes.** A **named tunnel** (`scripts/setup-public-dashboard.sh`
  does the one-time browser login, tunnel creation, DNS route, and
  `~/.cloudflared/config.yml`) gives a **stable** hostname such as
  `https://dash.yourdomain.com` and lets Cloudflare's edge stream SSE for
  instant updates — this is the durable option and requires a Cloudflare account
  with a domain. A throwaway **quick tunnel**
  (`cloudflared tunnel --url http://localhost:3000`) needs no account but mints a
  **new random `*.trycloudflare.com` URL every time it restarts** and buffers
  SSE, so it is only suitable for temporary sharing. A quick-tunnel URL that
  "stopped working" almost always means the tunnel process was restarted (new
  URL) or its edge connection dropped — relaunch it and read the new URL from
  `dashboard/logs/tunnel.log`.
- **Near-real-time without edge SSE.** Because the quick tunnel buffers SSE, the
  client also safety-net polls every 10 s (`useData.ts`, tunable via
  `NEXT_PUBLIC_DASHBOARD_POLL_MS`). The `/api/stream` route sends a 2 KB flush
  preamble and is excluded from the blanket cache header so its
  `Cache-Control: no-transform` survives proxies.
- **Login-persistent services.** `scripts/install-services.sh` installs two macOS
  launchd agents (`com.alphaforge.dashboard`, `com.alphaforge.tunnel`) that
  auto-start at login and restart on crash.
- **macOS TCC gotcha.** launchd cannot read the TCC-protected `~/Desktop` tree,
  so the service wrappers and their logs live under
  `~/Library/Application Support/alphaforge` and `~/Library/Logs/alphaforge`. The
  node process still reads the repo on the Desktop, so the **node binary needs a
  one-time Full Disk Access grant** — without it the dashboard service dies with
  `EPERM … open …/next`. If the launchd dashboard service is failing this way,
  either grant Full Disk Access to node or run the production server manually
  from the repo.

## Recommended operating procedure

### 1. Validate the environment

```bash
python bot.py doctor --online
```

Confirm data providers, Gemini, SQLite, dependencies, and the codegen sandbox.

### 2. Start in shadow mode

```bash
python bot.py learn \
  --robustness-mode shadow \
  --mc-paths 10000 \
  --assets-per-strategy 0
```

Do not use reduced asset batches for final approval unless the research question
explicitly concerns that smaller universe.

### 3. Review evidence by asset class

Compare stocks with stocks, crypto with crypto, and futures with futures. Do not
assume the same turnover, drawdown, or Sharpe threshold is equally realistic in
every market.

### 4. Reject suspicious winners

Reject or investigate strategies with:

- Few OOS trades
- Missing Bull or Bear trades (hard gate), or profit concentrated in only one
  mood (review warning)
- One dominant asset
- One dominant time fold
- An isolated parameter peak
- Poor 2×-cost behavior
- Large gap-through-stop exposure
- Negative skew and high excess kurtosis
- Weak DSR or high PBO
- A large difference between OOS and holdout
- Synthetic rather than online market data

### 5. Forward-test outside this repo

Paper trading was removed on 2026-10-24. Before any capital, forward-test a
survivor with fixed code and parameters elsewhere (a broker paper account): do
not retune during the observation window, and compare actual fills, spreads,
missed orders, latency, and P&L against the backtest assumptions.

### 6. Consider enforcement

After collecting enough shadow-mode finalists, enable:

```bash
ROBUSTNESS_GATE_MODE=enforce
```

Review rejection rates separately by asset class before making enforcement the
long-running default.

### 7. Require human approval for capital

A human should inspect the source logic, code, trades, drawdowns, stress
failures, data quality, and forward-test results before any capital allocation.

## What tests passing proves

The implementation has passed the complete automated Python suite, dashboard
type checking and production build, compilation checks, schema/workbook smoke
tests, and an offline end-to-end CLI cycle.

After the 2026-10-24 audit (paper trading removed, trade floor, warm OOS
windows, benchmark Sharpe, research salvage, lane backoff, persistent Tavily
cap, PSR/DSR units, robustness benchmark check, dashboard redesign) the full
Python suite passes, followed by the dashboard TypeScript check and an
optimized production build; every dashboard page was also rendered headless and
checked by eye. The migration/export
coverage opens pre-change databases additively (including the
`runs.oos_total_trades` backfill) and preserves existing evidence.

The live workflow observability addition is covered by focused tests proving
that the representative chart uses genuine sandbox equity, that monitored
runtimes publish the expected code/metric payload, and that repeated updates
leave exactly one bounded row per workflow rather than accumulating an event
archive. The optimized dashboard build also verifies the lazy workflow-evidence
API route.

Repository-owned Python sources compile successfully. The literal recursive
`compileall .` command also enters `.venv` and currently reports seven syntax
errors in CCXT's installed vendored `static_dependencies/bip` files; those are
third-party environment files, not repository source, and are never imported. This exception is retained here rather than being hidden by
a misleading blanket compilation claim.

This gives strong evidence that:

- The code paths behave as specified on tested inputs
- Migrations and persistence contracts work
- Deterministic simulations are repeatable
- Sandbox defenses pass the included escape tests
- Frontend contracts compile and build

It does not prove:

- Historical data is error-free
- A strategy has genuine economic edge
- Future returns match historical returns
- Broker fills match simulated fills
- All sandbox escapes are impossible
- Every exchange, asset, or crisis is correctly modeled

Software correctness and investment validity are different questions.

## Code audit findings

### 2026-10-24 audit

Found from the live database and loop logs, then fixed with regression tests:

| Finding | Effect before the fix | Current behavior |
|---|---|---|
| The trade floor judged the per-asset AVERAGE (`num_trades`) against 30, while code comments said the batch total | After the first runnable draft only 4 of ~120 later candidates were ever accepted; 1 of ~294 codegen runs ever reached `passes_filters`. Builders 2-4 across all cycles spent Gemini calls on edits that could not be accepted | Acceptance, ranking and the keep filter judge total OOS trades across the batch (`runs.oos_total_trades`); `oos_trades` stays the per-asset average for display |
| The OOS window and walk-forward folds ran with cold indicators | A 200-bar trend filter left most of a short OOS window (often all of it) unable to trade | OOS and fold slices prepend up to 250 already-seen bars as warmup and scope metrics with `eval_start`, exactly like the holdout and lockbox |
| The benchmark Sharpe was arithmetic mean/std x sqrt(252); the strategy Sharpe is backtesting.py's geometric definition | Holding the asset itself "lost" the Sharpe comparison by ~0.3-0.4 on volatile assets | The benchmark Sharpe is computed with backtesting.py's own `compute_stats` (templates: the engine's own formula); both builders share `beats_benchmark` |
| Final-gate risk filters ran after the holdout | Finalists that could never be kept spent the touched-once holdout and lockbox | `risk_filters` (drawdown, trades, decay, expectancy, Bull+Bear coverage) runs right after viability + alpha |
| `asset_scope="any"` produced a five-class batch | Every asset-agnostic strategy failed to converge before one backtest (50 seen) | The blind sampler is drawn from the spec's own class |
| Research rejects: `source_evidence` missing from the schema shown to Gemini; mixed-class universes; short replies voided the batch | ~21% of research slots (496 of ~2,372) were replaced by unrelated curated fallbacks | Schema lists every validated field; mixed universes test their majority class; a short reply only loses the missing slots; curated substitutes are tagged `curated_fallback` |
| A starved lane restarted instantly | ~27 failed fills/second (1,855 error batches in a minute), each free to reach billed search | Exponential idle backoff (`LANE_IDLE_BACKOFF_SECONDS`, default 30s, max 10 min) |
| `TAVILY_DAILY_CAP` was an in-process counter | Each workflow process got its own cap (2x spend) and every restart reset it | Calls are counted in `provider_daily_usage` (SQLite), shared by every process and kept across restarts |
| A daily-quota 429 and a 503 overload were forgotten at each strategy boundary | 240 failed calls/day on the top four rungs, re-paid per strategy | A per-day 429 marks that (key, model) spent until midnight Pacific in the shared limiter; an exhausted 503 parks the model for `GEMINI_OVERLOAD_PARK_SECONDS` (30 min) |
| PSR/DSR/MinTRL/Sharpe SE used the annualized Sharpe; DSR's hurdle was unscaled | PSR ~1.0 for any positive Sharpe; minimum track record "4 days" for Sharpe 1 | All use the per-period Sharpe; DSR's hurdle is scaled by the estimator's standard error |
| `mlbot` final fit used labels that look into the holdout | Reported "out-of-sample" ML results were partly in-sample | `purged_holdout_split` drops the label horizon + embargo before the holdout |
| Builder prompts claimed 0.1% commission for every asset and an "S&P 500" benchmark | Builders traded too rarely on equities and chased the wrong benchmark | Prompts state the class's real rate and the buy-and-hold rule; the gate ladder mirrors the real return-or-Sharpe check |

Found while redesigning the dashboard and reading its evidence views:

| Finding | Effect before the fix | Current behavior |
|---|---|---|
| The robustness `primary_benchmark` check compared return only, while the gate passes on return OR Sharpe | A strategy shown as beating buy-and-hold also showed a failed benchmark check, and in `enforce` mode every Sharpe-path winner failed robustness | Both engines record the gate's own decision as `base_metrics["beats_benchmark"]`; the check reports it (older analyses fall back to return-only) |
| Benchmark badges always read "Added +X%" / "Beat by X pts" for a pass | A strategy that won on Sharpe while trailing buy-and-hold's return was shown as out-returning it | `lib/benchmark.ts` states which test was won and by how much |
| A cache row left `building` by a dead process kept its live progress bar | "Over estimate · 12221m 03s" on an idle dashboard | Shown as "Interrupted while building", no bar; durations roll over into hours and days |
| Unmeasured values rendered as numbers | "Best OOS Sharpe 0.00" with no survivors, "Holdout 0" for strategies that never reached it, "+0.00%" for a regime with no trades | Rendered as "—", "not run" or "no trades" |
| Table and card colors overrode each other | Positive returns on the rejected page were printed red | Values are colored by sign; table defaults use `:where()` so per-cell colors win |
| The Tavily card said the call counter was in-process | Daily spend was shown only as a proxy | The card reads `provider_daily_usage` and shows calls against `TAVILY_DAILY_CAP` |
| Chart details | Gain/loss bars failed the colorblind check; tiny returns printed every tick as "0.0%"; codegen folds showed "Fold 0"; batch parameters printed "[object Object]" | Blue/red bars; adaptive tick precision; folds numbered by position; per-asset parameter maps collapsed or summarized |
| Muted text was `#98a1b0` on white | 2.6:1 contrast for most labels | Every text color clears 4.5:1 |
| `bot.py cycle` printed "No runs available yet" after logging runs | Read as if nothing had run | Same wording as the loop: "No runs pass the risk/robustness gates" |

The 2026-07 findings below are historical; their paper-trading rows describe
code that was removed on 2026-10-24.

### Earlier audit

The execution, regime, statistical, and validation audit found six material
issues and closed them:

| Finding | Previous risk | Current behavior |
|---|---|---|
| `self.position.close()` bypassed delay wrapping | Exit stress could look better than delayed buy/sell behavior | Close is proxied into the identical deterministic delay queue and broker-cost path |
| Same-bar stop and target were library-order dependent | An ambiguous OHLC candle could book the profit first | Trusted order processing always gives a reachable stop priority |
| Favorable-market winners had no simple regime requirement | A strategy could qualify without ever trading one broad market mood | Every exit is tagged from a causal 200-day line and OOS must contain at least one Bull and one Bear exit; per-mood return remains review evidence |
| DSR used raw correlated attempts as independent trials | Small parameter nudges could receive the penalty for many unrelated experiments | DSR uses correlation-adjusted effective trials while retaining the raw count for audit |
| Validation folds had no holding-period embargo | Boundary-adjacent observations could share a trade/label horizon and create ghost alpha | IS/OOS, OOS/holdout, walk-forward, and lockbox boundaries skip the maximum holding-period bars |
| Repeated research reused only per-run holdouts | Humans or the LLM process could gradually fit the same era through many finalists | The newest six calendar months are removed before research and unlocked only for a frozen survivor after the ordinary holdout |

The audit also confirmed these useful controls:

- Template signals fill no earlier than the next bar; delay stress adds another
  bar rather than replacing normal next-bar execution.
- Generated strategies see one split at a time and do not receive holdout during
  parameter selection.
- Generated strategies do not receive the global-lockbox path during any build,
  reflection, tuning, stress, walk-forward, or ordinary-holdout sandbox run.
- The full frame is mood-tagged before splitting, so the first OOS row can use
  genuinely prior IS history without recalculating a truncated OOS-only average.
- Historical rows are not relabeled from unavailable data.
- The shortlist, Excel shortlist, archive gate, dashboard classification, and
  robustness verdict all use the new mood evidence.
- Pessimistic fill behavior and close-delay equivalence are covered by
  subprocess-level regression tests, not only by inspection.
- Effective-trial behavior is tested at identical, approximately 90%-correlated,
  independent, and partially missing return-stream cases.

The July 2026 pipeline consistency audit also closed these cross-stage gaps:

| Finding | Previous risk | Current behavior |
|---|---|---|
| Single-asset codegen confirmation omitted optimized parameters | OOS could select one parameter set while holdout/lockbox silently ran defaults | The IS-selected parameter mapping is frozen and passed unchanged to OOS, holdout, and global lockbox |
| Batch walk-forward ignored asset sandbox failures | A profitable subset could pass while missing symbols contributed no evidence | Every fold records expected/evaluated asset counts and any missing asset makes that fold and the final walk-forward gate fail closed |
| Paper shortlist trusted `passes_filters` without benchmark evidence | A risk-filter survivor that lost to buy-and-hold could be promoted | Selection, Excel shortlist, and dashboard acceptance require stored `beats_market=1`; legacy rows without it fail closed |
| Paper strategy state was parsed without checking its stored hash | Direct state-row corruption could alter future signals | Every bar verifies `state_json` against `state_hash`; mismatch records a paper failure and produces no decision |
| Backtest dates were inferred from first/last trades in the UI | Long flat periods before the first or after the last trade disappeared from the claimed test window | Evaluators persist exact loaded data start/end; batches use the common overlap, and legacy rows say not recorded |
| Dashboard regime wording had drifted from selection | The UI and guide claimed both moods had to make money | Selection, Excel, dashboard, and this guide consistently require Bull/Bear trade coverage while reporting each mood's percentage return |

The July 22 repository-wide cleanup then removed confirmed dead code and
repeated work without changing trading thresholds or financial semantics:

| Cleanup | Evidence and effect |
|---|---|
| Unused Python symbols and one obsolete baton argument | Ruff's undefined/unused checks and Vulture at 90% confidence are clean across repository-owned source; the unused `scan_first` argument and its two constant call-site values were removed |
| Repeated per-trade helper creation | Finalist trade normalization now uses one module-level value reader rather than allocating the same closure for every stored trade |
| Redundant paper mark query data | The live marking query no longer selects or unpacks an unused campaign-start column |
| Repeated dashboard derivations | A run's market-beater verdict is computed once while mapping it, and the agent-token scale is computed once per workflow card rather than once per agent row |
| Silent length truncation in paired evidence | Query grids, researched specs/documents, and SQLite row/column mapping use strict zips so inconsistent lengths fail visibly instead of dropping unmatched data |
| Dead imports, locals, and no-op intermediates | Removed from runtime, paper, ML, source, test, and dashboard files; repository Python still compiles and the production UI still builds |

This cleanup deliberately leaves isolation-boundary exception handling in hot
loops (market-data consumers, symbol fetches, sandbox probes, and per-asset
tests). Those handlers are not dead overhead: removing them would allow one bad
campaign, provider event, or asset to terminate unrelated work.

This audit does not make generated code arbitrary or opaque: the live builder
remains bounded/sandboxed, rejected drafts are not durably archived, the current
winning preview is overwritten in place, and only actual stored metrics and
telemetry are shown to operators.

The audit found remaining engineering limitations that should not be hidden:

- Purge length is only as honest as `max_hold` or the extracted
  `holding_period_days`. Generated logic that secretly holds longer than its
  specification can still make the configured embargo too short.
- Parameter neighborhoods preserve `reward_risk`, numeric type, positivity, and
  a 25-point cap, but do not encode every possible cross-parameter relation.
  Invalid points may be skipped by the engine rather than replaced from a full
  audited constraint graph.
- Moving-block Monte Carlo drives terminal-return and drawdown distributions.
  Trade resampling currently drives losing-streak evidence; it does not produce
  a second independent terminal-return/drawdown distribution.
- Full normalized trade rows are persisted for finalist OOS evidence. The many
  transient IS/OOS tuning attempts retain aggregate metrics and attempt logs,
  not every full-resolution trade, to control database size.
- Re-analysis can recompute from archived equity/trades, but it cannot honestly
  recreate missing folds, code, market data, or regime tags for arbitrary
  legacy rows.
- Effective trials use an average-correlation shortcut. One scalar cannot fully
  represent clustered families of variants, nonlinear dependence, or changes
  in correlation through time. The raw count remains visible for that reason.
- The robustness engine is strong for a single strategy result, not a shared-
  cash portfolio or broker/exchange simulator.

These are not reasons to discard the tool. They define the boundary between a
credible research laboratory and a production trading/risk platform.

## Known limitations and residual risks

### Lockbox governance still matters

The code now removes a six-calendar-month global lockbox before research and
evaluates it last. That closes direct pipeline leakage, but software cannot stop
an operator from repeatedly inspecting lockbox outcomes and then launching new
ideas inspired by them. Doing so turns the lockbox into another validation set.

For a serious campaign, pin `GLOBAL_LOCKBOX_START`, define a reveal date and a
maximum number of finalists in advance, never paste lockbox results back into
Gemini, and retire or roll the lockbox after the campaign. Forward testing on
genuinely future observations remains the cleanest next test. The default
rolling-six-month boundary is convenient and deterministic per dataset, but it
is not immutable across later downloads unless the start date is pinned.

### Historical universe bias

Testing today's symbols through old history can introduce survivorship bias.
Delisted stocks, discontinued futures contracts, failed exchanges, and changing
index membership may be absent.

### Data-provider limitations

Free market data may contain adjusted-price decisions, missing bars, stale
volume, corporate-action artifacts, timezone differences, and continuous-
futures roll assumptions. These can materially change results.

### Bar-based execution

OHLC bars do not reveal the exact intrabar path. When both a stop and target are
reachable in one bar, this system deliberately books the stop first. That is
conservative, but it is still an assumption rather than knowledge of the true
tick path. Real queue position, partial fills, rejected orders, auctions, halts,
and limit-up/limit-down behavior are not fully represented.

The one-bar lag stress is deterministic and bar-based. One “bar” means one day
on daily data and one hour on hourly data; it is not a wall-clock latency model.
It does not simulate broker outages, venue routing, acknowledgements, or an
order arriving partway through a candle.

### Binary 200-day mood limitations

The mood rule is intentionally understandable, not comprehensive. The 200-day
average is lagging and can whipsaw around sideways prices. An exit-based label
describes the mood at trade closure; a long trade can begin in Bull conditions
and close in Bear conditions and is counted in Bear. Aggregate P&L can also be
dominated by one unusually large trade.

The first 200 completed daily observations are `Unknown`, so short histories
cannot satisfy the rule. Assets that never cross the line during OOS also fail
because there is no evidence for the missing mood. This is conservative and can
reject valid regime-specific strategies. A future version could supplement the
binary tag with entry mood, volatility, trend strength, liquidity, and crisis
labels, but those should be new evidence—not a reason to weaken the current
rule silently.

### Simplified market impact and capacity

The capacity estimate uses historical dollar volume, not an order book. It does
not model spread widening caused by the strategy, nonlinear impact, borrow fees,
short availability, funding rates, futures margin changes, or liquidation.

### Portfolio interactions

Batch averages are not a deployable portfolio simulation. They do not fully
model simultaneous positions, cross-asset correlations during crises, shared
cash, portfolio leverage, concentration, or correlated gap risk.

### Statistical assumptions

PSR, DSR, PBO, VaR, CVaR, and bootstrap results depend on sample size and model
assumptions. Few trades and short histories can make estimates unstable even
when formulas return finite numbers.

### Regime change

No historical technique can guarantee survival under a genuinely new market
structure, regulation, fee schedule, participant mix, volatility regime, or
technology failure.

### Security boundary

The bounded-template path is preferable. Generated code requires maintained OS-
level isolation. Sandbox dependencies and host configuration must be kept
current, and the included escape tests should run after security-related
upgrades.

## Practical readiness levels

| Use | Current readiness |
|---|---|
| Learning financial research concepts | Ready |
| Scanning and structuring public ideas | Ready |
| Rejecting obviously weak historical strategies | Ready |
| Comparing candidates with an audit trail | Ready |
| Producing a forward-test shortlist | Ready, with human review |
| Automated forward paper campaigns | Removed 2026-10-24 (recoverable from git) |
| Unattended real-money execution | Not ready |
| Large-capital deployment | Not ready |
| Claiming statistically proven future profit | Impossible from backtests alone |

## Highest-value future improvements

1. Add a lockbox campaign registry that enforces a scheduled reveal date,
   finalist budget, and automatic retirement instead of relying on operator
   discipline after results are displayed.
2. Add quote/NBBO and deeper-liquidity evidence for finalists without changing
   frozen strategies.
3. Use point-in-time universes including delisted instruments and historical
   index membership.
4. Add broker-specific tick/quote replay for finalists.
5. Add portfolio-level shared-cash, correlation, leverage, and stress analysis.
6. Add futures roll, margin, funding, borrow, and liquidation models by asset
   class.
7. Compare the average-correlation effective-trial estimate with clustered or
   eigenvalue-based sensitivity estimates on large candidate families.
8. Extend the existing mandatory Bull/Bear exit-mood coverage test with entry mood,
   high/low volatility, sideways, inflationary, liquidity, and crisis labels.
9. Once forward testing returns, compare its fills with modeled fills and
   recalibrate cost assumptions without retuning strategy logic.
10. Establish a promotion workflow: research → shadow → paper → tiny capital →
    scaled capital, with explicit human approval at every transition.

## Commands and auxiliary capabilities

| Command | What it actually does |
|---|---|
| `bot.py research` | Previews theme-derived specs in a temporary directory; does not archive them |
| `bot.py scan` | Fetches and stores the latest source corpus without building strategies |
| `bot.py source-research` | Previews specs extracted from the latest scanned documents |
| `bot.py cycle` | Runs a one-shot research/build/store/export/select workflow |
| `bot.py learn` | Scans sources, extracts specs, evaluates them, persists results, and ranks survivors |
| `bot.py loop` | Repeats the learn workflow, with heartbeat, cache, wake, and graceful-stop support |
| `bot.py build` | Evaluates existing handoff JSON files without rescanning sources |
| `bot.py select` | Reads SQLite and prints only rows passing every mandatory selection rule |
| `bot.py doctor` | Checks dependencies, files, keys, providers, and optional online services |
| `bot.py robustness` | Recomputes deterministic evidence only when archived trades/equity are sufficient |
| `bot.py wake` | Tells a sleeping loop to start the next cycle early |
| `bot.py terminate` | Requests a graceful stop after the current cycle is safely stored |

Common data flags have important semantics. Omitting `--symbols` lets the
strategy specification and code-owned asset class choose the batch; providing
it pins every strategy to that list. `--assets-per-strategy` only caps a
class-wide batch (0 = no cap); see Cross-asset batches for how a batch is chosen. Omitting `--period` and `--interval` lets holding
period and strategy timeframe route the lookback/granularity; explicit flags
override that routing. `--offline` permits cached/synthetic test data and marks
its provenance; an online data failure otherwise fails the attempted batch.
`--global-lockbox-months` controls the rolling fallback; the preferred research
setup is a fixed `--global-lockbox-start YYYY-MM-DD` chosen before any trials.

The dashboard is read-only. It monitors database state and backend heartbeats;
it does not control capital or mutate strategy results. The wake/terminate
commands communicate through durable runtime state rather than through a
browser-side trading API.

The `mlbot/` directory is a second, supervised-machine-learning experiment with
causal features, triple-barrier labels, purged walk-forward training, threshold
selection, futures contract metadata, and its own next-bar/cost/risk engine. It
is not called by `bot.py`, does not participate in the article-builder gates,
does not receive the new Bull/Bear database rule, and does not appear in the
main robustness dashboard. Its results must therefore be assessed separately.

## Command reference

```bash
# Environment and online-provider checks
python bot.py doctor --online

# Safe bounded-template research with advisory robustness
python bot.py learn --robustness-mode shadow --mc-paths 10000 \
  --global-lockbox-start 2026-01-01

# Continuous isolated codegen research
python bot.py loop --use-codegen --robustness-mode shadow --mc-paths 10000 \
  --global-lockbox-start 2026-01-01

# Turn the new verdict into an approval requirement
python bot.py loop --use-codegen --robustness-mode enforce --mc-paths 10000

# Recalculate stored Monte Carlo/confidence evidence for a compatible finalist
python bot.py robustness --run-id 123 --mc-paths 10000

# Print the current shortlist
python bot.py select --limit 20

# Verify Python and dashboard behavior
pytest -q
cd dashboard && npm run lint && npm run build
```

## Final conclusion

The system is now a credible and useful **research laboratory**. Its strongest
feature is not that it finds attractive backtests; it is that it makes weak,
unstable, cost-sensitive, statistically doubtful, and poorly generalized
backtests harder to mistake for deployable strategies.

That is meaningful robustness. It is not certainty. The correct next milestone
is a substantial, data-quality-controlled forward-test record compared against
broker-specific shadow evidence—not immediate real-money automation.

Research software only; not financial advice.
