// Read-only access to the Python runtime's SQLite store.
import fs from "node:fs";
import path from "node:path";
import type BetterSqlite3 from "better-sqlite3";
import { GATE } from "./config";
import type {
  AssetPerformance,
  BuilderIteration,
  FailuresPayload,
  FetchFailuresPayload,
  FetchFailure,
  GateStep,
  Overview,
  RuntimeStatus,
  StrategyFailure,
  TelemetryRollup,
  Termination,
  StrategySummary,
} from "./types";

const STALE_AFTER_SECONDS = 90;

// A market-beating strategy cleared the viability gate (advanced past Cycle 1)
// AND the OOS alpha gate: positive OOS return, Sharpe >= floor, the risk filters
// (drawdown, trade floor, IS→OOS decay, positive expectancy), underlying
// outperformance, and at least one OOS exit in both Bull and Bear market moods.
// Mood profitability is reported evidence, not a hard gate. This is
// derived from the run's METRICS, not from the persisted `passed_alpha_gate`
// flag: that flag is written 0 by the template and per-asset code paths (and
// for every historical row predating it), so keying this off it silently
// collapsed the set to zero — even a strategy that reached Cycle 3 (only
// reachable by passing the alpha gate) is stored with passed_alpha_gate = 0.
// beats_market, by contrast, is persisted correctly, so recomputing the gate
// from columns still requires it. This is the row-level mirror of marketBeaterSql:
// the alpha-gate risk filters here must stay in lockstep with alphaGateSql.
function isMarketBeater(r: any): boolean {
  const base = !!r.passes_filters
    && Math.max(1, int(r.cycle_number || 1)) >= 2
    && num(r.oos_return_pct) > 0
    && num(r.oos_sharpe) >= GATE.minOosSharpe
    && num(r.oos_max_drawdown_pct) > -25
    && totalTrades(r) >= GATE.minOosTrades
    && num(r.degradation) < GATE.maxDegradation
    && num(r.oos_expectancy_pct) > 0
    && !!r.beats_market
    && int(r.oos_bull_trades) > 0
    && int(r.oos_bear_trades) > 0;
  return base
    && r.global_lockbox_status === "complete"
    && r.global_lockbox_pass === 1
    && (r.robustness_mode !== "enforce" || r.robustness_pass === 1);
}

function dbPath(): string {
  return process.env.DASHBOARD_DB || path.resolve(process.cwd(), "..", "results.db");
}

/** Absolute path to the SQLite store; used by the SSE stream to watch for writes. */
export function databaseFilePath(): string {
  return dbPath();
}

export function hasLiveDb(): boolean {
  try {
    const p = dbPath();
    return fs.existsSync(p) && fs.statSync(p).size > 0;
  } catch {
    return false;
  }
}

let cachedPath = "";
let cachedDb: BetterSqlite3.Database | null = null;
function open(): BetterSqlite3.Database | null {
  if (!hasLiveDb()) return null;
  try {
    const p = dbPath();
    if (cachedDb && cachedPath === p) return cachedDb;
    const Database = require("better-sqlite3") as typeof BetterSqlite3;
    cachedDb = new Database(p, { readonly: true, fileMustExist: true });
    cachedDb.pragma("busy_timeout = 4000");
    cachedPath = p;
    return cachedDb;
  } catch {
    cachedDb = null;
    cachedPath = "";
    return null;
  }
}

function tableExists(db: BetterSqlite3.Database, table: string): boolean {
  const row = db
    .prepare("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?")
    .get(table);
  return !!row;
}

function columnExists(db: BetterSqlite3.Database, table: string, column: string): boolean {
  if (!tableExists(db, table)) return false;
  return (db.prepare(`PRAGMA table_info(${table})`).all() as any[])
    .some((row) => row.name === column);
}

// OOS trades the floor judges: a batch's TOTAL. runs.oos_trades is the per-asset
// average; rows written before oos_total_trades existed fall back to
// average x batch size.
function totalTradesSql(db: BetterSqlite3.Database): string {
  const batch = columnExists(db, "runs", "batch_size") ? "MAX(COALESCE(batch_size, 1), 1)" : "1";
  return columnExists(db, "runs", "oos_total_trades")
    ? `COALESCE(oos_total_trades, oos_trades * ${batch})`
    : `oos_trades * ${batch}`;
}

function totalTrades(r: any): number {
  if (r.oos_total_trades !== null && r.oos_total_trades !== undefined) return int(r.oos_total_trades);
  return int(r.oos_trades) * Math.max(1, int(r.batch_size || 1));
}

// SQL for the Alpha Gate (Gate 2): the middle confirmation between the viability
// gate and the final OOS-survivor set. It is the funnel's cumulative predicate
// through the "Beats its benchmark" step (funnel steps 1-9): clearing viability,
// a positive OOS return, the Sharpe floor, the risk filters (drawdown, trade
// count, IS→OOS decay, positive expectancy), benchmark outperformance, and
// coverage of both regimes — but NOT the terminal lockbox/robustness/passes_filters
// confirmation that promotes a strategy to a market beater. Predicates over
// missing columns (legacy DBs) fall back to always-pass so the gate never
// collapses to zero. Thresholds mirror the funnel exactly (same GATE constants),
// so the headline Alpha count equals funnel step 9.
function alphaGateSql(db: BetterSqlite3.Database): string {
  const guard = (col: string, pred: string) => (columnExists(db, "runs", col) ? pred : "1");
  const moods = columnExists(db, "runs", "oos_bull_trades")
    && columnExists(db, "runs", "oos_bear_trades")
    ? "oos_bull_trades > 0 AND oos_bear_trades > 0" : "1";
  return [
    guard("cycle_number", "cycle_number >= 2"),
    guard("oos_return_pct", "oos_return_pct > 0"),
    guard("oos_sharpe", `oos_sharpe >= ${GATE.minOosSharpe.toFixed(1)}`),
    guard("oos_max_drawdown_pct", "oos_max_drawdown_pct > -25"),
    guard("oos_trades", `${totalTradesSql(db)} >= ${GATE.minOosTrades}`),
    guard("degradation", `degradation < ${GATE.maxDegradation.toFixed(2)}`),
    guard("oos_expectancy_pct", "oos_expectancy_pct > 0"),
    moods,
    guard("beats_market", "beats_market = 1"),
  ].join(" AND ");
}

// SQL mirror of isMarketBeater(): the alpha gate PLUS the terminal lockbox +
// robustness + passes_filters confirmation, independent of the unreliable
// passed_alpha_gate flag column. Composed from alphaGateSql so the two can never
// drift: this is the funnel's FINAL cumulative row, and it stays a strict subset
// of the alpha gate. Monotonicity: viability >= alpha gate >= market beaters.
function marketBeaterSql(db: BetterSqlite3.Database): string {
  const robustness = columnExists(db, "runs", "robustness_mode")
    ? " AND (robustness_mode != 'enforce' OR robustness_pass = 1)" : "";
  const lockbox = columnExists(db, "runs", "global_lockbox_status")
    ? " AND global_lockbox_status = 'complete' AND global_lockbox_pass = 1"
    : " AND 0 = 1";
  const filters = columnExists(db, "runs", "passes_filters")
    ? " AND passes_filters = 1" : "";
  return `${alphaGateSql(db)}${lockbox}${robustness}${filters}`;
}

// Ordered gate ladder mirroring rejectionDecision(): each strategy must clear
// every earlier gate before it reaches the next. Predicates over missing columns
// (legacy DBs) fall back to always-pass so the funnel never collapses to zero.
// Step 9 ("Beats its benchmark") reconciles with the headline "Beat the
// benchmark" Alpha count (alphaGateSql shares these predicates and thresholds),
// and the final gate folds in lockbox/robustness/passes_filters so its count
// reconciles with the headline market-beating total (marketBeaterSql).
// The finalist robustness analysis (robustness.gate_verdict) records its checks
// inside runs.robustness_json rather than as columns, so they cannot join the
// cumulative SQL ladder. They are surfaced as `source: "analysis"` steps whose
// count is "how many analyzed finalists passed THIS check" — a per-check
// breakdown, not a running survivor total, because gate_verdict requires all of
// them at once and the useful question is which one is doing the killing.
// Keyed by the exact check name robustness.gate_verdict emits.
const ROBUSTNESS_CHECK_COPY: Record<string, { desc: string; what: string; threshold: string }> = {
  walk_forward: {
    desc: "Walk-forward folds",
    what: "The strategy is re-tested on a series of rolling out-of-sample windows instead of one single split, so a result that only worked in one stretch of history is exposed. A majority of the folds must make money and the typical fold must be profitable.",
    threshold: "more than half of folds positive AND median fold return > 0.00%",
  },
  parameter_stability: {
    desc: "Parameter neighborhood",
    what: "Every numeric parameter is nudged ±10–20% and the backtest re-run at each nearby point. A strategy that only works at one exact setting is a curve-fit, not an edge; the surrounding region has to work too.",
    threshold: "≥ 70% of neighbors profitable AND median neighbor Sharpe ≥ 0.50 AND worst neighbor drawdown > −25.00%",
  },
  cost_2x: {
    desc: "Double trading costs",
    what: "The same trades are replayed with commission and slippage doubled. This is the margin-of-safety test: an edge that only survives at modelled costs will not survive a real broker.",
    threshold: "return > 0.00% AND expectancy > 0.00% at 2× commission and slippage",
  },
  execution_delay: {
    desc: "One-bar execution delay",
    what: "Every entry and exit is pushed one bar later than the signal. It measures how much of the result depends on filling instantly at the signal price — the most common way a backtest flatters itself.",
    threshold: "return > 0.00% AND expectancy > 0.00% with a 1-bar delay",
  },
  monte_carlo_loss: {
    desc: "Monte Carlo loss probability",
    what: "The daily return series is resampled in blocks into thousands of alternate histories. This asks how often the strategy would have finished below its starting equity if the same returns had arrived in a different order.",
    threshold: "≤ 30.00% of simulated paths end negative",
  },
  monte_carlo_drawdown: {
    desc: "Monte Carlo 25% drawdown risk",
    what: "Across those same resampled paths, how often a −25% peak-to-trough loss shows up. It measures the drawdown the strategy could plausibly have had, not just the one it happened to have.",
    threshold: "≤ 5.00% of simulated paths breach −25.00% drawdown",
  },
  monte_carlo_ruin: {
    desc: "Monte Carlo 50% ruin risk",
    what: "The tail-risk version of the same test: how often an alternate ordering of the returns halves the account. This is the check that separates a volatile strategy from an account-destroying one.",
    threshold: "≤ 1.00% of simulated paths breach −50.00% drawdown",
  },
  psr: {
    desc: "Probabilistic Sharpe ratio",
    what: "The confidence that the true Sharpe is above zero once the sample length and the return distribution's skew and fat tails are accounted for. A high Sharpe measured over very few trades scores badly here, as it should.",
    threshold: "PSR ≥ 95.00%",
  },
  dsr: {
    desc: "Deflated Sharpe ratio",
    what: "PSR after deflating for how many strategy variants were tried to find this one. Testing enough variants guarantees a good-looking Sharpe by luck alone; this discounts the result by the number of effectively independent trials.",
    threshold: "DSR ≥ 95.00%",
  },
  pbo: {
    desc: "Probability of backtest overfitting",
    what: "A combinatorially symmetric cross-validation estimate of how likely it is that this configuration was picked because it fit the in-sample noise — i.e. the chance it ranks below median out-of-sample.",
    threshold: "PBO ≤ 20.00%",
  },
  primary_benchmark: {
    desc: "Excess return over benchmark",
    what: "The finalist's measured return minus the return of simply holding the same assets over the identical window. Positive excess return is the whole point of trading the rules instead of buying the asset.",
    threshold: "excess return > 0.00%",
  },
  bull_and_bear_covered: {
    desc: "Bull and bear coverage",
    what: "The out-of-sample window must have actually exercised the strategy in both a rising and a falling market. Per-regime profit is reported as evidence but is not required — coverage is, so the result is not a single-regime artifact.",
    threshold: "≥ 1 OOS exit in a Bull regime AND ≥ 1 in a Bear regime",
  },
  holdout: {
    desc: "Holdout confirmation",
    what: "The final slice of history, scored exactly once with the parameters frozen. Nothing from this window can feed back into tuning, so it is the first genuinely clean read on the finished strategy.",
    threshold: "≥ 1 trade AND return > 0.00% AND drawdown > −25.00%",
  },
  global_lockbox: {
    desc: "Global lockbox confirmation",
    what: "A separate date range that no builder, tuner, or selection step has ever touched, opened once at the very end with frozen code and parameters. It is the last independent evidence that the strategy generalizes.",
    threshold: "≥ 1 trade AND return > 0.00% AND drawdown > −25.00%",
  },
};

const ROBUSTNESS_CHECK_ORDER = Object.keys(ROBUSTNESS_CHECK_COPY);

/**
 * Per-check pass counts from the stored finalist robustness analyses. Returns
 * the checks in gate_verdict order along with how many analyzed finalists the
 * counts are drawn from, so the UI can state the denominator honestly.
 */
function robustnessCheckCounts(db: BetterSqlite3.Database): { steps: Array<{ name: string; passed: number }>; analyzed: number } {
  if (!columnExists(db, "runs", "robustness_json")) return { steps: [], analyzed: 0 };
  const rows = db.prepare(
    `WITH latest AS (
       SELECT * FROM runs WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
     )
     SELECT robustness_json FROM latest
     WHERE robustness_json IS NOT NULL AND robustness_json != ''`
  ).all() as any[];
  const tally = new Map<string, number>();
  const seen = new Set<string>();
  let analyzed = 0;
  for (const row of rows) {
    const checks = (jsonObject(row.robustness_json) as any)?.verdict?.checks;
    if (!Array.isArray(checks) || !checks.length) continue;
    analyzed += 1;
    for (const check of checks) {
      const name = String(check?.name ?? "");
      if (!name) continue;
      seen.add(name);
      if (check?.passed === true) tally.set(name, (tally.get(name) ?? 0) + 1);
    }
  }
  // Known checks first, in the order gate_verdict adds them; anything new the
  // Python side starts emitting still shows up rather than silently vanishing.
  const names = [
    ...ROBUSTNESS_CHECK_ORDER.filter((name) => seen.has(name)),
    ...[...seen].filter((name) => !ROBUSTNESS_CHECK_ORDER.includes(name)).sort(),
  ];
  return { steps: names.map((name) => ({ name, passed: tally.get(name) ?? 0 })), analyzed };
}

function gateFunnelCounts(db: BetterSqlite3.Database): GateStep[] {
  if (!tableExists(db, "runs")) return [];
  const has = (col: string) => columnExists(db, "runs", col);
  const guard = (col: string, pred: string) => (has(col) ? pred : "1");
  const s = GATE.minOosSharpe.toFixed(2);
  const t = String(GATE.minOosTrades);
  const d = GATE.maxDegradation.toFixed(2);
  // { desc, what, threshold, gate, predicate } in strict pipeline order. `desc`
  // stays terse for the row header; `what` is the plain-language explanation the
  // disclosure shows so a reader knows exactly what each gate tests.
  const ladder: Array<{ desc: string; what: string; threshold: string; gate: 1 | 2 | 3; pred: string }> = [
    {
      desc: "Produced a working strategy and reached the optimization cycles",
      what: "The viability gate. A research article's specification has to compile into a strategy that actually runs, produce a scored baseline backtest, and survive Cycle 1 of the 4-builder × 3-cycle loop. Anything that fails to build, throws inside the sandbox, trades zero times, or is early-stopped by the architect/debugger never reaches Cycle 2 and dies here.",
      threshold: "cycle_number ≥ 2 (of 3 cycles / 12 builder iterations)",
      gate: 1,
      pred: guard("cycle_number", "cycle_number >= 2"),
    },
    {
      desc: "Positive out-of-sample return",
      what: "The first out-of-sample test. Total return is measured on the OOS window — data the builders were never allowed to optimize against — after commission and slippage. A strategy that only made money on the data it was fitted to stops here.",
      threshold: "oos_return_pct > 0.00%",
      gate: 2,
      pred: guard("oos_return_pct", "oos_return_pct > 0"),
    },
    {
      desc: `Out-of-sample Sharpe ≥ ${s}`,
      what: "Risk-adjusted quality, not raw profit: annualized return divided by the volatility taken to get it. This rejects strategies that made money only by accepting wild swings.",
      threshold: `oos_sharpe ≥ ${s}`,
      gate: 2,
      pred: guard("oos_sharpe", `oos_sharpe >= ${s}`),
    },
    {
      desc: "Maximum drawdown better than −25%",
      what: "The worst peak-to-trough equity loss inside the OOS window. It caps how much pain the strategy inflicted on the way to its return — a survivability floor, independent of the final number.",
      threshold: "oos_max_drawdown_pct > −25.00%",
      gate: 2,
      pred: guard("oos_max_drawdown_pct", "oos_max_drawdown_pct > -25"),
    },
    {
      desc: `At least ${t} out-of-sample trades`,
      what: "Sample size. Three lucky trades can produce any Sharpe you like; this is the floor at which the other statistics start meaning something. Strategies with a strong Sharpe but too few trades are held here rather than promoted.",
      threshold: `total OOS trades across the batch ≥ ${t}`,
      gate: 2,
      pred: guard("oos_trades", `${totalTradesSql(db)} >= ${t}`),
    },
    {
      desc: `In-sample → out-of-sample decay < ${d}`,
      what: "The overfitting tell: how much Sharpe was lost moving from the data the strategy was tuned on to data it had never seen. A large gap means the builders fitted noise, so a strategy can fail here even with a good OOS result.",
      threshold: `is_sharpe − oos_sharpe < ${d}`,
      gate: 2,
      pred: guard("degradation", `degradation < ${d}`),
    },
    {
      desc: "Positive per-trade expectancy",
      what: "The average result of a completed trade once winners and losers are combined. It is the check win rate cannot fake — a strategy can win 80% of the time and still fail here if the 20% of losses are large enough.",
      threshold: "oos_expectancy_pct > 0.00%",
      gate: 2,
      pred: guard("oos_expectancy_pct", "oos_expectancy_pct > 0"),
    },
    {
      desc: "Traded in both bull and bear regimes",
      what: "Regime coverage. Every OOS exit is labelled Bull or Bear by where price sat against its 200-period market average, and the window must have exercised the strategy in both. Per-regime profit is reported as evidence but is deliberately not required — coverage is, so a result is not a single-regime artifact.",
      threshold: "oos_bull_trades > 0 AND oos_bear_trades > 0",
      gate: 2,
      pred: has("oos_bull_trades") && has("oos_bear_trades") ? "oos_bull_trades > 0 AND oos_bear_trades > 0" : "1",
    },
    {
      desc: "Beat its benchmark",
      what: "The strategy is compared against simply buying and holding the same assets over the identical window. It passes by making more money OR by delivering a better Sharpe than buy-and-hold, so a lower-risk strategy is not auto-failed against a raging bull market it cannot out-return outright.",
      threshold: "oos_return > benchmark return OR oos_sharpe > benchmark Sharpe",
      gate: 2,
      pred: guard("beats_market", "beats_market = 1"),
    },
    {
      desc: "Final holdout confirmation",
      what: "The last slice of the strategy's own history, deliberately withheld from every builder, tuner, and selection step and scored exactly once with the parameters frozen. Nothing measured here can feed back into tuning — that is what makes it evidence rather than another optimization target.",
      threshold: "holdout_trades ≥ 1 AND holdout return > 0.00% AND holdout drawdown > −25.00%",
      gate: 3,
      pred: has("holdout_trades") && has("holdout_return_pct") && has("holdout_max_drawdown_pct")
        ? "holdout_trades > 0 AND holdout_return_pct > 0 AND holdout_max_drawdown_pct > -25"
        : "1",
    },
    {
      desc: "Global lockbox pass",
      what: "A separate date range stored outside the research splits that no part of the system has ever read — not the builders, not the walk-forward folds, not the holdout. It is opened once, at the very end, against frozen code and parameters, and is the final independent proof the strategy generalizes. A run whose lockbox was never opened is 'not evaluated', not a pass.",
      threshold: "global_lockbox_status = 'complete' AND global_lockbox_pass = 1 (≥ 1 trade, return > 0.00%, drawdown > −25.00%)",
      gate: 3,
      pred: has("global_lockbox_status") ? "global_lockbox_status = 'complete' AND global_lockbox_pass = 1" : "1",
    },
    {
      desc: "Recorded as an accepted survivor",
      what: "The terminal bookkeeping step: the run is flagged as passing every acceptance filter, and — when the robustness gate is set to enforce rather than shadow — its full robustness verdict must have passed too. Strategies counted here are the ones promoted to the market-beater list.",
      threshold: "passes_filters = 1 AND (robustness_mode ≠ 'enforce' OR robustness_pass = 1)",
      gate: 3,
      pred: `${guard("robustness_mode", "(robustness_mode != 'enforce' OR robustness_pass = 1)")} AND ${guard("passes_filters", "passes_filters = 1")}`,
    },
  ];
  // Cumulative AND: step i's count requires clearing predicates 0..i.
  const cumulative: string[] = [];
  const selects = ladder.map((step, i) => {
    cumulative.push(step.pred);
    return `COALESCE(SUM(CASE WHEN ${cumulative.join(" AND ")} THEN 1 ELSE 0 END), 0) AS g${i}`;
  });
  const row = db.prepare(
    `WITH latest AS (
       SELECT * FROM runs WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
     )
     SELECT ${selects.join(", ")} FROM latest`
  ).get() as any;
  const steps: GateStep[] = ladder.map((step, i) => ({
    n: i + 1,
    desc: step.desc,
    passed: int(row[`g${i}`]),
    gate: step.gate,
    what: step.what,
    threshold: step.threshold,
    source: "column",
  }));

  // Robustness analysis checks, appended to Gate 3 as a diagnostic breakdown.
  const { steps: robustnessSteps, analyzed } = robustnessCheckCounts(db);
  const denominator = analyzed
    ? ` Measured on the ${analyzed} finalist${analyzed === 1 ? "" : "s"} that reached the robustness analysis.`
    : "";
  for (const check of robustnessSteps) {
    const copy = ROBUSTNESS_CHECK_COPY[check.name] ?? {
      desc: check.name.replaceAll("_", " "),
      what: "A finalist robustness check recorded by the analysis stage.",
      threshold: "see the robustness analysis",
    };
    steps.push({
      n: steps.length + 1,
      desc: copy.desc,
      passed: check.passed,
      gate: 3,
      what: `${copy.what}${denominator}`,
      threshold: copy.threshold,
      source: "analysis",
    });
  }
  return steps;
}

function mapStrategy(r: any): StrategySummary {
  const params = jsonObject(r.params_json);
  const spec = jsonObject(r.spec_json);
  const storedBatch = jsonArray(r.asset_batch_json);
  const assetBatch = storedBatch.length ? storedBatch : [String(r.symbol ?? "?")];
  const holdingPeriodSource = spec.holding_period_source === "source" ? "source"
    : spec.holding_period_source === "signal" || spec.holding_period_source === "default"
      ? "signal" : "";
  const marketBeater = isMarketBeater(r);
  const summary: StrategySummary = {
    id: String(r.id),
    strategyId: r.strategy_id ?? null,
    name: r.name ?? "(unnamed)",
    family: r.family ?? "unknown",
    template: r.template ?? "unknown",
    symbol: r.symbol ?? "?",
    assetClass: r.asset_class ?? "unknown",
    assetBatch,
    batchSize: Math.max(1, int(r.batch_size || assetBatch.length)),
    dataProvider: r.data_provider ?? "unknown",
    timeframe: r.timeframe ?? "",
    holdingPeriodDays: holdingPeriodSource === "source"
      ? optionalNum(spec.holding_period_days) : null,
    holdingPeriodSource,
    lookbackDays: optionalInt(spec.lookback_days),
    backtestStart: r.backtest_start ?? "",
    backtestEnd: r.backtest_end ?? "",
    ts: r.ts ?? "",
    sourceUrl: r.source_url ?? "",
    sourceTitle: r.source_title ?? "",
    decision: r.decision === "keep" ? "keep" : "discard",
    passesFilters: marketBeater,
    isSharpe: num(r.is_sharpe),
    oosSharpe: num(r.oos_sharpe),
    isReturnPct: num(r.is_return_pct),
    isTrades: int(r.is_trades),
    oosReturnPct: num(r.oos_return_pct),
    oosMaxDrawdownPct: num(r.oos_max_drawdown_pct),
    oosWinRatePct: num(r.oos_win_rate_pct),
    oosTrades: int(r.oos_trades),
    oosTotalTrades: totalTrades(r),
    oosExpectancyPct: num(r.oos_expectancy_pct),
    holdoutSharpe: num(r.holdout_sharpe),
    holdoutReturnPct: num(r.holdout_return_pct),
    holdoutTrades: int(r.holdout_trades),
    purgeBars: int(r.purge_bars),
    globalLockboxStatus: r.global_lockbox_status ?? "not_evaluated",
    globalLockboxStart: r.global_lockbox_start ?? "",
    globalLockboxEnd: r.global_lockbox_end ?? "",
    globalLockboxPass: r.global_lockbox_pass === null || r.global_lockbox_pass === undefined ? null : !!r.global_lockbox_pass,
    globalLockboxSharpe: num(r.global_lockbox_sharpe),
    globalLockboxReturnPct: num(r.global_lockbox_return_pct),
    globalLockboxMaxDrawdownPct: num(r.global_lockbox_max_drawdown_pct),
    globalLockboxTrades: int(r.global_lockbox_trades),
    marketReturnPct: num(r.market_return),
    marketSharpe: num(r.market_sharpe),
    beatsMarket: !!r.beats_market,
    passedAlphaGate: r.passed_alpha_gate === undefined
      ? marketBeater
      : !!r.passed_alpha_gate,
    completedIterations: int(r.completed_iterations) > 0
      ? int(r.completed_iterations)
      : int(params.completed_iterations) > 0
        ? int(params.completed_iterations)
        : Math.max(1, int(r.cycle_number || 1)) * 4,
    cycleNumber: Math.max(1, int(r.cycle_number || 1)),
    earlyStopReason: r.early_stop_reason ?? "",
    degradation: num(r.degradation),
    score: num(r.score),
    bestAttemptOosSharpe: optionalNum(r.best_attempt_oos_sharpe ?? params.best_test_oos_sharpe),
    worstAttemptOosSharpe: optionalNum(r.worst_attempt_oos_sharpe ?? params.worst_test_oos_sharpe),
    bestAttemptIteration: optionalInt(r.best_attempt_iteration ?? params.best_test_iteration),
    worstAttemptIteration: optionalInt(r.worst_attempt_iteration ?? params.worst_test_iteration),
    analysisStatus: r.analysis_status ?? "not_evaluated",
    robustnessMode: r.robustness_mode ?? "shadow",
    robustnessPass: r.robustness_pass === null || r.robustness_pass === undefined ? null : !!r.robustness_pass,
    approvalStatus: r.approval_status ?? (marketBeater ? "approved" : "rejected"),
    primaryBenchmarkReturnPct: num(r.primary_benchmark_return ?? r.market_return),
    spyReturnPct: num(r.spy_return),
    oosSortino: num(r.oos_sortino), oosCagrPct: num(r.oos_cagr_pct),
    oosCalmar: num(r.oos_calmar), oosProfitFactor: num(r.oos_profit_factor),
    oosVar95Pct: num(r.oos_var_95_pct), oosCvar95Pct: num(r.oos_cvar_95_pct),
    oosUlcerIndex: num(r.oos_ulcer_index), psr: num(r.psr), dsr: num(r.dsr),
    pbo: optionalNum(r.pbo),
    oosBullTrades: int(r.oos_bull_trades), oosBearTrades: int(r.oos_bear_trades),
    oosUnknownMoodTrades: int(r.oos_unknown_mood_trades),
    oosBullPnl: num(r.oos_bull_pnl), oosBearPnl: num(r.oos_bear_pnl),
    oosBullReturnPct: num(r.oos_bull_return_pct), oosBearReturnPct: num(r.oos_bear_return_pct),
    oosBullBearProfitable: !!r.oos_bull_bear_profitable,
  };
  const rejection = summary.passesFilters ? null : rejectionDecision(summary);
  summary.rejectReason = rejection?.reason ?? null;
  summary.rejectionGate = rejection?.gate ?? null;
  summary.rejectionGateLabel = rejection?.label ?? null;
  return summary;
}

function rejectionDecision(s: StrategySummary): { gate: string; label: string; reason: string } {
  const early = s.earlyStopReason.toLowerCase();
  if (s.cycleNumber < 2)
    return { gate: "viability", label: "Viability gate", reason: "Did not pass the viability gate (never reached cycle 2)" };
  if (early.includes("failed walk-forward") || early.includes("failed walk forward"))
    return { gate: "walk_forward", label: "Walk-forward gate", reason: s.earlyStopReason };
  if (early.startsWith("final holdout failed"))
    return { gate: "holdout", label: "Final holdout gate", reason: s.earlyStopReason };
  if (early.startsWith("global lockbox failed"))
    return { gate: "global_lockbox", label: "Global lockbox", reason: s.earlyStopReason };
  if (early.includes("robustness"))
    return { gate: "robustness", label: "Robustness gate", reason: s.earlyStopReason };
  if (s.oosReturnPct <= 0)
    return { gate: "oos_return", label: "OOS return gate", reason: `OOS return ${s.oosReturnPct.toFixed(2)}% is not positive` };
  if (s.oosSharpe < GATE.minOosSharpe)
    return { gate: "oos_sharpe", label: "OOS Sharpe gate", reason: `OOS Sharpe ${s.oosSharpe.toFixed(2)} is below ${GATE.minOosSharpe.toFixed(1)}` };
  if (s.oosMaxDrawdownPct <= -25)
    return { gate: "oos_drawdown", label: "OOS drawdown gate", reason: `OOS drawdown ${s.oosMaxDrawdownPct.toFixed(2)}% must be better than -25.00%` };
  if (s.oosTotalTrades < GATE.minOosTrades)
    return { gate: "oos_trades", label: "OOS trade-count gate", reason: `${s.oosTotalTrades} OOS trades across the batch; at least ${GATE.minOosTrades} required` };
  if (s.degradation >= GATE.maxDegradation)
    return { gate: "degradation", label: "IS–OOS degradation gate", reason: `Sharpe degradation ${s.degradation.toFixed(2)} must stay below ${GATE.maxDegradation.toFixed(2)}` };
  if (s.oosExpectancyPct <= 0)
    return { gate: "expectancy", label: "OOS expectancy gate", reason: `OOS expectancy ${s.oosExpectancyPct.toFixed(2)}% is not positive` };
  if (s.oosBullTrades <= 0 || s.oosBearTrades <= 0)
    return { gate: "market_regime", label: "Market-regime coverage", reason: `OOS needs at least one Bull and one Bear exit; recorded ${s.oosBullTrades} Bull / ${s.oosBearTrades} Bear trades` };
  if (!s.beatsMarket)
    return { gate: "benchmark", label: "Buy-and-hold benchmark gate", reason: `Neither out-returned buy-and-hold of the same assets (${s.oosReturnPct.toFixed(2)}% vs ${s.marketReturnPct.toFixed(2)}%) nor beat its Sharpe` };
  if (s.globalLockboxStatus !== "complete")
    return { gate: "global_lockbox", label: "Global lockbox", reason: "Global lockbox not evaluated — rebuild required" };
  if (!s.globalLockboxPass)
    return { gate: "global_lockbox", label: "Global lockbox", reason: `Global lockbox failed (${s.globalLockboxReturnPct.toFixed(2)}% return, ${s.globalLockboxTrades} trades)` };
  if (s.robustnessMode === "enforce" && !s.robustnessPass)
    return { gate: "robustness", label: "Robustness gate", reason: "Robustness analysis did not meet the enforced acceptance checks" };
  if (!s.passesFilters)
    return { gate: "oos_filters", label: "OOS financial gate", reason: s.earlyStopReason || "Did not clear the recorded OOS/confirmation filters" };
  return { gate: "alpha", label: "Alpha gate", reason: "Did not pass the Alpha Gate" };
}

function classifyStrategyFailure(r: any): Pick<StrategyFailure, "category" | "categoryLabel" | "origin" | "explanation"> {
  const stage = String(r.stage ?? "").toLowerCase();
  const detail = `${r.status ?? ""} ${r.error ?? ""}`.toLowerCase();

  if (/syntaxerror|syntax error|invalid syntax|unexpected indent|unterminated string|was never closed|invalid decimal literal/.test(detail)) {
    return {
      category: "llm_syntax",
      categoryLabel: "LLM syntax error",
      origin: "Generated strategy code",
      explanation: "The generated Python could not be parsed or compiled, so no financial backtest result was produced.",
    };
  }
  if (stage === "proxy_triage" || /rejected by (?:the )?oos|candidate rejected|failed (?:the )?(?:alpha|financial|holdout|lockbox) gate|did not clear (?:the )?pre-holdout/.test(detail)) {
    return {
      category: "financial_gate",
      categoryLabel: "Financial gate rejection",
      origin: stage === "proxy_triage" ? "Pre-backtest viability proxy" : "Executed strategy / financial metrics",
      explanation: stage === "proxy_triage"
        ? "The bounded template proxy was untradeable, so it was stopped before spending LLM calls on a full build."
        : "The strategy executed, but its OOS or confirmation metrics did not meet an acceptance gate.",
    };
  }
  if (stage.includes("market_data") || stage.includes("benchmark")) {
    return {
      category: "data_source",
      categoryLabel: "Market-data error",
      origin: "Price history or benchmark provider",
      explanation: "The strategy could not be evaluated because required market or benchmark data was unavailable.",
    };
  }
  if (stage.includes("handoff") || stage.includes("validation")) {
    return {
      category: "input_validation",
      categoryLabel: "Specification validation error",
      origin: "Research handoff / strategy contract",
      explanation: "The extracted strategy specification failed validation before a trustworthy backtest could run.",
    };
  }
  return {
    category: "runtime",
    categoryLabel: "Build or runtime error",
    origin: stage ? `Pipeline stage: ${stage}` : "Strategy testing pipeline",
    explanation: "The build or evaluation stopped unexpectedly; this is an execution failure, not evidence that the strategy lost money.",
  };
}

export function liveStrategies(): StrategySummary[] {
  const db = open();
  if (!db || !tableExists(db, "runs")) return [];
  const marketBeater = marketBeaterSql(db);
  const rows = db.prepare(
     `SELECT * FROM runs
     WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
     ORDER BY (${marketBeater}) DESC, score DESC, ts DESC`
  ).all() as any[];
  return rows.map(mapStrategy);
}

/** Positive-OOS archive: result metadata and article links only, never code. */
export function liveProfitableStrategies(): StrategySummary[] {
  const db = open();
  if (!db || !tableExists(db, "runs")) return [];
  const rows = db.prepare(
    `SELECT * FROM runs
     WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
       AND oos_return_pct > 0
     ORDER BY oos_return_pct DESC, oos_sharpe DESC, ts DESC`
  ).all() as any[];
  return rows.map(mapStrategy);
}

export function liveStrategyDetail(id: string) {
  const db = open();
  if (!db || !tableExists(db, "runs")) return null;
  const run = (db.prepare("SELECT * FROM runs WHERE id = ?").get(id) as any)
    || (db.prepare("SELECT * FROM runs WHERE strategy_id = ? ORDER BY ts DESC LIMIT 1").get(id) as any);
  if (!run) return null;
  const params = jsonObject(run.params_json);
  return {
    ...mapStrategy(run),
    params,
    iterations: liveIterationsFor(run.strategy_id, run.symbol),
    assetResults: liveAssetResultsFor(int(run.id), run.strategy_id),
    robustness: liveRobustnessFor(int(run.id), run),
  };
}

function liveRobustnessFor(runId: number, run: any) {
  const db = open();
  const raw: any = jsonObject(run.robustness_json);
  if (!db) return { status: "not_evaluated", mode: "shadow", passed: null, checks: [], baseMetrics: {}, confidence: {}, monteCarlo: {}, stressTests: {}, walkForward: {}, parameterStability: {}, pbo: {}, equity: [], trades: [], returnBins: [], drawdownBins: [] };
  const equityRows = tableExists(db, "run_equity_points")
    ? db.prepare("SELECT * FROM run_equity_points WHERE run_id=? ORDER BY point").all(runId) as any[]
    : [];
  const normalizeSeries = (values: Array<number | null>): Array<number | null> => {
    const base = values.find((value) => value !== null && Number.isFinite(value) && value !== 0);
    if (base === undefined || base === null) return values.map(() => null);
    return values.map((value) => value === null || !Number.isFinite(value)
      ? null : ((value / base) - 1) * 100);
  };
  const rawEquity = equityRows.map((row) => num(row.equity));
  const strategyReturns = normalizeSeries(rawEquity) as number[];
  const benchmarkReturns = normalizeSeries(equityRows.map((row) => optionalNum(row.benchmark)));
  const spyReturns = normalizeSeries(equityRows.map((row) => optionalNum(row.spy)));
  let peak = Number.NEGATIVE_INFINITY;
  const equity = equityRows.map((row, index) => {
    peak = Math.max(peak, rawEquity[index]);
    const calculatedDrawdown = peak > 0 ? (rawEquity[index] / peak - 1) * 100 : 0;
    return {
      ts: row.ts ?? "",
      equity: strategyReturns[index],
      drawdownPct: calculatedDrawdown,
      benchmark: benchmarkReturns[index],
      spy: spyReturns[index],
    };
  });
  const trades = tableExists(db, "run_trades") ? (db.prepare("SELECT * FROM run_trades WHERE run_id=? ORDER BY trade_number").all(runId) as any[]).map((r) => ({ tradeNumber: int(r.trade_number), entryTs: r.entry_ts ?? "", exitTs: r.exit_ts ?? "", returnPct: num(r.return_pct), pnl: num(r.pnl), barsHeld: int(r.bars_held), reason: r.reason ?? "", marketMood: r.market_mood === "Bull" || r.market_mood === "Bear" ? r.market_mood : "Unknown" })) : [];
  const bins = tableExists(db, "monte_carlo_bins") ? db.prepare("SELECT * FROM monte_carlo_bins WHERE run_id=? ORDER BY distribution,bin_number").all(runId) as any[] : [];
  const mapBins = (kind: string) => bins.filter((r) => r.distribution === kind).map((r) => ({ left: num(r.left_value), right: num(r.right_value), count: int(r.count) }));
  return {
    status: run.analysis_status ?? "not_evaluated", mode: run.robustness_mode ?? "shadow",
    passed: run.robustness_pass === null || run.robustness_pass === undefined ? null : !!run.robustness_pass,
    checks: raw.verdict?.checks ?? [], baseMetrics: raw.base_metrics ?? {},
    confidence: raw.confidence ?? {}, monteCarlo: raw.monte_carlo ?? {},
    stressTests: raw.stress_tests ?? {}, walkForward: raw.walk_forward ?? {},
    parameterStability: raw.parameter_stability ?? {}, pbo: raw.pbo ?? {},
    equity, trades, returnBins: mapBins("return"), drawdownBins: mapBins("drawdown"),
  };
}

function liveAssetResultsFor(runId: number, strategyId: string | null): AssetPerformance[] {
  const db = open();
  if (!db) return [];
  let rows = tableExists(db, "run_asset_results")
    ? db.prepare("SELECT * FROM run_asset_results WHERE run_id = ? ORDER BY id").all(runId) as any[]
    : [];
  // Older databases stored one run per symbol. Preserve a useful breakdown for
  // those historical winners until they are rebuilt under the batch schema.
  if (!rows.length && strategyId && tableExists(db, "runs")) {
    rows = db.prepare(
      `SELECT *, '{}' AS optimized_params_json
       FROM runs
       WHERE strategy_id = ? AND id IN (
         SELECT MAX(id) FROM runs WHERE strategy_id = ? GROUP BY symbol
       ) AND symbol NOT LIKE '%, %'
       ORDER BY id`
    ).all(strategyId, strategyId) as any[];
  }
  return rows.map((r) => ({
    id: int(r.id),
    symbol: r.symbol ?? "?",
    assetClass: r.asset_class ?? "unknown",
    dataProvider: r.data_provider ?? "unknown",
    isSharpe: num(r.is_sharpe),
    isReturnPct: num(r.is_return_pct),
    isMaxDrawdownPct: num(r.is_max_drawdown_pct),
    isTrades: int(r.is_trades),
    oosSharpe: num(r.oos_sharpe),
    oosReturnPct: num(r.oos_return_pct),
    oosMaxDrawdownPct: num(r.oos_max_drawdown_pct),
    oosWinRatePct: num(r.oos_win_rate_pct),
    oosTrades: int(r.oos_trades),
    oosExpectancyPct: num(r.oos_expectancy_pct),
    holdoutSharpe: num(r.holdout_sharpe),
    holdoutReturnPct: num(r.holdout_return_pct),
    holdoutMaxDrawdownPct: num(r.holdout_max_drawdown_pct),
    holdoutWinRatePct: num(r.holdout_win_rate_pct),
    holdoutTrades: int(r.holdout_trades),
    holdoutExpectancyPct: num(r.holdout_expectancy_pct),
    purgeBars: int(r.purge_bars),
    globalLockboxStatus: r.global_lockbox_status ?? "not_evaluated",
    globalLockboxPass: r.global_lockbox_pass === null || r.global_lockbox_pass === undefined ? null : !!r.global_lockbox_pass,
    globalLockboxSharpe: num(r.global_lockbox_sharpe),
    globalLockboxReturnPct: num(r.global_lockbox_return_pct),
    globalLockboxMaxDrawdownPct: num(r.global_lockbox_max_drawdown_pct),
    globalLockboxTrades: int(r.global_lockbox_trades),
    marketReturnPct: num(r.market_return),
    beatsMarket: !!r.beats_market,
    optimizedParams: jsonObject(r.optimized_params_json),
    primaryBenchmarkReturnPct: num(r.primary_benchmark_return ?? r.market_return),
    spyReturnPct: num(r.spy_return), oosSortino: num(r.oos_sortino),
    oosCagrPct: num(r.oos_cagr_pct), oosCalmar: num(r.oos_calmar),
    oosProfitFactor: num(r.oos_profit_factor), oosVar95Pct: num(r.oos_var_95_pct),
    oosCvar95Pct: num(r.oos_cvar_95_pct), oosUlcerIndex: num(r.oos_ulcer_index),
    psr: num(r.psr), dsr: num(r.dsr),
    oosBullTrades: int(r.oos_bull_trades), oosBearTrades: int(r.oos_bear_trades),
    oosBullPnl: num(r.oos_bull_pnl), oosBearPnl: num(r.oos_bear_pnl),
    oosBullReturnPct: num(r.oos_bull_return_pct), oosBearReturnPct: num(r.oos_bear_return_pct),
    oosBullBearProfitable: !!r.oos_bull_bear_profitable,
  }));
}

export function liveIterationsFor(strategyId: string | null, symbol?: string): BuilderIteration[] {
  const db = open();
  if (!db || !strategyId || !tableExists(db, "builder_iterations")) return [];
  const rows = symbol
    ? db.prepare(
      "SELECT * FROM builder_iterations WHERE strategy_id = ? AND symbol = ? ORDER BY iteration, ts"
    ).all(strategyId, symbol) as any[]
    : db.prepare(
      "SELECT * FROM builder_iterations WHERE strategy_id = ? ORDER BY iteration, ts"
    ).all(strategyId) as any[];
  return rows.map((r, i) => ({
    id: int(r.id ?? i), strategyId: r.strategy_id ?? null,
    iteration: int(r.iteration), role: roleForIteration(int(r.iteration), r.hypothesis),
    hypothesis: r.hypothesis ?? "", isSharpe: nullableNum(r.is_sharpe),
    oosSharpe: nullableNum(r.oos_sharpe), isReturnPct: nullableNum(r.is_return_pct),
    oosReturnPct: nullableNum(r.oos_return_pct), oosTrades: nullableInt(r.oos_trades),
    marketReturnPct: nullableNum(r.market_return), beatsMarket: !!r.beats_market,
    cycleNumber: Math.max(1, int(r.cycle_number || 1)),
    gateName: r.gate_name ?? "", terminationReason: r.termination_reason ?? "",
    degradation: nullableNum(r.degradation), score: nullableNum(r.score),
    accepted: !!r.accepted, error: r.error || null, ts: r.ts ?? "",
  }));
}

export function liveOverview(): Overview {
  const db = open();
  const empty: Overview = {
    source: "none", generatedAt: new Date().toISOString(), strategiesEvaluated: 0,
    passedViabilityGate: 0,
    passedAlphaGate: 0,
    gateFunnel: [],
    passedGate: 0, rejectedGate: 0, rejectionRate: 0, bestOosSharpe: 0,
    bestOosReturnPct: 0, symbolsCovered: 0, builderIterations: 0,
    failedStrategies: 0, tokensSpent: 0,
    fullyProcessed: {
      minutes15: 0, minutes30: 0, hour1: 0, hours24: 0,
      week1: 0, month1: 0, year1: 0, ytd: 0,
    },
    gate: GATE, champion: null,
  };
  if (!db || !tableExists(db, "runs")) return empty;
  const marketBeater = marketBeaterSql(db);
  const alphaGate = alphaGateSql(db);
  const batchSizeExpr = columnExists(db, "runs", "batch_size") ? "batch_size" : "1";
  // Market-beater / best metrics count the same latest aggregate batch row per
  // strategy that the strategy lists render.
  const totals = db.prepare(
    `WITH latest AS (
       SELECT * FROM runs WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
     )
     SELECT (SELECT COUNT(DISTINCT strategy_id) FROM runs) AS strategiesTested,
            (SELECT COUNT(DISTINCT strategy_id) FROM runs WHERE cycle_number >= 2) AS passedViability,
            COUNT(*) AS latestStrategies,
            COALESCE(SUM(CASE WHEN ${alphaGate} THEN 1 ELSE 0 END),0) AS passedAlpha,
            COALESCE(SUM(CASE WHEN ${marketBeater} THEN 1 ELSE 0 END),0) AS passed,
            COALESCE(SUM(${batchSizeExpr}),0) AS symbols,
            COALESCE(MAX(CASE WHEN ${marketBeater} THEN oos_sharpe END),0) AS bestSharpe,
            COALESCE(MAX(CASE WHEN ${marketBeater} THEN oos_return_pct END),0) AS bestReturn
     FROM latest`
  ).get() as any;
  const iterations = tableExists(db, "builder_iterations")
    ? int((db.prepare("SELECT COUNT(*) AS n FROM builder_iterations").get() as any).n) : 0;
  const failures = tableExists(db, "strategy_failures")
    ? int((db.prepare("SELECT COUNT(*) AS n FROM strategy_failures").get() as any).n) : 0;
  const tokens = tableExists(db, "system_telemetry")
    ? int((db.prepare("SELECT COALESCE(SUM(total_tokens),0) AS n FROM system_telemetry").get() as any).n) : 0;
  const now = new Date();
  // Python persists UTC timestamps with a +00:00 suffix. Matching that format
  // keeps SQLite's indexed text comparisons chronological and avoids a costly
  // julianday() conversion on every row.
  const isoUtc = (date: Date) => date.toISOString().replace("Z", "+00:00");
  const ago = (milliseconds: number) => isoUtc(new Date(now.getTime() - milliseconds));
  const calendarMonthsAgo = (months: number) => {
    const targetYear = now.getUTCFullYear();
    const targetMonth = now.getUTCMonth() - months;
    const lastTargetDay = new Date(Date.UTC(targetYear, targetMonth + 1, 0)).getUTCDate();
    const target = new Date(Date.UTC(
      targetYear,
      targetMonth,
      Math.min(now.getUTCDate(), lastTargetDay),
      now.getUTCHours(),
      now.getUTCMinutes(),
      now.getUTCSeconds(),
      now.getUTCMilliseconds(),
    ));
    return isoUtc(target);
  };
  const ytd = isoUtc(new Date(Date.UTC(now.getUTCFullYear(), 0, 1)));
  // `built` is the runtime's successful terminal cache status: it includes
  // strategies rejected by a designed gate, while excluding infrastructure or
  // data failures marked `failed`. Fall back to logged runs for legacy DBs.
  const hasCompletionLedger = tableExists(db, "strategy_cache")
    && columnExists(db, "strategy_cache", "completed_ts");
  const processedTable = hasCompletionLedger ? "strategy_cache" : "runs";
  const processedTs = hasCompletionLedger ? "completed_ts" : "ts";
  const processedPredicate = hasCompletionLedger ? "status = 'built'" : "template = 'codegen'";
  const processedValue = hasCompletionLedger
    ? "1"
    : "COALESCE(NULLIF(strategy_id, ''), 'run:' || id)";
  const countExpression = (alias: string) => hasCompletionLedger
    ? `COALESCE(SUM(CASE WHEN ${processedTs} >= ? AND ${processedPredicate} THEN 1 ELSE 0 END), 0) AS ${alias}`
    : `COUNT(DISTINCT CASE WHEN ${processedTs} >= ? AND ${processedPredicate} THEN ${processedValue} END) AS ${alias}`;
  const processed = db.prepare(
    `SELECT
       ${countExpression("minutes15")},
       ${countExpression("minutes30")},
       ${countExpression("hour1")},
       ${countExpression("hours24")},
       ${countExpression("week1")},
       ${countExpression("month1")},
       ${countExpression("year1")},
       ${countExpression("ytd")}
     FROM ${processedTable}`
  ).get(
    ago(15 * 60_000),
    ago(30 * 60_000),
    ago(60 * 60_000),
    ago(24 * 60 * 60_000),
    ago(7 * 24 * 60 * 60_000),
    calendarMonthsAgo(1),
    calendarMonthsAgo(12),
    ytd,
  ) as any;
  const championRow = db.prepare(
    `SELECT * FROM runs
     WHERE id IN (SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)
       AND (${marketBeater})
     ORDER BY score DESC, ts DESC LIMIT 1`
  ).get() as any;
  // strategiesTested = distinct strategy_id over all runs; the latest CTE keeps
  // one aggregate batch row per strategy so passed/rejected reconcile exactly.
  const strategiesTested = int(totals.strategiesTested);
  const latestStrategies = int(totals.latestStrategies);
  const passed = int(totals.passed);
  const gateFunnel = gateFunnelCounts(db);
  return {
    source: "database", generatedAt: new Date().toISOString(), strategiesEvaluated: strategiesTested,
    passedViabilityGate: int(totals.passedViability),
    passedAlphaGate: int(totals.passedAlpha),
    gateFunnel,
    passedGate: passed, rejectedGate: Math.max(0, latestStrategies - passed),
    rejectionRate: latestStrategies ? (latestStrategies - passed) / latestStrategies : 0,
    bestOosSharpe: num(totals.bestSharpe), bestOosReturnPct: num(totals.bestReturn),
    symbolsCovered: int(totals.symbols), builderIterations: iterations,
    failedStrategies: failures, tokensSpent: tokens,
    fullyProcessed: {
      minutes15: int(processed.minutes15), minutes30: int(processed.minutes30),
      hour1: int(processed.hour1), hours24: int(processed.hours24),
      week1: int(processed.week1), month1: int(processed.month1),
      year1: int(processed.year1), ytd: int(processed.ytd),
    },
    gate: GATE,
    champion: championRow ? mapStrategy(championRow) : null,
  };
}

export function liveRuntimeStatus(): RuntimeStatus {
  const db = open();
  const generatedAt = new Date().toISOString();
  if (!db) return {
    source: "none", generatedAt, databaseAvailable: false, active: false,
    staleAfterSeconds: STALE_AFTER_SECONDS, processes: [], workflows: [],
    sources: { scanned: 0, inUse: 0, used: 0 },
    cache: { queued: 0, building: 0, completed: 0, entries: [], buildingEntries: [] },
    liveSnapshots: [],
    termination: emptyTermination(),
  };
  const now = Date.now();
  const rows = tableExists(db, "runtime_processes")
    ? db.prepare("SELECT * FROM runtime_processes ORDER BY heartbeat_ts DESC LIMIT 20").all() as any[]
    : [];
  const processes = rows.map((r) => {
    const heartbeatMs = Date.parse(r.heartbeat_ts || "");
    const active = r.status === "running" && Number.isFinite(heartbeatMs)
      && now - heartbeatMs <= STALE_AFTER_SECONDS * 1000;
    return {
      id: String(r.process_id), pid: int(r.pid), hostname: r.hostname ?? "",
      command: r.command ?? "unknown",
      workflowId: r.workflow_id ?? "", stage: r.stage ?? "unknown",
      detail: r.detail ?? "",
      status: active ? "running" : (r.status === "running" ? "stale" : (r.status ?? "stale")),
      active, startedAt: r.started_ts ?? "", heartbeatAt: r.heartbeat_ts ?? "",
    };
  });
  const activeProcessIds = new Set(processes.filter((p) => p.active).map((p) => p.id));
  const workflowRows = tableExists(db, "workflow_status")
    ? db.prepare("SELECT * FROM workflow_status ORDER BY updated_ts DESC LIMIT 20").all() as any[]
    : [];
  const workflows = workflowRows.map((r) => ({
    processId: String(r.process_id), workflowId: r.workflow_id ?? "?",
    stage: r.stage ?? "unknown", builderNumber: int(r.builder_number),
    detail: r.detail ?? "", status: r.status ?? "unknown",
    active: activeProcessIds.has(String(r.process_id)) && r.status === "running",
    startedAt: r.started_ts ?? "", updatedAt: r.updated_ts ?? "",
  }));
  const backendActive = processes.some((p) => p.active);
  const snapshotRows = tableExists(db, "workflow_live_snapshots")
    ? db.prepare("SELECT * FROM workflow_live_snapshots ORDER BY updated_ts DESC").all() as any[]
    : [];
  // Status is polled even when every inspector is collapsed, so keep this list
  // metadata-only. The code/chart/history payload is fetched lazily from the
  // workflow-specific API only after a user opens that lane.
  const liveSnapshots = snapshotRows.map((row) => mapWorkflowSnapshot(row, false));
  return {
    source: "database", generatedAt, databaseAvailable: true,
    active: backendActive, staleAfterSeconds: STALE_AFTER_SECONDS,
    processes: processes.filter((p, i) => p.active || i < 5),
    workflows: workflows.filter((w, i) => w.active || i < 4),
    sources: sourceCounts(db),
    cache: cacheCounts(db),
    liveSnapshots,
    termination: terminationStatus(db, backendActive),
  };
}

export function liveWorkflowSnapshot(workflowId: string) {
  const db = open();
  if (!db || !tableExists(db, "workflow_live_snapshots")) return null;
  const workflow = String(workflowId || "").toUpperCase();
  if (!/^[AB]$/.test(workflow)) return null;
  const row = db.prepare(
    "SELECT * FROM workflow_live_snapshots WHERE workflow_id=?"
  ).get(workflow) as any;
  return row ? mapWorkflowSnapshot(row, true) : null;
}

function mapWorkflowSnapshot(row: any, includeEvidence: boolean) {
  const payload: any = jsonObject(row.payload_json);
  if (!includeEvidence) {
    payload.latestCode = "";
    payload.winningCode = "";
    payload.history = [];
    payload.equity = {};
    payload.monteCarlo = {};
    payload.robustness = {};
  }
  if (process.env.DASHBOARD_EXPOSE_GENERATED_CODE === "0") {
    payload.latestCode = "";
    payload.winningCode = "";
    payload.codeVisible = false;
  }
  return {
    ...payload,
    workflowId: String(row.workflow_id ?? payload.workflowId ?? "?"),
    processId: String(row.process_id ?? ""),
    updatedAt: String(row.updated_ts ?? ""),
    strategyId: String(row.strategy_id ?? payload.strategyId ?? ""),
    strategyName: String(row.strategy_name ?? payload.strategyName ?? "Unnamed strategy"),
    stage: String(row.stage ?? payload.stage ?? "unknown"),
    iteration: int(row.iteration ?? payload.iteration),
  };
}

function emptyTermination(): Termination {
  return { state: "idle", detail: "", requestedAt: "", updatedAt: "" };
}

function terminationStatus(db: BetterSqlite3.Database, backendActive: boolean): Termination {
  if (!tableExists(db, "control_flags")) return emptyTermination();
  const row = db
    .prepare("SELECT value, detail, requested_ts, updated_ts FROM control_flags WHERE key = 'termination'")
    .get() as any;
  if (!row) return emptyTermination();
  let state = ["idle", "requested", "draining", "completed"].includes(row.value)
    ? row.value : "idle";
  let detail = row.detail ?? "";
  // Reconcile a stuck shutdown. The flag is only ever marked "completed" by the
  // backend's own graceful finalize. A mandatory/forced stop (signal, kill, or
  // crash) exits the loop before that runs, leaving the flag pinned at
  // "requested"/"draining" — so the banner would spin "still processing" forever
  // even though nothing is running. If no backend process is alive anymore, the
  // sequence is over: present it as completed instead of perpetually processing.
  if (!backendActive && (state === "requested" || state === "draining")) {
    state = "completed";
    detail = "Backend stopped before the graceful sequence finished; termination ended.";
  }
  return {
    state, detail,
    requestedAt: row.requested_ts ?? "", updatedAt: row.updated_ts ?? "",
  };
}

export function liveFailures(limit = 500): FailuresPayload {
  const db = open();
  const generatedAt = new Date().toISOString();
  if (!db || !tableExists(db, "strategy_failures")) {
    return { source: db ? "database" : "none", generatedAt, total: 0, failures: [] };
  }
  const total = int((db.prepare("SELECT COUNT(*) AS n FROM strategy_failures").get() as any).n);
  const rows = db.prepare(
    `SELECT id, ts, strategy_id, name, source_url, stage, status, error
     FROM strategy_failures ORDER BY ts DESC, id DESC LIMIT ?`
  ).all(limit) as any[];
  const failures: StrategyFailure[] = rows.map((r) => ({
    id: int(r.id), ts: r.ts ?? "", strategyId: r.strategy_id ?? null,
    name: r.name || "(unnamed)", sourceUrl: r.source_url ?? "",
    stage: r.stage ?? "", status: r.status ?? "",
    error: String(r.error ?? "").slice(0, 600),
    ...classifyStrategyFailure(r),
  }));
  return { source: "database", generatedAt, total, failures };
}

export function liveFetchFailures(limit = 500): FetchFailuresPayload {
  const db = open();
  const generatedAt = new Date().toISOString();
  if (!db || !tableExists(db, "fetch_failures")) {
    return { source: db ? "database" : "none", generatedAt, total: 0, byDomain: [], failures: [] };
  }
  const total = int((db.prepare("SELECT COUNT(*) AS n FROM fetch_failures").get() as any).n);
  const byDomain = (db.prepare(
    `SELECT domain, COUNT(*) AS count, MAX(status) AS lastStatus
     FROM fetch_failures GROUP BY domain ORDER BY count DESC LIMIT 8`
  ).all() as any[]).map((r) => ({
    domain: r.domain || "(unknown)",
    count: int(r.count),
    lastStatus: r.lastStatus == null ? null : int(r.lastStatus),
  }));
  const rows = db.prepare(
    `SELECT id, ts, url, domain, status, error, permanent
     FROM fetch_failures ORDER BY ts DESC, id DESC LIMIT ?`
  ).all(limit) as any[];
  const failures: FetchFailure[] = rows.map((r) => ({
    id: int(r.id), ts: r.ts ?? "", url: r.url ?? "", domain: r.domain ?? "",
    status: r.status == null ? null : int(r.status),
    error: String(r.error ?? "").slice(0, 300),
    permanent: !!r.permanent,
  }));
  return { source: "database", generatedAt, total, byDomain, failures };
}

/** Per-model free-tier caps (RPM, RPD, TPM), mirroring ratelimit.model_limits. */
export function geminiModelLimits(model: string): { rpm: number; rpd: number; tpm: number } {
  const low = (model || "").toLowerCase();
  if (low.includes("flash-lite") || low.includes("flash_lite")) return { rpm: 15, rpd: 500, tpm: 250_000 };
  if (low.includes("flash")) return { rpm: 5, rpd: 20, tpm: 250_000 };
  return { rpm: 15, rpd: 500, tpm: 250_000 };
}

// Single source of truth for the Gemini fallback ladders, mirroring llm.py
// (see lines ~30-105) so the dashboard's model list can never drift out of
// sync with the actual routing code. Builders 1-4 (architect/debugger/tuner/
// optimizer) lead with Flash 3.6 and ladder down to Flash-Lite 3.1 as the
// terminal rung (_BUILDER_MODEL -> _FALLBACK_MODELS -> _BUILDER_FALLBACK_MODEL).
// The Research Agent runs ONE job on its key: summarization
// (_RESEARCH_SUMMARY_MODELS, turns a fetched article into builder specs, 4 per
// request). URL discovery is NOT a model job any more -- Tavily (a keyed search
// API, TAVILY_ONLY=1) finds the URLs, and grounded Gemini search is opt-in.
// Shared Gemini chain (llm.py _GEMINI_CHAIN): 3.8 head, 3.1-flash-lite terminal.
const GEMINI_CHAIN: string[] = [
  "gemini-3.8-flash",
  "gemini-3.7-flash",
  "gemini-3.6-flash",
  "gemini-3.5-flash",
  "gemini-3.5-flash-lite",
  "gemini-3-flash-preview",
  "gemini-3.1-flash-lite",
];
const BUILDER_LADDER: string[] = GEMINI_CHAIN;
const RESEARCH_SUMMARY_LADDER: string[] = GEMINI_CHAIN;

type ResearchStage = "summarization";

/** Every (stage, rung) pair this model occupies across the two research
 * ladders -- empty if the model isn't part of either ladder. A model that
 * appears in both ladders is returned with its two DIFFERENT priorities. */
function researchStagesFor(model: string): { stage: ResearchStage; rung: number }[] {
  const stages: { stage: ResearchStage; rung: number }[] = [];
  const summaryRung = RESEARCH_SUMMARY_LADDER.indexOf(model);
  if (summaryRung >= 0) stages.push({ stage: "summarization", rung: summaryRung + 1 });
  return stages;
}

/** This role's single sortable rung position for `model`, plus (research
 * only) the per-stage breakdown behind it. An operator-overridden model that
 * isn't actually in the configured ladder sorts after every known rung
 * rather than colliding with rung 1. */
function modelRungInfo(role: string, model: string): {
  rung: number;
  stages: { stage: ResearchStage; rung: number }[];
} {
  if (role === "research") {
    const stages = researchStagesFor(model);
    const rung = stages.length
      ? Math.min(...stages.map((s) => s.rung))
      : RESEARCH_SUMMARY_LADDER.length + 1;
    return { rung, stages };
  }
  const idx = BUILDER_LADDER.indexOf(model);
  return { rung: idx >= 0 ? idx + 1 : BUILDER_LADDER.length + 1, stages: [] };
}

// Union of both research ladders, de-duplicated (per-model quota gauges must
// render once per model, not once per stage), ordered by each model's best
// (earliest) rung across either job so the union still reads as one coherent
// priority list.
const RESEARCH_MODELS: string[] = Array.from(
  new Set<string>(RESEARCH_SUMMARY_LADDER),
).sort((a, b) => modelRungInfo("research", a).rung - modelRungInfo("research", b).rung);
const BUILDER_MODELS: string[] = BUILDER_LADDER;

function configuredModels(role: string) {
  const models = role === "research" ? RESEARCH_MODELS : BUILDER_MODELS;
  return models.map((model) => {
    const limits = geminiModelLimits(model);
    const { rung, stages } = modelRungInfo(role, model);
    return {
      model, rpm: 0, tpm: 0, rpd: 0,
      rpmLimit: limits.rpm, rpdLimit: limits.rpd, tpmLimit: limits.tpm,
      rung, stages,
    };
  });
}

export function liveTelemetry(): TelemetryRollup {
  const db = open();
  const roles = ["research", "builder_1", "builder_2", "builder_3", "builder_4"];
  const zeroAgents = ["A", "B"].flatMap((workflowId) => roles.map((role) => ({
    workflowId, role, calls: 0, totalTokens: 0, tpm: 0, rpm: 0, rpd: 0,
    currentModel: "", rpmLimit: 15, rpdLimit: 500, tpmLimit: 250_000,
    models: configuredModels(role),
    avgResponseMs: 0, lastResponseMs: null as number | null,
    lastCalledAt: "", lastStatus: "never", localSweeps: 0,
  })));
  const empty: TelemetryRollup = {
    source: db ? "database" : "none", generatedAt: new Date().toISOString(),
    rollingRpm: 0, rollingTpm: 0, dailyRpd: 0, totalTokens: 0,
    avgStrategyMs: 0, strategiesProcessed: 0,
    byRole: [],
    byWorkflow: [
      { workflowId: "A", calls: 0, tokens: 0, tpm: 0, avgStrategyMs: 0 },
      { workflowId: "B", calls: 0, tokens: 0, tpm: 0, avgStrategyMs: 0 },
    ],
    perAgent: zeroAgents,
    recent: [],
    discovery: {
      provider: "tavily", dailyCap: 33, queries: 0, urlsAdded: 0, urlsSurvived: 0, lastQueryAt: "",
      frontier: { pending: 0, fetched: 0, rejected: 0, dead: 0, parked: 0 }, addedToday: 0,
      callsToday: 0, exhaustedToday: false,
      docs: { cached: 0, used: 0, other: 0 },
    },
  };
  if (!db || !tableExists(db, "system_telemetry")) return empty;
  const minuteCutoff = new Date(Date.now() - 60_000).toISOString();
  const dayCutoff = pacificMidnightIso();
  const totals = db.prepare(
    `SELECT COALESCE(SUM(total_tokens),0) AS tokens FROM system_telemetry`
  ).get() as any;
  const minute = db.prepare(
    `SELECT COUNT(*) AS rpm, COALESCE(SUM(total_tokens),0) AS tpm
     FROM system_telemetry WHERE ts >= ?`
  ).get(minuteCutoff) as any;
  const day = db.prepare(
    `SELECT COUNT(*) AS rpd FROM system_telemetry WHERE ts >= ?`
  ).get(dayCutoff) as any;
  // Average total processing time per strategy. The Python builder logs one count
  // + elapsed-seconds under a "strategy_total" stage (prefixed per workflow, e.g.
  // "A:strategy_total") for EVERY strategy it processes to a result -- a cycle-1
  // early-grave (short) through a full cycle-3 build (long) -- each contributing
  // its own total processing time. The mean is therefore total-time over that
  // whole population, not the time to reach any gate. Only Failed-to-Converge
  // specs (which never produce runs) are excluded.
  const strategyTime = tableExists(db, "runtime_averages")
    ? (db.prepare(
        `SELECT COALESCE(SUM(count),0) AS count, COALESCE(SUM(total_seconds),0) AS totalSeconds
         FROM runtime_averages WHERE stage = 'strategy_total' OR stage LIKE '%:strategy_total'`
      ).get() as any)
    : { count: 0, totalSeconds: 0 };
  const timedStrategies = int(strategyTime.count);
  const strategiesProcessed = tableExists(db, "runs")
    ? int((db.prepare("SELECT COUNT(DISTINCT strategy_id) AS n FROM runs").get() as any).n)
    : timedStrategies;
  // Do not display stale/test timing observations as a production forecast when
  // no persisted strategy run exists to support them.
  const avgStrategyMs = timedStrategies && strategiesProcessed
    ? (num(strategyTime.totalSeconds) / timedStrategies) * 1000
    : 0;
  // Per-workflow mean build time. Workflow A and B run the same Builder 1-4 loop
  // but their actual averages diverge (different articles/strategies), so each
  // lane's loading bar is most accurate when estimated against its OWN history
  // rather than a fixed multiple of the pooled mean. Falls back to the overall
  // average (below) when a workflow has no timed strategies yet.
  const workflowTimeRows = tableExists(db, "runtime_averages")
    ? (db.prepare(
        `SELECT workflow_id AS wf, COALESCE(SUM(count),0) AS count,
                COALESCE(SUM(total_seconds),0) AS totalSeconds
         FROM runtime_averages
         WHERE (stage = 'strategy_total' OR stage LIKE '%:strategy_total')
           AND workflow_id IN ('A','B')
         GROUP BY workflow_id`
      ).all() as any[])
    : [];
  const workflowAvgMs = new Map<string, number>(
    (strategiesProcessed ? workflowTimeRows : [])
      .filter((r) => int(r.count) > 0)
      .map((r) => [String(r.wf), (num(r.totalSeconds) / int(r.count)) * 1000]),
  );
  // The count shown next to the average is the SAME population the average covers
  // (every strategy that produced a result) -- which is exactly what the
  // "Strategies tested" header counts -- so derive it from the authoritative
  // distinct strategy_id in runs. (The timing aggregate above only supplies the
  // mean; its own row count can lag behind because the average's measurement window
  // was reset, so it must not drive this headline count.)
  const recordedAgents = db.prepare(
    `SELECT t.workflow_id AS workflowId, t.agent_role AS role,
            COUNT(*) AS calls, COALESCE(SUM(t.total_tokens),0) AS totalTokens,
            COALESCE(SUM(CASE WHEN t.ts >= ? THEN t.total_tokens ELSE 0 END),0) AS tpm,
            COALESCE(SUM(CASE WHEN t.ts >= ? THEN 1 ELSE 0 END),0) AS rpm,
            COALESCE(SUM(CASE WHEN t.ts >= ? THEN 1 ELSE 0 END),0) AS rpd,
            COALESCE(AVG(t.duration_ms),0) AS avgResponseMs,
            MAX(t.ts) AS lastCalledAt,
            (SELECT x.duration_ms FROM system_telemetry x
             WHERE x.workflow_id=t.workflow_id AND x.agent_role=t.agent_role
             ORDER BY x.ts DESC, x.id DESC LIMIT 1) AS lastResponseMs,
            (SELECT x.status FROM system_telemetry x
             WHERE x.workflow_id=t.workflow_id AND x.agent_role=t.agent_role
             ORDER BY x.ts DESC, x.id DESC LIMIT 1) AS lastStatus,
            (SELECT x.model FROM system_telemetry x
             WHERE x.workflow_id=t.workflow_id AND x.agent_role=t.agent_role
             ORDER BY x.ts DESC, x.id DESC LIMIT 1) AS currentModel
     FROM system_telemetry t
     WHERE t.workflow_id IN ('A','B')
     GROUP BY t.workflow_id, t.agent_role`
  ).all(minuteCutoff, minuteCutoff, dayCutoff) as any[];
  const recordedByKey = new Map(
    recordedAgents.map((row) => [`${row.workflowId}:${row.role}`, row])
  );
  // Google meters the free tier per model, and one key legitimately uses several
  // models in a day (the research key has separate URL and summary ladders).
  // Roll up rpm/rpd/tpm PER (workflow, role, model) so each model's usage is shown
  // against its OWN quota, rather than collapsing to a single misleading "current
  // model". `local-sweep` and any non-Gemini/test placeholder ids are excluded --
  // they are not rate-limited API calls.
  const perModelRows = db.prepare(
    `SELECT workflow_id AS workflowId, agent_role AS role, model,
            COALESCE(SUM(CASE WHEN ts >= ? THEN 1 ELSE 0 END),0) AS rpm,
            COALESCE(SUM(CASE WHEN ts >= ? THEN total_tokens ELSE 0 END),0) AS tpm,
            COALESCE(SUM(CASE WHEN ts >= ? THEN 1 ELSE 0 END),0) AS rpd,
            MAX(ts) AS lastTs
     FROM system_telemetry
     WHERE workflow_id IN ('A','B') AND model LIKE 'gemini-%'
     GROUP BY workflow_id, agent_role, model`
  ).all(minuteCutoff, minuteCutoff, dayCutoff) as any[];
  // Models each agent has used TODAY, most-recent first, each with its own caps.
  const modelsByAgent = new Map<string, any[]>();
  for (const r of perModelRows) {
    if (int(r.rpd) <= 0) continue; // only models actually used since Pacific midnight
    const key = `${r.workflowId}:${r.role}`;
    const limits = geminiModelLimits(r.model);
    const { rung, stages } = modelRungInfo(r.role, r.model);
    const list = modelsByAgent.get(key) ?? [];
    list.push({
      model: r.model, lastTs: r.lastTs ?? "",
      rpm: int(r.rpm), tpm: int(r.tpm), rpd: int(r.rpd),
      rpmLimit: limits.rpm, rpdLimit: limits.rpd, tpmLimit: limits.tpm,
      rung, stages,
    });
    modelsByAgent.set(key, list);
  }
  for (const list of modelsByAgent.values()) {
    list.sort((a, b) => String(b.lastTs).localeCompare(String(a.lastTs)));
  }
  // Builder 3's free deterministic in-sample sweep is logged as model
  // "local-sweep": not an API call (no quota), but real tuner work each pass.
  const sweepRows = db.prepare(
    `SELECT workflow_id AS workflowId, COUNT(*) AS n FROM system_telemetry
     WHERE model = 'local-sweep' AND workflow_id IN ('A','B') AND ts >= ?
     GROUP BY workflow_id`
  ).all(dayCutoff) as any[];
  const sweepsByWorkflow = new Map(sweepRows.map((r) => [String(r.workflowId), int(r.n)]));
  const perAgent = zeroAgents.map((base) => {
    const zero = { ...base, localSweeps: base.role === "builder_3" ? sweepsByWorkflow.get(base.workflowId) ?? 0 : 0 };
    const row = recordedByKey.get(`${zero.workflowId}:${zero.role}`) as any;
    if (!row) return zero;
    const observed = (modelsByAgent.get(`${zero.workflowId}:${zero.role}`) ?? []);
    const observedByModel = new Map(
      observed.map(({ lastTs: _lastTs, ...rest }) => [rest.model, rest]),
    );
    // Always show the complete configured ladder, including zero-usage rungs,
    // then append any operator-overridden model observed in telemetry.
    const models = configuredModels(zero.role).map(
      (configured) => observedByModel.get(configured.model) ?? configured,
    );
    for (const { lastTs: _lastTs, ...extra } of observed) {
      if (!models.some((item) => item.model === extra.model)) models.push(extra);
    }
    // Headline model = the most-recently-used Gemini model today (falls back to
    // the latest logged model even if it is non-Gemini/idle). Top-level rpd/rpm/
    // tpm mirror that model so existing summaries keep working.
    const headline = observed[0];
    const currentModel = headline?.model ?? (row.currentModel ?? "");
    const limits = geminiModelLimits(currentModel);
    return {
      workflowId: zero.workflowId, role: zero.role,
      calls: int(row.calls), totalTokens: int(row.totalTokens),
      tpm: int(headline?.tpm ?? row.tpm), rpm: int(headline?.rpm ?? row.rpm), rpd: int(headline?.rpd ?? row.rpd),
      currentModel,
      rpmLimit: headline?.rpmLimit ?? limits.rpm, rpdLimit: headline?.rpdLimit ?? limits.rpd, tpmLimit: headline?.tpmLimit ?? limits.tpm,
      models,
      avgResponseMs: num(row.avgResponseMs),
      lastResponseMs: row.lastResponseMs == null ? null : num(row.lastResponseMs),
      lastCalledAt: row.lastCalledAt ?? "", lastStatus: row.lastStatus ?? "unknown",
      localSweeps: zero.localSweeps,
    };
  });
  const byWorkflow = ["A", "B"].map((workflowId) => {
    const agents = perAgent.filter((agent) => agent.workflowId === workflowId);
    return {
      workflowId,
      calls: agents.reduce((sum, agent) => sum + agent.calls, 0),
      tokens: agents.reduce((sum, agent) => sum + agent.totalTokens, 0),
      tpm: agents.reduce((sum, agent) => sum + agent.tpm, 0),
      // Lane's own mean build time; 0 (→ caller falls back to overall) until timed.
      avgStrategyMs: workflowAvgMs.get(workflowId) ?? 0,
    };
  });
  const byRole = roles.map((role) => {
    const agents = perAgent.filter((agent) => agent.role === role);
    const calls = agents.reduce((sum, agent) => sum + agent.calls, 0);
    return {
      role, calls,
      tokens: agents.reduce((sum, agent) => sum + agent.totalTokens, 0),
      avgMs: calls
        ? agents.reduce((sum, agent) => sum + agent.avgResponseMs * agent.calls, 0) / calls
        : 0,
    };
  });
  const recent = db.prepare(
    `SELECT ts, workflow_id AS workflowId, agent_role AS role, model,
            total_tokens AS totalTokens, duration_ms AS durationMs, status
     FROM system_telemetry ORDER BY ts DESC LIMIT 8`
  ).all() as any[];
  // Discovery (Tavily is the only active search provider). Frontier rows and
  // per-query yield are the durable record of what search produced; billed
  // calls are counted per UTC day in provider_daily_usage, the same row the
  // backend checks against TAVILY_DAILY_CAP.
  const discovery = {
    provider: "tavily",
    dailyCap: Math.max(0, parseInt(process.env.TAVILY_DAILY_CAP ?? "33", 10) || 0),
    queries: 0, urlsAdded: 0, urlsSurvived: 0, lastQueryAt: "",
    frontier: { pending: 0, fetched: 0, rejected: 0, dead: 0, parked: 0 },
    addedToday: 0,
    callsToday: 0,
    exhaustedToday: false,
    docs: { cached: 0, used: 0, other: 0 },
  };
  if (tableExists(db, "frontier_yield")) {
    const y = db.prepare(
      `SELECT COUNT(*) AS queries, COALESCE(SUM(urls_added),0) AS added,
              COALESCE(SUM(urls_survived),0) AS survived, MAX(last_used) AS lastUsed
       FROM frontier_yield WHERE producer = 'web:tavily'`
    ).get() as any;
    discovery.queries = int(y.queries);
    discovery.urlsAdded = int(y.added);
    discovery.urlsSurvived = int(y.survived);
    discovery.lastQueryAt = y.lastUsed ?? "";
  }
  if (tableExists(db, "frontier")) {
    const rows = db.prepare(
      `SELECT producer, status, COUNT(*) AS n FROM frontier GROUP BY producer, status`
    ).all() as any[];
    for (const r of rows) {
      if (r.producer !== "web:tavily") {
        // Legacy producers (feeds, GitHub, crawl) are parked under TAVILY_ONLY.
        if (r.status === "pending") discovery.frontier.parked += int(r.n);
        continue;
      }
      const key = String(r.status) as keyof typeof discovery.frontier;
      if (key in discovery.frontier && key !== "parked") discovery.frontier[key] += int(r.n);
    }
    discovery.addedToday = int((db.prepare(
      `SELECT COUNT(*) AS n FROM frontier WHERE producer = 'web:tavily' AND discovered_at >= ?`
    ).get(dayCutoff) as any).n);
  }
  if (tableExists(db, "provider_daily_usage")) {
    const usage = db.prepare(
      `SELECT calls, exhausted FROM provider_daily_usage WHERE provider = 'tavily' AND day = ?`
    ).get(new Date().toISOString().slice(0, 10)) as any;
    discovery.callsToday = int(usage?.calls);
    discovery.exhaustedToday = !!usage?.exhausted;
  }
  if (tableExists(db, "source_docs")) {
    for (const r of db.prepare(`SELECT status, COUNT(*) AS n FROM source_docs GROUP BY status`).all() as any[]) {
      if (r.status === "cached") discovery.docs.cached += int(r.n);
      else if (r.status === "used" || r.status === "built") discovery.docs.used += int(r.n);
      else discovery.docs.other += int(r.n);
    }
  }
  return {
    source: "database", generatedAt: new Date().toISOString(),
    rollingRpm: int(minute.rpm), rollingTpm: int(minute.tpm),
    dailyRpd: int(day.rpd), totalTokens: int(totals.tokens),
    avgStrategyMs, strategiesProcessed,
    byRole,
    byWorkflow,
    perAgent,
    recent: recent.map((x) => ({ ...x, totalTokens: int(x.totalTokens), durationMs: num(x.durationMs) })),
    discovery,
  };
}

function sourceCounts(db: BetterSqlite3.Database) {
  if (!tableExists(db, "source_docs")) return { scanned: 0, inUse: 0, used: 0 };
  const row = db.prepare(
    `SELECT COUNT(*) AS scanned,
            COALESCE(SUM(CASE WHEN status='in_use' THEN 1 ELSE 0 END),0) AS inUse,
            COALESCE(SUM(CASE WHEN status IN ('used','built') THEN 1 ELSE 0 END),0) AS used
     FROM source_docs`
  ).get() as any;
  return { scanned: int(row.scanned), inUse: int(row.inUse), used: int(row.used) };
}

function cacheCounts(db: BetterSqlite3.Database) {
  if (!tableExists(db, "strategy_cache") || !tableExists(db, "strategy_cache_batches")) {
    return { queued: 0, building: 0, completed: 0, entries: [], buildingEntries: [] };
  }
  const row = db.prepare(
    `SELECT COALESCE(SUM(CASE WHEN status='queued' THEN 1 ELSE 0 END),0) AS queued,
            COALESCE(SUM(CASE WHEN status='building' THEN 1 ELSE 0 END),0) AS building,
            COALESCE(SUM(CASE WHEN status IN ('built','failed','triaged') THEN 1 ELSE 0 END),0) AS completed
     FROM strategy_cache`
  ).get() as any;
  // Batches move through: filling (research is actively populating it) ->
  // ready (fully populated, waiting to become the active source) -> active
  // (the builder is currently drawing from it) -> complete (every article in
  // the batch reached a terminal state) or error. `active` / `filling` /
  // `ready` are the LIVE states — the batch a lane is actually working on
  // right now — while `complete` is a finished batch and `error` is never
  // shown. Each lane's newest LIVE batch always wins the page's entry budget
  // first (up to 4 articles x 2 lanes = 8 in steady state); a lane's most
  // recent `complete` batch only fills in the remaining room — during a
  // handover, or while a lane's live batch is still being populated and would
  // otherwise render empty — and the page as a whole is hard-capped at 8
  // entries, with live batches always ranked ahead of complete ones and ties
  // broken by created_ts DESC, so a stale long-`complete` batch can never
  // crowd out live work.
  const entries = db.prepare(
    `WITH live_batches AS (
       SELECT batch_id, status, workflow_id, created_ts,
              ROW_NUMBER() OVER (PARTITION BY workflow_id ORDER BY created_ts DESC) AS rn
       FROM strategy_cache_batches
       WHERE status IN ('active','filling','ready')
     ),
     complete_batches AS (
       SELECT batch_id, status, workflow_id, created_ts,
              ROW_NUMBER() OVER (PARTITION BY workflow_id ORDER BY created_ts DESC) AS rn
       FROM strategy_cache_batches
       WHERE status = 'complete'
     ),
     candidate_batches AS (
       SELECT batch_id, status, workflow_id, created_ts, 0 AS live_rank FROM live_batches WHERE rn = 1
       UNION ALL
       SELECT batch_id, status, workflow_id, created_ts, 1 AS live_rank FROM complete_batches WHERE rn = 1
     ),
     ranked AS (
       SELECT c.batch_id, b.status AS batch_status, c.position, c.workflow_id,
              c.spec_json, c.source_title, c.source_url, c.status, c.started_ts,
              ROW_NUMBER() OVER (
                ORDER BY b.live_rank ASC, b.created_ts DESC, c.workflow_id, c.position
              ) AS page_rank
       FROM strategy_cache c
       JOIN candidate_batches b ON b.batch_id = c.batch_id
     )
     SELECT * FROM ranked WHERE page_rank <= 8 ORDER BY page_rank`
  ).all() as any[];
  const mapEntry = (entry: any) => {
    const spec = jsonObject(entry.spec_json);
    return {
      batchId: entry.batch_id ?? "", batchStatus: entry.batch_status ?? "unknown",
      position: int(entry.position), workflowId: entry.workflow_id ?? "?",
      strategyName: String(spec.name ?? "Unnamed strategy"),
      assetClass: String(spec.asset_class ?? "unknown"),
      articleTitle: entry.source_title ?? "Untitled article",
      articleUrl: entry.source_url ?? "", status: entry.status ?? "unknown",
      startedAt: entry.started_ts ?? "",
    };
  };
  // Every strategy being built RIGHT NOW, whichever batch it belongs to. The
  // page-budgeted `entries` list above shows only each lane's newest live batch,
  // which is usually a freshly-filled `ready` batch of queued strategies while
  // the builder is still working through the older `active` one -- so building
  // rows would otherwise vanish from view.
  const buildingEntries = db.prepare(
    `SELECT c.batch_id, b.status AS batch_status, c.position, c.workflow_id,
            c.spec_json, c.source_title, c.source_url, c.status, c.started_ts
     FROM strategy_cache c
     LEFT JOIN strategy_cache_batches b ON b.batch_id = c.batch_id
     WHERE c.status = 'building'
     ORDER BY c.workflow_id, c.started_ts`
  ).all() as any[];
  return {
    queued: int(row.queued), building: int(row.building), completed: int(row.completed),
    entries: entries.map(mapEntry),
    buildingEntries: buildingEntries.map(mapEntry),
  };
}

function roleForIteration(iteration: number, hypothesis: string): string {
  const h = (hypothesis || "").toLowerCase();
  if (h.includes("architect") || h.includes("draft") || h.includes("baseline")) return "architect";
  if (h.includes("repair") || h.includes("debug") || h.includes("fix")) return "debugger";
  if (h.includes("tune")) return "tuner";
  if (h.includes("optim")) return "optimizer";
  return ["architect", "debugger", "tuner", "optimizer"][Math.max(0, iteration) % 4];
}

function num(v: any): number {
  const n = typeof v === "number" ? v : parseFloat(v);
  return Number.isFinite(n) ? n : 0;
}
function int(v: any): number { return Math.round(num(v)); }
function nullableNum(v: any): number | null { return v === null || v === undefined ? null : num(v); }
function nullableInt(v: any): number | null { return v === null || v === undefined ? null : int(v); }
function optionalNum(v: unknown): number | null {
  if (v === null || v === undefined || v === "") return null;
  const n = typeof v === "number" ? v : parseFloat(String(v));
  return Number.isFinite(n) ? n : null;
}
function optionalInt(v: unknown): number | null {
  const n = optionalNum(v);
  return n === null ? null : Math.round(n);
}
function jsonObject(value: unknown): Record<string, unknown> {
  try {
    const parsed = JSON.parse(typeof value === "string" ? value : "{}");
    return parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : {};
  } catch {
    return {};
  }
}

function jsonArray(value: unknown): string[] {
  try {
    const parsed = JSON.parse(typeof value === "string" ? value : "[]");
    return Array.isArray(parsed) ? parsed.map(String).filter(Boolean) : [];
  } catch {
    return [];
  }
}

function pacificMidnightIso(): string {
  const now = new Date();
  const formatter = new Intl.DateTimeFormat("en-US", {
    timeZone: "America/Los_Angeles", year: "numeric", month: "2-digit", day: "2-digit",
    hour: "2-digit", minute: "2-digit", second: "2-digit", hourCycle: "h23",
  });
  const values = Object.fromEntries(
    formatter.formatToParts(now).filter((part) => part.type !== "literal").map((part) => [part.type, part.value])
  );
  const y = Number(values.year), m = Number(values.month), d = Number(values.day);
  const guess = new Date(Date.UTC(y, m - 1, d, 12));
  const guessValues = Object.fromEntries(
    formatter.formatToParts(guess).filter((part) => part.type !== "literal").map((part) => [part.type, part.value])
  );
  const represented = Date.UTC(
    Number(guessValues.year), Number(guessValues.month) - 1, Number(guessValues.day),
    Number(guessValues.hour), Number(guessValues.minute), Number(guessValues.second),
  );
  const offsetMs = represented - guess.getTime();
  return new Date(Date.UTC(y, m - 1, d) - offsetMs).toISOString();
}
