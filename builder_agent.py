"""
Builder Agent.

The runtime builder is self-improving without executing arbitrary LLM code:
Gemini/Research emits a strategy spec, this Builder turns it into a bounded
template search, evaluates each tweak, accepts only OOS-robust improvements,
archives the best configuration, and moves on to the next strategy.
"""
from __future__ import annotations

import multiprocessing
import math
import os
import re
from itertools import product
from pathlib import Path
from typing import Any

import pandas as pd

from strategy import BacktestConfig, BacktestResult, run_backtest
from robustness import analyze_template_finalist, gate_verdict, robustness_mode
from strategy_templates import resolve_template
from market_regime import add_market_mood

STRATEGY_ARCHIVE = Path("strategies")

# Minimum OOS trade count for a result to be trustworthy. 30 is the statistical
# target and is enforced whenever the OOS window is dense enough to realistically
# produce it (intraday data). For sparse daily windows the bar scales down to a
# credibility floor so legitimately low-frequency strategies are not categorically
# rejected, while still demanding enough trades for the Sharpe estimate to mean
# something.
MIN_TRADES_TARGET = 30
MIN_TRADES_FLOOR = 15
BARS_PER_TRADE_TARGET = 40
# Minimum out-of-sample Sharpe for a finalist to clear the OOS filters (and thus
# earn a holdout + global-lockbox evaluation). Kept in sync with
# selection.pick_best's shortlist floor -- both must agree or a strategy can pass
# one gate and be blocked at the other. Lowered from 1.0 to 0.5 so more marginal
# survivors reach the holdout and lockbox confirmations; raise it back to
# tighten research acceptance.
MIN_OOS_SHARPE = 0.5

# How much history to pull per strategy, sized to its own trade-holding period
# rather than one flat default: a strategy that holds trades for ~1 month needs
# far more calendar history than a day-trading strategy to realistically clear
# the OOS_FRAC-sized OOS split's MIN_TRADES_TARGET gate. Bounded so a very short
# holding period doesn't request an unreasonably tiny window and a very long one
# doesn't request more history than most instruments actually have.
OOS_FRAC = 0.30
LOOKBACK_MIN_DAYS = 180
LOOKBACK_MAX_DAYS = 20 * 365
_PERIOD_RE = re.compile(r"(\d+)([dmy])")

# Evaluation carves the most recent GLOBAL_LOCKBOX_MONTHS out of every history as
# an untouchable lockbox BEFORE any IS/OOS split, then requires
# MIN_PRE_LOCKBOX_BARS bars in what is left. A lookback sized only for the OOS
# trade-count gate therefore under-requests by the entire lockbox window: a
# 3-day-hold spec asked for 300 calendar days (~207 trading bars), the 6-month
# lockbox took ~126 of them, and evaluation died on "needs at least 250
# pre-lockbox bars; got 81" before a single builder call was spent. Size the
# request for BOTH consumers.
MIN_PRE_LOCKBOX_BARS = 250
# Trading bars per calendar day for an exchange-traded instrument (weekends and
# holidays removed). Crypto trades every day, so using the equity ratio for both
# only ever over-requests history, which is safe.
_CALENDAR_DAYS_PER_TRADING_DAY = 365 / 252
# Slack on top of that conversion: a `start=` date is a request, not a promise --
# listings begin late, providers trim, and holidays cluster.
_LOOKBACK_SLACK = 1.10


def min_required_trades(oos_bars: int | None = None) -> int:
    """Sample-aware minimum OOS trade count (see module constants)."""
    if not oos_bars or oos_bars <= 0:
        return MIN_TRADES_TARGET
    return max(MIN_TRADES_FLOOR, min(MIN_TRADES_TARGET, oos_bars // BARS_PER_TRADE_TARGET))


# Ranking penalty for candidates that cannot clear the OOS trade-count gate.
# `_passes_filters`/`accept_candidate` HARD-require >= min_required_trades OOS
# trades, so a candidate below that floor is unshippable no matter how good its
# Sharpe looks. Ranking objectives must therefore push those DOWN, not reward
# them -- otherwise the picker selects a 4-trade Sharpe-0.8 variant over a
# 40-trade Sharpe-0.35 one that can actually pass the gate (the observed
# trade<->Sharpe bifurcation). Zero at/above the floor; grows toward
# TRADE_FLOOR_MAX_PENALTY (large enough to dominate any realistic Sharpe edge) as
# trades -> 0.
TRADE_FLOOR_MAX_PENALTY = 2.0
# Commission drag is already priced into returns/Sharpe, so the previous ">40
# trades" penalty double-counted it AND fought the trade-count gate. Only
# genuinely pathological churn far above the gate is discouraged now.
TRADE_CHURN_SOFT_CAP = 80


def trade_floor_penalty(num_trades: float, oos_bars: int | None = None) -> float:
    """Fitness penalty aligning candidate ranking with the OOS trade-count gate.

    Below the sample-aware floor the penalty scales up to ``TRADE_FLOOR_MAX_PENALTY``
    (dominating any Sharpe advantage a trade-starved candidate could show); at or
    above the floor it is ~0, with only a mild term above ``TRADE_CHURN_SOFT_CAP``
    to discourage pathological churn.
    """
    floor = min_required_trades(oos_bars)
    n = max(0.0, float(num_trades))
    if n >= floor:
        return max(0.0, n - TRADE_CHURN_SOFT_CAP) * 0.002
    return TRADE_FLOOR_MAX_PENALTY * (floor - n) / floor


def global_lockbox_days() -> int:
    """Calendar days the global lockbox will reserve out of a fresh history.

    Mirrors ``split_global_lockbox``'s own configuration so the lookback and the
    split can never disagree about how much history the lockbox will consume.
    """
    configured = os.environ.get("GLOBAL_LOCKBOX_START")
    if configured:
        try:
            return max(0, int((pd.Timestamp.today() - pd.Timestamp(configured)).days))
        except (TypeError, ValueError):
            pass
    try:
        months = int(os.environ.get("GLOBAL_LOCKBOX_MONTHS", "6"))
    except (TypeError, ValueError):
        months = 6
    if months <= 0:
        months = 6
    return int(round(months * 365 / 12))


def min_history_days() -> int:
    """Smallest lookback that can still leave ``MIN_PRE_LOCKBOX_BARS`` pre-lockbox bars."""
    pre_lockbox = MIN_PRE_LOCKBOX_BARS * _CALENDAR_DAYS_PER_TRADING_DAY * _LOOKBACK_SLACK
    return int(math.ceil(pre_lockbox)) + global_lockbox_days()


def lookback_days_for_holding(holding_period_days: float, oos_frac: float = OOS_FRAC) -> int:
    """Calendar days of history so the OOS split alone can contain MIN_TRADES_TARGET holds.

    The lockbox is removed BEFORE the IS/OOS split, so its window is added on top
    of the trade-count target rather than being spent out of it, and the floor is
    whatever ``min_history_days`` needs to clear the pre-lockbox bar minimum.
    """
    target = float(holding_period_days) * MIN_TRADES_TARGET / oos_frac + global_lockbox_days()
    floor = max(LOOKBACK_MIN_DAYS, min_history_days())
    return int(max(floor, min(target, LOOKBACK_MAX_DAYS)))


def _period_to_days(period: str) -> int | None:
    match = _PERIOD_RE.fullmatch(str(period).lower().strip())
    if not match:
        return None
    n, unit = int(match.group(1)), match.group(2)
    return {"d": n, "m": n * 30, "y": n * 365}[unit]


def resolve_lookback_start(
    holding_period_days: float | None,
    cli_start: str | None,
    cli_period: str | None,
    end: str | None = None,
) -> tuple[str | None, str | None, int | None]:
    """Pick the backtest lookback window for one strategy.

    Precedence: an explicit CLI ``start``/``period`` is a manual override and
    wins outright. Otherwise the window is sized from the strategy's own
    trade-holding-period estimate. With neither, keep the legacy flat default.
    Returns ``(start, period, requested_lookback_days)`` where exactly one of
    ``start``/``period`` is set, mirroring ``get_market_data``'s own pair.
    """
    end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()
    if cli_start:
        return cli_start, None, int((end_ts - pd.Timestamp(cli_start)).days)
    if cli_period:
        return None, cli_period, _period_to_days(cli_period)
    if holding_period_days and holding_period_days > 0:
        days = lookback_days_for_holding(float(holding_period_days))
        start = str((end_ts - pd.Timedelta(days, unit="D")).date())
        return start, None, days
    return None, "7y", 365 * 7


# Compact numeric intraday forms: "1h"/"4h"/"90m"/"15min" etc. Bare "m" means
# minutes in trading-timeframe shorthand ("15m"); "1mo"/"month" is handled by the
# word check first and never reaches these patterns.
_INTRADAY_HOUR_RE = re.compile(r"(\d+)\s*-?\s*h(?:r|rs|our|ours)?")
_INTRADAY_MIN_RE = re.compile(r"(\d+)\s*-?\s*m(?:in|ins|inute|inutes)?")
# Coarse (>= daily) words that must map to daily bars even though some contain
# short substrings the intraday check might otherwise trip on.
_DAILY_WORDS = ("month", "week", "quarter", "annual", "year", "swing", "position")
# Intraday words. "intraday" is checked here (before any "day" match) precisely
# because it contains the substring "day".
_INTRADAY_WORDS = ("intraday", "intra-day", "intra day", "hour", "minute", "min", "scalp", "tick")


# Every strategy trades, and every backtest runs, on 1-day candlesticks. Source
# cadences are still parsed (canonical_signal_timeframe) so the spec can record
# what the article said, but the timeframe actually used is always this one.
STRATEGY_TIMEFRAME = "1d"


def canonical_signal_timeframe(timeframe: str | None) -> str:
    """Normalize the strategy's required signal cadence without erasing it."""
    text = str(timeframe or "").strip().lower()
    compact = re.sub(r"\s+", " ", text)
    if not compact:
        return "1d"
    minute = _INTRADAY_MIN_RE.fullmatch(compact)
    if minute:
        return f"{max(1, int(minute.group(1)))}m"
    hour = _INTRADAY_HOUR_RE.fullmatch(compact)
    if hour:
        return f"{max(1, int(hour.group(1)))}h"
    if compact in {"hourly", "hour", "intraday", "intra-day", "intra day"}:
        return "1h"
    if any(word in compact for word in ("scalp", "tick")):
        return "5m"
    if compact in {"weekly", "week", "1w", "1wk"}:
        return "1w"
    if compact in {"monthly", "month", "1mo"}:
        return "1mo"
    if compact in {"quarterly", "quarter", "3mo"}:
        return "3mo"
    if compact in {"daily", "day", "1d", "d", "eod", "end of day"}:
        return "1d"
    # Unknown labels cannot safely invent an intraday cadence.
    return "1d"


def data_interval_for_timeframe(timeframe: str | None) -> str:
    """Map an LLM-authored spec ``timeframe`` to a yfinance data interval.

    Free-ish text from the model, so parse liberally. Intraday timeframes
    ("1h", "4h", "15m", "hourly", "intraday", ...) collapse to ``"1h"`` -- the
    only intraday bar yfinance serves with usable history (see the 730d clamp in
    ``data.py``). Everything else -- daily/weekly/monthly/unspecified/unknown --
    maps to ``"1d"`` so the long-history daily path (sized by
    ``resolve_lookback_start`` from the strategy's holding period) is used.
    """
    signal = canonical_signal_timeframe(timeframe)
    if signal.endswith("m"):
        minutes = int(signal[:-1])
        # Intervals served directly by yfinance. Other minute cadences use the
        # nearest finer source and are resampled locally by the orchestrator.
        if minutes in {1, 2, 5, 15, 30, 60, 90}:
            return "60m" if minutes == 60 else signal
        return "1m" if minutes < 5 else "5m"
    if signal.endswith("h"):
        return "1h"
    # Weekly/monthly strategy signals are built from locally resampled daily
    # OHLCV so they retain long history without pretending they are daily rules.
    return "1d"


def resample_to_signal_timeframe(df: pd.DataFrame, timeframe: str | None) -> pd.DataFrame:
    """Aggregate fetched OHLCV into the strategy's required decision bars."""
    signal = canonical_signal_timeframe(timeframe)
    if df.empty or not isinstance(df.index, pd.DatetimeIndex):
        return df
    rule = ""
    if signal.endswith("h") and signal != "1h":
        rule = f"{int(signal[:-1])}h"
    elif signal.endswith("m"):
        minutes = int(signal[:-1])
        # Exact provider bars need no second aggregation.
        if data_interval_for_timeframe(signal) in {signal, "60m" if signal == "60m" else ""}:
            return df
        rule = f"{minutes}min"
    elif signal == "1w":
        rule = "W-FRI"
    elif signal == "1mo":
        rule = "ME"
    elif signal == "3mo":
        rule = "QE"
    else:
        return df
    aggregated = df.resample(rule).agg({
        "Open": "first",
        "High": "max",
        "Low": "min",
        "Close": "last",
        "Volume": "sum",
    })
    return aggregated.dropna(subset=["Open", "High", "Low", "Close"])


def split_three_way(
    df: pd.DataFrame,
    is_frac: float = 0.50,
    oos_frac: float = 0.30,
    purge_bars: int = 0,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not 0.2 <= is_frac <= 0.8 or not 0.1 <= oos_frac <= 0.6 or is_frac + oos_frac >= 0.95:
        raise ValueError("Invalid split fractions.")
    n = len(df)
    a = int(n * is_frac)
    b = int(n * (is_frac + oos_frac))
    purge = max(0, int(purge_bars))
    if a + purge >= b or b + purge >= n:
        raise ValueError(
            f"Purge gap of {purge} bars leaves an empty OOS or holdout split "
            f"for {n} available bars. Load more history or reduce the strategy holding period."
        )
    return df.iloc[:a], df.iloc[a + purge:b], df.iloc[b + purge:]


def holding_period_bars(
    spec: dict[str, Any] | None,
    index: pd.Index,
    params: dict[str, Any] | None = None,
) -> int:
    """Conservative embargo length for this strategy and data granularity."""
    params = params or {}
    try:
        maximum = int(math.ceil(float(params.get("max_hold")))) if params.get("use_time_exit") else 0
    except (TypeError, ValueError, OverflowError):
        maximum = 0
    if maximum > 0:
        return maximum
    try:
        days = float((spec or {}).get("holding_period_days", 0.0))
    except (TypeError, ValueError):
        days = 0.0
    if not math.isfinite(days) or days <= 0:
        return 1
    bars_per_day = 1.0
    if isinstance(index, pd.DatetimeIndex) and len(index):
        counts = pd.Series(1, index=index).groupby(index.normalize()).sum()
        if len(counts):
            bars_per_day = max(1.0, float(counts.median()))
    return max(1, int(math.ceil(days * bars_per_day)))


# Warmup bars prepended to the short confirmation windows (holdout, global
# lockbox) before they are backtested. A frozen finalist run on a bare ~6-month
# slice has cold (mostly-NaN) indicators over most of the window and trades
# ~zero times, which used to fail the num_trades>0 confirmation gate for every
# strategy. Prepending the immediately-preceding (already-seen) bars warms the
# indicators; the caller scopes every reported metric back to the true window
# (run_strategy(eval_start=...) in the sandbox / run_backtest(eval_start=...) for
# templates), so the warmup prefix ONLY primes indicators and never contributes
# to the confirmation result -- "touched once" stays true because the window
# itself is still run exactly once.
_CONFIRM_WARMUP_BARS = 250


def _warmup_extended_slice(
    prior: pd.DataFrame, window: pd.DataFrame
) -> tuple[pd.DataFrame, int]:
    """Prepend up to ``_CONFIRM_WARMUP_BARS`` contiguous bars from ``prior`` onto
    ``window``. Returns ``(slice_df, warmup_bars)`` where ``warmup_bars`` is the
    caller's ``eval_start`` for scoping metrics back to ``window``. ``prior`` must
    be the history immediately preceding ``window`` (same instrument, no gap) so
    the concatenation is a real continuous price series."""
    warm = prior.iloc[-_CONFIRM_WARMUP_BARS:] if len(prior) else prior.iloc[:0]
    if len(warm):
        return pd.concat([warm, window]), len(warm)
    return window, 0


def split_global_lockbox(
    df: pd.DataFrame,
    *,
    start: str | pd.Timestamp | None = None,
    months: int | None = None,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.Timestamp]:
    """Remove a calendar lockbox before any IS/OOS/holdout construction.

    Set ``GLOBAL_LOCKBOX_START`` to keep one immutable boundary across runs.
    Without it, the latest six calendar months in the supplied history are used.
    """
    if not isinstance(df.index, pd.DatetimeIndex) or df.empty:
        raise ValueError("Global lockbox requires non-empty DatetimeIndex market data.")
    configured = start or os.environ.get("GLOBAL_LOCKBOX_START")
    try:
        window_months = int(months or os.environ.get("GLOBAL_LOCKBOX_MONTHS", "6"))
    except (TypeError, ValueError):
        window_months = 6
    if window_months <= 0:
        raise ValueError("GLOBAL_LOCKBOX_MONTHS must be positive.")
    latest = pd.Timestamp(df.index.max())
    cutoff = pd.Timestamp(configured) if configured else latest - pd.DateOffset(months=window_months)
    if latest.tzinfo is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(latest.tzinfo)
    elif latest.tzinfo is None and cutoff.tzinfo is not None:
        cutoff = cutoff.tz_localize(None)
    research = df.loc[df.index < cutoff]
    lockbox = df.loc[df.index >= cutoff]
    if len(lockbox) < 2:
        raise ValueError(
            f"Global lockbox beginning {cutoff.isoformat()} has fewer than two bars."
        )
    return research, lockbox, cutoff


def confirmation_pass(metrics: dict[str, Any] | None) -> bool:
    """Minimum untouched-window confirmation rule."""
    metrics = metrics or {}
    return (
        int(metrics.get("num_trades", 0) or 0) > 0
        and float(metrics.get("return_pct", 0.0) or 0.0) > 0.0
        and float(metrics.get("max_drawdown_pct", -100.0) or -100.0) > -25.0
    )


# Non-holdout geometry: the default 50/30/20 IS/OOS/holdout split (above) keeps
# the final 20% of every strategy's history as a touched-once holdout. Walk-forward
# folds therefore live entirely inside the first 80% so the holdout is never used
# for model selection. Below this many non-holdout bars a rolling scheme cannot
# produce statistically meaningful folds, so we degrade to today's single IS/OOS
# split (see walk_forward_folds).
_NON_HOLDOUT_FRAC = 0.80
_MIN_WALK_FORWARD_BARS = 500


def walk_forward_folds(
    df: pd.DataFrame,
    n_folds: int = 3,
    train_frac: float = 0.6,
    purge_bars: int = 0,
) -> list[tuple[pd.DataFrame, pd.DataFrame]]:
    """Rolling chronological (train, test) folds over the NON-holdout data.

    Geometry (respects the 50/30/20 IS/OOS/holdout split used everywhere else):

    * Only the first ``_NON_HOLDOUT_FRAC`` (80%) of ``df`` is used; the final 20%
      is the touched-once holdout and is never returned in any fold.
    * Inside that region of ``m`` bars the training window is a fixed-size rolling
      block of ``train_frac * m`` bars; the ``n_folds`` test windows each span
      ``(1 - train_frac) * m / n_folds`` bars, slide forward by exactly one test
      window, begin only after ``purge_bars`` embargo bars, are chronological and
      NON-overlapping, and together tile the tail of
      the region (the last fold absorbs any rounding remainder so it ends exactly
      at the holdout boundary).
    * Fallback: if the non-holdout region is too short for meaningful folds
      (< ``_MIN_WALK_FORWARD_BARS`` bars, or ``n_folds`` / ``train_frac`` are
      degenerate) a SINGLE fold equal to today's IS/OOS split is returned, so
      hourly/short-history strategies behave exactly as before.

    Params are NOT re-optimized per fold by callers -- the finished strategy is
    replayed on each test window with fixed params -- so the train window is
    informational (it documents what the strategy would have been fit on).
    """
    n = len(df)
    non_holdout = int(n * _NON_HOLDOUT_FRAC)
    region = df.iloc[:non_holdout]
    m = len(region)
    purge = max(0, int(purge_bars))

    def _single_fold() -> list[tuple[pd.DataFrame, pd.DataFrame]]:
        is_df, oos_df, _holdout = split_three_way(df, purge_bars=purge)
        return [(is_df, oos_df)]

    if m < _MIN_WALK_FORWARD_BARS or n_folds < 2 or not 0.1 < train_frac < 0.9:
        return _single_fold()

    train_size = int(m * train_frac)
    test_size = (m - train_size - purge) // n_folds
    if train_size <= 0 or test_size <= 0:
        return _single_fold()

    folds: list[tuple[pd.DataFrame, pd.DataFrame]] = []
    for i in range(n_folds):
        train_start = i * test_size
        train_end = train_start + train_size
        test_start = train_end + purge
        # Last fold runs to the holdout boundary so no non-holdout bars are wasted.
        test_end = m if i == n_folds - 1 else test_start + test_size
        folds.append((region.iloc[train_start:train_end], region.iloc[test_start:test_end]))
    return folds


def expand_param_grid(
    base_params: dict[str, Any],
    param_grid: dict[str, list[Any]],
    max_trials: int = 20,
) -> list[dict[str, Any]]:
    if max_trials <= 0:
        raise ValueError("max_trials must be positive.")
    keys = list(param_grid)
    values = [param_grid[k] for k in keys]
    combos = []
    for row in product(*values):
        params = dict(base_params)
        params.update(dict(zip(keys, row, strict=True)))
        combos.append(params)

    if not combos:
        return [dict(base_params)]
    if len(combos) <= max_trials:
        return combos

    step = (len(combos) - 1) / max(max_trials - 1, 1)
    selected = []
    seen: set[int] = set()
    for i in range(max_trials):
        idx = round(i * step)
        if idx not in seen:
            selected.append(combos[idx])
            seen.add(idx)
    return selected[:max_trials]


def accept_candidate(cand: dict[str, Any], best: dict[str, Any] | None, oos_bars: int | None = None) -> bool:
    if cand.get("error"):
        return False
    if best is None:
        return True
    def metric(row: dict[str, Any], flat: str, nested: str) -> float:
        if flat in row:
            return float(row.get(flat, 0.0))
        return float((row.get("oos_m") or {}).get(nested, 0.0))

    def fitness(row: dict[str, Any]) -> float:
        sharpe = metric(row, "oos_sharpe", "sharpe")
        return_pct = metric(row, "oos_return_pct", "return_pct")
        win_rate = metric(row, "oos_win_rate_pct", "win_rate_pct")
        expectancy = metric(row, "oos_expectancy_pct", "expectancy_pct")
        trades = metric(row, "oos_trades", "num_trades")
        return (
            sharpe + return_pct * 0.01 + (win_rate - 50.0) * 0.006 + expectancy * 0.04
            - trade_floor_penalty(trades, oos_bars)
        )

    cand_sharpe = metric(cand, "oos_sharpe", "sharpe")
    best_sharpe = metric(best, "oos_sharpe", "sharpe")
    floor = min_required_trades(oos_bars)
    cand_clears_floor = cand["oos_trades"] >= floor
    best_clears_floor = metric(best, "oos_trades", "num_trades") >= floor
    degradation = cand["is_sharpe"] - cand["oos_sharpe"]

    # The candidate itself must be shippable on trade count -- nothing below the
    # gate can be accepted, however good it looks.
    if not cand_clears_floor:
        return False
    # If the incumbent is UNSHIPPABLE (below the trade floor) but the candidate
    # clears it, the candidate is a strict upgrade: it is the only one that can
    # ever pass the gate. Accept it as long as it is non-overfit and profitable,
    # bypassing the Sharpe-robustness guard that would otherwise pin us to a
    # trade-starved high-Sharpe incumbent forever.
    if not best_clears_floor:
        return degradation < 0.75 and metric(cand, "oos_return_pct", "return_pct") > 0.0

    oos_up = fitness(cand) > fitness(best)
    profit_or_win_up = (
        metric(cand, "oos_return_pct", "return_pct") > metric(best, "oos_return_pct", "return_pct")
        or metric(cand, "oos_win_rate_pct", "win_rate_pct") > metric(best, "oos_win_rate_pct", "win_rate_pct")
        or cand_sharpe > best_sharpe
    )
    sharpe_stays_robust = cand_sharpe >= best_sharpe - 0.15
    return oos_up and profit_or_win_up and sharpe_stays_robust and degradation < 0.75


def _score_candidate(is_result: BacktestResult, oos_result: BacktestResult, trial_count: int) -> float:
    is_sharpe = float(is_result.metrics["sharpe"])
    oos_sharpe = float(oos_result.metrics["sharpe"])
    oos_return = float(oos_result.metrics["return_pct"])
    expectancy = float(oos_result.metrics["expectancy_pct"])
    max_dd = float(oos_result.metrics["max_drawdown_pct"])
    degradation = is_sharpe - oos_sharpe
    return (
        oos_sharpe
        + expectancy * 0.04
        + oos_return * 0.01
        + (float(oos_result.metrics["win_rate_pct"]) - 50.0) * 0.006
        - max(0.0, degradation) * 0.35
        - abs(min(0.0, max_dd)) * 0.015
        - max(0, trial_count - 5) * 0.01
        - trade_floor_penalty(oos_result.metrics["num_trades"])
    )


def _trial_record(
    spec: dict[str, Any],
    template: str,
    params: dict[str, Any],
    iteration: int,
    is_result: BacktestResult,
    oos_result: BacktestResult,
    accepted: bool,
    hypothesis: str,
) -> dict[str, Any]:
    is_m = is_result.metrics
    oos_m = oos_result.metrics
    degradation = float(is_m["sharpe"]) - float(oos_m["sharpe"])
    return {
        "strategy_id": spec.get("id"),
        "name": spec["name"],
        "family": spec["family"],
        "template": template,
        "iteration": iteration,
        "hypothesis": hypothesis,
        "params": params,
        "is_return_pct": float(is_m["return_pct"]),
        "is_sharpe": float(is_m["sharpe"]),
        "is_sortino": float(is_m["sortino"]),
        "is_max_drawdown_pct": float(is_m["max_drawdown_pct"]),
        "is_win_rate_pct": float(is_m["win_rate_pct"]),
        "is_trades": int(is_m["num_trades"]),
        "is_expectancy_pct": float(is_m["expectancy_pct"]),
        "oos_return_pct": float(oos_m["return_pct"]),
        "oos_sharpe": float(oos_m["sharpe"]),
        "oos_sortino": float(oos_m["sortino"]),
        "oos_max_drawdown_pct": float(oos_m["max_drawdown_pct"]),
        "oos_win_rate_pct": float(oos_m["win_rate_pct"]),
        "oos_trades": int(oos_m["num_trades"]),
        "oos_expectancy_pct": float(oos_m["expectancy_pct"]),
        "degradation": degradation,
        "accepted": accepted,
        "error": "",
    }


def beats_benchmark(
    return_pct: float,
    market_return_pct: float,
    sharpe: float,
    market_sharpe: float,
) -> bool:
    """Whether a strategy beats its buy-and-hold benchmark on RETURN or RISK-ADJUSTED terms.

    Raw-return-only ``return > market_return`` auto-fails any lower-exposure,
    lower-volatility long-only strategy against a raging bull it can't out-return
    outright -- the observed ``beats_market = 0`` wall. A strategy legitimately
    beats the market if it either made MORE money OR delivered a better Sharpe
    than buy-and-hold. The Sharpe path only counts when the benchmark Sharpe is a
    real, positive figure; when it is unavailable (0.0) we fall back to raw
    return so a missing benchmark can't hand out a cheap pass. ``market_sharpe``
    must be computed with the SAME definition as ``sharpe`` (see each engine's
    benchmark helper), or the comparison is biased. Set ``BEATS_MARKET_LEGACY=1``
    to restore raw-return-only behavior.
    """
    raw = float(return_pct) > float(market_return_pct)
    if os.environ.get("BEATS_MARKET_LEGACY", "0").strip().lower() in {"1", "true", "yes"}:
        return raw
    risk_adjusted = float(market_sharpe) > 0.0 and float(sharpe) > float(market_sharpe)
    return bool(raw or risk_adjusted)


def _buy_and_hold_sharpe(close: pd.Series, asset_class: str = "") -> float:
    """Buy-and-hold Sharpe on the template engine's own Sharpe definition.

    Mirrors ``financial_metrics.compute_financial_metrics`` (mean excess bar
    return over its standard deviation, annualized by ``periods_per_year``,
    clipped to +/-10) so the template path's benchmark comparison is like-for-like.
    """
    from financial_metrics import periods_per_year

    prices = pd.to_numeric(close, errors="coerce").dropna()
    returns = prices.pct_change(fill_method=None).replace([float("inf"), float("-inf")], float("nan")).dropna()
    if len(returns) < 20:
        return 0.0
    std = float(returns.std(ddof=1))
    if not math.isfinite(std) or std <= 0:
        return 0.0
    ppy = periods_per_year(prices.index, asset_class)
    try:
        risk_free = float(os.environ.get("RISK_FREE_RATE", "0") or 0.0)
    except ValueError:
        risk_free = 0.0
    sharpe = (float(returns.mean()) - risk_free / ppy) / std * math.sqrt(ppy)
    return max(-10.0, min(10.0, sharpe)) if math.isfinite(sharpe) else 0.0


def _passes_filters(oos_m: dict[str, Any], degradation: float, oos_bars: int | None = None) -> bool:
    return (
        float(oos_m["sharpe"]) >= MIN_OOS_SHARPE
        and float(oos_m["max_drawdown_pct"]) > -25.0
        and int(oos_m["num_trades"]) >= min_required_trades(oos_bars)
        and degradation < 0.75
        and float(oos_m["expectancy_pct"]) > 0.0
    )


def evaluate(
    df: pd.DataFrame,
    spec: dict[str, Any],
    max_trials: int = 20,
    train_fraction: float | None = None,
    cfg: BacktestConfig | None = None,
    robustness: str | None = None,
    mc_paths: int | None = None,
) -> dict[str, Any]:
    """
    Tune on IS only, score candidate acceptance on OOS, and reserve holdout for
    final confirmation of the accepted best parameter set.
    """
    template, base_params, param_grid = resolve_template(spec)
    full_data = add_market_mood(df[["Open", "High", "Low", "Close", "Volume"]].dropna().copy())
    data, lockbox_df, lockbox_start = split_global_lockbox(full_data)
    if len(data) < 250:
        raise ValueError(
            f"Need at least 250 pre-lockbox bars to evaluate; got {len(data)}."
        )
    purge_params = dict(base_params)
    if "max_hold" in param_grid and param_grid["max_hold"]:
        try:
            purge_params["max_hold"] = max(float(value) for value in param_grid["max_hold"])
        except (TypeError, ValueError):
            pass
    purge_bars = holding_period_bars(spec, data.index, purge_params)
    lockbox_df = lockbox_df.iloc[purge_bars:]
    if len(lockbox_df) < 2:
        raise ValueError(
            f"Purge gap of {purge_bars} bars leaves insufficient global lockbox data."
        )

    if train_fraction is not None:
        is_df, rest, holdout_df = split_three_way(
            data, is_frac=train_fraction, oos_frac=0.30, purge_bars=purge_bars
        )
        if holdout_df.empty:
            is_df, oos_df, holdout_df = split_three_way(data, purge_bars=purge_bars)
        else:
            oos_df = rest
    else:
        is_df, oos_df, holdout_df = split_three_way(data, purge_bars=purge_bars)

    # The OOS window is warmed the same way as the confirmation windows below,
    # from the IS tail and purge gap right before it, so a 200-bar trend filter
    # does not spend the first 200 OOS bars unable to trade.
    oos_slice, oos_eval_start = _warmup_extended_slice(
        data.loc[data.index < oos_df.index[0]], oos_df
    )
    # Warmup-extended confirmation slices: prepend the immediately-preceding
    # (already-seen) bars so the frozen finalist's indicators are warm at the true
    # window start; run_backtest(eval_start=...) scopes metrics back to the window
    # so the warmup prefix never enters the confirmation result.
    holdout_prior = data.loc[data.index < holdout_df.index[0]] if len(holdout_df) else data.iloc[:0]
    holdout_slice, holdout_eval_start = _warmup_extended_slice(holdout_prior, holdout_df)
    lockbox_prior = full_data.loc[full_data.index < lockbox_df.index[0]] if len(lockbox_df) else full_data.iloc[:0]
    lockbox_slice, lockbox_eval_start = _warmup_extended_slice(lockbox_prior, lockbox_df)

    trials = expand_param_grid(base_params, param_grid, max_trials=max_trials)
    best_trial: dict[str, Any] | None = None
    best_params: dict[str, Any] | None = None
    best_is: BacktestResult | None = None
    best_oos: BacktestResult | None = None
    trial_records: list[dict[str, Any]] = []
    trial_returns: list[Any] = []

    for iteration, params in enumerate(trials):
        hypothesis = f"bounded parameter tweak {iteration + 1}/{len(trials)}"
        is_result = run_backtest(is_df, template, params, cfg=cfg)
        oos_result = run_backtest(oos_slice, template, params, cfg=cfg, eval_start=oos_eval_start)
        if hasattr(oos_result, "equity_curve"):
            trial_returns.append(
                oos_result.equity_curve.pct_change(fill_method=None).replace([float("inf"), float("-inf")], 0.0).fillna(0.0).to_numpy()
            )
        candidate = {
            "oos_sharpe": float(oos_result.metrics["sharpe"]),
            "is_sharpe": float(is_result.metrics["sharpe"]),
            "oos_trades": int(oos_result.metrics["num_trades"]),
            "oos_return_pct": float(oos_result.metrics["return_pct"]),
            "oos_win_rate_pct": float(oos_result.metrics["win_rate_pct"]),
            "oos_expectancy_pct": float(oos_result.metrics["expectancy_pct"]),
        }
        accepted = accept_candidate(candidate, best_trial, oos_bars=len(oos_df))
        score = _score_candidate(is_result, oos_result, len(trial_records) + 1)
        if best_trial is None:
            accepted = True
            best_trial = {
                **candidate,
                "score": score,
                "degradation": candidate["is_sharpe"] - candidate["oos_sharpe"],
            }
            best_params = params
            best_is = is_result
            best_oos = oos_result
        elif accepted:
            best_trial = {
                **candidate,
                "score": score,
                "degradation": candidate["is_sharpe"] - candidate["oos_sharpe"],
            }
            best_params = params
            best_is = is_result
            best_oos = oos_result
        record = _trial_record(spec, template, params, iteration, is_result, oos_result, accepted, hypothesis)
        record["score"] = score
        trial_records.append(record)

    if best_trial is None or best_params is None or best_is is None or best_oos is None:
        raise RuntimeError("No parameter trials were evaluated.")

    is_m = best_is.metrics
    oos_m = best_oos.metrics
    benchmark_return = (
        (float(oos_df["Close"].iloc[-1]) / float(oos_df["Close"].iloc[0]) - 1.0) * 100.0
        if len(oos_df) > 1 and float(oos_df["Close"].iloc[0]) else 0.0
    )
    oos_m["benchmark_return_pct"] = benchmark_return
    oos_m["market_return_pct"] = benchmark_return
    oos_m["market_sharpe"] = _buy_and_hold_sharpe(
        oos_df["Close"], str(spec.get("asset_class", ""))
    )
    oos_m["spy_return_pct"] = 0.0
    # Same return-or-Sharpe rule as the codegen path, so "beats the market"
    # means one thing across both builders.
    oos_m["beats_market"] = beats_benchmark(
        oos_m["return_pct"], benchmark_return, oos_m["sharpe"], oos_m["market_sharpe"]
    )
    degradation = float(is_m["sharpe"]) - float(oos_m["sharpe"])
    passes = _passes_filters(oos_m, degradation, oos_bars=len(oos_df))
    mode = robustness_mode(robustness)
    robustness_result: dict[str, Any] = {
        "analysis_status": "not_evaluated" if not passes else "off",
        "verdict": {"status": "unavailable", "passed": False, "checks": [], "reasons": []},
    }
    effective_cfg = cfg or BacktestConfig()
    if passes and mode != "off" and hasattr(best_oos, "equity_curve") and hasattr(best_oos, "trades"):
        folds = walk_forward_folds(data, purge_bars=purge_bars)
        robustness_result = analyze_template_finalist(
            data=data, oos_data=oos_df, template=template, params=best_params,
            base_result=best_oos, cfg=effective_cfg,
            folds=folds,
            oos_window=(oos_slice, oos_eval_start),
            fold_windows=[
                _warmup_extended_slice(data.loc[data.index < test.index[0]], test)
                for _train, test in folds if len(test)
            ],
            trial_returns=trial_returns, strategy_id=str(spec.get("id") or spec["name"]),
            asset_class=str(spec.get("asset_class", "unknown")),
            mc_paths=int(mc_paths or os.environ.get("ROBUSTNESS_MC_PATHS", "10000")),
            run_backtest=run_backtest,
            raw_trial_count=len(trial_records),
            beats_benchmark=bool(oos_m["beats_market"]),
        )
        if mode == "enforce" and not robustness_result["verdict"].get("passed", False):
            passes = False

    # Holdout is always last and cannot rescue a failed pre-holdout gate.
    holdout_result = (
        run_backtest(holdout_slice, template, best_params, cfg=effective_cfg,
                     eval_start=holdout_eval_start)
        if len(holdout_df) and passes else None
    )
    hold_m = holdout_result.metrics if holdout_result is not None else {}
    if robustness_result.get("analysis_status") == "complete" and holdout_result is not None:
        robustness_result["verdict"] = gate_verdict(robustness_result, hold_m)
        if mode == "enforce":
            passes = passes and bool(robustness_result["verdict"].get("passed"))
    lockbox_m: dict[str, Any] = {}
    lockbox_status = "not_evaluated"
    if passes and confirmation_pass(hold_m):
        lockbox_result = run_backtest(lockbox_slice, template, best_params, cfg=effective_cfg,
                                      eval_start=lockbox_eval_start)
        lockbox_m = lockbox_result.metrics
        lockbox_benchmark = (
            (float(lockbox_df["Close"].iloc[-1]) / float(lockbox_df["Close"].iloc[0]) - 1.0) * 100.0
            if len(lockbox_df) > 1 and float(lockbox_df["Close"].iloc[0]) else 0.0
        )
        lockbox_m["benchmark_return_pct"] = lockbox_benchmark
        lockbox_m["beats_market"] = float(lockbox_m.get("return_pct", 0.0)) > lockbox_benchmark
        lockbox_status = "complete"
    lockbox_pass = lockbox_status == "complete" and confirmation_pass(lockbox_m)
    passes = bool(passes and lockbox_pass)
    if robustness_result.get("analysis_status") == "complete":
        robustness_result["verdict"] = gate_verdict(
            robustness_result,
            hold_m if hold_m else None,
            lockbox_m if lockbox_status == "complete" else None,
        )
    rejection_reason = ""
    if not passes:
        if hold_m and not confirmation_pass(hold_m):
            rejection_reason = (
                "Final holdout failed: requires at least one trade, positive "
                "return, and drawdown better than -25%."
            )
        elif lockbox_status == "complete" and not lockbox_pass:
            rejection_reason = (
                "Global lockbox failed: requires at least one trade, positive "
                "return, and drawdown better than -25%."
            )
        elif robustness_result.get("verdict", {}).get("reasons"):
            rejection_reason = "Robustness gate failed: " + ", ".join(
                robustness_result["verdict"]["reasons"]
            )
        else:
            rejection_reason = "Did not clear the pre-holdout OOS gates."
    source_url = spec.get("source_url", "")
    source_title = spec.get("source_title", "")

    result = {
        "strategy_id": spec.get("id"),
        "name": spec["name"],
        "family": spec["family"],
        "template": template,
        "symbol": spec["universe"][0],
        "timeframe": spec["timeframe"],
        "asset_class": spec.get("asset_class", "unknown"),
        "data_provider": spec.get("data_provider", "unknown"),
        "source_url": source_url,
        "source_title": source_title,
        "backtest_start": pd.Timestamp(full_data.index.min()).isoformat(),
        "backtest_end": pd.Timestamp(full_data.index.max()).isoformat(),
        "params": best_params,
        "trials": len(trials),
        "max_trials": max_trials,
        "trial_records": trial_records,
        "is_metrics": is_m,
        "oos_metrics": oos_m,
        "holdout_metrics": hold_m,
        "global_lockbox_metrics": lockbox_m,
        "is_sharpe": float(is_m["sharpe"]),
        "is_return_pct": float(is_m["return_pct"]),
        "is_max_drawdown_pct": float(is_m["max_drawdown_pct"]),
        "is_trades": int(is_m["num_trades"]),
        "oos_sharpe": float(oos_m["sharpe"]),
        "oos_return_pct": float(oos_m["return_pct"]),
        "oos_max_drawdown_pct": float(oos_m["max_drawdown_pct"]),
        "oos_win_rate_pct": float(oos_m["win_rate_pct"]),
        "oos_trades": int(oos_m["num_trades"]),
        "oos_expectancy_pct": float(oos_m["expectancy_pct"]),
        "holdout_sharpe": float(hold_m.get("sharpe", 0.0)),
        "holdout_return_pct": float(hold_m.get("return_pct", 0.0)),
        "holdout_max_drawdown_pct": float(hold_m.get("max_drawdown_pct", 0.0)),
        "holdout_win_rate_pct": float(hold_m.get("win_rate_pct", 0.0)),
        "holdout_trades": int(hold_m.get("num_trades", 0)),
        "holdout_expectancy_pct": float(hold_m.get("expectancy_pct", 0.0)),
        "purge_bars": purge_bars,
        "global_lockbox_status": lockbox_status,
        "global_lockbox_start": lockbox_start.isoformat(),
        "global_lockbox_end": pd.Timestamp(lockbox_df.index.max()).isoformat(),
        "global_lockbox_pass": lockbox_pass,
        "global_lockbox_sharpe": float(lockbox_m.get("sharpe", 0.0)),
        "global_lockbox_return_pct": float(lockbox_m.get("return_pct", 0.0)),
        "global_lockbox_max_drawdown_pct": float(lockbox_m.get("max_drawdown_pct", 0.0)),
        "global_lockbox_trades": int(lockbox_m.get("num_trades", 0)),
        "degradation": degradation,
        "score": float(best_trial["score"]),
        "passes_filters": passes,
        "decision": "keep" if passes else "discard",
        "analysis_status": robustness_result.get("analysis_status", "not_evaluated"),
        "robustness_mode": mode,
        "robustness_pass": robustness_result.get("verdict", {}).get("passed") if robustness_result.get("analysis_status") == "complete" else None,
        "approval_status": "approved" if passes else "rejected",
        "robustness_rejection_reasons": robustness_result.get("verdict", {}).get("reasons", []),
        "robustness": robustness_result,
        "market_return": benchmark_return,
        "oos_market_sharpe": float(oos_m["market_sharpe"]),
        "passed_alpha_gate": bool(passes and oos_m["beats_market"]),
        "beats_market": bool(oos_m["beats_market"]),
        "completed_iterations": len(trial_records),
        "early_stop_reason": rejection_reason,
    }
    result["code_path"] = ""
    return result


# --------------------------------------------------------------------------- #
# Parallel multi-strategy improvement loop.                                    #
#                                                                              #
# Each strategy gets its OWN isolated loop: its own Gemini calls (rate-limited #
# system-wide in llm/ratelimit), its own backtest cycle, its own DB writes --  #
# serialized through a shared multiprocessing.Lock so concurrent SQLite writes #
# cannot corrupt the file. A failed strategy returns an error marker and never #
# kills its siblings.                                                          #
# --------------------------------------------------------------------------- #
def improve(
    spec: dict[str, Any],
    df: pd.DataFrame,
    db_path: str,
    lock: Any | None = None,
    use_templates: bool = True,
    max_trials: int = 20,
) -> dict[str, Any]:
    """
    Run one strategy's full improvement loop end-to-end in isolation, then log
    the run to SQLite (under `lock` when given). Returns a small picklable
    summary. NEVER raises -- a failed strategy must not abort sibling loops.
    """
    from store import connect, log_run

    try:
        if use_templates:
            result = evaluate(df, spec, max_trials=max_trials)
        else:
            from codegen_builder import evaluate as codegen_evaluate
            result = codegen_evaluate(df, spec, max_trials=max_trials)
    except Exception as exc:  # noqa: BLE001
        return {"ok": False, "strategy_id": spec.get("id"),
                "name": spec.get("name"), "error": repr(exc)}

    conn = connect(db_path)
    try:
        run_id = log_run(conn, spec, result, lock=lock)
    finally:
        conn.close()
    return {
        "ok": True,
        "strategy_id": spec.get("id"),
        "name": result["name"],
        "symbol": result["symbol"],
        "oos_sharpe": float(result["oos_sharpe"]),
        "decision": result["decision"],
        "run_id": run_id,
    }


def improve_strategies(
    jobs: list[tuple[dict[str, Any], pd.DataFrame]],
    db_path: str,
    pool_size: int | None = None,
    use_templates: bool = True,
    max_trials: int = 20,
) -> list[dict[str, Any]]:
    """
    Improve several strategies concurrently. `jobs` is a list of ``(spec, df)``.

    Up to ``max(1, CPU//2)`` loops run at once via ProcessPoolExecutor with a
    shared (Manager) lock serializing DB writes. Falls back to a plain
    sequential loop -- with ``lock=None`` -- when parallelism is not viable or
    the pool raises.
    """
    import parallel

    parallel.log_startup()
    if pool_size is None:
        pool_size = parallel.improve_pool_size()
    pool_size = parallel.effective_pool_size(pool_size)

    def _sequential() -> list[dict[str, Any]]:
        return [
            improve(spec, df, db_path, None, use_templates, max_trials)
            for spec, df in jobs
        ]

    if pool_size <= 1 or len(jobs) <= 1:
        return _sequential()

    from concurrent.futures import ProcessPoolExecutor, as_completed

    manager = None
    try:
        manager = multiprocessing.Manager()
        lock = manager.Lock()  # proxy lock is picklable across the executor
        with ProcessPoolExecutor(max_workers=pool_size) as executor:
            futures = {
                executor.submit(improve, spec, df, db_path, lock,
                                use_templates, max_trials): spec
                for spec, df in jobs
            }
            return [future.result() for future in as_completed(futures)]
    except Exception as exc:  # noqa: BLE001 - parallel layer must never be fatal
        print(f"[parallel] improve pool failed ({exc!r}); sequential fallback")
        return _sequential()
    finally:
        if manager is not None:
            manager.shutdown()
