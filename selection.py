"""Risk-first strategy selection."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from store import runs_dataframe

# A real strategy is only in a position part of the time; a 20-day-hold
# strategy in a 2-year OOS window cannot rack up hundreds of trades even
# trading perfectly back-to-back. ~0.5 approximates "in a position half the
# OOS window", which is generous but not free.
_TRADE_CAPTURE_RATE = 0.5
# Below ~10 OOS trades there is no statistical evidence either way.
_MIN_REQUIRED_TRADES_FLOOR = 10
# IS 50% / OOS 30% / holdout 20% three-way split (see CLAUDE.md / builder specs).
_OOS_WINDOW_FRACTION = 0.30


def _required_oos_trades(row: pd.Series, ceiling: int) -> int:
    """Scale the OOS-trade-count gate to what the strategy's own window and
    holding period actually permit, instead of demanding a flat trade count
    regardless of trading frequency.

    An hourly strategy and a 20-day-hold swing strategy backtested over the
    same OOS window can differ by orders of magnitude in how many trades they
    can possibly complete. Gating both on the same flat minimum unfairly
    penalizes low-frequency strategies (they can never clear the bar) while
    barely constraining high-frequency ones (they clear it trivially).

    ``lookback_days`` and ``holding_period_days`` are read from the run's
    ``spec_json`` blob (logged verbatim from the research spec). When either
    is missing or non-positive -- e.g. older rows logged before these fields
    existed, or specs that never populated them -- this falls back to
    ``ceiling`` so historical/legacy behavior is unchanged.

    Formula: ``oos_window_days = lookback_days * _OOS_WINDOW_FRACTION`` (the
    IS 50% / OOS 30% / holdout 20% split), then
    ``required = round(oos_window_days / holding_period_days * _TRADE_CAPTURE_RATE)``,
    clamped to ``[_MIN_REQUIRED_TRADES_FLOOR, ceiling]``. ``ceiling`` is the
    caller-supplied ``min_trades`` (default 30), so the gate never demands
    more evidence than today's flat rule and never accepts less than the
    floor.
    """
    try:
        batch_size = int(row.get("batch_size") or 1)
    except (TypeError, ValueError):
        batch_size = 1
    if batch_size > 1:
        # A batch row is judged on its TOTAL trades across the batch, against the
        # same flat floor the builder applied; the capacity scaling below is a
        # single-asset estimate.
        return ceiling
    spec_raw = row.get("spec_json")
    try:
        spec = json.loads(spec_raw) if spec_raw else {}
    except (TypeError, ValueError):
        spec = {}
    if not isinstance(spec, dict):
        spec = {}

    lookback_days = spec.get("lookback_days")
    holding_period_days = spec.get("holding_period_days")
    try:
        lookback_days = float(lookback_days)
        holding_period_days = float(holding_period_days)
    except (TypeError, ValueError):
        return ceiling
    if not (lookback_days > 0 and holding_period_days > 0):
        return ceiling

    oos_window_days = lookback_days * _OOS_WINDOW_FRACTION
    required = round(oos_window_days / holding_period_days * _TRADE_CAPTURE_RATE)
    return int(min(ceiling, max(_MIN_REQUIRED_TRADES_FLOOR, required)))


def pick_best(
    db: str | Path = "results.db",
    limit: int | None = 5,
    min_trades: int = 30,
    max_drawdown_pct: float = -25.0,
    max_degradation: float = 0.75,
    # Keep in sync with builder_agent.MIN_OOS_SHARPE: the builder's OOS filter
    # (which sets passes_filters, required here) uses the same floor, so a
    # mismatch would let a run pass one gate and be silently blocked at the other.
    min_oos_sharpe: float = 0.5,
) -> pd.DataFrame:
    df = runs_dataframe(db)
    if df.empty:
        return df
    # A pre-migration/mock row has no honest regime evidence.  Treat it as not
    # evaluated (zero evidence), never as an implicit pass.
    for column in (
        "oos_bull_trades", "oos_bear_trades", "oos_bull_pnl", "oos_bear_pnl",
        "oos_bull_bear_profitable",
    ):
        if column not in df.columns:
            df[column] = 0
    if "global_lockbox_status" not in df.columns:
        df["global_lockbox_status"] = "not_evaluated"
    if "global_lockbox_pass" not in df.columns:
        df["global_lockbox_pass"] = 0
    if "beats_market" not in df.columns:
        # Legacy rows without exact-window benchmark evidence fail closed.
        df["beats_market"] = 0
    # oos_trades is a batch row's per-asset AVERAGE; the floor judges the total.
    batch_size = df["batch_size"].fillna(1).clip(lower=1) if "batch_size" in df.columns else 1
    estimated_total = df["oos_trades"] * batch_size
    if "oos_total_trades" in df.columns:
        df["gate_oos_trades"] = df["oos_total_trades"].fillna(estimated_total)
    else:
        df["gate_oos_trades"] = estimated_total
    dedupe_cols = [c for c in ["strategy_id"] if c in df.columns]
    df = df.sort_values("ts", ascending=False).drop_duplicates(dedupe_cols, keep="first")
    if "spec_json" in df.columns:
        df["required_oos_trades"] = df.apply(
            lambda row: _required_oos_trades(row, min_trades), axis=1
        )
    else:
        df["required_oos_trades"] = min_trades
    ok = df[
        (df["passes_filters"] == 1)
        # Template `passes_filters` historically covered risk/OOS checks but
        # did not itself guarantee benchmark outperformance. The shortlist
        # must only hold actual market beaters.
        & (df["beats_market"] == 1)
        & (df["oos_sharpe"] >= min_oos_sharpe)
        & (df["gate_oos_trades"] >= df["required_oos_trades"])
        & (df["oos_max_drawdown_pct"] > max_drawdown_pct)
        & (df["degradation"] < max_degradation)
        & (df["oos_expectancy_pct"] > 0)
        # Regime-coverage floor: the OOS window must have exercised the strategy
        # in both a bull and a bear regime. The stricter "profitable in BOTH
        # regimes" restraint (oos_bull_pnl/oos_bear_pnl > 0, oos_bull_bear_profitable)
        # was removed -- a strategy that beats the market on risk-adjusted terms
        # but loses in one regime is no longer disqualified outright.
        & (df["oos_bull_trades"] > 0)
        & (df["oos_bear_trades"] > 0)
        & (df["global_lockbox_status"] == "complete")
        & (df["global_lockbox_pass"] == 1)
        & ((df.get("robustness_mode", "shadow") != "enforce") | (df.get("robustness_pass", 0) == 1))
    ].copy()
    if ok.empty:
        return ok
    ok["rank_score"] = (
        ok["oos_sharpe"]
        + ok["oos_expectancy_pct"] * 0.04
        + ok["oos_return_pct"] * 0.005
        - ok["degradation"].clip(lower=0) * 0.35
        - ok["oos_max_drawdown_pct"].clip(upper=0).abs() * 0.015
    )
    ranked = ok.sort_values(
        ["passes_filters", "oos_return_pct", "oos_win_rate_pct", "oos_sharpe", "rank_score", "ts"],
        ascending=[False, False, False, False, False, False],
    )
    return ranked if limit is None else ranked.head(limit)


def printable_columns(df: pd.DataFrame) -> list[str]:
    columns = [
        "strategy_id",
        "name",
        "symbol",
        "asset_class",
        "template",
        "decision",
        "oos_sharpe",
        "oos_return_pct",
        "oos_win_rate_pct",
        "oos_max_drawdown_pct",
        "oos_trades",
        "oos_total_trades",
        "oos_expectancy_pct",
        "oos_bull_trades",
        "oos_bear_trades",
        "oos_bull_pnl",
        "oos_bear_pnl",
        "oos_bull_bear_profitable",
        "holdout_sharpe",
        "holdout_return_pct",
        "purge_bars",
        "global_lockbox_status",
        "global_lockbox_pass",
        "global_lockbox_return_pct",
        "global_lockbox_sharpe",
        "source_url",
        "degradation",
        "rank_score",
        "analysis_status",
        "robustness_mode",
        "robustness_pass",
        "psr",
        "dsr",
        "pbo",
    ]
    return [c for c in columns if c in df.columns]
