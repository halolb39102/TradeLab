"""
Template backtesting engine.

Signals are computed from bar t close and executed at bar t+1 open. Stops and
targets are checked with conservative intrabar assumptions, and every fill pays
slippage plus commission. This is intentionally simple and auditable.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from financial_metrics import compute_financial_metrics, periods_per_year
from market_regime import (
    MOOD_AVERAGE_COLUMN,
    MOOD_COLUMN,
    add_market_mood,
    mood_for_price,
)
from strategy_templates import generate_signals, merge_params


@dataclass(frozen=True)
class BacktestConfig:
    initial_cash: float = 100_000.0
    commission: float = 0.001
    slippage_bps: float = 2.0
    risk_per_trade: float = 0.01
    max_position_pct: float = 1.0
    allow_fractional: bool = True
    # Additional bars beyond the normal next-open execution. Zero preserves the
    # production model; robustness stress uses one.
    execution_delay_bars: int = 0


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict[str, float | int]
    params: dict[str, Any]


def _buy_fill(price: float, cfg: BacktestConfig) -> float:
    return float(price) * (1.0 + cfg.slippage_bps / 10_000.0)


def _sell_fill(price: float, cfg: BacktestConfig) -> float:
    return float(price) * (1.0 - cfg.slippage_bps / 10_000.0)


def _quantity(equity: float, entry: float, stop_distance: float, cfg: BacktestConfig) -> float:
    if equity <= 0 or entry <= 0 or stop_distance <= 0:
        return 0.0
    risk_qty = (equity * cfg.risk_per_trade) / stop_distance
    notional_qty = (equity * cfg.max_position_pct) / entry
    qty = min(risk_qty, notional_qty)
    return float(qty if cfg.allow_fractional else np.floor(qty))


def run_backtest(
    df: pd.DataFrame,
    template: str,
    params: dict[str, Any] | None = None,
    cfg: BacktestConfig | None = None,
    eval_start: int = 0,
) -> BacktestResult:
    """``eval_start`` > 0 marks a confirmation-window run whose ``df`` PREPENDS
    that many warmup bars so indicators are warm at the true window start; the
    reported metrics/trades/equity are scoped to the bars at/after that index so
    the warmup prefix only primes indicators and never enters the result."""
    cfg = cfg or BacktestConfig()
    params = merge_params(template, params)
    source = df.copy()
    if MOOD_COLUMN not in source or MOOD_AVERAGE_COLUMN not in source:
        source = add_market_mood(source)
    data = source[
        ["Open", "High", "Low", "Close", "Volume", MOOD_AVERAGE_COLUMN, MOOD_COLUMN]
    ].copy().dropna(subset=["Open", "High", "Low", "Close", "Volume"])
    signals = generate_signals(data, template, params)

    idx = data.index
    open_ = data["Open"].to_numpy(float)
    high = data["High"].to_numpy(float)
    low = data["Low"].to_numpy(float)
    close = data["Close"].to_numpy(float)
    entries = signals["entry"].to_numpy(bool)
    exits = signals["exit"].to_numpy(bool)
    atr = signals["atr"].to_numpy(float)

    cash = float(cfg.initial_cash)
    position: dict[str, Any] | None = None
    pending_entry: tuple[int, float, int] | None = None
    pending_exit_at: int | None = None
    equity = np.full(len(data), np.nan)
    trades: list[dict[str, Any]] = []

    def close_position(i: int, raw_price: float, reason: str) -> None:
        nonlocal cash, position
        if position is None:
            return
        fill = _sell_fill(raw_price, cfg)
        proceeds = fill * position["qty"]
        fee = proceeds * cfg.commission
        cash += proceeds - fee
        pnl = proceeds - fee - position["cost"]
        ret = pnl / position["cost"] if position["cost"] else 0.0
        trades.append(
            {
                "entry_date": position["entry_date"],
                "exit_date": idx[i],
                "entry_price": position["entry_price"],
                "exit_price": fill,
                "qty": position["qty"],
                "entry_fee": position["entry_fee"],
                "exit_fee": fee,
                "pnl": pnl,
                "return_pct": ret * 100.0,
                "bars_held": i - position["entry_idx"],
                "reason": reason,
                "stop_price": position.get("stop"),
                "gap_through_stop": bool(
                    reason == "STOP" and raw_price < float(position.get("stop", raw_price))
                ),
                "market_mood": mood_for_price(data, i, fill),
            }
        )
        position = None

    for i in range(len(data)):
        # 1. Execute orders scheduled from the previous close at this open.
        if position is not None and pending_exit_at is not None and i >= pending_exit_at:
            pending_exit_at = None
            close_position(i, open_[i], "SIGNAL")

        if position is None and pending_entry is not None and i >= pending_entry[2]:
            signal_i, signal_atr, _due = pending_entry
            pending_entry = None
            if np.isfinite(signal_atr) and signal_atr > 0:
                entry_price = _buy_fill(open_[i], cfg)
                stop_distance = float(params["atr_stop_mult"]) * signal_atr
                qty = _quantity(cash, entry_price, stop_distance, cfg)
                notional = qty * entry_price
                fee = notional * cfg.commission
                if qty > 0 and cash >= notional + fee:
                    cash -= notional + fee
                    position = {
                        "entry_idx": i,
                        "entry_signal_idx": signal_i,
                        "entry_date": idx[i],
                        "entry_price": entry_price,
                        "qty": qty,
                        "atr": signal_atr,
                        "stop": entry_price - stop_distance,
                        "target": (
                            entry_price + float(params["reward_risk"]) * stop_distance
                            if params.get("use_profit_target") else None
                        ),
                        "entry_fee": fee,
                        "cost": notional + fee,
                        "highest_close": close[i],
                    }

        # 2. Manage stop, target, trailing stop, and max hold during this bar.
        if position is not None:
            exit_price: float | None = None
            reason: str | None = None
            if low[i] <= position["stop"]:
                exit_price = min(position["stop"], open_[i])
                reason = "STOP"
            elif position["target"] is not None and high[i] >= position["target"]:
                exit_price = max(position["target"], open_[i]) if open_[i] >= position["target"] else position["target"]
                reason = "TARGET"
            elif params.get("use_time_exit") and i - position["entry_idx"] >= int(params["max_hold"]):
                exit_price = close[i]
                reason = "TIME"

            if exit_price is not None and reason is not None:
                close_position(i, exit_price, reason)
            else:
                position["highest_close"] = max(position["highest_close"], close[i])
                trail_mult = float(params.get("trail_atr_mult", 0.0) or 0.0)
                if trail_mult > 0:
                    trail = position["highest_close"] - trail_mult * position["atr"]
                    position["stop"] = max(position["stop"], trail)

        # 3. Mark equity at the close.
        equity[i] = cash + (position["qty"] * close[i] if position is not None else 0.0)

        # 4. Schedule next-bar orders from close-of-bar signals.
        if i + 1 < len(data):
            if position is not None and exits[i]:
                pending_exit_at = i + 1 + max(0, int(cfg.execution_delay_bars))
            elif position is None and pending_entry is None and entries[i]:
                pending_entry = (i, atr[i], i + 1 + max(0, int(cfg.execution_delay_bars)))

    if position is not None:
        close_position(len(data) - 1, close[-1], "END")
        equity[-1] = cash

    equity_curve = pd.Series(equity, index=idx, name="equity").ffill()
    trades_df = pd.DataFrame(trades)
    # Scope to the post-warmup window: measure the return from the window-start
    # equity (not the original cash base) and keep only trades opened in the
    # window, so the warmup prefix used to prime indicators never leaks in.
    base_cash = float(cfg.initial_cash)
    if 0 < eval_start < len(data):
        window_start_ts = idx[eval_start]
        equity_curve = equity_curve.iloc[eval_start:]
        if len(equity_curve):
            base_cash = float(equity_curve.iloc[0])
        if not trades_df.empty and "entry_date" in trades_df:
            trades_df = trades_df[trades_df["entry_date"] >= window_start_ts].reset_index(drop=True)
    metrics = compute_metrics(equity_curve, trades_df, base_cash)
    return BacktestResult(equity_curve=equity_curve, trades=trades_df, metrics=metrics, params=params)


def _periods_per_year(index: pd.Index) -> float:
    """Infer the annualization factor from the bar spacing.

    Sharpe/Sortino must annualize by the number of return periods in a year.
    Daily bars -> 252; intraday bars -> 252 * bars_per_session. Without this an
    hourly strategy's Sharpe is under-annualized by ~sqrt(bars_per_session) and
    silently fails the sharpe>=0.5 filter.
    """
    return periods_per_year(index)


def compute_metrics(equity: pd.Series, trades: pd.DataFrame, initial_cash: float) -> dict[str, float | int]:
    return compute_financial_metrics(equity, trades, initial_cash)
