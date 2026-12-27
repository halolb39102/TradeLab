"""
strategy.py
===========
Event-driven backtest engine with realistic execution.

Fixes vs. the original loop:
  * NEXT-BAR execution. A signal computed from bar t's CLOSE is executed at bar
    t+1's OPEN. The original entered at the *same* bar's close it had just used
    to compute the signal -- a look-ahead leak.
  * Transaction costs: taker fee on entry, maker fee on the resting exit order,
    plus configurable slippage (default 2 bps) applied to every fill.
  * Correct ATR position sizing: risk is capped at 1.5% of equity (see risk.py),
    instead of the original which risked the raw ATR% (often 2-4%).
  * Trailing stop + daily-drawdown circuit breaker are enforced every bar.
  * Equity is marked-to-market each bar so drawdown / Sharpe are meaningful.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from mlbot.risk import (
    DailyCircuitBreaker,
    Instrument,
    RiskConfig,
    position_size,
    position_size_contracts,
    update_trailing_stop,
)


@dataclass
class BacktestResult:
    equity_curve: pd.Series
    trades: pd.DataFrame
    metrics: dict
    breaker_trips: int = 0

    def __str__(self) -> str:
        m = self.metrics
        return (
            f"Trades={m['num_trades']:>4}  WinRate={m['win_rate']:.1%}  "
            f"PF={m['profit_factor']:.2f}  Ret={m['total_return']:.1%}  "
            f"CAGR={m['cagr']:.1%}  Sharpe={m['sharpe']:.2f}  "
            f"MaxDD={m['max_drawdown']:.1%}  Breaker={self.breaker_trips}"
        )


def _apply_slippage(price: float, side: str, cfg: RiskConfig) -> float:
    s = cfg.slippage_bps / 1e4
    return price * (1 + s) if side == "buy" else price * (1 - s)


def run_backtest(
    df: pd.DataFrame,
    proba: pd.Series,
    threshold: float,
    cfg: RiskConfig | None = None,
    starting_capital: float = 1000.0,
    max_hold: int = 15,
    atr_col: str = "ATR",
    instrument: Instrument | None = None,
) -> BacktestResult:
    """
    df         : feature-augmented OHLCV (Open/High/Low/Close + atr_col)
    proba      : model P(win) aligned to df.index (computed at each bar's close)
    instrument : how to size/bill the symbol. Default = a cash instrument
                 (fractional shares, full-notional cash, percentage fees -- the
                 original behaviour). For futures pass `Instrument.from_spec(...)`:
                 trades are sized in WHOLE contracts, P&L scales by point_value,
                 only `margin` is reserved per contract, and each fill costs a
                 flat `cfg.commission_per_trade` dollars instead of a percentage.
    """
    cfg = cfg or RiskConfig()
    instrument = instrument or Instrument.cash()
    pv = instrument.point_value            # $ per 1.00 price move, per unit
    futures = instrument.is_futures

    idx = df.index
    open_ = df["Open"].to_numpy(float)
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    close = df["Close"].to_numpy(float)
    atr = df[atr_col].to_numpy(float)
    p = proba.reindex(idx).to_numpy(float)
    n = len(df)

    breaker = DailyCircuitBreaker(cfg)
    cash = starting_capital
    pos = None                # dict when in a trade
    pending = None            # (signal_idx, atr_at_signal) -> enter next bar open
    equity_curve = np.empty(n)
    trades = []

    def close_position(i: int, raw_price: float, reason: str) -> None:
        nonlocal cash, pos
        if pos is None:
            return
        exit_price = _apply_slippage(raw_price, "sell", cfg)
        qty = pos["size"]
        if futures:
            exit_commission = cfg.commission_per_trade
            gross = (exit_price - pos["entry_price"]) * pv * qty
            cash += gross - exit_commission
            pnl = gross - pos["entry_commission"] - exit_commission
            basis = pos["margin_reserved"] or (qty * pos["entry_price"] * pv)
        else:
            proceeds = exit_price * qty
            exit_fee = proceeds * cfg.maker_fee
            cash += proceeds - exit_fee
            pnl = proceeds - exit_fee - pos["cost_basis"]
            basis = pos["cost_basis"]
        breaker.register_pnl(idx[i], pos["equity_at_entry"], pnl)
        trades.append({
            "entry_date": pos["entry_date"], "exit_date": idx[i],
            "entry": pos["entry_price"], "exit": exit_price,
            "size": qty, "pnl": pnl, "reason": reason,
            "return": pnl / basis if basis else 0.0,
        })
        pos = None

    for i in range(n):
        ts = idx[i]

        # ---- 1) Execute a pending entry at THIS bar's open ----------------- #
        if pos is None and pending is not None:
            _sig_i, atr_sig = pending
            pending = None
            equity_now = cash  # flat, so equity == cash
            if breaker.can_trade(ts, equity_now) and np.isfinite(atr_sig) and atr_sig > 0:
                entry_price = _apply_slippage(open_[i], "buy", cfg)
                stop_dist = cfg.atr_stop_mult * atr_sig
                target = entry_price + cfg.reward_risk * stop_dist
                if futures:
                    qty = position_size_contracts(
                        equity_now, stop_dist, pv, instrument.margin, cfg)
                    margin_req = qty * instrument.margin
                    entry_commission = cfg.commission_per_trade
                    # Need enough cash for the margin + the entry commission.
                    if qty > 0 and margin_req + entry_commission <= cash:
                        cash -= entry_commission       # margin is reserved, not spent
                        pos = {
                            "entry_idx": i, "entry_date": ts, "entry_price": entry_price,
                            "size": qty, "atr": atr_sig,
                            "stop": entry_price - stop_dist, "target": target,
                            "margin_reserved": margin_req,
                            "entry_commission": entry_commission,
                            "equity_at_entry": equity_now,
                        }
                else:
                    qty = position_size(equity_now, entry_price, stop_dist, cfg)
                    notional = qty * entry_price
                    entry_fee = notional * cfg.taker_fee
                    if qty > 0 and notional + entry_fee <= cash:
                        cash -= notional + entry_fee
                        pos = {
                            "entry_idx": i, "entry_date": ts, "entry_price": entry_price,
                            "size": qty, "atr": atr_sig,
                            "stop": entry_price - stop_dist, "target": target,
                            "cost_basis": notional + entry_fee,
                            "equity_at_entry": equity_now,
                        }

        # ---- 2) Manage this bar after its open ------------------------------ #
        # This includes positions entered above, so an entry-bar stop/target is
        # never skipped. The trailing stop is updated only after the bar survives;
        # using this bar's high before checking its low assumes an unknowable and
        # potentially favorable intrabar ordering.
        if pos is not None:
            if low[i] <= pos["stop"]:
                close_position(i, min(pos["stop"], open_[i]), "STOP")
            elif high[i] >= pos["target"]:
                fill = max(pos["target"], open_[i]) if open_[i] >= pos["target"] else pos["target"]
                close_position(i, fill, "TARGET")
            elif (i - pos["entry_idx"]) >= max_hold:
                close_position(i, close[i], "TIME")
            else:
                pos["stop"] = update_trailing_stop(pos["stop"], high[i], pos["atr"], cfg)

        # ---- 3) Generate a signal at THIS bar's close (for next bar) -------- #
        if pos is None and pending is None and i + 1 < n:
            equity_now = cash
            if (np.isfinite(p[i]) and p[i] >= threshold
                    and breaker.can_trade(ts, equity_now)):
                pending = (i, atr[i])

        # ---- 4) Mark-to-market equity -------------------------------------- #
        if pos is None:
            equity_curve[i] = cash
        elif futures:
            equity_curve[i] = cash + (close[i] - pos["entry_price"]) * pv * pos["size"]
        else:
            equity_curve[i] = cash + pos["size"] * close[i]

    # Realize the final open position so trade counts, fees, and ending equity
    # all describe the same closed test interval.
    if pos is not None:
        close_position(n - 1, close[-1], "END")
        equity_curve[-1] = cash

    equity = pd.Series(equity_curve, index=idx, name="equity")
    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(equity, trades_df, starting_capital)
    return BacktestResult(equity, trades_df, metrics, breaker_trips=breaker.trips)


def compute_metrics(equity: pd.Series, trades: pd.DataFrame,
                    starting_capital: float) -> dict:
    end = float(equity.iloc[-1])
    total_return = end / starting_capital - 1.0

    rets = equity.pct_change().dropna()
    sharpe = (rets.mean() / rets.std() * np.sqrt(252)) if rets.std() > 0 else 0.0

    years = max((equity.index[-1] - equity.index[0]).days / 365.25, 1e-9)
    cagr = (end / starting_capital) ** (1.0 / years) - 1.0 if end > 0 else -1.0

    running_max = equity.cummax()
    max_dd = float((equity / running_max - 1.0).min())

    if len(trades) > 0:
        wins = trades[trades["pnl"] > 0]
        losses = trades[trades["pnl"] <= 0]
        win_rate = len(wins) / len(trades)
        gross_win = wins["pnl"].sum()
        gross_loss = -losses["pnl"].sum()
        profit_factor = gross_win / gross_loss if gross_loss > 0 else float("inf")
        avg_trade = trades["pnl"].mean()
    else:
        win_rate = profit_factor = avg_trade = 0.0

    return {
        "num_trades": int(len(trades)),
        "win_rate": float(win_rate),
        "profit_factor": float(profit_factor),
        "total_return": float(total_return),
        "cagr": float(cagr),
        "sharpe": float(sharpe),
        "max_drawdown": max_dd,
        "avg_trade_pnl": float(avg_trade),
        "ending_equity": end,
    }
