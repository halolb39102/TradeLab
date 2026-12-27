"""Simple, auditable Bull/Bear labels based on a completed 200-day average."""
from __future__ import annotations

from typing import Any

import pandas as pd

MOOD_COLUMN = "MarketMood"
MOOD_AVERAGE_COLUMN = "MarketMA200"
MOOD_LOOKBACK = 200


def add_market_mood(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy tagged Bull/Bear/Unknown without using future prices.

    The line uses 200 completed daily closes. Intraday rows use the prior
    day's already-known line rather than incorrectly treating 200 intraday
    bars as 200 days or leaking the current day's closing price.
    """
    out = df.copy()
    close = pd.to_numeric(out.get("Close"), errors="coerce")
    average = close.rolling(MOOD_LOOKBACK, min_periods=MOOD_LOOKBACK).mean().shift(1)
    if isinstance(out.index, pd.DatetimeIndex) and len(out.index) > 1:
        deltas = out.index.to_series().sort_values().diff().dropna()
        intraday = not deltas.empty and deltas.median() < pd.Timedelta(23, unit="h")
        if intraday:
            daily_close = close.resample("1D").last().dropna()
            daily_average = daily_close.rolling(
                MOOD_LOOKBACK, min_periods=MOOD_LOOKBACK
            ).mean().shift(1)
            average = pd.Series(
                daily_average.reindex(out.index.normalize()).to_numpy(),
                index=out.index,
                dtype="float64",
            )
    mood = pd.Series("Unknown", index=out.index, dtype="object")
    ready = average.notna() & close.notna()
    mood.loc[ready & (close >= average)] = "Bull"
    mood.loc[ready & (close < average)] = "Bear"
    out[MOOD_AVERAGE_COLUMN] = average
    out[MOOD_COLUMN] = mood
    return out


def mood_at(frame: pd.DataFrame, position: int) -> str:
    try:
        value = str(frame.iloc[position].get(MOOD_COLUMN, "Unknown"))
    except (IndexError, TypeError, AttributeError):
        return "Unknown"
    return value if value in {"Bull", "Bear"} else "Unknown"


def mood_for_price(frame: pd.DataFrame, position: int, price: float) -> str:
    """Classify an actual fill price against the line known at that bar."""
    try:
        average = float(frame.iloc[position].get(MOOD_AVERAGE_COLUMN))
        fill = float(price)
    except (IndexError, TypeError, ValueError, AttributeError):
        return "Unknown"
    if not pd.notna(average) or not pd.notna(fill):
        return "Unknown"
    return "Bull" if fill >= average else "Bear"


def mood_performance(trades: pd.DataFrame | None) -> dict[str, Any]:
    """Summarize closed-trade profitability in each required market mood."""
    if trades is None or trades.empty:
        return {
            "bull_trades": 0, "bear_trades": 0, "unknown_mood_trades": 0,
            "bull_pnl": 0.0, "bear_pnl": 0.0,
            "bull_return_pct": 0.0, "bear_return_pct": 0.0,
            "bull_bear_profitable": False,
        }
    mood_col = "market_mood" if "market_mood" in trades else MOOD_COLUMN if MOOD_COLUMN in trades else ""
    if not mood_col:
        moods = pd.Series("Unknown", index=trades.index)
    else:
        moods = trades[mood_col].astype(str).where(
            trades[mood_col].astype(str).isin(["Bull", "Bear"]), "Unknown"
        )
    if "pnl" in trades:
        pnl = pd.to_numeric(trades["pnl"], errors="coerce").fillna(0.0)
    elif "PnL" in trades:
        pnl = pd.to_numeric(trades["PnL"], errors="coerce").fillna(0.0)
    else:
        pnl = pd.Series(0.0, index=trades.index)
    if "return_pct" in trades:
        returns = pd.to_numeric(trades["return_pct"], errors="coerce").fillna(0.0)
    elif "ReturnPct" in trades:
        returns = pd.to_numeric(trades["ReturnPct"], errors="coerce").fillna(0.0) * 100.0
    else:
        returns = pd.Series(0.0, index=trades.index)
    bull = moods == "Bull"
    bear = moods == "Bear"
    bull_pnl = float(pnl[bull].sum())
    bear_pnl = float(pnl[bear].sum())
    return {
        "bull_trades": int(bull.sum()),
        "bear_trades": int(bear.sum()),
        "unknown_mood_trades": int((moods == "Unknown").sum()),
        "bull_pnl": bull_pnl,
        "bear_pnl": bear_pnl,
        "bull_return_pct": float(returns[bull].sum()),
        "bear_return_pct": float(returns[bear].sum()),
        "bull_bear_profitable": bool(bull.any() and bear.any() and bull_pnl > 0.0 and bear_pnl > 0.0),
    }
