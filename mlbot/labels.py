"""
labels.py
=========
Triple-barrier labeling (Lopez de Prado, *Advances in Financial ML*).

The original model labeled `Close.shift(-4) > Close` -- "did price close higher
4 bars later". That target is only loosely related to whether a *trade* would
have made money, so the classifier optimizes the wrong thing and produces
"profitable looking" signals that fail in the backtest (false positives).

Here the label answers the question we actually care about:
    "If I enter long now with an ATR stop and an ATR take-profit, do I hit the
     take-profit before the stop within `horizon` bars?"

Using the future is legitimate for *labels* (they are only known historically at
training time). The leakage discipline lives in features.py / strategy.py.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def triple_barrier_labels(
    df: pd.DataFrame,
    atr_col: str = "ATR",
    horizon: int = 10,
    stop_mult: float = 1.5,
    reward_risk: float = 2.0,
    entry_offset: int = 1,
) -> pd.Series:
    """
    Returns an int Series (1 = take-profit hit first, 0 = stop hit first or
    horizon expired without a win). `entry_offset=1` means the trade is assumed
    to be entered at the NEXT bar's open -- consistent with how strategy.py
    executes -- so the label matches the tradable reality.

    NaN where there is not enough forward data to resolve the barrier.
    """
    high = df["High"].to_numpy(float)
    low = df["Low"].to_numpy(float)
    open_ = df["Open"].to_numpy(float)
    atr = df[atr_col].to_numpy(float)
    n = len(df)
    out = np.full(n, np.nan)

    for i in range(n):
        entry_idx = i + entry_offset
        if entry_idx >= n or np.isnan(atr[i]):
            continue
        entry = open_[entry_idx]
        stop_dist = stop_mult * atr[i]
        if not np.isfinite(stop_dist) or stop_dist <= 0:
            continue
        stop = entry - stop_dist
        target = entry + stop_dist * reward_risk

        label = 0
        for step in range(entry_idx, min(entry_idx + horizon, n)):
            # Conservative: if a bar's range spans both barriers, assume the
            # stop triggered first.
            if low[step] <= stop:
                label = 0
                break
            if high[step] >= target:
                label = 1
                break
        out[i] = label

    return pd.Series(out, index=df.index, name="target")
