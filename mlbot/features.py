"""
features.py
===========
Causal (look-ahead-free) feature engineering for the trading model.

Design rules enforced here:
  * Every feature at bar *t* uses information available at or before the CLOSE
    of bar *t*. No `.shift(-k)` (forward) operations live in this file.
  * Prices are never fed to the model raw. We feed stationarized transforms
    (log returns, fractional differentiation) and scale-free ratios so the
    model cannot learn the absolute price level (a classic source of
    lookback / non-stationarity bias).

The public entry point is `build_features(df)`.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


# --------------------------------------------------------------------------- #
# Low-level technical indicators (all causal)                                  #
# --------------------------------------------------------------------------- #
def ema(series: pd.Series, length: int) -> pd.Series:
    return series.ewm(span=length, adjust=False, min_periods=length).mean()


def true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat(
        [(high - low), (high - prev_close).abs(), (low - prev_close).abs()],
        axis=1,
    ).max(axis=1)


def atr(high: pd.Series, low: pd.Series, close: pd.Series, length: int = 14) -> pd.Series:
    """Wilder's ATR (RMA of the true range)."""
    tr = true_range(high, low, close)
    return tr.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()


def rsi(close: pd.Series, length: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    avg_loss = loss.ewm(alpha=1.0 / length, adjust=False, min_periods=length).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


# --------------------------------------------------------------------------- #
# Advanced / statistical features                                             #
# --------------------------------------------------------------------------- #
def log_returns(close: pd.Series, length: int = 1) -> pd.Series:
    """Stationary replacement for raw price differences."""
    return np.log(close / close.shift(length))


def _ffd_weights(d: float, thresh: float = 1e-4, max_size: int = 2000) -> np.ndarray:
    """Fixed-width-window weights for fractional differentiation (Lopez de Prado)."""
    w = [1.0]
    k = 1
    while k < max_size:
        w_ = -w[-1] * (d - k + 1) / k
        if abs(w_) < thresh:
            break
        w.append(w_)
        k += 1
    return np.array(w[::-1])  # oldest -> newest


def frac_diff_ffd(series: pd.Series, d: float = 0.4, thresh: float = 1e-4) -> pd.Series:
    """
    Fractional differentiation with a fixed window.

    Makes a price series (approximately) stationary while preserving memory,
    which plain log-returns destroy. We apply it to log(price). Purely
    backward-looking: bar t uses a trailing window only.
    """
    w = _ffd_weights(d, thresh)
    width = len(w)
    vals = series.to_numpy(dtype=float)
    out = np.full(len(series), np.nan)
    for i in range(width - 1, len(series)):
        window = vals[i - width + 1 : i + 1]
        if np.isnan(window).any():
            continue
        out[i] = float(np.dot(w, window))
    return pd.Series(out, index=series.index)


def garman_klass_vol(
    open_: pd.Series,
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    window: int = 14,
) -> pd.Series:
    """
    Garman-Klass volatility estimator (rolling). Uses the full OHLC bar, so it
    is far less noisy than close-to-close volatility for the same window.
    """
    log_hl = np.log(high / low) ** 2
    log_co = np.log(close / open_) ** 2
    gk_var_bar = 0.5 * log_hl - (2.0 * np.log(2.0) - 1.0) * log_co
    gk_var = gk_var_bar.rolling(window, min_periods=window).mean()
    return np.sqrt(gk_var.clip(lower=0.0))


def rolling_zscore(series: pd.Series, window: int = 50) -> pd.Series:
    """
    Rolling z-score: how many local std-devs the current value sits from its
    trailing mean. Scale-free and stationary; great for mean-reversion signals.
    """
    mean = series.rolling(window, min_periods=window).mean()
    std = series.rolling(window, min_periods=window).std(ddof=0)
    return (series - mean) / std.replace(0.0, np.nan)


def vwap_deviation(
    high: pd.Series,
    low: pd.Series,
    close: pd.Series,
    volume: pd.Series,
    window: int = 20,
) -> pd.Series:
    """
    Deviation of price from a rolling Volume-Weighted Average Price.
    Positive => price is rich vs where volume actually traded.
    """
    typical = (high + low + close) / 3.0
    pv = (typical * volume).rolling(window, min_periods=window).sum()
    vol = volume.rolling(window, min_periods=window).sum()
    vwap = pv / vol.replace(0.0, np.nan)
    return (close - vwap) / vwap


# --------------------------------------------------------------------------- #
# Public API                                                                   #
# --------------------------------------------------------------------------- #
# The model-facing feature columns. All are stationary / scale-free.
FEATURE_COLS = [
    "log_ret_1",
    "log_ret_5",
    "frac_diff_close",
    "rsi_z",
    "gk_vol",
    "vwap_dev",
    "atr_pct",
    "dist_200_ema",
    "ema_ratio",
    "ret_zscore",
]


def build_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Add all engineered feature columns plus the helper columns (ATR, EMA_200)
    the backtest needs. Returns a *new* DataFrame; does not mutate the input.

    Expects columns: Open, High, Low, Close, Volume.
    """
    out = df.copy()
    o, h, l, c, v = (out["Open"], out["High"], out["Low"], out["Close"], out["Volume"])

    # Trend / structure (kept from the original model, but only the scale-free
    # ratios are exposed to the model).
    out["EMA_50"] = ema(c, 50)
    out["EMA_200"] = ema(c, 200)
    out["ATR"] = atr(h, l, c, 14)

    out["dist_200_ema"] = (c - out["EMA_200"]) / out["EMA_200"]
    out["ema_ratio"] = out["EMA_50"] / out["EMA_200"] - 1.0
    out["atr_pct"] = out["ATR"] / c

    # Stationary price transforms.
    out["log_ret_1"] = log_returns(c, 1)
    out["log_ret_5"] = log_returns(c, 5)
    out["frac_diff_close"] = frac_diff_ffd(np.log(c), d=0.4)

    # Statistical / volatility features.
    out["rsi_z"] = rolling_zscore(rsi(c, 14), window=50)
    out["gk_vol"] = garman_klass_vol(o, h, l, c, window=14)
    out["vwap_dev"] = vwap_deviation(h, l, c, v, window=20)
    out["ret_zscore"] = rolling_zscore(out["log_ret_1"], window=50)

    return out
