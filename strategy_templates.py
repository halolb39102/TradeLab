"""
Fixed strategy templates used by the Builder Agent.

The Research Agent can suggest a template and parameter ranges, but it never
gets to execute arbitrary Python. This keeps the loop inspectable and prevents
LLM-generated code from becoming part of the trading path.
"""
from __future__ import annotations

from copy import deepcopy
from typing import Any

import numpy as np
import pandas as pd


def sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(int(window), min_periods=int(window)).mean()


def ema(series: pd.Series, window: int) -> pd.Series:
    return series.ewm(span=int(window), adjust=False, min_periods=int(window)).mean()


def true_range(df: pd.DataFrame) -> pd.Series:
    prev_close = df["Close"].shift(1)
    ranges = pd.concat(
        [
            df["High"] - df["Low"],
            (df["High"] - prev_close).abs(),
            (df["Low"] - prev_close).abs(),
        ],
        axis=1,
    )
    return ranges.max(axis=1)


def atr(df: pd.DataFrame, window: int = 14) -> pd.Series:
    return true_range(df).ewm(alpha=1.0 / int(window), adjust=False, min_periods=int(window)).mean()


def rsi(close: pd.Series, window: int = 14) -> pd.Series:
    delta = close.diff()
    gain = delta.clip(lower=0.0)
    loss = -delta.clip(upper=0.0)
    avg_gain = gain.ewm(alpha=1.0 / int(window), adjust=False, min_periods=int(window)).mean()
    avg_loss = loss.ewm(alpha=1.0 / int(window), adjust=False, min_periods=int(window)).mean()
    rs = avg_gain / avg_loss.replace(0.0, np.nan)
    return 100.0 - (100.0 / (1.0 + rs))


TEMPLATES: dict[str, dict[str, Any]] = {
    "ma_crossover": {
        "family": "trend",
        "description": "Long-only moving-average trend following with ATR risk exits.",
        "defaults": {
            "short_window": 20,
            "long_window": 100,
            "atr_period": 14,
            "atr_stop_mult": 2.5,
            "reward_risk": 2.0,
            "trail_atr_mult": 2.5,
            "max_hold": 80,
            "use_time_exit": False,
            "use_profit_target": False,
        },
        "grid": {
            "short_window": [10, 20, 30],
            "long_window": [80, 120, 200],
            "atr_stop_mult": [2.0, 2.5, 3.0],
            "max_hold": [50, 80, 120],
        },
    },
    "rsi_reversion": {
        "family": "mean_reversion",
        "description": "Long-only RSI pullback entries in a rising long-term trend.",
        "defaults": {
            "rsi_period": 5,
            "oversold": 30,
            "exit_rsi": 55,
            "trend_window": 200,
            "atr_period": 14,
            "atr_stop_mult": 2.0,
            "reward_risk": 2.0,
            "trail_atr_mult": 0.0,
            "max_hold": 15,
            "use_time_exit": False,
            "use_profit_target": False,
        },
        "grid": {
            "rsi_period": [2, 5, 10, 14],
            "oversold": [20, 25, 30, 35],
            "exit_rsi": [50, 55, 60],
            "trend_window": [1, 50, 100, 200],  # 1 disables the trend filter
            "max_hold": [4, 8, 12, 20],
        },
    },
    "bollinger_reversion": {
        "family": "mean_reversion",
        "description": "Long-only Bollinger lower-band reversion with mean exit.",
        "defaults": {
            "window": 20,
            "num_std": 2.0,
            "exit_z": 0.0,
            "trend_window": 150,
            "atr_period": 14,
            "atr_stop_mult": 2.0,
            "reward_risk": 2.0,
            "trail_atr_mult": 0.0,
            "max_hold": 20,
            "use_time_exit": False,
            "use_profit_target": False,
        },
        "grid": {
            "window": [15, 20, 30],
            "num_std": [1.8, 2.0, 2.4],
            "exit_z": [-0.25, 0.0, 0.25],
            "trend_window": [1, 75, 150],  # 1 disables the trend filter
            "max_hold": [8, 16, 30],
        },
    },
    "donchian_breakout": {
        "family": "breakout",
        "description": "Long-only Donchian breakout with lower-channel exit.",
        "defaults": {
            "entry_lookback": 55,
            "exit_lookback": 20,
            "atr_period": 14,
            "atr_stop_mult": 3.0,
            "reward_risk": 2.5,
            "trail_atr_mult": 3.0,
            "max_hold": 120,
            "use_time_exit": False,
            "use_profit_target": False,
        },
        "grid": {
            "entry_lookback": [20, 40, 55, 80],
            "exit_lookback": [10, 20, 30],
            "atr_stop_mult": [2.5, 3.0, 3.5],
            "max_hold": [60, 100, 160],
        },
    },
    "volume_momentum": {
        "family": "momentum",
        "description": "Momentum continuation filtered by volume expansion and trend.",
        "defaults": {
            "lookback": 20,
            "min_momentum": 0.04,
            "volume_window": 20,
            "volume_mult": 1.2,
            "trend_window": 100,
            "atr_period": 14,
            "atr_stop_mult": 2.2,
            "reward_risk": 2.0,
            "trail_atr_mult": 2.0,
            "max_hold": 60,
            "use_time_exit": False,
            "use_profit_target": False,
        },
        "grid": {
            "lookback": [10, 20, 40],
            "min_momentum": [0.02, 0.04, 0.08],
            "volume_mult": [1.0, 1.2, 1.5],
            "max_hold": [30, 60, 90],
        },
    },
}


def template_catalog() -> dict[str, dict[str, Any]]:
    return deepcopy(TEMPLATES)


def default_params(template: str) -> dict[str, Any]:
    return deepcopy(TEMPLATES[template]["defaults"])


def default_grid(template: str) -> dict[str, list[Any]]:
    return deepcopy(TEMPLATES[template]["grid"])


def merge_params(template: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
    merged = default_params(template)
    if params:
        merged.update(params)
    return merged


def resolve_template(spec: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, list[Any]]]:
    template = spec.get("template")
    if template not in TEMPLATES:
        raise ValueError(f"Unknown strategy template: {template!r}")
    params = merge_params(template, spec.get("params"))
    grid = deepcopy(spec.get("param_grid") or default_grid(template))
    return template, params, grid


def _trend_filter(close: pd.Series, window: int) -> pd.Series:
    """Long-term uptrend gate (close > SMA).

    A ``window`` of <= 1 disables the filter (always True). Exposing this as a
    tunable lets the OOS-gated search decide whether the trend confluence helps,
    instead of hardcoding a restrictive filter that throttles trade frequency.
    """
    if int(window) <= 1:
        return pd.Series(True, index=close.index)
    return close > sma(close, int(window))


def generate_signals(df: pd.DataFrame, template: str, params: dict[str, Any]) -> pd.DataFrame:
    """Return close-of-bar entry/exit booleans for the selected template."""
    p = merge_params(template, params)
    close = df["Close"]
    high = df["High"]
    low = df["Low"]
    volume = df["Volume"]

    if template == "ma_crossover":
        fast = sma(close, p["short_window"])
        slow = sma(close, p["long_window"])
        entry = (fast > slow) & (fast.shift(1) <= slow.shift(1))
        exit_ = (fast < slow) & (fast.shift(1) >= slow.shift(1))

    elif template == "rsi_reversion":
        value = rsi(close, p["rsi_period"])
        trend = _trend_filter(close, p["trend_window"])
        entry = (value < p["oversold"]) & trend
        exit_ = value > p["exit_rsi"]

    elif template == "bollinger_reversion":
        mid = sma(close, p["window"])
        std = close.rolling(p["window"], min_periods=p["window"]).std(ddof=0)
        z = (close - mid) / std.replace(0.0, np.nan)
        trend = _trend_filter(close, p["trend_window"])
        entry = (z < -float(p["num_std"])) & trend
        exit_ = z >= float(p["exit_z"])

    elif template == "donchian_breakout":
        upper = high.shift(1).rolling(p["entry_lookback"], min_periods=p["entry_lookback"]).max()
        lower = low.shift(1).rolling(p["exit_lookback"], min_periods=p["exit_lookback"]).min()
        entry = close > upper
        exit_ = close < lower

    elif template == "volume_momentum":
        momentum = close / close.shift(p["lookback"]) - 1.0
        avg_volume = volume.rolling(p["volume_window"], min_periods=p["volume_window"]).mean()
        volume_ratio = volume / avg_volume.replace(0.0, np.nan)
        trend = _trend_filter(close, p["trend_window"])
        entry = (momentum > p["min_momentum"]) & (volume_ratio > p["volume_mult"]) & trend
        exit_ = (momentum < 0.0) | (close < ema(close, max(2, int(p["trend_window"]) // 2)))

    else:
        raise ValueError(f"Unknown strategy template: {template!r}")

    out = pd.DataFrame({"entry": entry.fillna(False), "exit": exit_.fillna(False)}, index=df.index)
    out["atr"] = atr(df, p.get("atr_period", 14))
    return out
