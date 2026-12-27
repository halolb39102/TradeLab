"""
legacy.py
=========
Faithful refactor of the ORIGINAL bot.py strategy, kept *with its flaws intact*
so the benchmark has an honest baseline to beat. Do not "fix" anything here.

Reproduced flaws (each addressed by the new system):
  * Same-bar look-ahead: enters at the close of the very bar used to score.
  * Threshold = 98th percentile of the TEST set's predictions (leak).
  * "Risk %" = raw ATR% of balance, not a capped 1.5% of equity.
  * No transaction costs / slippage.
  * Plain GradientBoosting on raw-ish features, single 80/20 split.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from mlbot.features import atr as _atr
from mlbot.features import ema as _ema
from mlbot.features import rsi as _rsi
from mlbot.strategy import compute_metrics

LEGACY_FEATURES = ["Distance_200_EMA", "EMA_Ratio", "RSI", "ATR_Percent"]


def _build_legacy_frame(data: pd.DataFrame) -> pd.DataFrame:
    d = data.copy()
    d["EMA_50"] = _ema(d["Close"], 50)
    d["EMA_200"] = _ema(d["Close"], 200)
    d["ATR"] = _atr(d["High"], d["Low"], d["Close"], 14)
    d["Distance_200_EMA"] = (d["Close"] - d["EMA_200"]) / d["EMA_200"]
    d["EMA_Ratio"] = d["EMA_50"] / d["EMA_200"]
    d["RSI"] = _rsi(d["Close"], 14)
    d["ATR_Percent"] = d["ATR"] / d["Close"]
    d["Future_Close"] = d["Close"].shift(-4)
    d["Target"] = (d["Future_Close"] > d["Close"]).astype(int)
    return d.dropna()


def run_legacy_baseline(data: pd.DataFrame, starting_capital: float = 1000.0,
                        reward_risk: float = 2.0):
    d = _build_legacy_frame(data)
    X, y = d[LEGACY_FEATURES], d["Target"]
    split = int(len(d) * 0.8)
    X_tr, X_te = X.iloc[:split], X.iloc[split:]
    y_tr = y.iloc[:split]

    model = GradientBoostingClassifier(
        n_estimators=250, learning_rate=0.03, max_depth=4, random_state=42
    )
    model.fit(X_tr, y_tr)

    conf = pd.Series(model.predict_proba(X_te)[:, 1], index=X_te.index)
    elite = np.percentile(conf, 98.0)  # leak: threshold from the test set

    balance = starting_capital
    equity = pd.Series(starting_capital, index=X_te.index, dtype=float)
    trades = []
    in_trade, exit_date = False, None

    for i in range(len(X_te)):
        t = X_te.index[i]
        if in_trade:
            if t < exit_date:
                equity.loc[t] = balance
                continue
            in_trade = False

        if conf.iloc[i] >= elite:
            entry = d["Close"].loc[t]          # same-bar entry (leak)
            cur_atr = d["ATR"].loc[t]
            stop_dist = 1.5 * cur_atr
            tp_dist = stop_dist * reward_risk
            risk_pct = stop_dist / entry
            reward_pct = tp_dist / entry
            stop_p = entry - stop_dist
            tgt_p = entry + tp_dist
            gi = d.index.get_loc(t)
            resolved = False
            for step in range(1, 16):
                if gi + step >= len(d):
                    break
                bar = d.iloc[gi + step]
                if bar["Low"] <= stop_p:
                    balance -= balance * risk_pct
                    trades.append({"pnl": -starting_capital * risk_pct, "return": -risk_pct})
                    exit_date = d.index[gi + step]; in_trade = resolved = True
                    break
                if bar["High"] >= tgt_p:
                    balance += balance * reward_pct
                    trades.append({"pnl": starting_capital * reward_pct, "return": reward_pct})
                    exit_date = d.index[gi + step]; in_trade = resolved = True
                    break
            if not resolved and (gi + 15 < len(d)):
                exit_close = d["Close"].iloc[gi + 15]
                raw = (exit_close - entry) / entry
                balance += balance * raw
                trades.append({"pnl": starting_capital * raw, "return": raw})
                exit_date = d.index[gi + 15]; in_trade = True

        equity.loc[t] = balance

    equity = equity.ffill()
    trades_df = pd.DataFrame(trades)
    metrics = compute_metrics(equity, trades_df, starting_capital)
    metrics["ending_equity"] = balance
    metrics["total_return"] = balance / starting_capital - 1.0
    return metrics, equity, trades_df
