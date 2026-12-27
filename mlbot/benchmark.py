"""
benchmark.py
============
Apples-to-apples comparison of the ORIGINAL strategy vs. the REBUILT system on
the same symbol and the same out-of-sample window.

Both are evaluated on the final ~20% of history (a true holdout):
  * Legacy: trained on the first 80%, scored on the last 20% (with its leaks).
  * New:    tuned via purged walk-forward CV on the first 80%, then the frozen
            model + frozen threshold are applied to the last 20% and run through
            the realistic (fees + slippage + next-bar) backtest engine.

Usage:
    python benchmark.py                 # SPY, full tuning
    python benchmark.py --no-tune       # skip Optuna (fast smoke test)
    python benchmark.py --symbol QQQ --trials 60
"""
from __future__ import annotations

import argparse

import pandas as pd

from mlbot.data import load_ohlcv
from mlbot.legacy import run_legacy_baseline
from mlbot.risk import RiskConfig
from mlbot.strategy import run_backtest
from mlbot.train import prepare_dataset, purged_holdout_split, train_strategy

ROWS = [
    ("Trades", "num_trades", "{:d}"),
    ("Win rate", "win_rate", "{:.1%}"),
    ("Profit factor", "profit_factor", "{:.2f}"),
    ("Total return", "total_return", "{:.1%}"),
    ("CAGR", "cagr", "{:.1%}"),
    ("Sharpe", "sharpe", "{:.2f}"),
    ("Max drawdown", "max_drawdown", "{:.1%}"),
    ("Ending equity ($)", "ending_equity", "${:,.2f}"),
]


def _fmt(val, spec):
    try:
        return spec.format(val)
    except (ValueError, KeyError):
        return str(val)


def print_table(legacy: dict, new: dict) -> None:
    width = 22
    print("\n" + "=" * 64)
    print("BENCHMARK: original strategy  vs  rebuilt system (out-of-sample)")
    print("=" * 64)
    print(f"{'Metric':<20}{'OLD (legacy)':>{width}}{'NEW (rebuilt)':>{width}}")
    print("-" * 64)
    for label, key, spec in ROWS:
        print(f"{label:<20}{_fmt(legacy.get(key, 0), spec):>{width}}"
              f"{_fmt(new.get(key, 0), spec):>{width}}")
    print("=" * 64)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-06-01")
    ap.add_argument("--capital", type=float, default=1000.0)
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--no-tune", action="store_true")
    args = ap.parse_args()

    data = load_ohlcv(args.symbol, args.start, args.end)
    print(f"[bench] Loaded {len(data)} bars of {args.symbol} "
          f"({data.index[0].date()} -> {data.index[-1].date()})")

    # ---- Legacy baseline ------------------------------------------------- #
    legacy_metrics, _, _ = run_legacy_baseline(data, starting_capital=args.capital)

    # ---- New system ------------------------------------------------------ #
    feat, X, y = prepare_dataset(data)
    train_end, split = purged_holdout_split(len(X))
    X_train, y_train = X.iloc[:train_end], y.iloc[:train_end]
    X_hold = X.iloc[split:]
    hold_idx = X_hold.index

    strat = train_strategy(
        X_train, y_train, n_splits=5, n_trials=args.trials, tune=not args.no_tune
    )
    proba_hold = pd.Series(strat.predict_proba(X_hold), index=hold_idx)
    df_hold = feat.loc[hold_idx]

    result = run_backtest(
        df_hold, proba_hold, strat.threshold,
        cfg=RiskConfig(), starting_capital=args.capital,
    )
    print(f"[bench] New system holdout: {result}")

    print_table(legacy_metrics, result.metrics)
    print("\nNotes:")
    print("  * Legacy figures include the look-ahead leaks described in legacy.py")
    print("    (same-bar entry + test-set threshold), so its returns are optimistic.")
    print("  * New figures are net of fees + slippage with next-bar execution and")
    print(f"    a hard 1.5% risk cap; circuit breaker tripped on "
          f"{result.breaker_trips} day(s).")


if __name__ == "__main__":
    main()
