"""
bot.py
======
Thin entrypoint that wires the modular system together:

    data.py     -> OHLCV loading (live or cached/synthetic)
    features.py -> causal, stationarized feature engineering
    labels.py   -> triple-barrier targets
    train.py    -> purged walk-forward CV + tuning + threshold selection
    strategy.py -> realistic (fees/slippage/next-bar) backtest engine
    risk.py     -> ATR sizing, trailing stop, daily circuit breaker

Run:
    python bot.py                  # train + out-of-sample backtest on SPY
    python bot.py --symbol QQQ
    python bot.py --no-tune        # fast smoke test

Compare against the old strategy with:
    python benchmark.py
"""
from __future__ import annotations

import argparse

import pandas as pd

from mlbot.data import get_contract_spec, load_ohlcv
from mlbot.risk import Instrument, RiskConfig
from mlbot.strategy import run_backtest
from mlbot.train import prepare_dataset, purged_holdout_split, train_strategy


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--symbol", default="SPY")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-06-01")
    ap.add_argument("--capital", type=float, default=None,
                    help="starting capital; defaults to $1,000 cash / $100,000 futures")
    ap.add_argument("--commission", type=float, default=5.0,
                    help="flat $/contract/fill for futures (ignored for cash instruments)")
    ap.add_argument("--trials", type=int, default=40)
    ap.add_argument("--no-tune", action="store_true")
    args = ap.parse_args()

    data = load_ohlcv(args.symbol, args.start, args.end)
    print(f"Loaded {len(data)} bars of {args.symbol}")

    # Futures are sized in whole contracts off their point value and need enough
    # capital to post margin -- so they get their own instrument, dollar-per-trade
    # commission, and a larger default account than the $1,000 cash default.
    spec = get_contract_spec(args.symbol)
    if spec is not None:
        instrument = Instrument.from_spec(spec)
        cfg = RiskConfig(commission_per_trade=args.commission)
        capital = args.capital if args.capital is not None else 100_000.0
        print(f"Futures contract spec: {spec}  |  commission=${args.commission:.2f}/fill")
    else:
        instrument = None
        cfg = RiskConfig()
        capital = args.capital if args.capital is not None else 1_000.0

    feat, X, y = prepare_dataset(data)
    train_end, split = purged_holdout_split(len(X))
    strat = train_strategy(
        X.iloc[:train_end], y.iloc[:train_end],
        n_splits=5, n_trials=args.trials, tune=not args.no_tune,
    )

    hold_idx = X.iloc[split:].index
    proba = pd.Series(strat.predict_proba(X.loc[hold_idx]), index=hold_idx)
    result = run_backtest(
        feat.loc[hold_idx], proba, strat.threshold,
        cfg=cfg, starting_capital=capital, instrument=instrument,
    )

    print("\n=== OUT-OF-SAMPLE PERFORMANCE (net of fees + slippage) ===")
    for k, v in result.metrics.items():
        print(f"  {k:<18}: {v}")
    print(f"  circuit_breaker   : tripped on {result.breaker_trips} day(s)")

    if len(result.trades):
        print("\n=== LAST 10 TRADES ===")
        cols = ["entry_date", "exit_date", "entry", "exit", "pnl", "reason"]
        print(result.trades[cols].tail(10).to_string(index=False))


if __name__ == "__main__":
    main()
