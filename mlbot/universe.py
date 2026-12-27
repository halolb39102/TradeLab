"""
universe.py
===========
Multi-instrument runner + selector across the full trading universe
(ETFs, stocks, crypto, futures defined in `config.yaml` / `data.UNIVERSE`).

For each instrument it trains the leak-free model on the first 80% and scores
the held-out last 20% (the out-of-sample / OOS slice) through the realistic
backtest engine -- using each futures contract's point value, margin, and a
flat dollar-per-trade commission.

Selection rules (the part that matters when scoring across asset classes):

  * A per-instrument OOS minimum-trade threshold of >= 30. An instrument that
    fired fewer than 30 OOS trades is reported but EXCLUDED from the headline
    score -- its Sharpe is too noisy to trust.
  * The headline number is the MEDIAN OOS Sharpe computed only over instruments
    that fired. Futures (or anything else) that simply don't trigger on a given
    strategy are not counted against it; non-participation is not a penalty.

Usage:
    python universe.py                       # whole universe, fast (no tuning)
    python universe.py --asset-class futures # just the 10 futures
    python universe.py --max-symbols 8 --tune
"""
from __future__ import annotations

import argparse
import math

import numpy as np
import pandas as pd

from mlbot.data import asset_class, get_contract_spec, load_config, load_ohlcv
from mlbot.risk import Instrument, RiskConfig
from mlbot.strategy import run_backtest
from mlbot.train import prepare_dataset, train_strategy

# Per-instrument OOS minimum trade count for an instrument to count toward the
# headline median Sharpe.
MIN_OOS_TRADES = 30

# Asset-class defaults: cash instruments run a small account; futures need
# enough to post margin and are sized in whole contracts off point value.
CASH_CAPITAL = 1_000.0
FUTURES_CAPITAL = 100_000.0
FUTURES_COMMISSION = 5.0


def select_universe(asset_class_filter: str = "all") -> list[str]:
    """Flat list of symbols for the requested asset class ('all' for everything)."""
    uni = load_config()["universe"]
    if asset_class_filter == "all":
        return uni["etfs"] + uni["stocks"] + uni["crypto"] + uni["futures"]
    key = {"etf": "etfs", "etfs": "etfs", "stock": "stocks", "stocks": "stocks",
           "crypto": "crypto", "future": "futures", "futures": "futures"}.get(
        asset_class_filter, asset_class_filter)
    if key not in uni:
        raise ValueError(f"Unknown asset class {asset_class_filter!r}; "
                         f"choose from all/etfs/stocks/crypto/futures.")
    return list(uni[key])


def evaluate_symbol(symbol: str, start: str, end: str,
                    tune: bool = False, trials: int = 30) -> dict | None:
    """
    Train on the first 80%, evaluate the OOS last 20% through the backtest.
    Returns a metrics row, or None if there is not enough data to split/train.
    """
    data = load_ohlcv(symbol, start, end)
    feat, X, y = prepare_dataset(data)
    if len(X) < 250:
        return None
    split = int(len(X) * 0.8)
    if split < 100 or (len(X) - split) < 50 or y.iloc[:split].nunique() < 2:
        return None

    strat = train_strategy(
        X.iloc[:split], y.iloc[:split],
        n_splits=5, n_trials=trials, tune=tune,
    )
    hold_idx = X.iloc[split:].index
    proba = pd.Series(strat.predict_proba(X.loc[hold_idx]), index=hold_idx)

    spec = get_contract_spec(symbol)
    if spec is not None:
        instrument = Instrument.from_spec(spec)
        cfg = RiskConfig(commission_per_trade=FUTURES_COMMISSION)
        capital = FUTURES_CAPITAL
    else:
        instrument = None
        cfg = RiskConfig()
        capital = CASH_CAPITAL

    result = run_backtest(
        feat.loc[hold_idx], proba, strat.threshold,
        cfg=cfg, starting_capital=capital, instrument=instrument,
    )
    m = result.metrics
    return {
        "symbol": symbol,
        "asset_class": asset_class(symbol),
        "oos_trades": m["num_trades"],
        "fired": m["num_trades"] >= MIN_OOS_TRADES,
        "sharpe": m["sharpe"],
        "total_return": m["total_return"],
        "max_drawdown": m["max_drawdown"],
        "win_rate": m["win_rate"],
    }


def median_oos_sharpe(rows: list[dict]) -> float:
    """
    Median OOS Sharpe over ONLY the instruments that fired (>= MIN_OOS_TRADES).
    NaN if nothing fired. Instruments that didn't trigger are not penalized.
    """
    fired = [r["sharpe"] for r in rows if r["oos_trades"] >= MIN_OOS_TRADES]
    return float(np.median(fired)) if fired else float("nan")


def score_universe(symbols: list[str], start: str, end: str,
                   tune: bool = False, trials: int = 30) -> tuple[list[dict], float]:
    rows: list[dict] = []
    for sym in symbols:
        try:
            row = evaluate_symbol(sym, start, end, tune=tune, trials=trials)
        except Exception as exc:  # noqa: BLE001 - one bad symbol shouldn't sink the run
            print(f"[universe] {sym}: skipped ({exc!r})")
            continue
        if row is None:
            print(f"[universe] {sym}: skipped (insufficient data)")
            continue
        flag = "fired" if row["fired"] else f"only {row['oos_trades']} trades (excluded)"
        print(f"[universe] {sym:<8} {row['asset_class']:<7} "
              f"trades={row['oos_trades']:>3}  sharpe={row['sharpe']:>6.2f}  {flag}")
        rows.append(row)
    return rows, median_oos_sharpe(rows)


def print_table(rows: list[dict], headline: float) -> None:
    if not rows:
        print("\nNo instruments evaluated.")
        return
    df = pd.DataFrame(rows).sort_values(
        ["fired", "sharpe"], ascending=[False, False])
    print("\n" + "=" * 78)
    print("UNIVERSE SCAN (out-of-sample, last 20% holdout per instrument)")
    print("=" * 78)
    header = f"{'Symbol':<8}{'Class':<8}{'OOSTrades':>10}{'Sharpe':>9}{'Return':>9}{'MaxDD':>9}{'Fired':>7}"
    print(header)
    print("-" * 78)
    for _, r in df.iterrows():
        print(f"{r['symbol']:<8}{r['asset_class']:<8}{int(r['oos_trades']):>10}"
              f"{r['sharpe']:>9.2f}{r['total_return']:>8.1%}{r['max_drawdown']:>9.1%}"
              f"{('yes' if r['fired'] else 'no'):>7}")
    print("=" * 78)
    n_fired = int(df["fired"].sum())
    print(f"Instruments that fired (>= {MIN_OOS_TRADES} OOS trades): {n_fired}/{len(df)}")
    if math.isnan(headline):
        print("Median OOS Sharpe over fired instruments: n/a (none fired)")
    else:
        print(f"Median OOS Sharpe over fired instruments: {headline:.2f}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asset-class", default="all",
                    help="all | etfs | stocks | crypto | futures")
    ap.add_argument("--start", default="2015-01-01")
    ap.add_argument("--end", default="2026-06-01")
    ap.add_argument("--max-symbols", type=int, default=None,
                    help="cap how many symbols to evaluate (handy for a quick scan)")
    ap.add_argument("--trials", type=int, default=30)
    ap.add_argument("--tune", action="store_true",
                    help="enable Optuna tuning per symbol (slow); default off")
    args = ap.parse_args()

    symbols = select_universe(args.asset_class)
    if args.max_symbols:
        symbols = symbols[: args.max_symbols]
    print(f"[universe] Scoring {len(symbols)} instruments "
          f"({args.asset_class}) | tune={args.tune}")

    rows, headline = score_universe(
        symbols, args.start, args.end, tune=args.tune, trials=args.trials)
    print_table(rows, headline)


if __name__ == "__main__":
    main()
