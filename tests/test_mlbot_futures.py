"""
tests/test_futures_smoke.py
===========================
End-to-end smoke test for the futures path.

Downloads `ES=F` daily data (falling back to data.py's offline synthetic series
when the network is unavailable, so this is safe to run anywhere), splits it
IS / OOS / holdout, runs a trivial strategy through the backtest engine on the
OOS slice using the ES=F contract spec, and confirms the metrics come back
populated and finite.

Run either way:
    pytest tests/test_futures_smoke.py
    python tests/test_futures_smoke.py
"""
from __future__ import annotations

import math
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mlbot.data import get_contract_spec, load_ohlcv  # noqa: E402
from mlbot.risk import Instrument, RiskConfig  # noqa: E402
from mlbot.strategy import run_backtest  # noqa: E402
from mlbot.train import prepare_dataset  # noqa: E402

SYMBOL = "ES=F"


def _split_is_oos_holdout(n: int) -> tuple[slice, slice, slice]:
    """60% in-sample / 20% out-of-sample / 20% holdout, in time order."""
    i1, i2 = int(n * 0.6), int(n * 0.8)
    return slice(0, i1), slice(i1, i2), slice(i2, n)


def test_es_futures_oos_backtest_returns_metrics() -> None:
    # --- data: ES=F is a known futures contract -------------------------- #
    spec = get_contract_spec(SYMBOL)
    assert spec is not None, "ES=F must be in CONTRACT_SPECS"
    assert {"point_value", "tick_size", "margin"} <= set(spec)

    data = load_ohlcv(SYMBOL)  # futures -> period='10y' fetch, synthetic fallback
    assert len(data) > 300, "need a meaningful history to split three ways"

    feat, X, y = prepare_dataset(data)
    _, oos, _ = _split_is_oos_holdout(len(X))
    oos_idx = X.iloc[oos].index
    assert len(oos_idx) > 30, "OOS slice should be non-trivial"

    # --- trivial strategy: take roughly the top-decile bars by a cheap,
    #     causal score so trades actually fire on the OOS slice ------------ #
    score = feat.loc[oos_idx, "log_ret_5"].rank(pct=True)
    proba = score.fillna(0.0)
    threshold = 0.90

    instrument = Instrument.from_spec(spec)
    cfg = RiskConfig(commission_per_trade=5.0)  # $5/contract/fill, not a percentage

    result = run_backtest(
        feat.loc[oos_idx], proba, threshold,
        cfg=cfg, starting_capital=100_000.0, instrument=instrument,
    )

    # --- metrics must come back, fully populated and finite -------------- #
    m = result.metrics
    for key in ("num_trades", "win_rate", "profit_factor", "total_return",
                "cagr", "sharpe", "max_drawdown", "ending_equity"):
        assert key in m, f"missing metric {key}"
    assert isinstance(m["num_trades"], int)
    for key in ("sharpe", "total_return", "max_drawdown", "ending_equity"):
        assert not math.isnan(m[key]), f"{key} is NaN"
    assert m["ending_equity"] > 0
    assert len(result.equity_curve) == len(oos_idx)

    # If any trade fired it must be sized in whole contracts.
    if len(result.trades):
        sizes = result.trades["size"].to_numpy(float)
        assert np.all(sizes == np.floor(sizes)), "futures must trade whole contracts"

    print(f"[smoke] {SYMBOL}: spec={spec}")
    print(f"[smoke] OOS bars={len(oos_idx)}  trades={m['num_trades']}  "
          f"sharpe={m['sharpe']:.2f}  ending_equity=${m['ending_equity']:,.0f}")


def test_entry_bar_stop_is_recorded_and_final_position_is_closed() -> None:
    idx = pd.date_range("2026-01-01", periods=3, freq="D")
    frame = pd.DataFrame(
        {
            "Open": [100.0, 100.0, 100.0],
            "High": [101.0, 101.0, 101.0],
            "Low": [99.0, 80.0, 99.0],
            "Close": [100.0, 100.0, 100.0],
            "ATR": [10.0, 10.0, 10.0],
        },
        index=idx,
    )
    result = run_backtest(
        frame,
        pd.Series([1.0, 0.0, 0.0], index=idx),
        threshold=0.5,
        starting_capital=1_000.0,
    )
    assert result.metrics["num_trades"] == 1
    assert result.trades.iloc[0]["reason"] == "STOP"
    assert result.trades.iloc[0]["exit_date"] == idx[1]

    end_frame = frame.iloc[:2].copy()
    end_frame.loc[idx[1], "Low"] = 99.0
    end_result = run_backtest(
        end_frame,
        pd.Series([1.0, 0.0], index=end_frame.index),
        threshold=0.5,
        starting_capital=1_000.0,
    )
    assert end_result.metrics["num_trades"] == 1
    assert end_result.trades.iloc[0]["reason"] == "END"


if __name__ == "__main__":
    test_es_futures_oos_backtest_returns_metrics()
    print("OK: futures smoke test passed.")


def test_final_holdout_split_purges_labels_that_peek_into_the_holdout():
    from mlbot.train import LABEL_HORIZON, purged_holdout_split

    train_end, holdout_start = purged_holdout_split(1000)
    assert holdout_start == 800
    # The last training label's barrier window (LABEL_HORIZON bars ahead) must
    # end before the holdout begins, or holdout prices decide training labels.
    assert train_end - 1 + LABEL_HORIZON < holdout_start
