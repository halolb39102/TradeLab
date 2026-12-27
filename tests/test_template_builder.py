"""main's template parameter-search builder (the --use-templates path)."""
from types import SimpleNamespace

import pytest

import builder_agent
from builder_agent import (
    canonical_signal_timeframe,
    data_interval_for_timeframe,
    evaluate,
    holding_period_bars,
    resample_to_signal_timeframe,
    split_global_lockbox,
    split_three_way,
    walk_forward_folds,
)
from tests._strategies import synthetic_ohlcv

SPEC = {
    "name": "MA Crossover", "family": "trend", "universe": ["SPY"],
    "timeframe": "1d", "template": "ma_crossover",
}


def test_three_way_split_purges_max_holding_period_at_both_boundaries():
    df = synthetic_ohlcv(n=1000)
    is_df, oos_df, holdout_df = split_three_way(df, purge_bars=7)
    positions = {stamp: i for i, stamp in enumerate(df.index)}
    assert positions[oos_df.index[0]] - positions[is_df.index[-1]] == 8
    assert positions[holdout_df.index[0]] - positions[oos_df.index[-1]] == 8
    assert len(is_df) == 500 and len(oos_df) == 293 and len(holdout_df) == 193


def test_walk_forward_folds_apply_the_same_embargo():
    df = synthetic_ohlcv(n=1000)
    positions = {stamp: i for i, stamp in enumerate(df.index)}
    folds = walk_forward_folds(df, n_folds=3, purge_bars=5)
    assert len(folds) == 3
    for train, test in folds:
        assert positions[test.index[0]] - positions[train.index[-1]] == 6
        assert test.index.max() < df.index[800]


def test_holding_period_converts_calendar_days_to_intraday_bars():
    import pandas as pd

    index = pd.date_range("2026-01-01", periods=72, freq="h")
    assert holding_period_bars({"holding_period_days": 2}, index) == 48
    assert holding_period_bars(
        {"holding_period_days": 20}, index,
        {"max_hold": 9, "use_time_exit": True},
    ) == 9


def test_global_lockbox_is_removed_before_research_splits():
    import pandas as pd

    df = synthetic_ohlcv(n=700)
    cutoff = pd.Timestamp(df.index.max()) - pd.DateOffset(months=6)
    research, lockbox, actual = split_global_lockbox(df, start=cutoff)
    assert actual == cutoff
    assert research.index.max() < cutoff <= lockbox.index.min()
    assert len(research) + len(lockbox) == len(df)


@pytest.mark.parametrize(
    "timeframe, expected",
    [
        # Daily / coarse / unspecified -> long-history daily bars.
        ("Daily", "1d"),
        ("daily", "1d"),
        ("1D", "1d"),
        ("1d", "1d"),
        ("d", "1d"),
        ("EOD", "1d"),
        ("end of day", "1d"),
        ("weekly", "1d"),
        ("1w", "1d"),
        ("1wk", "1d"),
        ("monthly", "1d"),
        ("1mo", "1d"),
        ("quarterly", "1d"),
        ("swing", "1d"),
        ("position trade", "1d"),
        ("", "1d"),
        (None, "1d"),
        ("   ", "1d"),
        ("gibberish", "1d"),
        (123, "1d"),
        # Intraday provider intervals preserve exact supported cadences; larger
        # hourly signals fetch 1h and are resampled locally.
        ("1h", "1h"),
        ("4h", "1h"),
        ("4-hour", "1h"),
        ("4 hour", "1h"),
        ("hourly", "1h"),
        ("Hourly", "1h"),
        ("60m", "60m"),
        ("15m", "15m"),
        ("15min", "15m"),
        ("30 min", "30m"),
        ("5-minute", "5m"),
        ("intraday", "1h"),
        ("Intra-day", "1h"),
        ("scalping", "5m"),
        ("tick", "5m"),
    ],
)
def test_data_interval_for_timeframe(timeframe, expected):
    assert data_interval_for_timeframe(timeframe) == expected


def test_signal_timeframe_preserves_coarse_and_intraday_requirements():
    assert canonical_signal_timeframe("4-hour") == "4h"
    assert canonical_signal_timeframe("weekly") == "1w"
    assert canonical_signal_timeframe("monthly") == "1mo"
    assert canonical_signal_timeframe("15 minutes") == "15m"


def test_hourly_source_bars_are_resampled_to_four_hour_strategy_bars():
    import pandas as pd

    index = pd.date_range("2026-01-01", periods=12, freq="h")
    frame = pd.DataFrame({
        "Open": range(12),
        "High": [value + 2 for value in range(12)],
        "Low": [value - 1 for value in range(12)],
        "Close": [value + 1 for value in range(12)],
        "Volume": [10] * 12,
    }, index=index)
    result = resample_to_signal_timeframe(frame, "4h")
    assert len(result) == 3
    assert result.iloc[0]["Open"] == 0
    assert result.iloc[0]["High"] == 5
    assert result.iloc[0]["Low"] == -1
    assert result.iloc[0]["Close"] == 4
    assert result.iloc[0]["Volume"] == 40


def test_split_three_way_is_chronological():
    df = synthetic_ohlcv(n=1000)
    is_df, oos_df, holdout = split_three_way(df, is_frac=0.5, oos_frac=0.3)
    assert len(is_df) == 500 and len(oos_df) == 300 and len(holdout) == 200
    assert is_df.index[-1] < oos_df.index[0] < holdout.index[0]


def test_walk_forward_folds_geometry_is_chronological_and_holdout_safe():
    df = synthetic_ohlcv(n=5000)
    holdout_start = int(len(df) * 0.80)
    folds = walk_forward_folds(df, n_folds=3, train_frac=0.6)

    assert len(folds) == 3
    prev_test_end_ts = None
    for train_df, test_df in folds:
        # Each fold is chronological (train strictly precedes its own test).
        assert train_df.index[-1] < test_df.index[0]
        # No fold -- train OR test -- may touch the final-20% holdout.
        assert test_df.index[-1] < df.index[holdout_start]
        assert train_df.index[-1] < df.index[holdout_start]
        # Test windows are non-overlapping and strictly advancing in time.
        if prev_test_end_ts is not None:
            assert test_df.index[0] > prev_test_end_ts
        prev_test_end_ts = test_df.index[-1]

    # Test windows tile the tail of the non-holdout region up to the holdout edge.
    assert folds[-1][1].index[-1] == df.index[holdout_start - 1]
    # Training block is a fixed-size rolling window that slides forward each fold.
    assert len({len(train_df) for train_df, _ in folds}) == 1
    assert folds[0][0].index[0] < folds[1][0].index[0] < folds[2][0].index[0]


def test_walk_forward_folds_short_history_falls_back_to_single_is_oos_split():
    # < ~500 non-holdout bars: degrade to today's single IS/OOS split so
    # hourly/short-history strategies behave exactly as before.
    df = synthetic_ohlcv(n=400)
    folds = walk_forward_folds(df, n_folds=3, train_frac=0.6)
    assert len(folds) == 1
    is_df, oos_df, holdout = split_three_way(df)
    train_df, test_df = folds[0]
    assert train_df.equals(is_df)
    assert test_df.equals(oos_df)
    # The fallback still never returns the holdout window.
    assert test_df.index[-1] < holdout.index[0]


def test_template_evaluate_returns_main_result_shape():
    # The trend template's audited max holding period is 120 bars, so enough
    # history is required for two full purge gaps plus the six-month lockbox.
    df = synthetic_ohlcv(n=1500)
    result = evaluate(df, SPEC, max_trials=4)
    assert result["template"] == "ma_crossover"
    assert result["decision"] in {"keep", "discard"}
    for k in ("oos_sharpe", "oos_trades", "oos_max_drawdown_pct",
              "degradation", "passes_filters", "score", "trial_records"):
        assert k in result
    assert len(result["trial_records"]) >= 1


def test_template_evaluate_does_not_adopt_score_only_candidate(monkeypatch):
    df = synthetic_ohlcv(n=700)

    monkeypatch.setattr(
        builder_agent,
        "resolve_template",
        lambda _spec: ("ma_crossover", {}, {"marker": [1, 2]}),
    )
    monkeypatch.setattr(
        builder_agent,
        "_score_candidate",
        lambda _is_result, _oos_result, trial_count: 100.0 if trial_count == 2 else 0.0,
    )

    metrics_by_call = iter(
        [
            {"sharpe": 1.2, "return_pct": 12.0, "sortino": 1.0, "max_drawdown_pct": -5.0,
             "win_rate_pct": 55.0, "num_trades": 40, "expectancy_pct": 0.8},
            {"sharpe": 1.0, "return_pct": 10.0, "sortino": 0.9, "max_drawdown_pct": -5.0,
             "win_rate_pct": 54.0, "num_trades": 40, "expectancy_pct": 0.7},
            {"sharpe": 0.9, "return_pct": 30.0, "sortino": 2.0, "max_drawdown_pct": -3.0,
             "win_rate_pct": 80.0, "num_trades": 50, "expectancy_pct": 3.0},
            {"sharpe": 0.8, "return_pct": 28.0, "sortino": 2.0, "max_drawdown_pct": -3.0,
             "win_rate_pct": 80.0, "num_trades": 50, "expectancy_pct": 3.0},
            {"sharpe": 0.7, "return_pct": 7.0, "sortino": 0.7, "max_drawdown_pct": -4.0,
             "win_rate_pct": 52.0, "num_trades": 20, "expectancy_pct": 0.4},
            {"sharpe": 0.6, "return_pct": 5.0, "sortino": 0.6, "max_drawdown_pct": -6.0,
             "win_rate_pct": 51.0, "num_trades": 12, "expectancy_pct": 0.3},
        ]
    )

    def fake_backtest(_df, _template, params, cfg=None, eval_start=0):
        return SimpleNamespace(metrics=next(metrics_by_call), params=params)

    monkeypatch.setattr(builder_agent, "run_backtest", fake_backtest)

    result = evaluate(df, SPEC, max_trials=2)

    assert result["params"]["marker"] == 1
    assert result["oos_sharpe"] == 1.0
    assert result["trial_records"][1]["accepted"] is False


def test_oos_fitness_rewards_profit_and_win_rate_without_sacrificing_robustness():
    best = {
        "is_sharpe": 1.1, "oos_sharpe": 1.0, "oos_trades": 40,
        "oos_return_pct": 5.0, "oos_win_rate_pct": 50.0,
        "oos_expectancy_pct": 0.5,
    }
    improved = {
        "is_sharpe": 1.1, "oos_sharpe": 0.95, "oos_trades": 45,
        "oos_return_pct": 18.0, "oos_win_rate_pct": 66.0,
        "oos_expectancy_pct": 1.1,
    }
    fragile_win_rate = {
        "is_sharpe": 1.1, "oos_sharpe": 0.3, "oos_trades": 45,
        "oos_return_pct": 18.0, "oos_win_rate_pct": 90.0,
        "oos_expectancy_pct": 0.1,
    }

    assert builder_agent.accept_candidate(improved, best)
    assert not builder_agent.accept_candidate(fragile_win_rate, best)


def test_trade_floor_penalty_dominates_below_floor_and_is_zero_above():
    floor = builder_agent.min_required_trades(None)  # 30
    assert builder_agent.trade_floor_penalty(floor) == 0.0
    assert builder_agent.trade_floor_penalty(floor + 10) == 0.0
    # A near-zero-trade candidate is penalized more than any realistic Sharpe edge,
    # and the penalty grows monotonically as trades fall.
    assert builder_agent.trade_floor_penalty(4) > 1.0
    assert builder_agent.trade_floor_penalty(4) > builder_agent.trade_floor_penalty(20)


def test_accept_candidate_replaces_trade_starved_incumbent():
    # Incumbent has a great Sharpe but only 4 OOS trades -> unshippable (below the
    # 30 floor). A lower-Sharpe candidate that CLEARS the floor is the only one
    # that can pass the gate, so it must replace the starved incumbent even though
    # the Sharpe-robustness guard would normally block the drop.
    starved = {
        "is_sharpe": 0.9, "oos_sharpe": 0.80, "oos_trades": 4,
        "oos_return_pct": 6.0, "oos_win_rate_pct": 55.0, "oos_expectancy_pct": 0.5,
    }
    viable = {
        "is_sharpe": 0.6, "oos_sharpe": 0.34, "oos_trades": 44,
        "oos_return_pct": 20.0, "oos_win_rate_pct": 52.0, "oos_expectancy_pct": 0.4,
    }
    assert builder_agent.accept_candidate(viable, starved)
    # A still-below-floor candidate is never accepted, even over a starved incumbent.
    still_starved = {
        "is_sharpe": 0.9, "oos_sharpe": 0.9, "oos_trades": 5,
        "oos_return_pct": 7.0, "oos_win_rate_pct": 60.0, "oos_expectancy_pct": 0.6,
    }
    assert not builder_agent.accept_candidate(still_starved, starved)


def test_min_required_trades_scales_with_sample_size():
    # Dense (intraday) windows must still clear the 30 statistical target.
    assert builder_agent.min_required_trades(60_000) == 30
    assert builder_agent.min_required_trades(1_400) == 30
    # Sparse daily windows scale down to the credibility floor, not below it.
    assert builder_agent.min_required_trades(530) == builder_agent.MIN_TRADES_FLOOR
    assert builder_agent.min_required_trades(0) == 30
    assert builder_agent.min_required_trades(None) == 30


def test_low_frequency_daily_candidate_accepted_under_scaled_gate():
    best = {
        "is_sharpe": 1.1, "oos_sharpe": 1.0, "oos_trades": 18,
        "oos_return_pct": 5.0, "oos_win_rate_pct": 50.0, "oos_expectancy_pct": 0.5,
    }
    cand = {
        "is_sharpe": 1.1, "oos_sharpe": 1.05, "oos_trades": 18,
        "oos_return_pct": 9.0, "oos_win_rate_pct": 58.0, "oos_expectancy_pct": 0.9,
    }
    # 18 trades fails the flat-30 gate but clears the scaled daily floor (~530 bars).
    assert not builder_agent.accept_candidate(cand, best)
    assert builder_agent.accept_candidate(cand, best, oos_bars=530)


def test_trend_filter_disable_increases_entries():
    from strategy_templates import generate_signals
    df = synthetic_ohlcv(n=1500)
    base = {"rsi_period": 2, "oversold": 30, "exit_rsi": 55, "max_hold": 8}
    gated = generate_signals(df, "rsi_reversion", {**base, "trend_window": 200})
    ungated = generate_signals(df, "rsi_reversion", {**base, "trend_window": 1})
    # Disabling the trend filter can only admit more (or equal) entry signals.
    assert int(ungated["entry"].sum()) >= int(gated["entry"].sum())
    assert int(ungated["entry"].sum()) > 0


def test_sharpe_annualization_tracks_bar_frequency():
    import numpy as np
    import pandas as pd
    from strategy import compute_metrics

    # At least one closed trade: with zero trades compute_metrics deliberately
    # zeroes the risk-adjusted metrics (no evidence of an edge).
    trades = pd.DataFrame({"return_pct": [1.0], "pnl": [100.0]})
    rng = np.random.default_rng(0)
    steps = rng.normal(0.0005, 0.01, size=2000)
    curve = 10_000 * np.cumprod(1 + steps)

    daily = pd.Series(curve, index=pd.date_range("2020-01-01", periods=2000, freq="B"))
    hourly = pd.Series(curve, index=pd.date_range("2020-01-01", periods=2000, freq="h"))

    sharpe_daily = compute_metrics(daily, trades, 10_000)["sharpe"]
    sharpe_hourly = compute_metrics(hourly, trades, 10_000)["sharpe"]
    # Identical per-bar returns annualize higher when bars are more frequent.
    assert sharpe_hourly > sharpe_daily > 0


def test_zero_trades_zeroes_risk_adjusted_metrics():
    import numpy as np
    import pandas as pd
    from strategy import compute_metrics

    empty_trades = pd.DataFrame(columns=["return_pct", "pnl"])
    curve = 10_000 * np.cumprod(1 + np.full(500, 0.001))
    equity = pd.Series(curve, index=pd.date_range("2020-01-01", periods=500, freq="B"))

    m = compute_metrics(equity, empty_trades, 10_000)
    assert m["num_trades"] == 0
    assert m["sharpe"] == 0.0 and m["sortino"] == 0.0
    # The equity curve itself is still reported truthfully.
    assert m["return_pct"] > 0


def test_degenerate_equity_curve_sharpe_is_clamped():
    import numpy as np
    import pandas as pd
    from strategy import compute_metrics

    trades = pd.DataFrame({"return_pct": [0.01], "pnl": [1.0]})
    # Tiny but nonzero variance around a steady drift: raw Sharpe explodes.
    rng = np.random.default_rng(1)
    steps = 0.0001 + rng.normal(0.0, 1e-7, size=500)
    curve = 10_000 * np.cumprod(1 + steps)
    equity = pd.Series(curve, index=pd.date_range("2020-01-01", periods=500, freq="B"))

    m = compute_metrics(equity, trades, 10_000)
    assert -10.0 <= m["sharpe"] <= 10.0
    assert -10.0 <= m["sortino"] <= 10.0


def test_template_buy_and_hold_sharpe_matches_the_engine_sharpe():
    import pandas as pd
    import pytest

    import builder_agent
    from financial_metrics import compute_financial_metrics
    from tests._strategies import synthetic_ohlcv

    df = synthetic_ohlcv(n=300)
    equity = df["Close"] / df["Close"].iloc[0] * 100_000
    engine = compute_financial_metrics(equity, pd.DataFrame([{"return_pct": 1.0, "pnl": 1.0}]), 100_000)
    assert builder_agent._buy_and_hold_sharpe(df["Close"]) == pytest.approx(engine["sharpe"])


def test_template_path_beats_market_on_return_or_sharpe():
    import builder_agent

    assert builder_agent.beats_benchmark(2.0, 10.0, 1.5, 0.5)       # out-Sharpes it
    assert builder_agent.beats_benchmark(12.0, 10.0, 0.1, 0.9)      # out-returns it
    assert not builder_agent.beats_benchmark(2.0, 10.0, 1.5, 0.0)   # no benchmark Sharpe: return only
