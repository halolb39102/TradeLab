from __future__ import annotations

import math

import numpy as np
import pandas as pd
import pytest
from types import SimpleNamespace

from financial_metrics import (
    compute_financial_metrics,
    deflated_sharpe_ratio,
    effective_independent_trials,
    probabilistic_sharpe_ratio,
)
from market_regime import MOOD_AVERAGE_COLUMN, MOOD_COLUMN, add_market_mood, mood_performance
from robustness import (
    analyze_template_finalist,
    gate_verdict,
    monte_carlo_analysis,
    parameter_neighborhood,
    probability_backtest_overfitting,
)
from strategy import BacktestConfig, run_backtest


def _equity(n: int = 260) -> pd.Series:
    index = pd.date_range("2024-01-01", periods=n, freq="B")
    returns = np.tile([0.002, -0.001, 0.0015, -0.0005], n // 4 + 1)[:n]
    return pd.Series(100_000 * np.cumprod(1 + returns), index=index)


def _trades() -> pd.DataFrame:
    return pd.DataFrame({
        "return_pct": [2.0, -1.0, 3.0, -0.5, 1.0],
        "pnl": [2000, -1000, 3000, -500, 1000],
        "bars_held": [3, 2, 5, 1, 4],
    })


def test_extended_metrics_are_finite_and_complete():
    metrics = compute_financial_metrics(_equity(), _trades(), 100_000)
    expected = {
        "cagr_pct", "sortino", "calmar", "profit_factor", "payoff_ratio",
        "recovery_factor", "ulcer_index", "max_drawdown_duration", "var_95_pct",
        "cvar_95_pct", "skew", "excess_kurtosis", "longest_loss_streak",
        "exposure_pct", "turnover", "psr", "dsr", "minimum_track_record",
    }
    assert expected <= metrics.keys()
    assert all(np.isfinite(float(metrics[key])) for key in expected)
    assert metrics["cvar_95_pct"] <= metrics["var_95_pct"]


def test_zero_trades_remove_ratio_evidence():
    metrics = compute_financial_metrics(_equity(), pd.DataFrame(), 100_000)
    assert metrics["num_trades"] == 0
    assert metrics["sharpe"] == metrics["sortino"] == 0


def test_psr_and_dsr_are_probabilities_and_dsr_penalizes_trials():
    # Per-period Sharpe 0.1 over a year of daily bars ~ annualized 1.59.
    psr = probabilistic_sharpe_ratio(0.1, 252, 0.0, 0.0)
    dsr = deflated_sharpe_ratio(0.1, 252, 0.0, 0.0, 20)
    assert 0 <= dsr < psr < 1


def test_confidence_metrics_use_the_per_period_sharpe():
    # A year of daily returns with an annualized Sharpe of ~1. PSR fed the
    # annualized figure read ~1.0 for any positive Sharpe; on the per-period
    # Sharpe it is ~0.84, and the track record needed is years, not days.
    rng = np.random.default_rng(11)
    returns = rng.normal(0.0, 0.01, 252)
    returns = returns - returns.mean() + 0.01 / math.sqrt(252)   # Sharpe exactly 1.0 annualized
    equity = pd.Series(100_000 * np.cumprod(1 + returns), index=pd.bdate_range("2023-01-02", periods=252))
    trades = pd.DataFrame([{"return_pct": 1.0, "pnl": 1.0}])
    metrics = compute_financial_metrics(equity, trades, 100_000 / (1 + returns[0]))
    assert 0.9 < metrics["sharpe"] < 1.1
    assert 0.7 < metrics["psr"] < 0.9
    assert metrics["minimum_track_record"] > 252   # bars, i.e. more than a year
    assert metrics["sharpe_ci_low"] < 0 < metrics["sharpe_ci_high"]


def test_effective_trials_collapse_identical_variants_to_one():
    stream = np.linspace(-0.01, 0.01, 500)
    evidence = effective_independent_trials([stream.copy() for _ in range(12)], 12)
    assert evidence["raw_trial_count"] == 12
    assert evidence["average_trial_correlation"] == pytest.approx(1.0)
    assert evidence["effective_trial_count"] == pytest.approx(1.0)


def test_effective_trials_match_requested_correlation_adjustment():
    rng = np.random.default_rng(81)
    common = rng.normal(size=20_000)
    streams = [
        np.sqrt(0.9) * common + np.sqrt(0.1) * rng.normal(size=len(common))
        for _ in range(12)
    ]
    evidence = effective_independent_trials(streams, 12)
    assert evidence["average_trial_correlation"] == pytest.approx(0.9, abs=0.01)
    assert evidence["effective_trial_count"] == pytest.approx(2.1, abs=0.11)


def test_effective_trials_keep_full_penalty_for_independent_or_missing_evidence():
    rng = np.random.default_rng(9)
    independent = rng.normal(size=(12, 20_000))
    full = effective_independent_trials(independent, 12)
    assert full["average_trial_correlation"] == pytest.approx(0.0, abs=0.01)
    assert full["effective_trial_count"] == pytest.approx(12.0, abs=0.11)

    # One observed duplicate pair cannot excuse ten missing return streams;
    # unmeasured pairs conservatively contribute zero correlation.
    partial = effective_independent_trials([independent[0], independent[0]], 12)
    assert partial["effective_trial_count"] > 11.8


def test_effective_trial_dsr_is_less_harsh_but_still_bounded():
    raw = deflated_sharpe_ratio(0.1, 252, 0.0, 0.0, 12)
    effective = deflated_sharpe_ratio(0.1, 252, 0.0, 0.0, 2.1)
    nearly_one = deflated_sharpe_ratio(0.1, 252, 0.0, 0.0, 1.01)
    psr = probabilistic_sharpe_ratio(0.1, 252, 0.0, 0.0)
    assert 0 <= raw < effective <= psr <= 1
    assert nearly_one == pytest.approx(psr)
    metrics = compute_financial_metrics(_equity(), _trades(), 100_000, trial_count=2.1)
    assert metrics["dsr_trial_count"] == pytest.approx(2.1)


def test_template_finalist_uses_effective_not_raw_trials_for_dsr():
    from tests._strategies import synthetic_ohlcv

    data = synthetic_ohlcv(n=300)
    equity = _equity(n=300)
    trades = _trades()
    metrics = compute_financial_metrics(equity, trades, 100_000)
    result = SimpleNamespace(equity_curve=equity, trades=trades, metrics=metrics)

    analysis = analyze_template_finalist(
        data=data,
        oos_data=data.iloc[-100:],
        template="ma_crossover",
        params={"reward_risk": 2.0},
        base_result=result,
        cfg=BacktestConfig(),
        folds=[(data.iloc[:100], data.iloc[100:200])],
        trial_returns=[equity.pct_change().fillna(0.0).to_numpy() for _ in range(12)],
        strategy_id="effective-trials-test",
        asset_class="etf",
        mc_paths=20,
        run_backtest=lambda *_args, **_kwargs: result,
    )
    confidence = analysis["confidence"]
    assert confidence["raw_trial_count"] == 12
    assert confidence["effective_trial_count"] == pytest.approx(1.0)
    assert analysis["base_metrics"]["dsr_trial_count"] == pytest.approx(1.0)


def _benchmark_check(base_metrics: dict) -> dict:
    verdict = gate_verdict({"base_metrics": base_metrics})
    return next(row for row in verdict["checks"] if row["name"] == "primary_benchmark")


def test_primary_benchmark_check_reports_the_gates_own_decision():
    # A strategy the alpha gate passed on Sharpe while trailing buy-and-hold's
    # return must not then show a failed benchmark check in its evidence.
    sharpe_win = {"excess_return_pct": -6.6, "beats_benchmark": True}
    assert _benchmark_check(sharpe_win)["passed"] is True
    return_loss = {"excess_return_pct": 4.0, "beats_benchmark": False}
    assert _benchmark_check(return_loss)["passed"] is False


def test_primary_benchmark_check_falls_back_to_return_for_legacy_analyses():
    assert _benchmark_check({"excess_return_pct": 1.5})["passed"] is True
    assert _benchmark_check({"excess_return_pct": -1.5})["passed"] is False


def test_template_finalist_records_the_gate_benchmark_decision():
    from tests._strategies import synthetic_ohlcv

    data = synthetic_ohlcv(n=300)
    equity = _equity(n=300)
    trades = _trades()
    result = SimpleNamespace(
        equity_curve=equity, trades=trades,
        metrics=compute_financial_metrics(equity, trades, 100_000),
    )
    analysis = analyze_template_finalist(
        data=data,
        oos_data=data.iloc[-100:],
        template="ma_crossover",
        params={"reward_risk": 2.0},
        base_result=result,
        cfg=BacktestConfig(),
        folds=[(data.iloc[:100], data.iloc[100:200])],
        trial_returns=[equity.pct_change().fillna(0.0).to_numpy()],
        strategy_id="benchmark-flag-test",
        asset_class="etf",
        mc_paths=20,
        run_backtest=lambda *_args, **_kwargs: result,
        beats_benchmark=True,
    )
    assert analysis["base_metrics"]["beats_benchmark"] is True
    check = next(row for row in analysis["verdict"]["checks"] if row["name"] == "primary_benchmark")
    assert check["passed"] is True


def test_monte_carlo_is_deterministic_and_histograms_sum_to_paths():
    first = monte_carlo_analysis(_equity(), _trades(), paths=1000, seed=42)
    second = monte_carlo_analysis(_equity(), _trades(), paths=1000, seed=42)
    assert first == second
    assert first["paths"] == 1000
    assert sum(row["count"] for row in first["return_histogram"]) == 1000
    assert sum(row["count"] for row in first["drawdown_histogram"]) == 1000


def test_pbo_is_deterministic_and_bounded():
    rng = np.random.default_rng(7)
    matrix = rng.normal(0.0002, 0.01, size=(6, 240))
    result = probability_backtest_overfitting(matrix)
    assert result["status"] == "complete"
    assert 0 <= result["pbo"] <= 1
    assert result == probability_backtest_overfitting(matrix)


def test_parameter_neighborhood_preserves_reward_risk_and_cap():
    rows = parameter_neighborhood({"fast": 10, "slow": 40, "reward_risk": 2.5}, cap=10)
    assert len(rows) <= 10
    assert all(row["reward_risk"] == 2.5 for row in rows)
    assert any(row["fast"] != 10 for row in rows)


def test_one_bar_stress_delays_template_entries():
    from tests._strategies import synthetic_ohlcv
    data = synthetic_ohlcv(n=400)
    params = {"fast": 5, "slow": 20, "atr_period": 14, "atr_stop_mult": 1.5,
              "reward_risk": 2.0, "max_hold": 10, "trail_atr_mult": 0.0}
    base = run_backtest(data, "ma_crossover", params, cfg=BacktestConfig())
    delayed = run_backtest(data, "ma_crossover", params, cfg=BacktestConfig(execution_delay_bars=1))
    if not base.trades.empty and not delayed.trades.empty:
        assert delayed.trades.iloc[0]["entry_date"] > base.trades.iloc[0]["entry_date"]


def test_template_engine_assumes_stop_before_target_on_ambiguous_bar(monkeypatch):
    index = pd.bdate_range("2020-01-01", periods=500)
    data = pd.DataFrame({
        "Open": 100.0, "High": 101.0, "Low": 99.0,
        "Close": 100.0, "Volume": 1_000_000.0,
    }, index=index)
    data.loc[index[205], ["High", "Low"]] = [106.0, 94.0]

    def signals(frame, _template, _params):
        result = pd.DataFrame(index=frame.index)
        result["entry"] = False
        result["exit"] = False
        result["atr"] = 5.0
        result.loc[index[204], "entry"] = True
        return result

    monkeypatch.setattr("strategy.generate_signals", signals)
    result = run_backtest(data, "ma_crossover", {
        "fast": 5, "slow": 20, "atr_period": 14, "atr_stop_mult": 1.0,
        "reward_risk": 1.0, "max_hold": 10, "trail_atr_mult": 0.0,
    }, cfg=BacktestConfig(commission=0.0, slippage_bps=0.0))
    assert len(result.trades) == 1
    assert result.trades.iloc[0]["reason"] == "STOP"
    assert result.trades.iloc[0]["return_pct"] < 0


def test_flat_and_short_equity_never_emits_nan():
    equity = pd.Series([100.0, 100.0], index=pd.date_range("2025-01-01", periods=2))
    metrics = compute_financial_metrics(equity, pd.DataFrame(), 100.0)
    assert all(np.isfinite(float(value)) for value in metrics.values())


def test_market_mood_uses_only_200_completed_daily_closes():
    index = pd.date_range("2024-01-01", periods=202, freq="D")
    close = np.array([100.0] * 200 + [101.0, 99.0])
    frame = pd.DataFrame({"Close": close}, index=index)
    tagged = add_market_mood(frame)
    assert (tagged[MOOD_COLUMN].iloc[:200] == "Unknown").all()
    assert tagged[MOOD_AVERAGE_COLUMN].iloc[200] == pytest.approx(100.0)
    assert tagged[MOOD_COLUMN].iloc[200] == "Bull"
    # The day-202 line includes the completed day-201 close, never day 202.
    assert tagged[MOOD_AVERAGE_COLUMN].iloc[201] == pytest.approx(100.005)
    assert tagged[MOOD_COLUMN].iloc[201] == "Bear"


def test_intraday_mood_means_200_days_not_200_bars():
    index = pd.date_range("2024-01-01 10:00", periods=402, freq="12h")
    frame = pd.DataFrame({"Close": np.full(len(index), 100.0)}, index=index)
    tagged = add_market_mood(frame)
    # Roughly 201 calendar days are present; the first 200 intraday bars must
    # still be Unknown because they represent only about 100 days.
    assert (tagged[MOOD_COLUMN].iloc[:300] == "Unknown").all()
    assert tagged[MOOD_COLUMN].iloc[-1] == "Bull"


def test_bull_bear_gate_requires_both_groups_and_positive_aggregate_pnl():
    passing = pd.DataFrame({
        "market_mood": ["Bull", "Bull", "Bear"],
        "pnl": [10.0, -2.0, 1.0],
        "return_pct": [1.0, -0.2, 0.1],
    })
    assert mood_performance(passing)["bull_bear_profitable"] is True
    failing = passing.copy()
    failing.loc[2, "pnl"] = -1.0
    assert mood_performance(failing)["bull_bear_profitable"] is False
