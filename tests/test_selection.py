"""
Tests for the OOS-trade-count gate in selection.pick_best.

The gate used to be a flat `oos_trades >= min_trades` (default 30) regardless
of how frequently a strategy trades. That is unfair across regimes: a
20-day-hold swing strategy in a 2-year OOS window can only complete a
few dozen trades even trading back-to-back, while an hourly strategy can
complete thousands. These tests cover the scaled replacement in
`selection._required_oos_trades` and its wiring into `pick_best`.
"""
import json

import pandas as pd

from selection import _required_oos_trades, pick_best


def _row(spec: dict) -> pd.Series:
    return pd.Series({"spec_json": json.dumps(spec)})


def test_daily_swing_strategy_gets_a_lowered_requirement():
    # ~2-year OOS window (lookback_days * 0.30 == 730 days) and a 20-day hold:
    # round(730 / 20 * 0.5) == 18, well under the flat ceiling of 30.
    spec = {"lookback_days": 730 / 0.30, "holding_period_days": 20}
    assert _required_oos_trades(_row(spec), ceiling=30) == 18


def test_high_frequency_strategy_is_capped_at_the_ceiling():
    # A short holding period implies a huge theoretical trade capacity; the
    # gate must never demand *more* evidence than today's flat rule.
    spec = {"lookback_days": 730, "holding_period_days": 0.5}
    assert _required_oos_trades(_row(spec), ceiling=30) == 30


def test_requirement_never_drops_below_the_statistical_floor():
    # A very long hold relative to the window would compute a required count
    # under 10; the floor exists because below ~10 OOS trades there is no
    # evidence either way.
    spec = {"lookback_days": 400, "holding_period_days": 500}
    assert _required_oos_trades(_row(spec), ceiling=30) == 10


def test_missing_holding_period_falls_back_to_flat_ceiling():
    spec = {"lookback_days": 730}  # no holding_period_days
    assert _required_oos_trades(_row(spec), ceiling=30) == 30


def test_missing_lookback_days_falls_back_to_flat_ceiling():
    spec = {"holding_period_days": 20}  # no lookback_days
    assert _required_oos_trades(_row(spec), ceiling=30) == 30


def test_missing_spec_json_falls_back_to_flat_ceiling():
    assert _required_oos_trades(pd.Series({}), ceiling=30) == 30


def test_non_positive_fields_fall_back_to_flat_ceiling():
    spec = {"lookback_days": 0, "holding_period_days": 20}
    assert _required_oos_trades(_row(spec), ceiling=30) == 30
    spec = {"lookback_days": 730, "holding_period_days": -5}
    assert _required_oos_trades(_row(spec), ceiling=30) == 30


def test_custom_ceiling_is_respected_as_the_upper_bound():
    # min_trades stays the caller-facing override/ceiling: a caller that
    # tightens it to 20 should never see a scaled requirement above 20.
    spec = {"lookback_days": 730, "holding_period_days": 0.5}
    assert _required_oos_trades(_row(spec), ceiling=20) == 20


def _base_row(**overrides) -> dict:
    row = {
        "strategy_id": "s1",
        "symbol": "SPY",
        "ts": "2026-01-01",
        "passes_filters": 1,
        "beats_market": 1,
        "oos_sharpe": 1.2,
        "oos_return_pct": 10.0,
        "oos_win_rate_pct": 55.0,
        "oos_max_drawdown_pct": -5.0,
        "oos_expectancy_pct": 0.3,
        "degradation": 0.1,
        "oos_trades": 18,
        "oos_bull_trades": 9,
        "oos_bear_trades": 9,
        "oos_bull_pnl": 100.0,
        "oos_bear_pnl": 50.0,
        "oos_bull_bear_profitable": 1,
        "global_lockbox_status": "complete",
        "global_lockbox_pass": 1,
        "spec_json": json.dumps({}),
    }
    row.update(overrides)
    return row


def test_pick_best_admits_low_frequency_strategy_under_scaled_gate(monkeypatch):
    # 18 OOS trades would fail the old flat min_trades=30 gate outright, but
    # is exactly what a 20-day-hold strategy over a 2-year OOS window can be
    # expected to produce.
    spec = {"lookback_days": 730 / 0.30, "holding_period_days": 20}
    rows = pd.DataFrame([_base_row(spec_json=json.dumps(spec), oos_trades=18)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    result = pick_best("unused.db")
    assert not result.empty
    assert result.iloc[0]["required_oos_trades"] == 18


def test_pick_best_still_rejects_low_frequency_strategy_below_its_own_bar(monkeypatch):
    spec = {"lookback_days": 730 / 0.30, "holding_period_days": 20}
    rows = pd.DataFrame([_base_row(spec_json=json.dumps(spec), oos_trades=10)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert pick_best("unused.db").empty


def test_pick_best_admits_a_strategy_that_loses_in_bear_trades(monkeypatch):
    # The "profitable in BOTH regimes" restraint was removed: a strategy that
    # traded in both a bull and a bear regime but lost money in the bear one is
    # no longer disqualified, so long as it clears every other gate.
    rows = pd.DataFrame([_base_row(
        oos_trades=35, oos_bear_pnl=-1.0, oos_bull_bear_profitable=0
    )])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert not pick_best("unused.db").empty


def test_pick_best_still_requires_both_regime_coverage(monkeypatch):
    # The milder regime-COVERAGE floor stays: an OOS window that never exercised
    # the strategy in a bear regime (no bear trades) is still rejected.
    rows = pd.DataFrame([_base_row(oos_trades=35, oos_bear_trades=0)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert pick_best("unused.db").empty


def test_pick_best_rejects_risk_pass_that_did_not_beat_market(monkeypatch):
    rows = pd.DataFrame([_base_row(oos_trades=35, beats_market=0)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert pick_best("unused.db").empty


def test_pick_best_rejects_legacy_row_without_benchmark_evidence(monkeypatch):
    row = _base_row(oos_trades=35)
    row.pop("beats_market")
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: pd.DataFrame([row]))
    assert pick_best("unused.db").empty


def test_pick_best_rejects_legacy_row_without_lockbox_evidence(monkeypatch):
    row = _base_row(oos_trades=35)
    row.pop("global_lockbox_status")
    row.pop("global_lockbox_pass")
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: pd.DataFrame([row]))
    assert pick_best("unused.db").empty


def test_pick_best_keeps_flat_gate_for_rows_without_spec_fields(monkeypatch):
    # Legacy rows (or specs missing the new fields) must behave exactly as
    # before: flat min_trades=30 ceiling, no scaling.
    rows = pd.DataFrame([_base_row(spec_json=json.dumps({}), oos_trades=18)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert pick_best("unused.db").empty  # 18 < flat 30

    rows = pd.DataFrame([_base_row(spec_json=json.dumps({}), oos_trades=35)])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    result = pick_best("unused.db")
    assert not result.empty
    assert result.iloc[0]["required_oos_trades"] == 30
