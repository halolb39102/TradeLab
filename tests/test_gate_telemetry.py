"""Gate-funnel telemetry: funnel counts, nearest near-miss, trade/Sharpe frontier."""

import gate_telemetry as gt


def _row(**kw):
    base = dict(
        cycle_number=3, oos_return_pct=5.0, oos_sharpe=0.6, oos_max_drawdown_pct=-10.0,
        oos_trades=40, degradation=0.2, oos_expectancy_pct=0.3, beats_market=1,
        oos_bull_trades=20, oos_bear_trades=20,
        strategy_id="s", symbol="SPY",
    )
    base.update(kw)
    return base


def test_funnel_counts_are_cumulative_monotonic_subsets():
    rows = [_row(), _row(oos_sharpe=0.2), _row(oos_trades=4)]
    counts = gt.funnel_counts(rows)
    passed = [c["passed"] for c in counts]
    assert passed[0] == 3                       # all ran cycles
    assert all(passed[i] >= passed[i + 1] for i in range(len(passed) - 1))  # monotonic
    sharpe_gate = next(c["passed"] for c in counts if c["gate"].startswith("OOS Sharpe"))
    assert sharpe_gate == 2                       # the 0.2-Sharpe row drops out here


def test_nearest_near_miss_prefers_furthest_gate_then_smaller_gap():
    # r_early fails the Sharpe gate (index 2); r_late clears Sharpe/drawdown and
    # fails the trades gate (index 4) -> r_late got further, so it is the nearest.
    r_early = _row(strategy_id="early", oos_sharpe=0.45)
    r_late = _row(strategy_id="late", oos_trades=28)
    nm = gt.nearest_near_miss([r_early, r_late])
    assert nm["strategy_id"] == "late"
    assert nm["stuck_gate"].startswith(">= ")     # the trade-count gate
    assert nm["gap"] == 2.0                        # 30 - 28

    # Two runs stuck at the SAME gate -> the smaller gap wins.
    nm2 = gt.nearest_near_miss([_row(strategy_id="a", oos_sharpe=0.30),
                                _row(strategy_id="b", oos_sharpe=0.48)])
    assert nm2["strategy_id"] == "b"


def test_nearest_near_miss_none_when_all_pass():
    assert gt.nearest_near_miss([_row(), _row()]) is None


def test_frontier_summary_flags_the_bifurcation():
    rows = [
        _row(oos_sharpe=0.8, oos_trades=4),    # high Sharpe, trade-starved
        _row(oos_sharpe=0.34, oos_trades=44),  # floor-clearing, low Sharpe
        _row(oos_sharpe=0.6, oos_trades=35),   # sweet spot (floor + Sharpe>=0.5)
    ]
    fr = gt.frontier_summary(rows)
    assert fr["total"] == 3
    assert fr["floor_clearing"] == 2
    assert fr["sweet_spot"] == 1
    assert fr["high_sharpe_but_trade_starved"] == 1
    assert abs(fr["best_sharpe_among_floor_clearing"] - 0.6) < 1e-9


def test_trade_floor_judges_the_batch_total_not_the_per_asset_average():
    # A 3-asset batch averaging 12 OOS trades per asset has 36 in total: it
    # clears the 30-trade floor even though no single asset reaches 30.
    batch = _row(oos_trades=12, batch_size=3, oos_total_trades=36)
    assert gt._trades(batch) == 36
    assert gt.nearest_near_miss([batch]) is None
    # Rows written before oos_total_trades existed estimate it from the average.
    legacy = _row(oos_trades=12, batch_size=3)
    assert gt._trades(legacy) == 36
    starved = _row(oos_trades=5, batch_size=3, oos_total_trades=15)
    assert gt.nearest_near_miss([starved])["stuck_gate"].startswith(">= 30 OOS trades")


def test_regime_coverage_is_a_funnel_step():
    one_regime = _row(oos_bull_trades=40, oos_bear_trades=0)
    assert gt.nearest_near_miss([one_regime])["stuck_gate"] == "bull + bear regime coverage"
