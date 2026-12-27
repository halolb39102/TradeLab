"""
SAFETY-CRITICAL sandbox tests (BUILD-BRIEF task 3 acceptance).

A malicious strategy that imports os / runs os.system must be blocked and must
NOT touch the host; an infinite loop must be killed; a valid strategy must run
and return metrics. These gate everything else in the system.
"""
import os

import pandas as pd
import pytest

from sandbox.runner import compute_trade_digest, run_strategy
from tests._strategies import (
    INFINITE_LOOP,
    MALICIOUS_IMPORT,
    MALICIOUS_OBJGRAPH_OSSYSTEM,
    MALICIOUS_OBJGRAPH_POPEN,
    VALID_SMA,
    write_ohlcv,
)


def test_valid_strategy_returns_metrics(tmp_path):
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(VALID_SMA, data_path, timeout=90)
    assert "error" not in m, m
    for k in ("return_pct", "sharpe", "max_dd_pct", "win_rate_pct", "num_trades"):
        assert k in m
    assert isinstance(m["num_trades"], int)


def test_parameter_sweep_returns_is_selected_parameters(tmp_path):
    data_path = write_ohlcv(str(tmp_path))
    metrics = run_strategy(VALID_SMA, data_path, timeout=90, optimize=True)
    assert "error" not in metrics, metrics
    assert set(metrics["optimized_params"]) == {"n1", "n2"}
    assert metrics["optimized_params"]["n1"] in {8, 10, 12}
    assert metrics["optimized_params"]["n2"] in {24, 30, 36}


def test_malicious_import_is_blocked_and_host_unharmed(tmp_path):
    sentinel = str(tmp_path / "PWNED")
    assert not os.path.exists(sentinel)
    code = MALICIOUS_IMPORT.format(sentinel=sentinel)
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(code, data_path, timeout=30)
    assert "error" in m, "malicious import should fail the run"
    assert not os.path.exists(sentinel), "SANDBOX ESCAPE: host file was created!"


def test_objgraph_popen_escape_is_blocked_and_host_unharmed(tmp_path):
    # An import denylist alone does NOT stop reaching subprocess.Popen via the
    # object graph; the process-creation lockdown must. Regression for the
    # demonstrated escape that ran /bin/sh with no import at all.
    sentinel = str(tmp_path / "PWNED_OBJGRAPH")
    assert not os.path.exists(sentinel)
    code = MALICIOUS_OBJGRAPH_POPEN.format(sentinel=sentinel)
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(code, data_path, timeout=30)
    assert "error" in m, "object-graph Popen escape should fail the run"
    assert not os.path.exists(sentinel), "SANDBOX ESCAPE: host file was created!"


def test_objgraph_os_system_escape_is_blocked_and_host_unharmed(tmp_path):
    # Reaches the live os module via a function's __globals__ and calls
    # os.system. Verifies we patch the posix/nt re-export path, not just `os`.
    sentinel = str(tmp_path / "PWNED_OSSYS")
    assert not os.path.exists(sentinel)
    code = MALICIOUS_OBJGRAPH_OSSYSTEM.format(sentinel=sentinel)
    data_path = write_ohlcv(str(tmp_path))
    run_strategy(code, data_path, timeout=30)
    # os.system itself raises (blocked) rather than spawning; either way the
    # host file must never appear. The run may surface an error or complete with
    # the blocked call swallowed inside init -- the host invariant is what gates.
    assert not os.path.exists(sentinel), "SANDBOX ESCAPE: host file was created!"


def test_infinite_loop_is_killed(tmp_path):
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(INFINITE_LOOP, data_path, timeout=8)
    assert "error" in m  # subprocess timeout or RLIMIT_CPU


def test_missing_contract_class_is_rejected(tmp_path):
    code = ("from backtesting import Strategy\n"
            "class NotTheRightName(Strategy):\n"
            "    def init(self): pass\n"
            "    def next(self): pass\n")
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(code, data_path, timeout=30)
    assert "error" in m and "Strategy_impl" in m["error"]


def test_pandas_file_write_is_blocked_and_host_unharmed(tmp_path):
    sentinel = tmp_path / "PANDAS_WRITE.csv"
    code = f"""
from backtesting import Strategy
import pandas as pd
class Strategy_impl(Strategy):
    def init(self):
        pd.DataFrame({{"x": [1]}}).to_csv(r"{sentinel}")
    def next(self): pass
"""
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(code, data_path, timeout=30)
    assert "error" in m
    assert not sentinel.exists(), "SANDBOX ESCAPE: pandas wrote a host file!"


def test_eval_start_scopes_metrics_to_confirmation_window(tmp_path):
    # Confirmation windows (holdout / global lockbox) are backtested on a slice
    # that PREPENDS warmup bars; eval_start marks where the measured window starts.
    # The reported metrics must reflect ONLY the post-warmup window: fewer-or-equal
    # trades than the full run, and eval_start=0 must be identical to no eval_start.
    data_path = write_ohlcv(str(tmp_path), n=600)
    full = run_strategy(VALID_SMA, data_path, timeout=90)
    identity = run_strategy(VALID_SMA, data_path, timeout=90, eval_start=0)
    windowed = run_strategy(VALID_SMA, data_path, timeout=90, eval_start=520)
    assert "error" not in full and "error" not in windowed, (full, windowed)
    # eval_start=0 is a no-op: same result as an unscoped run.
    assert identity["num_trades"] == full["num_trades"]
    # Scoping to the tail measures only window-opened trades -> a strict subset.
    assert windowed["num_trades"] <= full["num_trades"]
    assert isinstance(windowed["num_trades"], int)
    # An eval_start at/after the end of the data is a safe no-op, never a crash.
    degenerate = run_strategy(VALID_SMA, data_path, timeout=90, eval_start=10_000)
    assert "error" not in degenerate, degenerate
    assert degenerate["num_trades"] == full["num_trades"]


def test_warmup_prefix_recovers_trades_lost_to_cold_start(tmp_path):
    # A frozen strategy on a BARE short window has cold (NaN) indicators over its
    # lookback and under-trades; running the same window WITH a warmup prefix and
    # scoping back to it recovers the trades the cold start suppressed. This is the
    # root-cause fix for finalists failing the num_trades>0 confirmation gate.
    import pandas as pd
    from tests._strategies import synthetic_ohlcv
    full_df = synthetic_ohlcv(n=700, seed=11)
    window = 120
    bare = full_df.iloc[-window:]
    warm = full_df.iloc[-(window + 300):]
    bare_path = str(tmp_path / "bare.parquet")
    warm_path = str(tmp_path / "warm.parquet")
    bare.to_parquet(bare_path)
    warm.to_parquet(warm_path)
    cold = run_strategy(VALID_SMA, bare_path, timeout=90)
    warmed = run_strategy(VALID_SMA, warm_path, timeout=90, eval_start=len(warm) - window)
    assert "error" not in cold and "error" not in warmed, (cold, warmed)
    # Same measured window, but warm indicators never trade LESS than the cold start.
    assert warmed["num_trades"] >= cold["num_trades"]


def test_valid_strategy_includes_trade_digest(tmp_path):
    # End-to-end: the sandboxed child computes and returns the digest itself
    # (see compute_trade_digest's docstring -- it is copied verbatim into the
    # runner script), so this exercises the real subprocess round trip.
    data_path = write_ohlcv(str(tmp_path))
    m = run_strategy(VALID_SMA, data_path, timeout=90)
    assert "error" not in m, m
    assert m["num_trades"] > 0
    digest = m.get("trade_digest")
    assert digest is not None
    assert set(digest["exit_reasons"]) == {"stop", "tp", "signal"}
    assert sum(digest["exit_reasons"].values()) == m["num_trades"]
    assert digest["win_count"] + digest["loss_count"] <= m["num_trades"]
    assert len(digest["worst_trades"]) <= 3
    for trade in digest["worst_trades"]:
        assert set(trade) == {"return_pct", "bars_held"}


def test_delayed_position_close_matches_delayed_sell_fill_and_costs(tmp_path):
    data_path = write_ohlcv(str(tmp_path), n=500)
    source = '''
from backtesting import Strategy
class Strategy_impl(Strategy):
    reward_risk = 2.0
    def init(self): pass
    def next(self):
        if len(self.data) == 205 and not self.position:
            self.buy(size=1)
        elif len(self.data) == 212 and self.position:
            {exit_statement}
'''
    delayed = {"__execution_delay_bars": 1}
    via_close = run_strategy(
        source.format(exit_statement="self.position.close()"), data_path,
        commission=0.003, timeout=90, params=delayed,
    )
    via_sell = run_strategy(
        source.format(exit_statement="self.sell(size=1)"), data_path,
        commission=0.003, timeout=90, params=delayed,
    )
    assert "error" not in via_close, via_close
    assert "error" not in via_sell, via_sell
    assert len(via_close["trades"]) == len(via_sell["trades"]) == 1
    close_trade, sell_trade = via_close["trades"][0], via_sell["trades"][0]
    assert close_trade["entry_ts"] == sell_trade["entry_ts"]
    assert close_trade["exit_ts"] == sell_trade["exit_ts"]
    assert close_trade["pnl"] == pytest.approx(sell_trade["pnl"])
    assert close_trade["return_pct"] == pytest.approx(sell_trade["return_pct"])


def test_same_bar_stop_and_target_collision_fills_stop_first(tmp_path):
    rows = 500
    index = pd.bdate_range("2020-01-01", periods=rows)
    frame = pd.DataFrame({
        "Open": 100.0, "High": 101.0, "Low": 99.0,
        "Close": 100.0, "Volume": 1_000_000.0,
    }, index=index)
    # Entry is submitted on bar 205 and filled on the next open.  On following
    # candles both 95 stop and 105 target are reachable from OHLC alone.
    frame.loc[index[205:210], "High"] = 106.0
    frame.loc[index[205:210], "Low"] = 94.0
    data_path = str(tmp_path / "collision.csv")
    frame.to_csv(data_path)
    code = '''
from backtesting import Strategy
class Strategy_impl(Strategy):
    reward_risk = 2.0
    def init(self): pass
    def next(self):
        if len(self.data) == 205 and not self.position:
            self.buy(size=1, sl=95, tp=105)
'''
    result = run_strategy(code, data_path, commission=0.0, timeout=90)
    assert "error" not in result, result
    assert len(result["trades"]) == 1
    assert result["trades"][0]["return_pct"] < 0
    assert result["trades"][0]["market_mood"] == "Bear"


def _trades(**cols) -> pd.DataFrame:
    return pd.DataFrame(cols)


def test_compute_trade_digest_classifies_stop_tp_and_signal_exits():
    # Long stop-out, long take-profit, long signal exit (no SL/TP hit), and a
    # short stop-out (short stops sit ABOVE entry, so this checks the
    # direction-aware comparison rather than a naive "exit <= SL").
    trades = _trades(
        Size=[10, 10, 10, -10],
        EntryBar=[0, 5, 10, 15],
        ExitBar=[3, 8, 12, 18],
        ExitPrice=[94.0, 110.0, 102.0, 106.0],
        SL=[95.0, 90.0, 90.0, 105.0],
        TP=[120.0, 105.0, 120.0, 90.0],
        ReturnPct=[-0.06, 0.10, 0.02, -0.06],
    )
    digest = compute_trade_digest(trades)
    assert digest["exit_reasons"] == {"stop": 2, "tp": 1, "signal": 1}
    assert digest["win_count"] == 2
    assert digest["loss_count"] == 2
    assert digest["avg_bars_held"] == pytest.approx(2.75)
    assert digest["avg_win_pct"] == pytest.approx(6.0)
    assert digest["avg_loss_pct"] == pytest.approx(-6.0)
    assert len(digest["worst_trades"]) == 3
    # Worst trades sorted ascending by ReturnPct (most negative first).
    assert digest["worst_trades"][0]["return_pct"] <= digest["worst_trades"][1]["return_pct"]
    assert digest["worst_trades"][1]["return_pct"] <= digest["worst_trades"][2]["return_pct"]


def test_compute_trade_digest_handles_missing_sl_tp_columns():
    # No SL/TP columns at all -- every trade must degrade to "signal" rather
    # than raising or misclassifying.
    trades = _trades(
        EntryBar=[0, 5],
        ExitBar=[2, 9],
        ExitPrice=[101.0, 99.0],
        ReturnPct=[0.01, -0.02],
    )
    digest = compute_trade_digest(trades)
    assert digest["exit_reasons"] == {"stop": 0, "tp": 0, "signal": 2}


def test_compute_trade_digest_handles_nan_values_gracefully():
    trades = _trades(
        Size=[10, float("nan")],
        EntryBar=[0, 5],
        ExitBar=[3, float("nan")],
        ExitPrice=[float("nan"), 100.0],
        SL=[95.0, float("nan")],
        TP=[float("nan"), float("nan")],
        ReturnPct=[float("nan"), 0.03],
    )
    digest = compute_trade_digest(trades)
    assert digest is not None
    assert digest["exit_reasons"] == {"stop": 0, "tp": 0, "signal": 2}
    assert digest["win_count"] == 1
    assert digest["loss_count"] == 0


def test_compute_trade_digest_returns_none_on_empty_or_missing_trades():
    assert compute_trade_digest(None) is None
    assert compute_trade_digest(pd.DataFrame()) is None


def test_sanitize_metrics_clamps_and_zeroes_degenerates():
    from sandbox.runner import sanitize_metrics

    # Degenerate equity curve: absurd ratio magnitudes are clamped.
    m = sanitize_metrics({
        "return_pct": -3.0, "sharpe": -257.0, "sortino": 400.0,
        "max_dd_pct": -4.0, "win_rate_pct": 40.0, "num_trades": 12,
        "expectancy_pct": -0.1,
    })
    assert m["sharpe"] == -10.0 and m["sortino"] == 10.0

    # Zero closed trades: risk/trade statistics carry no evidence and are
    # zeroed, while the equity-curve facts survive.
    m = sanitize_metrics({
        "return_pct": 8.0, "sharpe": 0.83, "sortino": 1.2,
        "max_dd_pct": -6.0, "win_rate_pct": 100.0, "num_trades": 0,
        "expectancy_pct": 2.0,
    })
    assert m["sharpe"] == 0.0 and m["sortino"] == 0.0
    assert m["win_rate_pct"] == 0.0 and m["expectancy_pct"] == 0.0
    assert m["return_pct"] == 8.0 and m["max_dd_pct"] == -6.0

    # Non-finite values become 0.0; error dicts pass through untouched.
    m = sanitize_metrics({"return_pct": float("nan"), "sharpe": float("inf"),
                          "num_trades": 3})
    assert m["return_pct"] == 0.0 and m["sharpe"] == 0.0
    assert sanitize_metrics({"error": "boom"}) == {"error": "boom"}
