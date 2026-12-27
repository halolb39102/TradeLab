"""SQLite results store and spreadsheet export."""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import math
import sqlite3
import os
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse
from zoneinfo import ZoneInfo

import pandas as pd

from assumptions import (
    inferred_assumptions,
    record_assumptions,
    render_assumption_document,
)
from store_schema import init

DEFAULT_DB = "results.db"
PACIFIC = ZoneInfo("America/Los_Angeles")


def connect(db: str | Path = DEFAULT_DB) -> sqlite3.Connection:
    timeout = float(os.environ.get("SQLITE_TIMEOUT_SECONDS", "120"))
    conn = sqlite3.connect(db, timeout=timeout)
    init(conn)
    return conn




def log_run(
    conn: sqlite3.Connection,
    spec: dict[str, Any],
    result: dict[str, Any],
    lock: Any | None = None,
) -> int:
    """
    Insert a run (and its trial iterations) for `spec`/`result`.

    When several processes write the same SQLite file concurrently (the parallel
    strategy-improvement loop), pass a ``multiprocessing.Lock`` so writes are
    serialized and the file cannot be corrupted. Reads are lock-free.
    """
    if lock is not None:
        lock.acquire()
    try:
        return _log_run_locked(conn, spec, result)
    finally:
        if lock is not None:
            lock.release()


def _finite_num(value: Any, default: float = 0.0) -> float:
    """Coerce to float, mapping NaN/inf/None to ``default``.

    SQLite binds a NaN as NULL, which violates the NOT NULL metric columns and
    raises IntegrityError mid-insert, aborting the writer. Sanitizing here keeps a
    degenerate result (e.g. a zero-trade backtest with NaN Sharpe) from crashing
    the run regardless of how it was produced upstream.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _log_run_locked(conn: sqlite3.Connection, spec: dict[str, Any], result: dict[str, Any]) -> int:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    params = result["params"]
    cur = conn.execute(
        """
        INSERT INTO runs (
            ts, strategy_id, name, family, template, symbol, asset_class,
            asset_batch_json, batch_size,
            data_provider, timeframe, source_url, source_title, code_path,
            best_attempt_iteration, best_attempt_oos_sharpe, best_attempt_oos_return_pct,
            worst_attempt_iteration, worst_attempt_oos_sharpe, worst_attempt_oos_return_pct,
            params_json, spec_json, trials, max_trials,
            is_sharpe, is_return_pct, is_max_drawdown_pct, is_trades,
            oos_sharpe, oos_return_pct, oos_max_drawdown_pct, oos_win_rate_pct,
            oos_trades, oos_expectancy_pct,
            holdout_sharpe, holdout_return_pct, holdout_max_drawdown_pct,
            holdout_win_rate_pct, holdout_trades, holdout_expectancy_pct,
            market_return, beats_market, passed_alpha_gate, completed_iterations,
            cycle_number, early_stop_reason,
            degradation, score, passes_filters, decision,
            source_fidelity, source_fidelity_note
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            ts,
            spec.get("id"),
            result["name"],
            result["family"],
            result["template"],
            result["symbol"],
            result.get("asset_class", "unknown"),
            json.dumps(result.get("asset_batch", [result["symbol"]])),
            int(result.get("batch_size", len(result.get("asset_batch", [])) or 1)),
            result.get("data_provider", "unknown"),
            result["timeframe"],
            result.get("source_url", spec.get("source_url", "")),
            result.get("source_title", spec.get("source_title", "")),
            result.get("code_path", ""),
            params.get("best_test_iteration"),
            params.get("best_test_oos_sharpe"),
            params.get("best_test_oos_return_pct"),
            params.get("worst_test_iteration"),
            params.get("worst_test_oos_sharpe"),
            params.get("worst_test_oos_return_pct"),
            json.dumps(params, sort_keys=True),
            json.dumps(spec, sort_keys=True),
            result["trials"],
            result["max_trials"],
            _finite_num(result["is_sharpe"]),
            _finite_num(result["is_return_pct"]),
            _finite_num(result["is_max_drawdown_pct"]),
            int(_finite_num(result["is_trades"])),
            _finite_num(result["oos_sharpe"]),
            _finite_num(result["oos_return_pct"]),
            _finite_num(result["oos_max_drawdown_pct"]),
            _finite_num(result["oos_win_rate_pct"]),
            int(_finite_num(result["oos_trades"])),
            _finite_num(result["oos_expectancy_pct"]),
            _finite_num(result.get("holdout_sharpe", 0.0)),
            _finite_num(result.get("holdout_return_pct", 0.0)),
            _finite_num(result.get("holdout_max_drawdown_pct", 0.0)),
            _finite_num(result.get("holdout_win_rate_pct", 0.0)),
            int(_finite_num(result.get("holdout_trades", 0))),
            _finite_num(result.get("holdout_expectancy_pct", 0.0)),
            _finite_num(result.get("market_return", 0.0)),
            1 if result.get("beats_market") else 0,
            1 if result.get("passed_alpha_gate") else 0,
            int(_finite_num(result.get("completed_iterations", result.get("trials", 0)))),
            int(_finite_num(result.get("cycle_number", 1), 1.0)),
            str(result.get("early_stop_reason", ""))[-2000:],
            _finite_num(result["degradation"]),
            _finite_num(result["score"]),
            1 if result["passes_filters"] else 0,
            result["decision"],
            str(result.get("source_fidelity", spec.get("source_fidelity", "unknown"))),
            str(result.get("source_fidelity_note", spec.get("source_fidelity_note", ""))),
        ),
    )
    run_id = int(cur.lastrowid)
    robustness = result.get("robustness") or {}
    base_metrics = robustness.get("base_metrics") or result.get("oos_metrics") or {}
    confidence = robustness.get("confidence") or {}
    mc = robustness.get("monte_carlo") or {}
    pbo = robustness.get("pbo") or {}
    stress = robustness.get("stress_tests") or {}
    conn.execute(
        """UPDATE runs SET backtest_start=?, backtest_end=?,
           analysis_status=?, robustness_mode=?, robustness_pass=?,
           approval_status=?, robustness_rejection_reasons_json=?, robustness_json=?,
           primary_benchmark_return=?, spy_return=?, market_sharpe=?, oos_sortino=?, oos_cagr_pct=?,
           oos_calmar=?, oos_profit_factor=?, oos_var_95_pct=?, oos_cvar_95_pct=?,
           oos_ulcer_index=?, psr=?, dsr=?, pbo=?, mc_probability_loss=?,
           mc_probability_drawdown_25=?, mc_probability_ruin_50=?,
           break_even_cost_multiplier=?, oos_bull_trades=?, oos_bear_trades=?,
           oos_unknown_mood_trades=?, oos_bull_pnl=?, oos_bear_pnl=?,
           oos_bull_return_pct=?, oos_bear_return_pct=?,
           oos_bull_bear_profitable=?, purge_bars=?, global_lockbox_status=?,
           global_lockbox_start=?, global_lockbox_end=?, global_lockbox_pass=?,
           global_lockbox_sharpe=?, global_lockbox_return_pct=?,
           global_lockbox_max_drawdown_pct=?, global_lockbox_trades=?,
           global_lockbox_json=?, oos_total_trades=? WHERE id=?""",
        (
            str(result.get("backtest_start", "")),
            str(result.get("backtest_end", "")),
            result.get("analysis_status", "not_evaluated"),
            result.get("robustness_mode", "shadow"),
            None if result.get("robustness_pass") is None else (1 if result.get("robustness_pass") else 0),
            result.get("approval_status", "approved" if result.get("passes_filters") else "rejected"),
            json.dumps(result.get("robustness_rejection_reasons") or []),
            json.dumps(robustness, default=str, separators=(",", ":")),
            _finite_num(base_metrics.get("benchmark_return_pct", result.get("market_return", 0.0))),
            _finite_num(base_metrics.get("spy_return_pct", 0.0)),
            _finite_num(result.get("oos_market_sharpe", base_metrics.get("market_sharpe", 0.0))),
            _finite_num(base_metrics.get("sortino", result.get("oos_metrics", {}).get("sortino", 0.0))),
            _finite_num(base_metrics.get("cagr_pct", 0.0)), _finite_num(base_metrics.get("calmar", 0.0)),
            _finite_num(base_metrics.get("profit_factor", 0.0)), _finite_num(base_metrics.get("var_95_pct", 0.0)),
            _finite_num(base_metrics.get("cvar_95_pct", 0.0)), _finite_num(base_metrics.get("ulcer_index", 0.0)),
            _finite_num(confidence.get("psr", base_metrics.get("psr", 0.0))),
            _finite_num(confidence.get("dsr", base_metrics.get("dsr", 0.0))),
            None if pbo.get("pbo") is None else _finite_num(pbo.get("pbo")),
            None if mc.get("probability_loss") is None else _finite_num(mc.get("probability_loss")),
            None if mc.get("probability_drawdown_25") is None else _finite_num(mc.get("probability_drawdown_25")),
            None if mc.get("probability_ruin_50") is None else _finite_num(mc.get("probability_ruin_50")),
            None if stress.get("break_even_cost_multiplier") is None else _finite_num(stress.get("break_even_cost_multiplier")),
            int(_finite_num(base_metrics.get("bull_trades", 0))),
            int(_finite_num(base_metrics.get("bear_trades", 0))),
            int(_finite_num(base_metrics.get("unknown_mood_trades", 0))),
            _finite_num(base_metrics.get("bull_pnl", 0.0)),
            _finite_num(base_metrics.get("bear_pnl", 0.0)),
            _finite_num(base_metrics.get("bull_return_pct", 0.0)),
            _finite_num(base_metrics.get("bear_return_pct", 0.0)),
            1 if base_metrics.get("bull_bear_profitable") else 0,
            int(_finite_num(result.get("purge_bars", 0))),
            str(result.get("global_lockbox_status", "not_evaluated")),
            str(result.get("global_lockbox_start", "")),
            str(result.get("global_lockbox_end", "")),
            None if result.get("global_lockbox_status") != "complete" else (
                1 if result.get("global_lockbox_pass") else 0
            ),
            _finite_num(result.get("global_lockbox_sharpe", 0.0)),
            _finite_num(result.get("global_lockbox_return_pct", 0.0)),
            _finite_num(result.get("global_lockbox_max_drawdown_pct", 0.0)),
            int(_finite_num(result.get("global_lockbox_trades", 0))),
            json.dumps(result.get("global_lockbox_metrics") or {}, default=str, separators=(",", ":")),
            # Batch TOTAL the trade gates judge (oos_trades is the per-asset
            # average). Batch builders report it; for a single asset it is the
            # count itself.
            int(_finite_num(
                result["oos_total_trades"] if result.get("oos_total_trades") is not None
                else _finite_num(result.get("oos_trades", 0))
                * max(1, int(result.get("batch_size", len(result.get("asset_batch", [])) or 1)))
            )),
            run_id,
        ),
    )
    for record in result.get("trial_records", []):
        log_builder_iteration(conn, result, record, commit=False)
    _log_asset_results(conn, run_id, result, ts)
    _log_robustness(conn, run_id, result)
    conn.commit()
    return run_id


def _log_robustness(conn: sqlite3.Connection, run_id: int, result: dict[str, Any]) -> None:
    analysis = result.get("robustness") or {}
    status = str(result.get("analysis_status", "not_evaluated"))
    mode = str(result.get("robustness_mode", "shadow"))
    passed = result.get("robustness_pass")
    dump = lambda value: json.dumps(value or {}, default=str, separators=(",", ":"))  # noqa: E731
    conn.execute(
        """INSERT OR REPLACE INTO robustness_results
           (run_id, analysis_status, mode, passed, rejection_reasons_json,
            confidence_json, pbo_json, monte_carlo_json, stress_json, verdict_json)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (run_id, status, mode, None if passed is None else int(bool(passed)),
         json.dumps(result.get("robustness_rejection_reasons") or []),
         dump(analysis.get("confidence")), dump(analysis.get("pbo")),
         dump(analysis.get("monte_carlo")), dump(analysis.get("stress_tests")),
         dump(analysis.get("verdict"))),
    )
    for split in ("is", "oos", "holdout", "global_lockbox"):
        metrics = result.get(f"{split}_metrics") or {}
        if metrics:
            conn.execute("INSERT OR REPLACE INTO run_metric_sets (run_id,symbol,split,scenario,metrics_json) VALUES (?,?,?,?,?)",
                         (run_id, "", split, "base", dump(metrics)))
    for scenario, metrics in (analysis.get("stress_tests") or {}).items():
        if isinstance(metrics, dict):
            conn.execute("INSERT OR REPLACE INTO run_metric_sets (run_id,symbol,split,scenario,metrics_json) VALUES (?,?,?,?,?)",
                         (run_id, "", "oos", str(scenario), dump(metrics)))
    wf_rows = (analysis.get("walk_forward") or {}).get("rows") or (analysis.get("walk_forward") or {}).get("folds") or []
    for index, row in enumerate(wf_rows, 1):
        conn.execute("INSERT OR REPLACE INTO walk_forward_results (run_id,fold,metrics_json) VALUES (?,?,?)",
                     (run_id, int(row.get("fold", index)), dump(row)))
    for index, row in enumerate((analysis.get("parameter_stability") or {}).get("rows") or []):
        conn.execute("INSERT OR REPLACE INTO parameter_stability_results (run_id,point,params_json,metrics_json) VALUES (?,?,?,?)",
                     (run_id, index, dump(row.get("params")), dump({k: v for k, v in row.items() if k != "params"})))
    mc = analysis.get("monte_carlo") or {}
    for distribution, key in (("return", "return_histogram"), ("drawdown", "drawdown_histogram")):
        for index, row in enumerate(mc.get(key) or []):
            conn.execute("""INSERT OR REPLACE INTO monte_carlo_bins
                         (run_id,distribution,bin_number,left_value,right_value,count) VALUES (?,?,?,?,?,?)""",
                         (run_id, distribution, index, _finite_num(row.get("left")), _finite_num(row.get("right")), int(_finite_num(row.get("count")))))
    for index, row in enumerate(analysis.get("equity_points") or []):
        conn.execute("""INSERT OR REPLACE INTO run_equity_points
                     (run_id,symbol,split,point,ts,equity,drawdown_pct,benchmark,spy) VALUES (?,?,?,?,?,?,?,?,?)""",
                     # An analysis with no usable calendar stores the bar ordinal
                     # rather than an empty string, so the dashboard renders
                     # "Bar 137" instead of trying to parse "" as a date.
                     (run_id, "", "oos", index, str(row.get("ts") or index), _finite_num(row.get("equity")),
                      _finite_num(row.get("drawdown_pct")), None if row.get("benchmark") is None else _finite_num(row.get("benchmark")),
                      None if row.get("spy") is None else _finite_num(row.get("spy"))))
    for index, row in enumerate(analysis.get("trades") or [], 1):
        conn.execute("""INSERT OR REPLACE INTO run_trades
                     (run_id,symbol,split,trade_number,entry_ts,exit_ts,return_pct,pnl,bars_held,reason,market_mood)
                     VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                     (run_id, str(row.get("symbol", "")), "oos", int(row.get("trade_number", index)),
                      str(row.get("entry_ts", "")), str(row.get("exit_ts", "")), _finite_num(row.get("return_pct")),
                      _finite_num(row.get("pnl")), int(_finite_num(row.get("bars_held"))), str(row.get("reason", "")),
                      str(row.get("market_mood", "Unknown"))))


def _log_asset_results(
    conn: sqlite3.Connection,
    run_id: int,
    result: dict[str, Any],
    ts: str,
) -> None:
    """Persist the final accepted candidate's metrics for each batch member."""
    rows = []
    for asset in result.get("asset_results", []):
        is_m = asset.get("is_metrics") or {}
        oos_m = asset.get("oos_metrics") or {}
        hold_m = asset.get("holdout_metrics") or {}
        lockbox_m = asset.get("global_lockbox_metrics") or {}
        rows.append((
            run_id,
            ts,
            result.get("strategy_id"),
            str(asset.get("symbol", "")),
            str(asset.get("asset_class", "unknown")),
            str(asset.get("data_provider", "unknown")),
            _finite_num(is_m.get("sharpe")),
            _finite_num(is_m.get("return_pct")),
            _finite_num(is_m.get("max_drawdown_pct")),
            int(_finite_num(is_m.get("num_trades"))),
            _finite_num(oos_m.get("sharpe")),
            _finite_num(oos_m.get("return_pct")),
            _finite_num(oos_m.get("max_drawdown_pct")),
            _finite_num(oos_m.get("win_rate_pct")),
            int(_finite_num(oos_m.get("num_trades"))),
            _finite_num(oos_m.get("expectancy_pct")),
            _finite_num(hold_m.get("sharpe")),
            _finite_num(hold_m.get("return_pct")),
            _finite_num(hold_m.get("max_drawdown_pct")),
            _finite_num(hold_m.get("win_rate_pct")),
            int(_finite_num(hold_m.get("num_trades"))),
            _finite_num(hold_m.get("expectancy_pct")),
            _finite_num(oos_m.get("market_return_pct")),
            1 if oos_m.get("beats_market") else 0,
            json.dumps(asset.get("optimized_params") or {}, sort_keys=True),
            _finite_num(oos_m.get("benchmark_return_pct", oos_m.get("market_return_pct"))),
            _finite_num(oos_m.get("spy_return_pct")),
            _finite_num(oos_m.get("sortino")), _finite_num(oos_m.get("cagr_pct")),
            _finite_num(oos_m.get("calmar")), _finite_num(oos_m.get("profit_factor")),
            _finite_num(oos_m.get("var_95_pct")), _finite_num(oos_m.get("cvar_95_pct")),
            _finite_num(oos_m.get("ulcer_index")), _finite_num(oos_m.get("psr")),
            _finite_num(oos_m.get("dsr")),
            int(_finite_num(oos_m.get("bull_trades"))),
            int(_finite_num(oos_m.get("bear_trades"))),
            int(_finite_num(oos_m.get("unknown_mood_trades"))),
            _finite_num(oos_m.get("bull_pnl")), _finite_num(oos_m.get("bear_pnl")),
            _finite_num(oos_m.get("bull_return_pct")), _finite_num(oos_m.get("bear_return_pct")),
            1 if oos_m.get("bull_bear_profitable") else 0,
            int(_finite_num(asset.get("purge_bars", result.get("purge_bars", 0)))),
            "complete" if lockbox_m else "not_evaluated",
            str(result.get("global_lockbox_start", "")),
            str(result.get("global_lockbox_end", "")),
            None if not lockbox_m else (1 if (
                int(lockbox_m.get("num_trades", 0) or 0) > 0
                and _finite_num(lockbox_m.get("return_pct")) > 0
                and _finite_num(lockbox_m.get("max_drawdown_pct"), -100.0) > -25
            ) else 0),
            _finite_num(lockbox_m.get("sharpe")),
            _finite_num(lockbox_m.get("return_pct")),
            _finite_num(lockbox_m.get("max_drawdown_pct")),
            int(_finite_num(lockbox_m.get("num_trades"))),
            json.dumps(lockbox_m, default=str, separators=(",", ":")),
        ))
    if not rows:
        return
    conn.executemany(
        """
        INSERT INTO run_asset_results (
            run_id, ts, strategy_id, symbol, asset_class, data_provider,
            is_sharpe, is_return_pct, is_max_drawdown_pct, is_trades,
            oos_sharpe, oos_return_pct, oos_max_drawdown_pct,
            oos_win_rate_pct, oos_trades, oos_expectancy_pct,
            holdout_sharpe, holdout_return_pct, holdout_max_drawdown_pct,
            holdout_win_rate_pct, holdout_trades, holdout_expectancy_pct,
            market_return, beats_market, optimized_params_json,
            primary_benchmark_return, spy_return, oos_sortino, oos_cagr_pct,
            oos_calmar, oos_profit_factor, oos_var_95_pct, oos_cvar_95_pct,
            oos_ulcer_index, psr, dsr, oos_bull_trades, oos_bear_trades,
            oos_unknown_mood_trades, oos_bull_pnl, oos_bear_pnl,
            oos_bull_return_pct, oos_bear_return_pct, oos_bull_bear_profitable,
            purge_bars, global_lockbox_status, global_lockbox_start,
            global_lockbox_end, global_lockbox_pass, global_lockbox_sharpe,
            global_lockbox_return_pct, global_lockbox_max_drawdown_pct,
            global_lockbox_trades, global_lockbox_json
        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        rows,
    )


def log_builder_iteration(
    conn: sqlite3.Connection,
    result: dict[str, Any],
    record: dict[str, Any],
    commit: bool = True,
) -> int:
    cur = conn.execute(
        """
        INSERT INTO builder_iterations (
            ts, strategy_id, name, family, template, symbol, asset_class,
            asset_batch_json, batch_size, source_url, code_path,
            iteration, hypothesis, params_json,
            is_return_pct, is_sharpe, is_sortino, is_max_drawdown_pct, is_win_rate_pct,
            is_trades, is_expectancy_pct,
            oos_return_pct, oos_sharpe, oos_sortino, oos_max_drawdown_pct, oos_win_rate_pct,
            oos_trades, oos_expectancy_pct, market_return, beats_market, cycle_number,
            gate_name, termination_reason, degradation, score, accepted, test_reused, error
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (
            dt.datetime.now(dt.timezone.utc).isoformat(),
            record.get("strategy_id"),
            record.get("name"),
            record.get("family"),
            record.get("template"),
            result.get("symbol"),
            result.get("asset_class", "unknown"),
            json.dumps(result.get("asset_batch", [result.get("symbol", "")])),
            int(result.get("batch_size", len(result.get("asset_batch", [])) or 1)),
            result.get("source_url", ""),
            record.get("code_path", ""),
            record.get("iteration"),
            record.get("hypothesis", ""),
            json.dumps(record.get("params", {}), sort_keys=True),
            record.get("is_return_pct"),
            record.get("is_sharpe"),
            record.get("is_sortino"),
            record.get("is_max_drawdown_pct"),
            record.get("is_win_rate_pct"),
            record.get("is_trades"),
            record.get("is_expectancy_pct"),
            record.get("oos_return_pct"),
            record.get("oos_sharpe"),
            record.get("oos_sortino"),
            record.get("oos_max_drawdown_pct"),
            record.get("oos_win_rate_pct"),
            record.get("oos_trades"),
            record.get("oos_expectancy_pct"),
            record.get("market_return"),
            1 if record.get("beats_market") else 0,
            record.get("cycle_number", 1),
            record.get("gate_name", ""),
            record.get("termination_reason", ""),
            record.get("degradation"),
            record.get("score"),
            1 if record.get("accepted") else 0,
            1 if record.get("test_reused") else 0,
            record.get("error", ""),
        ),
    )
    hypothesis = str(record.get("hypothesis") or "").strip()
    if hypothesis and hypothesis != "(no hypothesis)":
        record_assumptions(
            conn,
            [hypothesis],
            assumption_type="builder_hypothesis",
            workflow_id=str(record.get("workflow_id") or result.get("workflow_id") or ""),
            agent_role=str(record.get("builder_role") or record.get("agent_role") or "builder"),
            strategy_id=str(record.get("strategy_id") or ""),
            source_url=str(result.get("source_url") or ""),
            context={
                "builder_iteration_id": int(cur.lastrowid),
                "iteration": record.get("iteration"),
                "cycle_number": record.get("cycle_number", 1),
                "accepted": bool(record.get("accepted")),
            },
        )
    if commit:
        conn.commit()
    return int(cur.lastrowid)


def log_system_telemetry(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
    agent_role: str,
    model: str,
    prompt_tokens: int = 0,
    candidate_tokens: int = 0,
    duration_ms: float = 0.0,
    status: str = "ok",
    error: str = "",
) -> int:
    """
    Persist one LLM call's token usage and rolling per-model/per-workflow gauges.

    This is intentionally SQLite-backed now so a future dashboard can read it
    without attaching to live worker processes.
    """
    conn = connect(db)
    try:
        ts = dt.datetime.now(dt.timezone.utc)
        cutoff = (ts - dt.timedelta(seconds=60)).isoformat()
        pacific_now = ts.astimezone(PACIFIC)
        pacific_midnight = pacific_now.replace(hour=0, minute=0, second=0, microsecond=0)
        day_cutoff = pacific_midnight.astimezone(dt.timezone.utc).isoformat()
        total_tokens = int(prompt_tokens) + int(candidate_tokens)
        recent = conn.execute(
            """
            SELECT COUNT(*), COALESCE(SUM(total_tokens), 0)
            FROM system_telemetry
            WHERE ts >= ? AND workflow_id = ? AND agent_role = ? AND model = ?
            """,
            (cutoff, workflow_id, agent_role, model),
        ).fetchone()
        day_recent = conn.execute(
            """
            SELECT COUNT(*)
            FROM system_telemetry
            WHERE ts >= ? AND workflow_id = ? AND agent_role = ? AND model = ?
            """,
            (day_cutoff, workflow_id, agent_role, model),
        ).fetchone()
        rolling_rpm = int(recent[0] or 0) + 1
        rolling_tpm = int(recent[1] or 0) + total_tokens
        daily_rpd = int(day_recent[0] or 0) + 1
        cur = conn.execute(
            """
            INSERT INTO system_telemetry (
                ts, workflow_id, agent_role, model, prompt_tokens,
                candidate_tokens, total_tokens, rolling_rpm, rolling_tpm,
                daily_rpd, duration_ms, status, error
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                ts.isoformat(),
                workflow_id,
                agent_role,
                model,
                int(prompt_tokens),
                int(candidate_tokens),
                total_tokens,
                rolling_rpm,
                rolling_tpm,
                daily_rpd,
                float(duration_ms),
                status,
                str(error)[-2000:],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def reserve_provider_call(db: str | Path, provider: str, day: str, cap: int) -> bool:
    """Atomically count one billed call against ``provider``'s cap for ``day``.

    Returns False -- and counts nothing -- when the day is already at ``cap``
    (``cap <= 0`` means uncapped) or the provider reported its quota spent.
    ``BEGIN IMMEDIATE`` makes the check-and-increment atomic across every
    process sharing the database.
    """
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT calls, exhausted FROM provider_daily_usage WHERE provider=? AND day=?",
            (provider, day),
        ).fetchone()
        calls, exhausted = (int(row[0]), int(row[1])) if row else (0, 0)
        if exhausted or (cap > 0 and calls >= cap):
            conn.rollback()
            return False
        conn.execute(
            """
            INSERT INTO provider_daily_usage (provider, day, calls, updated_ts)
            VALUES (?, ?, 1, ?)
            ON CONFLICT(provider, day) DO UPDATE
            SET calls = calls + 1, updated_ts = excluded.updated_ts
            """,
            (provider, day, dt.datetime.now(dt.timezone.utc).isoformat()),
        )
        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def provider_day_usage(db: str | Path, provider: str, day: str) -> tuple[int, bool]:
    """``(calls, exhausted)`` recorded for ``provider`` on ``day``."""
    conn = connect(db)
    try:
        row = conn.execute(
            "SELECT calls, exhausted FROM provider_daily_usage WHERE provider=? AND day=?",
            (provider, day),
        ).fetchone()
        return (int(row[0]), bool(row[1])) if row else (0, False)
    finally:
        conn.close()


def mark_provider_exhausted(db: str | Path, provider: str, day: str) -> None:
    """Record that the provider itself refused the day (plan credits spent)."""
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO provider_daily_usage (provider, day, calls, exhausted, updated_ts)
            VALUES (?, ?, 0, 1, ?)
            ON CONFLICT(provider, day) DO UPDATE
            SET exhausted = 1, updated_ts = excluded.updated_ts
            """,
            (provider, day, dt.datetime.now(dt.timezone.utc).isoformat()),
        )
        conn.commit()
    finally:
        conn.close()


def log_github_rate_limit(
    db: str | Path = DEFAULT_DB,
    *,
    resource: str,
    limit: int,
    remaining: int,
    used: int = 0,
    reset_ts: str = "",
    authenticated: bool = False,
) -> None:
    """Upsert the latest GitHub API rate-limit snapshot for one resource bucket.

    GitHub's response headers (X-RateLimit-*) report the FULL bucket state on
    every call, so the dashboard only ever needs the most recent row per
    resource ("search" vs "core") rather than a history.
    """
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO github_rate_limit (
                resource, ts, limit_val, remaining, used, reset_ts, authenticated
            ) VALUES (?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(resource) DO UPDATE SET
                ts=excluded.ts, limit_val=excluded.limit_val,
                remaining=excluded.remaining, used=excluded.used,
                reset_ts=excluded.reset_ts, authenticated=excluded.authenticated
            """,
            (
                str(resource)[:30], dt.datetime.now(dt.timezone.utc).isoformat(),
                max(0, int(limit)), max(0, int(remaining)), max(0, int(used)),
                str(reset_ts)[:40], 1 if authenticated else 0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def log_runtime_observation(
    db: str | Path = DEFAULT_DB,
    *,
    stage: str,
    seconds: float,
    workflow_id: str = "",
) -> None:
    """
    Track only count + total duration per stage; averages are derived at export.
    """
    conn = connect(db)
    try:
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        workflow_id = (workflow_id or "").upper()
        stored_stage = f"{workflow_id}:{stage}" if workflow_id else stage
        conn.execute(
            """
            INSERT INTO runtime_averages (stage, workflow_id, count, total_seconds, updated_ts)
            VALUES (?, ?, 1, ?, ?)
            ON CONFLICT(stage) DO UPDATE SET
                workflow_id = excluded.workflow_id,
                count = count + 1,
                total_seconds = total_seconds + excluded.total_seconds,
                updated_ts = excluded.updated_ts
            """,
            (stored_stage, workflow_id, max(0.0, float(seconds)), ts),
        )
        conn.commit()
    finally:
        conn.close()


def start_runtime_process(
    db: str | Path = DEFAULT_DB,
    *,
    process_id: str,
    pid: int,
    command: str,
    hostname: str = "",
    stage: str = "starting",
    workflow_id: str = "",
    detail: str = "",
) -> None:
    """Create the durable heartbeat row used by the local dashboard."""
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO runtime_processes (
                process_id, pid, hostname, command, workflow_id, stage, detail, status,
                started_ts, heartbeat_ts, stopped_ts
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, 'running', ?, ?, '')
            ON CONFLICT(process_id) DO UPDATE SET
                pid=excluded.pid,
                hostname=excluded.hostname,
                command=excluded.command,
                workflow_id=excluded.workflow_id,
                stage=excluded.stage,
                detail=excluded.detail,
                status='running',
                started_ts=excluded.started_ts,
                heartbeat_ts=excluded.heartbeat_ts,
                stopped_ts=''
            """,
            (process_id, int(pid), hostname, command, workflow_id, stage, detail, now, now),
        )
        conn.commit()
    finally:
        conn.close()


def heartbeat_runtime_process(
    db: str | Path = DEFAULT_DB,
    *,
    process_id: str,
    stage: str | None = None,
    workflow_id: str | None = None,
    detail: str | None = None,
) -> bool:
    """Refresh a process heartbeat and optionally update its visible stage.

    Workflow-pool workers share the root loop's process_id (see
    ``set_runtime_stage``), so a worker orphaned by a hard-killed/crashed root
    process must not keep resurrecting that row to status='running' forever.
    The root pid is embedded as the leading segment of process_id; on this
    host we require it still be alive before writing. Returns False (no write)
    when the owning root process is confirmed dead here, else True.
    """
    import socket

    owner_pid = _owner_pid_from_process_id(process_id)
    conn = connect(db)
    try:
        if owner_pid is not None:
            row = conn.execute(
                "SELECT hostname FROM runtime_processes WHERE process_id = ?",
                (process_id,),
            ).fetchone()
            if row is not None and (row[0] or "") == socket.gethostname():
                if not _pid_alive(owner_pid):
                    return False
        assignments = ["heartbeat_ts = ?", "status = 'running'", "stopped_ts = ''"]
        values: list[Any] = [dt.datetime.now(dt.timezone.utc).isoformat()]
        if stage is not None:
            assignments.append("stage = ?")
            values.append(str(stage)[:200])
        if workflow_id is not None:
            assignments.append("workflow_id = ?")
            values.append(str(workflow_id)[:40])
        if detail is not None:
            assignments.append("detail = ?")
            values.append(str(detail)[:1000])
        values.append(process_id)
        conn.execute(
            f"UPDATE runtime_processes SET {', '.join(assignments)} WHERE process_id = ?",
            values,
        )
        conn.commit()
        return True
    finally:
        conn.close()


def stop_runtime_process(
    db: str | Path = DEFAULT_DB,
    *,
    process_id: str,
    status: str = "stopped",
    detail: str = "",
) -> None:
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            UPDATE runtime_processes
            SET status = ?, detail = ?, heartbeat_ts = ?, stopped_ts = ?
            WHERE process_id = ?
            """,
            (status, str(detail)[:1000], now, now, process_id),
        )
        conn.commit()
    finally:
        conn.close()


def upsert_workflow_status(
    db: str | Path = DEFAULT_DB,
    *,
    process_id: str,
    workflow_id: str,
    stage: str,
    builder_number: int = 0,
    detail: str = "",
) -> None:
    """Record the actual current stage of one Workflow A/B child lane."""
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO workflow_status (
                process_id, workflow_id, stage, builder_number, detail, status,
                started_ts, updated_ts, completed_ts
            )
            VALUES (?, ?, ?, ?, ?, 'running', ?, ?, '')
            ON CONFLICT(process_id, workflow_id) DO UPDATE SET
                stage=excluded.stage,
                builder_number=excluded.builder_number,
                detail=excluded.detail,
                status='running',
                updated_ts=excluded.updated_ts,
                completed_ts=''
            """,
            (
                process_id,
                str(workflow_id).upper()[:40],
                str(stage)[:200],
                max(0, min(4, int(builder_number))),
                str(detail)[:1000],
                now,
                now,
            ),
        )
        conn.commit()
    finally:
        conn.close()


def stop_workflow_status(
    db: str | Path = DEFAULT_DB,
    *,
    process_id: str,
    workflow_id: str | None = None,
    status: str = "completed",
    detail: str | None = None,
) -> None:
    """Finish one workflow lane, or every lane owned by a root runtime."""
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    assignments = ["status = ?", "updated_ts = ?", "completed_ts = ?"]
    values: list[Any] = [str(status)[:40], now, now]
    if detail is not None:
        assignments.append("detail = ?")
        values.append(str(detail)[:1000])
    where = "process_id = ?"
    values.append(process_id)
    if workflow_id is not None:
        where += " AND workflow_id = ?"
        values.append(str(workflow_id).upper()[:40])
    conn = connect(db)
    try:
        conn.execute(
            f"UPDATE workflow_status SET {', '.join(assignments)} WHERE {where}",
            values,
        )
        conn.commit()
    finally:
        conn.close()


def publish_workflow_snapshot(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
    snapshot: dict[str, Any],
    process_id: str = "",
) -> None:
    """Overwrite one compact, truthful live-evidence snapshot for a workflow.

    The caller publishes only at builder/test boundaries. Keeping one row per
    lane makes storage constant-size; hard caps are a final guard against an LLM
    producing unusually large source or an accidental oversized chart payload.
    Observability must never become an unbounded research artifact archive.
    """
    workflow = str(workflow_id or "").upper()[:40]
    if not workflow:
        return
    bounded = dict(snapshot or {})
    code = str(bounded.get("latestCode") or "")
    winning_code = str(bounded.get("winningCode") or "")
    max_code_chars = 60_000
    bounded["latestCodeTruncated"] = len(code) > max_code_chars
    bounded["winningCodeTruncated"] = len(winning_code) > max_code_chars
    bounded["latestCode"] = code[:max_code_chars]
    bounded["winningCode"] = winning_code[:max_code_chars]
    if isinstance(bounded.get("history"), list):
        bounded["history"] = bounded["history"][-12:]
    equity = bounded.get("equity")
    if isinstance(equity, dict) and isinstance(equity.get("points"), list):
        equity = dict(equity)
        equity["points"] = equity["points"][-200:]
        bounded["equity"] = equity
    payload = json.dumps(bounded, default=str, separators=(",", ":"))
    # A normal snapshot is tens of KB. If ancillary evidence somehow pushes it
    # over 256 KiB, retain the useful code/metrics/history and drop bulky charts.
    if len(payload.encode("utf-8")) > 262_144:
        bounded["equity"] = {}
        bounded["monteCarlo"] = {}
        bounded["payloadTrimmed"] = True
        payload = json.dumps(bounded, default=str, separators=(",", ":"))
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO workflow_live_snapshots (
                workflow_id, process_id, updated_ts, strategy_id,
                strategy_name, stage, iteration, payload_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(workflow_id) DO UPDATE SET
                process_id=excluded.process_id,
                updated_ts=excluded.updated_ts,
                strategy_id=excluded.strategy_id,
                strategy_name=excluded.strategy_name,
                stage=excluded.stage,
                iteration=excluded.iteration,
                payload_json=excluded.payload_json
            """,
            (
                workflow,
                str(process_id)[:100],
                now,
                str(bounded.get("strategyId") or "")[:200],
                str(bounded.get("strategyName") or "")[:500],
                str(bounded.get("stage") or "")[:100],
                int(_finite_num(bounded.get("iteration", 0))),
                payload,
            ),
        )
        conn.commit()
    finally:
        conn.close()


# --- Graceful termination control flag ------------------------------------
#
# `python bot.py terminate` sets the ``termination`` control flag. The running
# backend (the continuous loop) polls it at safe boundaries and, instead of
# starting another cycle, finishes the current full cycle, stores/exports every
# result, then deactivates. States: ``idle`` (default), ``requested`` (asked,
# current cycle still running), ``draining`` (loop acknowledged, exporting),
# ``completed`` (backend deactivated). The dashboard reads it for a live banner.

TERMINATION_KEY = "termination"
_TERMINATION_ACTIVE_STATES = {"requested", "draining"}


def set_control_flag(
    db: str | Path = DEFAULT_DB,
    *,
    key: str,
    value: str,
    detail: str = "",
    reset_requested_ts: bool = False,
) -> None:
    """Upsert one control flag row. ``requested_ts`` is kept stable across
    state transitions so the dashboard can show how long a request has run."""
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        if reset_requested_ts:
            conn.execute(
                """
                INSERT INTO control_flags (key, value, detail, requested_ts, updated_ts)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    detail=excluded.detail,
                    requested_ts=excluded.requested_ts,
                    updated_ts=excluded.updated_ts
                """,
                (key, value, str(detail)[:1000], now, now),
            )
        else:
            conn.execute(
                """
                INSERT INTO control_flags (key, value, detail, requested_ts, updated_ts)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(key) DO UPDATE SET
                    value=excluded.value,
                    detail=excluded.detail,
                    updated_ts=excluded.updated_ts
                """,
                (key, value, str(detail)[:1000], now, now),
            )
        conn.commit()
    finally:
        conn.close()


def get_control_flag(db: str | Path = DEFAULT_DB, *, key: str) -> dict[str, Any] | None:
    conn = connect(db)
    try:
        row = conn.execute(
            "SELECT key, value, detail, requested_ts, updated_ts FROM control_flags WHERE key = ?",
            (key,),
        ).fetchone()
    finally:
        conn.close()
    if not row:
        return None
    return {
        "key": row[0],
        "value": row[1],
        "detail": row[2] or "",
        "requested_ts": row[3] or "",
        "updated_ts": row[4] or "",
    }


def _pid_alive(pid: int) -> bool:
    """True if a local process with ``pid`` currently exists."""
    if pid <= 0:
        return False
    if os.name == "nt":
        # On Windows os.kill(pid, 0) TERMINATES the process instead of probing it.
        try:
            import psutil
        except ImportError:
            return True  # cannot prove it is gone, so never reap its row
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True  # exists but owned by another user
    except OSError:
        return False
    return True


def _owner_pid_from_process_id(process_id: str) -> int | None:
    """Extract the root loop pid RuntimeMonitor embeds as ``f"{pid}-{uuid}"``."""
    try:
        return int((process_id or "").split("-", 1)[0])
    except ValueError:
        return None


def reconcile_stale_runtime_processes(
    db: str | Path = DEFAULT_DB, *, stale_after_seconds: float = 90.0
) -> int:
    """Mark 'running' rows stopped when their process is provably gone.

    A hard kill (SIGKILL) or a reaped/orphaned loop never runs cleanup, so its
    ``runtime_processes`` row stays ``status='running'`` with no ``stopped_ts``
    and the dashboard keeps drawing a phantom backend lane. This reaps such rows:
    on THIS host a row whose pid is no longer alive is stopped immediately; rows
    from another/unknown host are stopped once their heartbeat is far older than
    the freshness window. The matching ``workflow_status`` lanes are closed too.
    Returns the number of process rows reconciled.
    """
    import socket

    this_host = socket.gethostname()
    now = dt.datetime.now(dt.timezone.utc)
    conn = connect(db)
    try:
        rows = conn.execute(
            "SELECT process_id, pid, hostname, heartbeat_ts FROM runtime_processes "
            "WHERE status = 'running'"
        ).fetchall()
        dead: list[str] = []
        for process_id, pid, hostname, heartbeat_ts in rows:
            if (hostname or "") == this_host:
                if not _pid_alive(int(pid)):
                    dead.append(process_id)
                continue
            # Different/unknown host: fall back to a generous heartbeat-age check.
            try:
                beat = dt.datetime.fromisoformat(heartbeat_ts)
                if beat.tzinfo is None:
                    beat = beat.replace(tzinfo=dt.timezone.utc)
                if (now - beat).total_seconds() > stale_after_seconds * 4:
                    dead.append(process_id)
            except (TypeError, ValueError):
                dead.append(process_id)
        ts = now.isoformat()
        for process_id in dead:
            conn.execute(
                "UPDATE runtime_processes SET status='stopped', detail='reaped: process not alive', "
                "stopped_ts=? WHERE process_id=? AND status='running'",
                (ts, process_id),
            )
            conn.execute(
                "UPDATE workflow_status SET status='stopped', completed_ts=? "
                "WHERE process_id=? AND status='running'",
                (ts, process_id),
            )
        conn.commit()
        return len(dead)
    finally:
        conn.close()


def active_runtime_processes(
    db: str | Path = DEFAULT_DB, *, stale_after_seconds: float = 90.0
) -> list[dict[str, Any]]:
    """Return monitored processes whose heartbeat is still fresh."""
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT process_id, pid, hostname, command, stage, status, heartbeat_ts
            FROM runtime_processes
            WHERE status = 'running'
            ORDER BY heartbeat_ts DESC
            """
        ).fetchall()
    finally:
        conn.close()
    now = dt.datetime.now(dt.timezone.utc)
    fresh: list[dict[str, Any]] = []
    for row in rows:
        try:
            beat = dt.datetime.fromisoformat(row[6])
        except (TypeError, ValueError):
            continue
        if beat.tzinfo is None:
            beat = beat.replace(tzinfo=dt.timezone.utc)
        if (now - beat).total_seconds() <= stale_after_seconds:
            fresh.append(
                {
                    "process_id": row[0],
                    "pid": int(row[1]),
                    "hostname": row[2] or "",
                    "command": row[3] or "",
                    "stage": row[4] or "",
                    "status": row[5] or "",
                    "heartbeat_ts": row[6] or "",
                }
            )
    return fresh


def request_termination(db: str | Path = DEFAULT_DB, *, detail: str = "") -> None:
    """Ask the running backend to finish the current cycle and deactivate."""
    set_control_flag(
        db,
        key=TERMINATION_KEY,
        value="requested",
        detail=detail or "graceful shutdown requested",
        reset_requested_ts=True,
    )


def mark_termination(db: str | Path = DEFAULT_DB, *, state: str, detail: str = "") -> None:
    set_control_flag(db, key=TERMINATION_KEY, value=str(state), detail=detail)


def clear_termination(db: str | Path = DEFAULT_DB) -> None:
    """Reset to idle so a freshly started backend is not killed by a stale flag."""
    set_control_flag(db, key=TERMINATION_KEY, value="idle", detail="", reset_requested_ts=True)


def termination_requested(db: str | Path = DEFAULT_DB) -> bool:
    flag = get_control_flag(db, key=TERMINATION_KEY)
    return bool(flag and flag["value"] in _TERMINATION_ACTIVE_STATES)


def get_termination(db: str | Path = DEFAULT_DB) -> dict[str, Any]:
    flag = get_control_flag(db, key=TERMINATION_KEY)
    if not flag:
        return {"state": "idle", "detail": "", "requested_ts": "", "updated_ts": ""}
    return {
        "state": flag["value"],
        "detail": flag["detail"],
        "requested_ts": flag["requested_ts"],
        "updated_ts": flag["updated_ts"],
    }


SKIP_WAIT_KEY = "skip_wait"


def request_skip_wait(db: str | Path = DEFAULT_DB, *, detail: str = "") -> None:
    """Ask a sleeping loop to cut its inter-cycle wait short and start the next
    cycle now. The signal is consumed once, the moment the loop observes it, so a
    single request skips exactly one wait — it does not terminate the backend."""
    set_control_flag(
        db,
        key=SKIP_WAIT_KEY,
        value="requested",
        detail=detail or "skip inter-cycle wait requested",
        reset_requested_ts=True,
    )


def clear_skip_wait(db: str | Path = DEFAULT_DB) -> None:
    """Reset to idle so a stale request from a prior run is not honored at startup."""
    set_control_flag(db, key=SKIP_WAIT_KEY, value="idle", detail="", reset_requested_ts=True)


def consume_skip_wait(db: str | Path = DEFAULT_DB) -> bool:
    """Atomically return True and reset the flag iff a skip-wait was requested.

    Atomic check-and-clear so the request is honored exactly once even if several
    pollers race on it.
    """
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        row = conn.execute(
            "SELECT value FROM control_flags WHERE key = ?", (SKIP_WAIT_KEY,)
        ).fetchone()
        requested = bool(row and row[0] == "requested")
        if requested:
            now = dt.datetime.now(dt.timezone.utc).isoformat()
            conn.execute(
                "UPDATE control_flags SET value='idle', detail='', updated_ts=? WHERE key=?",
                (now, SKIP_WAIT_KEY),
            )
        conn.commit()
        return requested
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def log_strategy_failure(
    db: str | Path = DEFAULT_DB,
    *,
    spec: dict[str, Any],
    stage: str,
    status: str,
    error: str,
) -> int:
    conn = connect(db)
    try:
        cur = conn.execute(
            """
            INSERT INTO strategy_failures (
                ts, strategy_id, name, source_url, stage, status, error
            )
            VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
            (
                dt.datetime.now(dt.timezone.utc).isoformat(),
                spec.get("id"),
                spec.get("name", ""),
                spec.get("source_url", ""),
                stage,
                status,
                str(error)[-4000:],
            ),
        )
        conn.commit()
        return int(cur.lastrowid)
    finally:
        conn.close()


def log_fetch_failures(
    db: str | Path = DEFAULT_DB,
    *,
    failures: list[dict[str, Any]],
    keep: int = 500,
) -> int:
    """Batch-insert scanner URL fetch failures; trim to the newest ``keep`` rows."""
    if not failures:
        return 0
    conn = connect(db)
    try:
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        conn.executemany(
            """
            INSERT INTO fetch_failures (ts, url, domain, status, error, permanent)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            [
                (
                    ts,
                    str(f.get("url", ""))[:1000],
                    str(f.get("domain", ""))[:255],
                    f.get("status"),
                    str(f.get("error", ""))[:1000],
                    1 if f.get("permanent") else 0,
                )
                for f in failures
            ],
        )
        # Bound the table so an unattended loop cannot grow it without limit.
        conn.execute(
            """
            DELETE FROM fetch_failures
            WHERE id NOT IN (
                SELECT id FROM fetch_failures ORDER BY id DESC LIMIT ?
            )
            """,
            (keep,),
        )
        conn.commit()
        return len(failures)
    finally:
        conn.close()


def log_source_docs(conn: sqlite3.Connection, docs: list[Any], status: str = "scanned") -> None:
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    for doc in docs:
        url = getattr(doc, "url", "")
        title = getattr(doc, "title", "")
        source = getattr(doc, "source", "")
        fetched_at = getattr(doc, "fetched_at", "")
        text = str(getattr(doc, "text", "") or "")
        content_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16] if text else ""
        doc_hash = hashlib.sha256(f"{url}|{title}".encode("utf-8")).hexdigest()[:16]
        conn.execute(
            """
            INSERT INTO source_docs (
                doc_hash, ts, url, title, source, fetched_at, content_hash,
                text_chars, status, strategy_id, notes
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(doc_hash) DO UPDATE SET
                ts=excluded.ts,
                status=CASE
                    WHEN source_docs.status IN ('in_use', 'cached', 'used', 'built', 'error', 'failed_to_converge', 'retry_pending', 'deferred')
                    THEN source_docs.status
                    ELSE excluded.status
                END,
                fetched_at=excluded.fetched_at,
                content_hash=excluded.content_hash,
                text_chars=excluded.text_chars
            """,
            (
                doc_hash, ts, url, title, source, fetched_at, content_hash,
                len(text), status, None, "",
            ),
        )
    conn.commit()


def source_doc_hash(doc: Any) -> str:
    url = getattr(doc, "url", "")
    title = getattr(doc, "title", "")
    return hashlib.sha256(f"{url}|{title}".encode("utf-8")).hexdigest()[:16]


def begin_strategy_cache_batch(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
    expected_count: int = 4,
) -> str | None:
    """Atomically reserve the next cache batch for one workflow, or return None.

    Each workflow owns an independent cache. A batch is reserved only when that
    workflow has no other batch still being filled or waiting to be claimed, so
    Workflow A and Workflow B refill their own caches concurrently without
    blocking each other.
    """
    workflow_id = str(workflow_id).upper()
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        stale_minutes = float(os.environ.get("STRATEGY_CACHE_FILL_STALE_MINUTES", "30"))
        stale_before = (
            dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=stale_minutes)
        ).isoformat()
        conn.execute(
            """
            UPDATE strategy_cache_batches
            SET status='error', error='stale cache fill recovered after process interruption'
            WHERE status='filling' AND workflow_id=? AND created_ts < ?
            """,
            (workflow_id, stale_before),
        )
        # Depth is how many researched-but-unbuilt batches a workflow may hold.
        # One is enough while a builder cycle is the slow half of the pipeline;
        # a faster builder drains a cache before research can refill it, so the
        # operator can buy a deeper buffer. Only ever ONE batch fills at a time,
        # whatever the depth: two concurrent fills in a lane would double-spend
        # research LLM calls and claim articles the lane may never reach.
        try:
            depth = max(1, int(os.environ.get("STRATEGY_CACHE_DEPTH", "2")))
        except ValueError:
            depth = 2
        held = conn.execute(
            """
            SELECT
                SUM(status = 'filling') AS filling,
                COUNT(*) AS held
            FROM strategy_cache_batches
            WHERE status IN ('filling', 'ready') AND workflow_id=?
            """,
            (workflow_id,),
        ).fetchone()
        filling = int((held[0] if held else 0) or 0)
        unbuilt = int((held[1] if held else 0) or 0)
        if filling or unbuilt >= depth:
            conn.rollback()
            return None
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        batch_id = (
            f"cache-{workflow_id}-{now[:19].replace(':', '').replace('-', '')}"
            f"-{uuid.uuid4().hex[:8]}"
        )
        conn.execute(
            """
            INSERT INTO strategy_cache_batches (
                batch_id, status, workflow_id, expected_count, created_ts
            ) VALUES (?, 'filling', ?, ?, ?)
            """,
            (batch_id, workflow_id, int(expected_count), now),
        )
        conn.commit()
        return batch_id
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def recover_orphaned_fill_batches(db: str | Path = DEFAULT_DB) -> int:
    """Clear orphaned ``filling`` cache batches so they stop blocking new fills.

    A batch is ``filling`` only while a process is actively researching a cache
    (between :func:`begin_strategy_cache_batch` and
    :func:`store_strategy_cache_batch`); it holds no usable ``strategy_cache``
    entries and cannot be resumed. If the owning process dies (crash, kill,
    restart) the batch is orphaned, and ``begin_strategy_cache_batch`` then
    refuses to start a fresh fill for that workflow until the orphan ages past
    ``STRATEGY_CACHE_FILL_STALE_MINUTES`` (default 30 min) — stranding the lane.

    Call this at loop startup, where the freshly started loop is the sole process
    so no fill can actually be in progress. Only ``filling`` rows are touched;
    ``active`` batches (which hold the durable, claimable strategy backlog) and
    every other status are left untouched. Returns the number recovered.
    """
    conn = connect(db)
    try:
        cur = conn.execute(
            "UPDATE strategy_cache_batches SET status='error', "
            "error='orphaned fill recovered at loop startup' "
            "WHERE status='filling'"
        )
        conn.commit()
        return int(cur.rowcount or 0)
    finally:
        conn.close()


def store_strategy_cache_batch(
    db: str | Path,
    *,
    batch_id: str,
    entries: list[dict[str, Any]],
) -> None:
    """Persist a complete researched batch and make it available to builders."""
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        batch = conn.execute(
            "SELECT expected_count, status FROM strategy_cache_batches WHERE batch_id = ?",
            (batch_id,),
        ).fetchone()
        if batch is None or str(batch[1]) != "filling":
            raise RuntimeError(f"cache batch {batch_id} is not fillable")
        expected = int(batch[0])
        if not entries:
            raise ValueError("cache batch requires at least one strategy")
        if len(entries) > expected:
            raise ValueError(f"cache batch holds at most {expected} strategies; got {len(entries)}")
        positions = {int(entry["position"]) for entry in entries}
        if positions != set(range(1, len(entries) + 1)):
            raise ValueError(f"cache positions must be 1..{len(entries)}; got {sorted(positions)}")
        if len(entries) < expected:
            # A short batch is supply being thin, not a failure. Refusing it here
            # used to discard every strategy the research call already paid for
            # and leave the lane idle; recording the batch at the size it
            # actually reached keeps the work and lets the next fill top up.
            expected = len(entries)
            conn.execute(
                "UPDATE strategy_cache_batches SET expected_count = ? WHERE batch_id = ?",
                (expected, batch_id),
            )
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        for entry in sorted(entries, key=lambda item: int(item["position"])):
            spec = dict(entry["spec"])
            doc_hash = str(entry["source_doc_hash"])
            conn.execute(
                """
                INSERT INTO strategy_cache (
                    batch_id, position, workflow_id, strategy_id,
                    source_doc_hash, source_url, source_title, spec_json,
                    status, created_ts
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'queued', ?)
                """,
                (
                    batch_id,
                    int(entry["position"]),
                    str(entry["workflow_id"]).upper(),
                    spec.get("id"),
                    doc_hash,
                    str(entry.get("source_url", "")),
                    str(entry.get("source_title", "")),
                    json.dumps(spec, sort_keys=True),
                    now,
                ),
            )
            record_assumptions(
                conn,
                inferred_assumptions(spec),
                assumption_type="research_inference",
                workflow_id=str(entry["workflow_id"]).upper(),
                agent_role="research_source_summary",
                strategy_id=str(spec.get("id") or ""),
                source_url=str(entry.get("source_url") or ""),
                context={
                    "batch_id": batch_id,
                    "position": int(entry["position"]),
                    "source_doc_hash": doc_hash,
                },
            )
            conn.execute(
                """
                UPDATE source_docs
                SET status='cached', workflow_id=?, strategy_id=?, notes=?
                WHERE doc_hash=?
                """,
                (
                    str(entry["workflow_id"]).upper(),
                    spec.get("id"),
                    f"cached in {batch_id}",
                    doc_hash,
                ),
            )
        conn.execute(
            """
            UPDATE strategy_cache_batches
            SET status='ready', ready_ts=?, error=''
            WHERE batch_id=?
            """,
            (now, batch_id),
        )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def fail_strategy_cache_batch(
    db: str | Path,
    *,
    batch_id: str,
    error: str,
) -> None:
    conn = connect(db)
    try:
        conn.execute(
            "UPDATE strategy_cache_batches SET status='error', error=? WHERE batch_id=?",
            (str(error)[-4000:], batch_id),
        )
        conn.commit()
    finally:
        conn.close()


def claim_strategy_cache_batch(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
) -> list[dict[str, Any]]:
    """Claim a cache batch for one workflow's builder lane.

    Resumes a stale ``active`` batch with unfinished entries before claiming a
    fresh ``ready`` one. A worker process that dies abruptly mid-batch (timeout
    kill, OOM, ``BrokenProcessPool``) bypasses ``mark_cached_strategy_complete``
    and leaves its batch ``active`` with ``queued``/``building`` entries that no
    later cycle would otherwise touch — stranding those cached strategies. We
    pick those back up first, returning only the not-yet-built positions, so the
    builders act on every cached strategy instead of orphaning them.
    """
    workflow_id = str(workflow_id).upper()
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        batch_id = ""

        # 1) Resume a stale active batch that still has unfinished work. The
        # staleness guard on activated_ts keeps us from stealing a batch from a
        # live worker; cycles are sequential, so an active batch at claim time is
        # normally from a dead run.
        stale_minutes = float(os.environ.get("STRATEGY_CACHE_ACTIVE_STALE_MINUTES", "30"))
        stale_before = (
            dt.datetime.now(dt.timezone.utc) - dt.timedelta(minutes=stale_minutes)
        ).isoformat()
        stale = conn.execute(
            """
            SELECT b.batch_id FROM strategy_cache_batches b
            WHERE b.status='active' AND b.workflow_id=?
              AND (b.activated_ts='' OR b.activated_ts < ?)
              AND EXISTS (
                  SELECT 1 FROM strategy_cache sc
                  WHERE sc.batch_id=b.batch_id
                    AND sc.status IN ('queued','building')
              )
            ORDER BY b.created_ts LIMIT 1
            """,
            (workflow_id, stale_before),
        ).fetchone()
        if stale is not None:
            batch_id = str(stale[0])
            # A 'building' entry was interrupted in flight; reopen it as queued.
            conn.execute(
                """
                UPDATE strategy_cache SET status='queued', started_ts=''
                WHERE batch_id=? AND status='building'
                """,
                (batch_id,),
            )
            conn.execute(
                "UPDATE strategy_cache_batches SET activated_ts=? WHERE batch_id=?",
                (now, batch_id),
            )
        else:
            # 2) No resumable batch — claim the oldest ready one.
            row = conn.execute(
                """
                SELECT batch_id FROM strategy_cache_batches
                WHERE status='ready' AND workflow_id=? ORDER BY created_ts LIMIT 1
                """,
                (workflow_id,),
            ).fetchone()
            if row is None:
                conn.rollback()
                return []
            batch_id = str(row[0])
            conn.execute(
                "UPDATE strategy_cache_batches SET status='active', activated_ts=? WHERE batch_id=?",
                (now, batch_id),
            )

        rows = conn.execute(
            """
            SELECT batch_id, position, workflow_id, strategy_id,
                   source_doc_hash, source_url, source_title, spec_json
            FROM strategy_cache
            WHERE batch_id=? AND status='queued' ORDER BY position
            """,
            (batch_id,),
        ).fetchall()
        conn.commit()
        return [
            {
                "batch_id": str(item[0]),
                "position": int(item[1]),
                "workflow_id": str(item[2]),
                "strategy_id": item[3],
                "source_doc_hash": str(item[4]),
                "source_url": str(item[5] or ""),
                "source_title": str(item[6] or ""),
                "spec": json.loads(item[7]),
            }
            for item in rows
        ]
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def pending_cache_strategy_count(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
) -> int:
    """Count cached strategies a workflow already has ready to build.

    Counts ``queued`` entries that belong to this workflow's ``ready`` or
    ``active`` cache batches — i.e. researched strategies that are sitting in the
    cache but have not been built yet. ``building`` entries (in flight) and
    entries from ``error``/``complete`` batches are excluded. A cycle uses this to
    decide, at its start, whether it already has enough cached work to run before
    researching anything new.
    """
    workflow_id = str(workflow_id).upper()
    conn = connect(db)
    try:
        row = conn.execute(
            """
            SELECT COUNT(*)
            FROM strategy_cache sc
            JOIN strategy_cache_batches b ON b.batch_id = sc.batch_id
            WHERE sc.workflow_id = ? AND sc.status = 'queued'
              AND b.status IN ('ready', 'active')
            """,
            (workflow_id,),
        ).fetchone()
        return int(row[0])
    finally:
        conn.close()


def claim_cached_strategies(
    db: str | Path = DEFAULT_DB,
    *,
    workflow_id: str,
    count: int = 4,
) -> list[dict[str, Any]]:
    """Consolidate a workflow's already-cached strategies for one builder cycle.

    Unlike :func:`claim_strategy_cache_batch` — which resumes a single
    dead-worker batch and is guarded by staleness so it never steals from a live
    lane — this is the *cycle-start* claim. It drains up to ``count`` ``queued``
    strategies across every ``ready``/``active`` batch the workflow owns, oldest
    batch first, so stranded batches left behind by interrupted cycles get picked
    up and built instead of accumulating forever. It is only called before any
    worker for this DB is live (cycles are sequential), so it does not need the
    staleness guard.

    Side effects, all inside one transaction:
      * every ``ready`` batch for the workflow is promoted to ``active``;
      * any ``building`` entry left mid-flight by an interrupted cycle is reopened
        as ``queued`` so it is reconsidered;
      * the returned entries stay ``queued`` — the builder lane marks them
        ``building`` via :func:`mark_cached_strategy_started` as it reaches each.
    """
    workflow_id = str(workflow_id).upper()
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        # Make every ready batch claimable, then reopen interrupted entries.
        conn.execute(
            """
            UPDATE strategy_cache_batches
            SET status = 'active', activated_ts = ?
            WHERE workflow_id = ? AND status = 'ready'
            """,
            (now, workflow_id),
        )
        conn.execute(
            """
            UPDATE strategy_cache
            SET status = 'queued', started_ts = ''
            WHERE workflow_id = ? AND status = 'building'
              AND batch_id IN (
                  SELECT batch_id FROM strategy_cache_batches
                  WHERE workflow_id = ? AND status = 'active'
              )
            """,
            (workflow_id, workflow_id),
        )
        rows = conn.execute(
            """
            SELECT sc.batch_id, sc.position, sc.workflow_id, sc.strategy_id,
                   sc.source_doc_hash, sc.source_url, sc.source_title, sc.spec_json
            FROM strategy_cache sc
            JOIN strategy_cache_batches b ON b.batch_id = sc.batch_id
            WHERE sc.workflow_id = ? AND sc.status = 'queued' AND b.status = 'active'
            ORDER BY b.created_ts, sc.position
            LIMIT ?
            """,
            (workflow_id, int(count)),
        ).fetchall()
        conn.commit()
        return [
            {
                "batch_id": str(item[0]),
                "position": int(item[1]),
                "workflow_id": str(item[2]),
                "strategy_id": item[3],
                "source_doc_hash": str(item[4]),
                "source_url": str(item[5] or ""),
                "source_title": str(item[6] or ""),
                "spec": json.loads(item[7]),
            }
            for item in rows
        ]
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_cached_strategy_started(
    db: str | Path,
    *,
    batch_id: str,
    position: int,
) -> None:
    conn = connect(db)
    try:
        conn.execute(
            """
            UPDATE strategy_cache SET status='building', started_ts=?, error=''
            WHERE batch_id=? AND position=?
            """,
            (dt.datetime.now(dt.timezone.utc).isoformat(), batch_id, int(position)),
        )
        conn.commit()
    finally:
        conn.close()


def mark_cached_strategy_complete(
    db: str | Path,
    *,
    batch_id: str,
    position: int,
    status: str,
    error: str = "",
) -> None:
    """Finish one cache entry and close the batch after every entry terminates.

    ``triaged`` is terminal too: the proxy-triage stage drops an unambiguously
    untradeable spec for zero LLM cost (orchestrator.run_baton_cycle) and must be
    able to retire its cache row. Rejecting it here left the row stuck ``building``
    forever — claim_cached_strategies reopened it every cycle, so the lane
    re-triaged the same dead spec and never drained or researched anything new.
    """
    if status not in {"built", "failed", "triaged"}:
        raise ValueError("cached strategy status must be built, failed, or triaged")
    conn = connect(db)
    try:
        conn.execute("BEGIN IMMEDIATE")
        now = dt.datetime.now(dt.timezone.utc).isoformat()
        conn.execute(
            """
            UPDATE strategy_cache
            SET status=?, completed_ts=?, error=?
            WHERE batch_id=? AND position=?
            """,
            (status, now, str(error)[-4000:], batch_id, int(position)),
        )
        remaining = conn.execute(
            """
            SELECT COUNT(*) FROM strategy_cache
            WHERE batch_id=? AND status NOT IN ('built', 'failed', 'triaged')
            """,
            (batch_id,),
        ).fetchone()[0]
        if int(remaining) == 0:
            conn.execute(
                "UPDATE strategy_cache_batches SET status='complete', completed_ts=? WHERE batch_id=?",
                (now, batch_id),
            )
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def strategy_cache_counts(db: str | Path = DEFAULT_DB) -> dict[str, int]:
    conn = connect(db)
    try:
        row = conn.execute(
            """
            SELECT
                COALESCE(SUM(CASE WHEN status='queued' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status='building' THEN 1 ELSE 0 END), 0),
                COALESCE(SUM(CASE WHEN status IN ('built','failed','triaged') THEN 1 ELSE 0 END), 0)
            FROM strategy_cache
            """
        ).fetchone()
        return {"queued": int(row[0]), "building": int(row[1]), "completed": int(row[2])}
    finally:
        conn.close()


def claimable_source_docs(
    db: str | Path = DEFAULT_DB,
    docs: list[Any] | None = None,
) -> list[Any]:
    """Return only new/retryable documents, preserving scanner order."""
    docs = list(docs or [])
    if not docs:
        return []
    conn = connect(db)
    try:
        hashes = [source_doc_hash(doc) for doc in docs]
        content_hashes = [
            hashlib.sha256(str(getattr(doc, "text", "") or "").encode("utf-8")).hexdigest()[:16]
            for doc in docs
        ]
        placeholders = ",".join("?" for _ in hashes)
        rows = conn.execute(
            f"""
            SELECT doc_hash, status, COALESCE(attempts, 0), claimed_at
            FROM source_docs
            WHERE doc_hash IN ({placeholders})
            """,
            hashes,
        ).fetchall()
        state = {str(row[0]): row[1:] for row in rows}
        content_placeholders = ",".join("?" for _ in content_hashes)
        content_rows = conn.execute(
            f"""
            SELECT content_hash, status FROM source_docs
            WHERE content_hash IN ({content_placeholders})
              AND status IN ('in_use','cached','used','built','error','failed_to_converge')
            """,
            content_hashes,
        ).fetchall()
        blocked_content = {str(row[0]) for row in content_rows if row[0]}
        now = dt.datetime.now(dt.timezone.utc)
        stale_minutes = float(os.environ.get("SOURCE_CLAIM_STALE_MINUTES", "180"))
        out: list[Any] = []
        for doc, doc_hash, content_hash in zip(docs, hashes, content_hashes, strict=True):
            row = state.get(doc_hash)
            if content_hash and content_hash in blocked_content:
                continue
            if row is None:
                out.append(doc)
                continue
            status, attempts, claimed_at = str(row[0] or ""), int(row[1] or 0), str(row[2] or "")
            if attempts >= 2 or status in {"cached", "used", "built", "error", "failed_to_converge"}:
                continue
            if status == "in_use":
                try:
                    claimed_ts = dt.datetime.fromisoformat(claimed_at).astimezone(dt.timezone.utc)
                except Exception:
                    claimed_ts = now
                if (now - claimed_ts).total_seconds() < stale_minutes * 60:
                    continue
            out.append(doc)
        return out
    finally:
        conn.close()


def exhausted_source_urls(db: str | Path = DEFAULT_DB) -> set[str]:
    """Return source URLs not worth re-fetching this cycle.

    A URL is exhausted when it already reached a terminal status
    (cached/used/built/error/failed_to_converge), used up its retries, or is
    still actively claimed by a workflow. Passing this set into ``scan_sources``
    lets the scanner drop those links before downloading their bodies — the same
    rule ``claimable_source_docs`` applies, only earlier, to avoid wasted fetches.
    """
    conn = connect(db)
    try:
        rows = conn.execute(
            "SELECT url, status, COALESCE(attempts, 0), claimed_at "
            "FROM source_docs WHERE url IS NOT NULL AND url != ''"
        ).fetchall()
    finally:
        conn.close()
    now = dt.datetime.now(dt.timezone.utc)
    stale_minutes = float(os.environ.get("SOURCE_CLAIM_STALE_MINUTES", "180"))
    terminal = {"cached", "used", "built", "error", "failed_to_converge"}
    out: set[str] = set()
    for url, status, attempts, claimed_at in rows:
        status = str(status or "")
        if int(attempts or 0) >= 2 or status in terminal:
            out.add(str(url))
            continue
        if status == "in_use":
            try:
                claimed_ts = dt.datetime.fromisoformat(str(claimed_at)).astimezone(dt.timezone.utc)
            except Exception:
                claimed_ts = now
            if (now - claimed_ts).total_seconds() < stale_minutes * 60:
                out.add(str(url))
    return out


def retryable_source_docs(
    db: str | Path = DEFAULT_DB,
    *,
    limit: int = 50,
) -> list[dict[str, str]]:
    """Return URL/title/source for docs that failed once and remain retryable.

    A source doc whose research fails transiently is parked at ``retry_pending``
    (or left ``in_use`` by a workflow that crashed mid-research). It only earns
    its second attempt if the scanner re-surfaces its URL, but ``scan_sources``
    walks a forward-only per-source article cursor that almost never revisits a
    URL it has already passed -- so the doc is orphaned: the dashboard counts it
    as "scanned" forever and it never reaches a terminal state. The claim path
    re-fetches these URLs directly (see ``source_scanner.refetch_articles``) so
    every scanned source eventually drains to ``used``/``built``/``error``.

    Oldest first, so the longest-stuck articles drain first. Eligibility mirrors
    ``claimable_source_docs``: ``retry_pending`` always, plus ``in_use`` whose
    claim has gone stale, with fewer than two attempts.
    """
    conn = connect(db)
    try:
        rows = conn.execute(
            "SELECT url, title, source, status, COALESCE(attempts, 0), claimed_at "
            "FROM source_docs "
            "WHERE url IS NOT NULL AND url != '' "
            "AND status IN ('retry_pending', 'in_use') "
            "AND COALESCE(attempts, 0) < 2 "
            "ORDER BY ts"
        ).fetchall()
    finally:
        conn.close()
    now = dt.datetime.now(dt.timezone.utc)
    stale_minutes = float(os.environ.get("SOURCE_CLAIM_STALE_MINUTES", "180"))
    out: list[dict[str, str]] = []
    for url, title, source, status, _attempts, claimed_at in rows:
        if str(status or "") == "in_use":
            try:
                claimed_ts = dt.datetime.fromisoformat(str(claimed_at)).astimezone(dt.timezone.utc)
            except Exception:
                claimed_ts = now
            # An in_use claim younger than the stale window is still being worked
            # by a live workflow; leave it alone.
            if (now - claimed_ts).total_seconds() < stale_minutes * 60:
                continue
        out.append({"url": str(url), "title": str(title or ""), "source": str(source or "")})
        if len(out) >= max(1, int(limit)):
            break
    return out


def claim_source_docs(
    db: str | Path = DEFAULT_DB,
    *,
    docs: list[Any],
    workflow_id: str,
    count: int,
) -> list[Any]:
    """
    Atomically claim up to ``count`` source docs for one workflow.

    Claimed docs are marked ``in_use`` so another workflow cannot research the
    same article. Docs that already reached ``used``/``built``/``error`` are
    skipped. A doc can be claimed at most twice, matching the one-retry rule for
    research failures.
    """
    if count <= 0:
        return []
    conn = connect(db)
    claimed: list[Any] = []
    try:
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        conn.execute("BEGIN IMMEDIATE")
        for doc in docs:
            if len(claimed) >= count:
                break
            doc_hash = source_doc_hash(doc)
            content_hash = hashlib.sha256(
                str(getattr(doc, "text", "") or "").encode("utf-8")
            ).hexdigest()[:16]
            duplicate = conn.execute(
                """
                SELECT 1 FROM source_docs
                WHERE content_hash=? AND doc_hash<>?
                  AND status IN ('in_use','cached','used','built','error','failed_to_converge')
                LIMIT 1
                """,
                (content_hash, doc_hash),
            ).fetchone()
            if content_hash and duplicate:
                continue
            row = conn.execute(
                """
                SELECT status, COALESCE(attempts, 0)
                FROM source_docs
                WHERE doc_hash = ?
                """,
                (doc_hash,),
            ).fetchone()
            if row is None:
                conn.execute(
                    """
                    INSERT OR IGNORE INTO source_docs (
                        doc_hash, ts, url, title, source, fetched_at,
                        content_hash, text_chars, status, strategy_id, notes
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, 'scanned', NULL, '')
                    """,
                    (
                        doc_hash,
                        ts,
                        getattr(doc, "url", ""),
                        getattr(doc, "title", ""),
                        getattr(doc, "source", ""),
                        getattr(doc, "fetched_at", ""),
                        content_hash,
                        len(str(getattr(doc, "text", "") or "")),
                    ),
                )
                row = ("scanned", 0)
            status = str(row[0] or "")
            attempts = int(row[1] or 0)
            if status == "in_use":
                stale_minutes = float(os.environ.get("SOURCE_CLAIM_STALE_MINUTES", "180"))
                claim_row = conn.execute(
                    "SELECT claimed_at FROM source_docs WHERE doc_hash = ?",
                    (doc_hash,),
                ).fetchone()
                claimed_at = str(claim_row[0] or "") if claim_row else ""
                try:
                    claimed_ts = dt.datetime.fromisoformat(claimed_at)
                except Exception:
                    claimed_ts = None
                if claimed_ts is not None:
                    age = dt.datetime.now(dt.timezone.utc) - claimed_ts.astimezone(dt.timezone.utc)
                    if age.total_seconds() >= stale_minutes * 60:
                        status = "retry_pending"
                if status == "in_use":
                    continue
            if status in {"cached", "used", "built", "error", "failed_to_converge"}:
                continue
            if attempts >= 2:
                conn.execute(
                    "UPDATE source_docs SET status = 'error', notes = ? WHERE doc_hash = ?",
                    ("research attempts exhausted", doc_hash),
                )
                continue
            conn.execute(
                """
                UPDATE source_docs
                SET status = 'in_use',
                    workflow_id = ?,
                    attempts = COALESCE(attempts, 0) + 1,
                    claimed_at = ?,
                    notes = ?
                WHERE doc_hash = ?
                """,
                (workflow_id, ts, f"claimed by workflow {workflow_id}", doc_hash),
            )
            claimed.append(doc)
        conn.commit()
        return claimed
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


def mark_source_docs_used(
    db: str | Path = DEFAULT_DB,
    *,
    docs: list[Any],
    workflow_id: str,
    strategy_id: str | None = None,
    notes: str = "",
) -> None:
    conn = connect(db)
    try:
        for doc in docs:
            conn.execute(
                """
                UPDATE source_docs
                SET status = 'used',
                    workflow_id = ?,
                    strategy_id = COALESCE(?, strategy_id),
                    notes = ?
                WHERE doc_hash = ?
                """,
                (workflow_id, strategy_id, notes[-2000:], source_doc_hash(doc)),
            )
        conn.commit()
    finally:
        conn.close()


def release_source_docs_after_error(
    db: str | Path = DEFAULT_DB,
    *,
    docs: list[Any],
    workflow_id: str,
    error: str,
) -> None:
    conn = connect(db)
    try:
        for doc in docs:
            doc_hash = source_doc_hash(doc)
            row = conn.execute(
                "SELECT COALESCE(attempts, 0) FROM source_docs WHERE doc_hash = ?",
                (doc_hash,),
            ).fetchone()
            attempts = int(row[0] if row else 1)
            status = "error" if attempts >= 2 else "retry_pending"
            conn.execute(
                """
                UPDATE source_docs
                SET status = ?,
                    workflow_id = ?,
                    notes = ?
                WHERE doc_hash = ?
                """,
                (status, workflow_id, str(error)[-2000:], doc_hash),
            )
        conn.commit()
    finally:
        conn.close()


def update_source_doc_status(
    conn: sqlite3.Connection,
    doc: Any,
    status: str,
    strategy_id: str | None = None,
    notes: str = "",
) -> None:
    import hashlib

    url = getattr(doc, "url", "")
    title = getattr(doc, "title", "")
    doc_hash = hashlib.sha256(f"{url}|{title}".encode("utf-8")).hexdigest()[:16]
    conn.execute(
        """
        UPDATE source_docs
        SET status = ?, strategy_id = COALESCE(?, strategy_id), notes = ?
        WHERE doc_hash = ?
        """,
        (status, strategy_id, notes[-2000:], doc_hash),
    )
    conn.commit()


# --------------------------------------------------------------------------- #
# Search-first discovery frontier (article_search.py). A queue of candidate    #
# article URLs from grounded search / GitHub repo search / link-graph         #
# harvesting; consumed through the same source_scanner gates as the legacy    #
# site-crawl path, so the frontier only ever adds candidates -- it never      #
# writes to source_docs itself.                                               #
# --------------------------------------------------------------------------- #
def frontier_url_key(url: str) -> str:
    """Normalize a URL for frontier dedup: drop the fragment, lowercase the
    scheme/host, and strip a trailing slash from the path so
    `https://x.com/a`, `https://x.com/a/` and `https://X.com/a#frag` collide."""
    try:
        parsed = urlparse(str(url or "").strip())
    except Exception:  # noqa: BLE001 - malformed input just keys on itself
        return str(url or "").strip()
    scheme = (parsed.scheme or "").lower()
    host = (parsed.netloc or "").lower()
    path = (parsed.path or "").rstrip("/")
    key = f"{scheme}://{host}{path}"
    if parsed.query:
        key = f"{key}?{parsed.query}"
    return key


def frontier_add(
    db: str | Path = DEFAULT_DB,
    urls: list[str] | None = None,
    *,
    producer: str,
    query: str = "",
    scores: dict[str, float] | None = None,
) -> int:
    """Insert new candidate URLs into the frontier as ``pending``.

    Dedupes by normalized ``url_key`` (INSERT OR IGNORE) and additionally skips
    any URL (or its trailing-slash variant) already present in ``source_docs``
    -- an article already scanned through the legacy path or a prior frontier
    pull must not be re-queued. Bumps ``frontier_yield.urls_added`` for
    ``(producer, query)`` by the number actually inserted.

    ``scores`` optionally carries the ranker's pre-fetch quality estimate per
    URL (see web_discovery); rows are drained best-first by
    ``frontier_pending(best_first=True)``. Producers that have no estimate
    (link-graph harvesting, GitHub repo rows) simply leave it at 0.
    """
    urls = [str(u).strip() for u in (urls or []) if u]
    if not urls:
        return 0
    conn = connect(db)
    try:
        variants: set[str] = set()
        for url in urls:
            variants.add(url)
            variants.add(url.rstrip("/"))
            # A DB row may carry the trailing slash the candidate lacks.
            variants.add(url.rstrip("/") + "/")
        placeholders = ",".join("?" for _ in variants)
        existing = {
            str(row[0]) for row in conn.execute(
                f"SELECT url FROM source_docs WHERE url IN ({placeholders})",
                list(variants),
            ).fetchall()
        }
        existing_rstrip = {u.rstrip("/") for u in existing}
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        inserted = 0
        seen_keys: set[str] = set()
        for url in urls:
            if url in existing or url.rstrip("/") in existing_rstrip:
                continue
            key = frontier_url_key(url)
            if key in seen_keys:
                continue
            seen_keys.add(key)
            cur = conn.execute(
                """
                INSERT OR IGNORE INTO frontier
                    (url, url_key, producer, query, status, discovered_at, score)
                VALUES (?, ?, ?, ?, 'pending', ?, ?)
                """,
                (url, key, producer, query, ts, float((scores or {}).get(url, 0.0))),
            )
            if cur.rowcount:
                inserted += 1
        if inserted:
            conn.execute(
                """
                INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used)
                VALUES (?, ?, ?, 0, ?)
                ON CONFLICT(producer, query) DO UPDATE SET
                    urls_added = urls_added + excluded.urls_added,
                    last_used = excluded.last_used
                """,
                (producer, query, inserted, ts),
            )
        conn.commit()
        return inserted
    finally:
        conn.close()


def frontier_pending(
    db: str | Path = DEFAULT_DB,
    limit: int = 50,
    producers: tuple[str, ...] | None = None,
    best_first: bool = False,
) -> list[dict[str, Any]]:
    """Pending frontier rows: ``{id, url, producer, query, score}``.

    Oldest-first by default. ``best_first=True`` drains by descending ranker
    score (ties broken oldest-first), which is what a fetch-budgeted pull wants:
    the fetch is the expensive step, so spend it on the best-looking candidates
    rather than on whatever happened to be queued first.
    """
    order = "score DESC, id ASC" if best_first else "id ASC"
    conn = connect(db)
    try:
        if producers:
            placeholders = ",".join("?" for _ in producers)
            rows = conn.execute(
                f"""
                SELECT id, url, producer, query, score FROM frontier
                WHERE status = 'pending' AND producer IN ({placeholders})
                ORDER BY {order} LIMIT ?
                """,
                (*producers, limit),
            ).fetchall()
        else:
            rows = conn.execute(
                f"""
                SELECT id, url, producer, query, score FROM frontier
                WHERE status = 'pending'
                ORDER BY {order} LIMIT ?
                """,
                (limit,),
            ).fetchall()
        return [
            {
                "id": row[0], "url": row[1], "producer": row[2], "query": row[3],
                "score": float(row[4] or 0.0),
            }
            for row in rows
        ]
    finally:
        conn.close()


def frontier_mark(db: str | Path = DEFAULT_DB, ids: list[int] | None = None, status: str = "") -> None:
    """Set ``status`` + ``consumed_at`` on the given frontier row ids.

    Reverting to ``pending`` (a fetched-but-surplus row handed back for a later
    fill) clears ``consumed_at`` so the row is indistinguishable from one that
    was never consumed.
    """
    ids = list(ids or [])
    if not ids:
        return
    conn = connect(db)
    try:
        ts = "" if status == "pending" else dt.datetime.now(dt.timezone.utc).isoformat()
        placeholders = ",".join("?" for _ in ids)
        conn.execute(
            f"UPDATE frontier SET status = ?, consumed_at = ? WHERE id IN ({placeholders})",
            (status, ts, *ids),
        )
        conn.commit()
    finally:
        conn.close()


def frontier_record_survivals(db: str | Path = DEFAULT_DB, rows: list[tuple[str, str]] | None = None) -> None:
    """Bump ``frontier_yield.urls_survived`` once per (producer, query) in ``rows``."""
    rows = rows or []
    if not rows:
        return
    conn = connect(db)
    try:
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        counts: dict[tuple[str, str], int] = {}
        for producer, query in rows:
            counts[(producer, query)] = counts.get((producer, query), 0) + 1
        for (producer, query), n in counts.items():
            conn.execute(
                """
                INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used)
                VALUES (?, ?, 0, ?, ?)
                ON CONFLICT(producer, query) DO UPDATE SET
                    urls_survived = urls_survived + excluded.urls_survived,
                    last_used = excluded.last_used
                """,
                (producer, query, n, ts),
            )
        conn.commit()
    finally:
        conn.close()


def frontier_pending_count(
    db: str | Path = DEFAULT_DB, producers: tuple[str, ...] | None = None
) -> int:
    conn = connect(db)
    try:
        if producers:
            placeholders = ",".join("?" for _ in producers)
            row = conn.execute(
                f"SELECT COUNT(*) FROM frontier WHERE status = 'pending' "
                f"AND producer IN ({placeholders})",
                tuple(producers),
            ).fetchone()
        else:
            row = conn.execute("SELECT COUNT(*) FROM frontier WHERE status = 'pending'").fetchone()
        return int(row[0] if row else 0)
    finally:
        conn.close()


def frontier_yield_weights(db: str | Path = DEFAULT_DB) -> dict[tuple[str, str], tuple[int, int]]:
    """``{(producer, query): (urls_added, urls_survived)}`` for every seen query."""
    conn = connect(db)
    try:
        rows = conn.execute(
            "SELECT producer, query, urls_added, urls_survived FROM frontier_yield"
        ).fetchall()
        return {(str(r[0]), str(r[1])): (int(r[2] or 0), int(r[3] or 0)) for r in rows}
    finally:
        conn.close()


def frontier_producer_yield(db: str | Path = DEFAULT_DB) -> dict[str, tuple[int, int]]:
    """``{producer: (urls_added, urls_survived)}`` -- the per-producer rollup the
    discovery bandit samples over when deciding which producer to spend the next
    call on."""
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT producer, SUM(urls_added), SUM(urls_survived)
            FROM frontier_yield GROUP BY producer
            """
        ).fetchall()
        return {str(r[0]): (int(r[1] or 0), int(r[2] or 0)) for r in rows}
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# Per-domain discovery reputation (web_discovery.py).                          #
# --------------------------------------------------------------------------- #
def _domain_of(url: str) -> str:
    try:
        host = (urlparse(str(url or "")).hostname or "").lower()
    except Exception:  # noqa: BLE001 - a malformed URL simply has no domain
        return ""
    return host[4:] if host.startswith("www.") else host


def record_domain_candidates(db: str | Path = DEFAULT_DB, domains: list[str] | None = None) -> None:
    """Count candidate URLs a domain supplied (pre-fetch, pre-gate)."""
    domains = [d for d in (domains or []) if d]
    if not domains:
        return
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    counts: dict[str, int] = {}
    for domain in domains:
        counts[domain] = counts.get(domain, 0) + 1
    conn = connect(db)
    try:
        for domain, n in counts.items():
            conn.execute(
                """
                INSERT INTO domain_reputation (domain, candidates, first_seen, last_seen)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    candidates = candidates + excluded.candidates,
                    last_seen = excluded.last_seen
                """,
                (domain, n, ts, ts),
            )
        conn.commit()
    finally:
        conn.close()


def record_domain_gate(
    db: str | Path = DEFAULT_DB,
    outcomes: list[tuple[str, bool, float]] | None = None,
) -> None:
    """Record (domain, passed_gate, quality_score) for fetched candidates.

    ``avg_quality`` is kept as a running mean over gate-passing documents only,
    so a domain that publishes a few excellent articles among many irrelevant
    pages is judged on what it actually contributes.
    """
    outcomes = list(outcomes or [])
    if not outcomes:
        return
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        for domain, passed, quality in outcomes:
            if not domain:
                continue
            row = conn.execute(
                "SELECT gate_pass, avg_quality FROM domain_reputation WHERE domain = ?",
                (domain,),
            ).fetchone()
            passes = int(row[0] or 0) if row else 0
            avg = float(row[1] or 0.0) if row else 0.0
            if passed:
                avg = (avg * passes + float(quality)) / (passes + 1)
            conn.execute(
                """
                INSERT INTO domain_reputation
                    (domain, gate_pass, gate_reject, avg_quality, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    gate_pass = gate_pass + excluded.gate_pass,
                    gate_reject = gate_reject + excluded.gate_reject,
                    avg_quality = excluded.avg_quality,
                    last_seen = excluded.last_seen
                """,
                (domain, 1 if passed else 0, 0 if passed else 1, avg, ts, ts),
            )
        conn.commit()
    finally:
        conn.close()


def record_domain_docs_used(db: str | Path = DEFAULT_DB, domains: list[str] | None = None) -> None:
    """Count documents a domain actually supplied to the research agent."""
    domains = [d for d in (domains or []) if d]
    if not domains:
        return
    counts: dict[str, int] = {}
    for domain in domains:
        counts[domain] = counts.get(domain, 0) + 1
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        for domain, n in counts.items():
            conn.execute(
                """
                INSERT INTO domain_reputation (domain, docs_used, first_seen, last_seen)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    docs_used = docs_used + excluded.docs_used,
                    last_seen = excluded.last_seen
                """,
                (domain, n, ts, ts),
            )
        conn.commit()
    finally:
        conn.close()


def mute_domain(db: str | Path = DEFAULT_DB, domain: str = "", days: int = 30) -> None:
    """Stop ranking candidates from ``domain`` for ``days`` (soft, expiring).

    Softer than the permanent ``blocked_urls.json`` blocklist on purpose: a
    domain that produced nothing for a month may still publish something good
    later, and a hard block is unrecoverable without operator action.
    """
    if not domain:
        return
    until = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(days=max(1, int(days)))).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO domain_reputation (domain, muted_until, first_seen, last_seen)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET muted_until = excluded.muted_until
            """,
            (domain, until, until, until),
        )
        conn.commit()
    finally:
        conn.close()


def domain_reputation(db: str | Path = DEFAULT_DB) -> dict[str, dict[str, Any]]:
    """Every known domain's reputation row, keyed by domain."""
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT domain, candidates, gate_pass, gate_reject, docs_used, strategies,
                   alpha_passes, best_oos_sharpe, avg_quality, muted_until, sitemap_polled
            FROM domain_reputation
            """
        ).fetchall()
    finally:
        conn.close()
    return {
        str(row[0]): {
            "domain": str(row[0]),
            "candidates": int(row[1] or 0),
            "gate_pass": int(row[2] or 0),
            "gate_reject": int(row[3] or 0),
            "docs_used": int(row[4] or 0),
            "strategies": int(row[5] or 0),
            "alpha_passes": int(row[6] or 0),
            "best_oos_sharpe": float(row[7] or 0.0),
            "avg_quality": float(row[8] or 0.0),
            "muted_until": str(row[9] or ""),
            "sitemap_polled": str(row[10] or ""),
        }
        for row in rows
    }


def mark_sitemap_polled(db: str | Path = DEFAULT_DB, domain: str = "") -> None:
    """Stamp ``domain``'s sitemap as harvested now, so the bulk producer rotates
    on to another proven domain instead of re-walking this one."""
    if not domain:
        return
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO domain_reputation (domain, sitemap_polled, first_seen, last_seen)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(domain) DO UPDATE SET sitemap_polled = excluded.sitemap_polled
            """,
            (domain, ts, ts, ts),
        )
        conn.commit()
    finally:
        conn.close()


def refresh_domain_reputation_from_runs(db: str | Path = DEFAULT_DB) -> int:
    """Fold backtest outcomes back into per-domain reputation.

    Joins ``runs.source_url`` to a domain and recomputes strategies /
    alpha_passes / best_oos_sharpe from scratch (idempotent, so it can run every
    cycle). This is the loop that makes keyless discovery compound: a domain is
    ultimately judged by whether the strategies written from its articles
    survived out-of-sample, not by how article-shaped its pages look.
    """
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT source_url, passed_alpha_gate, oos_sharpe FROM runs
            WHERE source_url IS NOT NULL AND source_url != ''
            """
        ).fetchall()
        agg: dict[str, list[float]] = {}
        for source_url, passed, sharpe in rows:
            domain = _domain_of(source_url)
            if not domain:
                continue
            entry = agg.setdefault(domain, [0.0, 0.0, 0.0])
            entry[0] += 1
            entry[1] += 1 if int(passed or 0) else 0
            entry[2] = max(entry[2], float(sharpe or 0.0))
        ts = dt.datetime.now(dt.timezone.utc).isoformat()
        for domain, (strategies, alpha_passes, best) in agg.items():
            conn.execute(
                """
                INSERT INTO domain_reputation
                    (domain, strategies, alpha_passes, best_oos_sharpe, first_seen, last_seen)
                VALUES (?, ?, ?, ?, ?, ?)
                ON CONFLICT(domain) DO UPDATE SET
                    strategies = excluded.strategies,
                    alpha_passes = excluded.alpha_passes,
                    best_oos_sharpe = excluded.best_oos_sharpe
                """,
                (domain, int(strategies), int(alpha_passes), float(best), ts, ts),
            )
        conn.commit()
        return len(agg)
    finally:
        conn.close()


# --------------------------------------------------------------------------- #
# RSS/Atom feed poll state (conditional GET) and near-duplicate memory.        #
# --------------------------------------------------------------------------- #
def feed_states(db: str | Path = DEFAULT_DB) -> dict[str, dict[str, Any]]:
    conn = connect(db)
    try:
        rows = conn.execute(
            """
            SELECT url, domain, etag, last_modified, last_polled, last_status,
                   items_added, failures
            FROM feed_state
            """
        ).fetchall()
    finally:
        conn.close()
    return {
        str(row[0]): {
            "url": str(row[0]), "domain": str(row[1] or ""), "etag": str(row[2] or ""),
            "last_modified": str(row[3] or ""), "last_polled": str(row[4] or ""),
            "last_status": int(row[5] or 0), "items_added": int(row[6] or 0),
            "failures": int(row[7] or 0),
        }
        for row in rows
    }


def feed_state_update(
    db: str | Path = DEFAULT_DB,
    url: str = "",
    *,
    domain: str = "",
    etag: str = "",
    last_modified: str = "",
    status: int = 0,
    items_added: int = 0,
    failed: bool = False,
) -> None:
    """Upsert a feed's conditional-GET validators and poll outcome."""
    if not url:
        return
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            """
            INSERT INTO feed_state
                (url, domain, etag, last_modified, last_polled, last_status, items_added, failures)
            VALUES (?, ?, ?, ?, ?, ?, ?, ?)
            ON CONFLICT(url) DO UPDATE SET
                domain = excluded.domain,
                etag = CASE WHEN excluded.etag != '' THEN excluded.etag ELSE feed_state.etag END,
                last_modified = CASE WHEN excluded.last_modified != ''
                    THEN excluded.last_modified ELSE feed_state.last_modified END,
                last_polled = excluded.last_polled,
                last_status = excluded.last_status,
                items_added = feed_state.items_added + excluded.items_added,
                failures = CASE WHEN ? THEN feed_state.failures + 1 ELSE 0 END
            """,
            (
                url, domain, etag, last_modified, ts, int(status), int(items_added),
                1 if failed else 0, 1 if failed else 0,
            ),
        )
        conn.commit()
    finally:
        conn.close()


_SIMHASH_KEEP = 5000


def simhash_add(db: str | Path = DEFAULT_DB, url_key: str = "", value: int = 0) -> None:
    """Remember a document's 64-bit simhash, pruning the oldest rows."""
    if not url_key:
        return
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            "INSERT OR REPLACE INTO doc_simhash (url_key, simhash, ts) VALUES (?, ?, ?)",
            (url_key, str(int(value)), ts),
        )
        conn.execute(
            """
            DELETE FROM doc_simhash WHERE url_key NOT IN (
                SELECT url_key FROM doc_simhash ORDER BY ts DESC LIMIT ?
            )
            """,
            (_SIMHASH_KEEP,),
        )
        conn.commit()
    finally:
        conn.close()


def simhash_values(db: str | Path = DEFAULT_DB, limit: int = _SIMHASH_KEEP) -> list[tuple[str, int]]:
    conn = connect(db)
    try:
        rows = conn.execute(
            "SELECT url_key, simhash FROM doc_simhash ORDER BY ts DESC LIMIT ?", (limit,)
        ).fetchall()
    finally:
        conn.close()
    out: list[tuple[str, int]] = []
    for url_key, value in rows:
        try:
            out.append((str(url_key), int(value)))
        except (TypeError, ValueError):
            continue
    return out


def runs_dataframe(db: str | Path = DEFAULT_DB) -> pd.DataFrame:
    conn = connect(db)
    try:
        return pd.read_sql_query("SELECT * FROM runs ORDER BY score DESC, ts DESC", conn)
    finally:
        conn.close()


def table_dataframe(db: str | Path, table: str) -> pd.DataFrame:
    conn = connect(db)
    try:
        return pd.read_sql_query(f"SELECT * FROM {table}", conn)
    finally:
        conn.close()


def export_xlsx(db: str | Path = DEFAULT_DB, out: str | Path = "results.xlsx") -> Path:
    df = runs_dataframe(db)
    out_path = Path(out)
    try:
        iterations = table_dataframe(db, "builder_iterations")
        asset_results = table_dataframe(db, "run_asset_results")
        sources = table_dataframe(db, "source_docs")
        telemetry = table_dataframe(db, "system_telemetry")
        failures = table_dataframe(db, "strategy_failures")
        averages = table_dataframe(db, "runtime_averages")
        cache = table_dataframe(db, "strategy_cache")
        cache_batches = table_dataframe(db, "strategy_cache_batches")
        robustness = table_dataframe(db, "robustness_results")
        metric_sets = table_dataframe(db, "run_metric_sets")
        walk_forward = table_dataframe(db, "walk_forward_results")
        parameter_stability = table_dataframe(db, "parameter_stability_results")
        monte_carlo = table_dataframe(db, "monte_carlo_bins")
        trades = table_dataframe(db, "run_trades")
        assumption_clusters = table_dataframe(db, "gemini_assumption_clusters")
        assumption_observations = table_dataframe(db, "gemini_assumption_observations")
        with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="runs", index=False)
            if not df.empty:
                # The sheet is exactly what `bot.py select` returns. It used to
                # re-implement the gate inline and had drifted (a flat 30-trade
                # per-asset floor the selector no longer applies).
                from selection import pick_best

                shortlist = pick_best(db, limit=None)
                if not shortlist.empty:
                    shortlist.to_excel(writer, sheet_name="shortlist", index=False)
            if not iterations.empty:
                iterations.sort_values(["strategy_id", "iteration", "ts"]).to_excel(
                    writer, sheet_name="iterations", index=False
                )
            if not asset_results.empty:
                asset_results.sort_values(["run_id", "symbol"]).to_excel(
                    writer, sheet_name="asset_breakdown", index=False
                )
            if not sources.empty:
                sources.sort_values(["ts", "source"]).to_excel(writer, sheet_name="sources", index=False)
            if not telemetry.empty:
                telemetry.sort_values(["ts", "workflow_id", "agent_role"]).to_excel(
                    writer, sheet_name="system_telemetry", index=False
                )
            if not averages.empty:
                averages = averages.copy()
                averages["avg_seconds"] = averages["total_seconds"] / averages["count"].clip(lower=1)
                averages.sort_values(["stage"]).to_excel(
                    writer, sheet_name="runtime_averages", index=False
                )
            if not failures.empty:
                failures.sort_values(["ts", "strategy_id"]).to_excel(
                    writer, sheet_name="strategy_failures", index=False
                )
            if not cache.empty:
                cache.sort_values(["created_ts", "batch_id", "position"]).to_excel(
                    writer, sheet_name="strategy_cache", index=False
                )
            if not cache_batches.empty:
                cache_batches.sort_values(["created_ts"]).to_excel(
                    writer, sheet_name="cache_batches", index=False
                )
            robustness.sort_values(["run_id"]).to_excel(writer, sheet_name="robustness", index=False)
            monte_carlo.sort_values(["run_id", "distribution", "bin_number"]).to_excel(writer, sheet_name="monte_carlo", index=False)
            walk_forward.sort_values(["run_id", "fold"]).to_excel(writer, sheet_name="walk_forward", index=False)
            parameter_stability.sort_values(["run_id", "point"]).to_excel(writer, sheet_name="parameter_stability", index=False)
            stress = metric_sets[metric_sets["scenario"] != "base"]
            stress.sort_values(["run_id", "scenario"]).to_excel(writer, sheet_name="stress_tests", index=False)
            trades.sort_values(["run_id", "trade_number"]).to_excel(writer, sheet_name="trades", index=False)
            if not assumption_clusters.empty:
                assumption_clusters.sort_values(
                    ["status", "occurrence_count", "last_seen_ts"],
                    ascending=[True, False, False],
                ).to_excel(writer, sheet_name="gemini_assumptions", index=False)
            if not assumption_observations.empty:
                assumption_observations.sort_values(
                    ["cluster_id", "ts"]
                ).to_excel(writer, sheet_name="assumption_evidence", index=False)
            if not df.empty:
                summary = (
                    df.groupby(["asset_class", "family", "template"], dropna=False)
                    .agg(
                        strategies=("strategy_id", "nunique"),
                        best_oos_sharpe=("oos_sharpe", "max"),
                        best_oos_return_pct=("oos_return_pct", "max"),
                        median_oos_return_pct=("oos_return_pct", "median"),
                        median_oos_trades=("oos_trades", "median"),
                        keep_count=("passes_filters", "sum"),
                    )
                    .reset_index()
                    .sort_values(["keep_count", "best_oos_sharpe"], ascending=[False, False])
                )
                summary.to_excel(writer, sheet_name="summary_by_asset", index=False)
        assumption_conn = connect(db)
        try:
            render_assumption_document(
                assumption_conn, out_path.with_name("GEMINI_ASSUMPTIONS.md")
            )
        finally:
            assumption_conn.close()
        return out_path
    except ImportError:
        csv_path = out_path.with_suffix(".csv")
        df.to_csv(csv_path, index=False)
        return csv_path


def latest_run(db: str | Path = DEFAULT_DB, strategy_id: str | None = None) -> dict[str, Any] | None:
    conn = connect(db)
    try:
        if strategy_id:
            row = conn.execute(
                "SELECT * FROM runs WHERE strategy_id = ? ORDER BY ts DESC LIMIT 1",
                (strategy_id,),
            ).fetchone()
        else:
            row = conn.execute("SELECT * FROM runs ORDER BY score DESC, ts DESC LIMIT 1").fetchone()
        if row is None:
            return None
        columns = [d[0] for d in conn.execute("SELECT * FROM runs LIMIT 0").description]
        return dict(zip(columns, row, strict=True))
    finally:
        conn.close()


def reanalyze_stored_run(db: str | Path, run_id: int, *, mc_paths: int = 10_000) -> dict[str, Any]:
    """Refresh deterministic Monte Carlo/confidence from persisted finalist evidence."""
    from financial_metrics import compute_financial_metrics
    from robustness import deterministic_seed, gate_verdict, monte_carlo_analysis

    conn = connect(db)
    try:
        run = conn.execute("SELECT * FROM runs WHERE id=?", (int(run_id),)).fetchone()
        if run is None:
            raise ValueError(f"run {run_id} does not exist")
        columns = [row[1] for row in conn.execute("PRAGMA table_info(runs)").fetchall()]
        run_row = dict(zip(columns, run, strict=True))
        points = pd.read_sql_query("SELECT * FROM run_equity_points WHERE run_id=? AND split='oos' ORDER BY point", conn, params=(run_id,))
        trades = pd.read_sql_query("SELECT * FROM run_trades WHERE run_id=? AND split='oos' ORDER BY trade_number", conn, params=(run_id,))
        if points.empty:
            raise RuntimeError("stored run has no finalist equity evidence; rebuild the strategy first")
        parsed = pd.to_datetime(points["ts"], errors="coerce")
        index = pd.DatetimeIndex(parsed) if parsed.notna().all() else pd.RangeIndex(len(points))
        equity = pd.Series(points["equity"].to_numpy(float), index=index)
        analysis = json.loads(run_row.get("robustness_json") or "{}")
        stored_confidence = analysis.get("confidence") or {}
        stored_base = analysis.get("base_metrics") or {}
        raw_trials = max(1, int(
            stored_confidence.get("raw_trial_count")
            or stored_base.get("raw_trial_count")
            or run_row.get("trials")
            or 1
        ))
        effective_trials = _finite_num(
            stored_confidence.get("effective_trial_count")
            or stored_base.get("effective_trial_count")
            or raw_trials,
            float(raw_trials),
        )
        effective_trials = max(1.0, min(float(raw_trials), effective_trials))
        metrics = compute_financial_metrics(
            equity, trades, float(equity.iloc[0]) if len(equity) else 100_000.0,
            asset_class=str(run_row.get("asset_class") or ""), trial_count=effective_trials,
        )
        metrics.update({
            "raw_trial_count": raw_trials,
            "effective_trial_count": effective_trials,
            "valid_return_streams": int(_finite_num(
                stored_confidence.get("valid_return_streams", stored_base.get("valid_return_streams", 0))
            )),
            "measured_correlation_pairs": int(_finite_num(
                stored_confidence.get("measured_correlation_pairs", stored_base.get("measured_correlation_pairs", 0))
            )),
            "average_trial_correlation": _finite_num(
                stored_confidence.get("average_trial_correlation", stored_base.get("average_trial_correlation", 0.0))
            ),
        })
        analysis["base_metrics"] = {**analysis.get("base_metrics", {}), **metrics}
        analysis["confidence"] = {key: metrics[key] for key in (
            "psr", "dsr", "minimum_track_record", "sharpe_ci_low", "sharpe_ci_high",
            "raw_trial_count", "valid_return_streams", "measured_correlation_pairs",
            "average_trial_correlation", "effective_trial_count",
        )}
        analysis["monte_carlo"] = monte_carlo_analysis(
            equity, trades, paths=mc_paths, seed=deterministic_seed(run_id, run_row.get("strategy_id"), len(equity))
        )
        holdout = {"return_pct": run_row.get("holdout_return_pct", 0), "max_drawdown_pct": run_row.get("holdout_max_drawdown_pct", 0)}
        analysis["analysis_status"] = "complete"
        analysis["verdict"] = gate_verdict(analysis, holdout)
        passed = bool(analysis["verdict"].get("passed"))
        conn.execute(
            """UPDATE runs SET analysis_status='complete', robustness_pass=?, robustness_json=?,
               robustness_rejection_reasons_json=?, psr=?, dsr=?, mc_probability_loss=?,
               mc_probability_drawdown_25=?, mc_probability_ruin_50=? WHERE id=?""",
            (int(passed), json.dumps(analysis, default=str, separators=(",", ":")),
             json.dumps(analysis["verdict"].get("reasons", [])), metrics["psr"], metrics["dsr"],
             analysis["monte_carlo"].get("probability_loss"), analysis["monte_carlo"].get("probability_drawdown_25"),
             analysis["monte_carlo"].get("probability_ruin_50"), run_id),
        )
        synthetic = {
            "analysis_status": "complete", "robustness_mode": run_row.get("robustness_mode", "shadow"),
            "robustness_pass": passed, "robustness_rejection_reasons": analysis["verdict"].get("reasons", []),
            "robustness": analysis,
        }
        _log_robustness(conn, run_id, synthetic)
        conn.commit()
        return {"run_id": run_id, "analysis_status": "complete", "passed": passed,
                "monte_carlo": analysis["monte_carlo"], "confidence": analysis["confidence"],
                "reasons": analysis["verdict"].get("reasons", [])}
    finally:
        conn.close()
