"""
Integration: research spec -> template builder -> store -> selection -> export.
Uses the offline template path (no key), exercising main's store + selection.
"""
import os
import json
import sqlite3

from openpyxl import load_workbook

from builder_agent import evaluate
from research_agent import propose_strategy
from selection import pick_best, printable_columns
from store import (
    begin_strategy_cache_batch,
    claim_strategy_cache_batch,
    claim_source_docs,
    connect,
    claim_cached_strategies,
    pending_cache_strategy_count,
    publish_workflow_snapshot,
    recover_orphaned_fill_batches,
    reconcile_stale_runtime_processes,
    export_xlsx,
    log_run,
    log_runtime_observation,
    log_source_docs,
    mark_source_docs_used,
    log_strategy_failure,
    log_system_telemetry,
    release_source_docs_after_error,
    runs_dataframe,
    table_dataframe,
    start_runtime_process,
    heartbeat_runtime_process,
    stop_runtime_process,
    stop_workflow_status,
    store_strategy_cache_batch,
    mark_cached_strategy_started,
    mark_cached_strategy_complete,
    strategy_cache_counts,
    upsert_workflow_status,
)
from source_scanner import SourceDoc
from tests._strategies import synthetic_ohlcv


def test_legacy_database_migrates_robustness_columns_as_not_evaluated(tmp_path):
    db = str(tmp_path / "legacy.db")
    raw = sqlite3.connect(db)
    raw.execute("CREATE TABLE runs (id INTEGER PRIMARY KEY, score REAL, ts TEXT, strategy_id TEXT, symbol TEXT)")
    raw.execute("INSERT INTO runs (score,ts,strategy_id,symbol) VALUES (0,'2020-01-01','legacy','SPY')")
    raw.commit()
    raw.close()
    conn = connect(db)
    try:
        row = conn.execute("SELECT analysis_status, robustness_pass FROM runs").fetchone()
        assert row == ("not_evaluated", None)
    finally:
        conn.close()


def test_log_select_export_roundtrip(tmp_path):
    db = str(tmp_path / "results.db")
    spec = propose_strategy("trend following momentum", use_gemini=False)
    assert spec.get("template")  # curated offline spec carries a template

    df = synthetic_ohlcv(n=1500)
    result = evaluate(df, spec, max_trials=4)
    result.update(
        {
            "oos_sharpe": 1.2,
            "oos_return_pct": 12.0,
            "oos_max_drawdown_pct": -8.0,
            "oos_win_rate_pct": 58.0,
            "oos_trades": 40,
            "oos_expectancy_pct": 0.9,
            "degradation": 0.2,
            "passes_filters": True,
            "beats_market": True,
            "decision": "keep",
        }
    )
    result["oos_metrics"].update({
        "bull_trades": 20, "bear_trades": 20, "unknown_mood_trades": 0,
        "bull_pnl": 500.0, "bear_pnl": 250.0,
        "bull_return_pct": 7.0, "bear_return_pct": 5.0,
        "bull_bear_profitable": True,
    })
    result.update({
        "global_lockbox_status": "complete",
        "global_lockbox_pass": True,
        "global_lockbox_return_pct": 5.0,
        "global_lockbox_sharpe": 0.8,
        "global_lockbox_max_drawdown_pct": -7.0,
        "global_lockbox_trades": 12,
        "global_lockbox_metrics": {
            "return_pct": 5.0, "sharpe": 0.8,
            "max_drawdown_pct": -7.0, "num_trades": 12,
        },
    })
    result.setdefault("robustness", {})["base_metrics"] = result["oos_metrics"]
    result["robustness"]["trades"] = [{
        "trade_number": 1, "entry_ts": "2024-01-01", "exit_ts": "2024-01-02",
        "return_pct": 1.0, "pnl": 100.0, "bars_held": 1,
        "reason": "signal", "market_mood": "Bear",
    }]
    # Exercise the parameter-stability logging path: a stray placeholder in the
    # INSERT once raised "5 values for 4 columns" whenever a run produced any
    # stability rows, aborting the whole cycle. Keep at least one row here.
    result["robustness"]["parameter_stability"] = {"rows": [
        {"params": {"fast": 10, "slow": 30}, "oos_sharpe": 1.1, "return_pct": 8.0},
        {"params": {"fast": 12, "slow": 26}, "oos_sharpe": 0.9, "return_pct": 6.0},
    ]}

    conn = connect(db)
    try:
        log_run(conn, spec, result)
    finally:
        conn.close()

    runs = runs_dataframe(db)
    assert len(runs) == 1
    assert runs.iloc[0]["template"] == "ma_crossover"
    assert runs.iloc[0]["backtest_start"] == result["backtest_start"]
    assert runs.iloc[0]["backtest_end"] == result["backtest_end"]

    best = pick_best(db, limit=5)
    assert not best.empty
    cols = printable_columns(best)
    assert "oos_sharpe" in cols and "decision" in cols

    out = export_xlsx(db, str(tmp_path / "results.xlsx"))
    assert os.path.exists(out)
    wb = load_workbook(out, read_only=True)
    assert {
        "runs", "shortlist", "iterations", "summary_by_asset", "robustness",
        "monte_carlo", "walk_forward", "parameter_stability", "stress_tests", "trades",
    }.issubset(set(wb.sheetnames))
    stability_rows = table_dataframe(db, "parameter_stability_results")
    assert len(stability_rows) == 2
    robustness_rows = table_dataframe(db, "robustness_results")
    assert len(robustness_rows) == 1
    assert robustness_rows.iloc[0]["analysis_status"] in {"complete", "not_evaluated", "off"}
    trade = table_dataframe(db, "run_trades").iloc[0]
    assert trade["market_mood"] == "Bear"


def test_selection_refuses_runs_that_fail_gates(tmp_path):
    db = str(tmp_path / "results.db")
    spec = propose_strategy("trend following momentum", use_gemini=False)
    df = synthetic_ohlcv(n=1500)
    result = evaluate(df, spec, max_trials=4)
    result.update(
        {
            "oos_sharpe": 3.0,
            "oos_return_pct": 90.0,
            "oos_max_drawdown_pct": -40.0,
            "oos_win_rate_pct": 95.0,
            "oos_trades": 5,
            "oos_expectancy_pct": 5.0,
            "degradation": 2.0,
            "passes_filters": False,
            "decision": "discard",
        }
    )

    conn = connect(db)
    try:
        log_run(conn, spec, result)
    finally:
        conn.close()

    assert pick_best(db, limit=5).empty


def test_builder_best_and_worst_attempts_are_columns_on_run_row(tmp_path):
    db = str(tmp_path / "results.db")
    spec = propose_strategy("trend following momentum", use_gemini=False)
    result = evaluate(synthetic_ohlcv(n=1500), spec, max_trials=1)
    result["params"].update({
        "best_test_iteration": 3,
        "best_test_oos_sharpe": 1.4,
        "best_test_oos_return_pct": 12.5,
        "worst_test_iteration": 1,
        "worst_test_oos_sharpe": -0.6,
        "worst_test_oos_return_pct": -4.0,
    })
    result.update({
        "market_return": 6.25,
        "beats_market": True,
        "passed_alpha_gate": True,
        "completed_iterations": 12,
        "asset_batch": ["SPY", "QQQ", "IWM"],
        "batch_size": 3,
        "cycle_number": 3,
        "early_stop_reason": "",
        "asset_results": [
            {
                "symbol": "SPY",
                "asset_class": "etf",
                "data_provider": "yfinance",
                "is_metrics": {
                    "sharpe": 1.2, "return_pct": 8.0,
                    "max_drawdown_pct": -6.0, "num_trades": 20,
                },
                "oos_metrics": {
                    "sharpe": 1.1, "return_pct": 7.0,
                    "max_drawdown_pct": -7.0, "win_rate_pct": 58.0,
                    "num_trades": 18, "expectancy_pct": 0.4,
                    "market_return_pct": 5.5, "beats_market": True,
                    "bull_trades": 10, "bear_trades": 8,
                    "bull_pnl": 400.0, "bear_pnl": 100.0,
                    "bull_return_pct": 5.0, "bear_return_pct": 2.0,
                    "bull_bear_profitable": True,
                },
                "holdout_metrics": {
                    "sharpe": 0.9, "return_pct": 4.0,
                    "max_drawdown_pct": -5.0, "win_rate_pct": 55.0,
                    "num_trades": 12, "expectancy_pct": 0.3,
                },
                "optimized_params": {"lookback": 20},
            }
        ],
    })
    result["trial_records"][0].update({
        "market_return": 5.5,
        "beats_market": True,
        "cycle_number": 1,
        "gate_name": "",
        "termination_reason": "",
    })
    conn = connect(db)
    try:
        log_run(conn, spec, result)
    finally:
        conn.close()

    row = runs_dataframe(db).iloc[0]
    assert row["best_attempt_oos_sharpe"] == 1.4
    assert row["worst_attempt_oos_sharpe"] == -0.6
    assert row["best_attempt_iteration"] == 3
    assert row["worst_attempt_iteration"] == 1
    assert row["market_return"] == 6.25
    assert row["beats_market"] == 1
    assert row["passed_alpha_gate"] == 1
    assert row["completed_iterations"] == 12
    assert row["asset_batch_json"] == '["SPY", "QQQ", "IWM"]'
    assert row["batch_size"] == 3
    assert row["cycle_number"] == 3
    iteration = table_dataframe(db, "builder_iterations").iloc[0]
    assert iteration["market_return"] == 5.5
    assert iteration["beats_market"] == 1
    assert iteration["asset_batch_json"] == '["SPY", "QQQ", "IWM"]'
    assert iteration["batch_size"] == 3
    asset = table_dataframe(db, "run_asset_results").iloc[0]
    assert asset["symbol"] == "SPY"
    assert asset["oos_sharpe"] == 1.1
    assert asset["market_return"] == 5.5
    assert asset["beats_market"] == 1
    assert asset["optimized_params_json"] == '{"lookback": 20}'
    assert asset["oos_bull_trades"] == 10
    assert asset["oos_bear_trades"] == 8
    assert asset["oos_bull_bear_profitable"] == 1
    out = export_xlsx(db, str(tmp_path / "breakdown.xlsx"))
    wb = load_workbook(out, read_only=True)
    assert "asset_breakdown" in wb.sheetnames
    assert iteration["cycle_number"] == 1


def test_selection_requires_recorded_pass_and_minimum_sharpe(monkeypatch):
    import pandas as pd

    rows = pd.DataFrame([
        {
            "strategy_id": "discarded", "symbol": "SPY", "ts": "2026-01-01",
            "passes_filters": 0, "oos_sharpe": 0.2, "oos_return_pct": 4.0,
            "oos_win_rate_pct": 55.0, "oos_trades": 40,
            "oos_max_drawdown_pct": -5.0, "oos_expectancy_pct": 0.2,
            "degradation": 0.1,
        }
    ])
    monkeypatch.setattr("selection.runs_dataframe", lambda _db: rows)
    assert pick_best("unused.db").empty


def test_runtime_process_heartbeat_lifecycle(tmp_path):
    db = str(tmp_path / "results.db")
    start_runtime_process(
        db, process_id="p1", pid=123, hostname="cloud-node",
        command="learn", stage="research",
    )
    heartbeat_runtime_process(db, process_id="p1", stage="backtest", detail="SPY")
    row = table_dataframe(db, "runtime_processes").iloc[0]
    assert row["status"] == "running"
    assert row["stage"] == "backtest"
    assert row["detail"] == "SPY"
    assert row["hostname"] == "cloud-node"

    stop_runtime_process(db, process_id="p1")
    row = table_dataframe(db, "runtime_processes").iloc[0]
    assert row["status"] == "stopped"
    assert row["stopped_ts"]


def test_reconcile_reaps_dead_local_pids_but_keeps_live_ones(tmp_path):
    import socket

    db = str(tmp_path / "results.db")
    host = socket.gethostname()
    # A live local process (this test's own pid) must survive reconciliation.
    start_runtime_process(
        db, process_id="alive", pid=os.getpid(), hostname=host, command="loop",
    )
    upsert_workflow_status(
        db, process_id="alive", workflow_id="A", stage="builder_1", builder_number=1,
    )
    # A dead local pid left 'running' by a hard kill must be reaped, and its
    # workflow lane closed.
    dead_pid = 2_000_000_000  # implausible: os.kill(pid, 0) -> ProcessLookupError
    start_runtime_process(
        db, process_id="dead", pid=dead_pid, hostname=host, command="loop",
    )
    upsert_workflow_status(
        db, process_id="dead", workflow_id="A", stage="builder_3", builder_number=3,
    )

    reaped = reconcile_stale_runtime_processes(db)

    assert reaped == 1
    procs = table_dataframe(db, "runtime_processes").set_index("process_id")
    assert procs.loc["alive", "status"] == "running"
    assert procs.loc["dead", "status"] == "stopped"
    assert procs.loc["dead", "stopped_ts"]
    lanes = table_dataframe(db, "workflow_status").set_index("process_id")
    assert lanes.loc["alive", "status"] == "running"
    assert lanes.loc["dead", "status"] == "stopped"


def test_reconcile_reaps_foreign_host_only_when_heartbeat_is_stale(tmp_path):
    import datetime as dt

    db = str(tmp_path / "results.db")
    # A different host's live pid cannot be probed, so a fresh heartbeat keeps it.
    start_runtime_process(
        db, process_id="remote-fresh", pid=4321, hostname="cloud-node", command="loop",
    )
    # An ancient heartbeat from another host is treated as dead.
    start_runtime_process(
        db, process_id="remote-stale", pid=8765, hostname="cloud-node", command="loop",
    )
    old = (dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=2)).isoformat()
    conn = connect(db)
    try:
        conn.execute(
            "UPDATE runtime_processes SET heartbeat_ts=? WHERE process_id='remote-stale'",
            (old,),
        )
        conn.commit()
    finally:
        conn.close()

    reaped = reconcile_stale_runtime_processes(db)

    assert reaped == 1
    procs = table_dataframe(db, "runtime_processes").set_index("process_id")
    assert procs.loc["remote-fresh", "status"] == "running"
    assert procs.loc["remote-stale", "status"] == "stopped"


def test_workflow_lanes_have_independent_builder_status(tmp_path):
    db = str(tmp_path / "results.db")
    start_runtime_process(db, process_id="root", pid=123, command="loop")
    upsert_workflow_status(
        db, process_id="root", workflow_id="A", stage="builder_1",
        builder_number=1, detail="architect draft",
    )
    upsert_workflow_status(
        db, process_id="root", workflow_id="B", stage="builder_3",
        builder_number=3, detail="bounded tune",
    )
    rows = table_dataframe(db, "workflow_status").set_index("workflow_id")
    assert rows.loc["A", "builder_number"] == 1
    assert rows.loc["B", "builder_number"] == 3
    stop_workflow_status(db, process_id="root", workflow_id="A")
    rows = table_dataframe(db, "workflow_status").set_index("workflow_id")
    assert rows.loc["A", "status"] == "completed"
    assert rows.loc["B", "status"] == "running"


def test_live_workflow_snapshot_is_bounded_and_overwrite_only(tmp_path):
    db = str(tmp_path / "results.db")
    publish_workflow_snapshot(
        db,
        workflow_id="A",
        process_id="root",
        snapshot={
            "strategyId": "s1", "strategyName": "First", "stage": "builder_complete",
            "iteration": 1, "latestCode": "x" * 70_000, "winningCode": "",
            "history": [{"iteration": i} for i in range(20)],
            "equity": {"points": [{"ts": str(i), "returnPct": i / 10} for i in range(300)]},
        },
    )
    publish_workflow_snapshot(
        db,
        workflow_id="A",
        process_id="root",
        snapshot={
            "strategyId": "s2", "strategyName": "Second", "stage": "complete",
            "iteration": 12, "latestCode": "print('real')", "winningCode": "",
            "history": [{"iteration": 12}], "equity": {"points": []},
        },
    )

    rows = table_dataframe(db, "workflow_live_snapshots")
    assert len(rows) == 1
    payload = json.loads(rows.iloc[0]["payload_json"])
    assert rows.iloc[0]["strategy_id"] == "s2"
    assert rows.iloc[0]["iteration"] == 12
    assert payload["latestCode"] == "print('real')"
    assert len(payload["history"]) == 1


def test_per_workflow_cache_lifecycle_is_durable_and_independent(tmp_path):
    db = str(tmp_path / "results.db")
    batch_a = begin_strategy_cache_batch(db, workflow_id="A", expected_count=4)
    batch_b = begin_strategy_cache_batch(db, workflow_id="B", expected_count=4)
    assert batch_a and batch_b and batch_a != batch_b

    for batch_id, wid in ((batch_a, "A"), (batch_b, "B")):
        store_strategy_cache_batch(
            db,
            batch_id=batch_id,
            entries=[
                {
                    "position": position,
                    "workflow_id": wid,
                    "source_doc_hash": f"hash-{wid}-{position}",
                    "source_url": f"https://example.com/{wid}/{position}",
                    "source_title": f"Article {wid}{position}",
                    "spec": {"id": f"s{wid}{position}", "name": f"Strategy {wid}{position}"},
                }
                for position in range(1, 5)
            ],
        )

    # Each workflow claims only its own four-strategy cache.
    claimed_a = claim_strategy_cache_batch(db, workflow_id="A")
    claimed_b = claim_strategy_cache_batch(db, workflow_id="B")
    assert [item["batch_id"] for item in claimed_a] == [batch_a] * 4
    assert [item["batch_id"] for item in claimed_b] == [batch_b] * 4
    assert {item["workflow_id"] for item in claimed_a} == {"A"}
    assert {item["workflow_id"] for item in claimed_b} == {"B"}
    assert strategy_cache_counts(db) == {"queued": 8, "building": 0, "completed": 0}

    for position in range(1, 5):
        mark_cached_strategy_started(db, batch_id=batch_a, position=position)
        mark_cached_strategy_complete(
            db, batch_id=batch_a, position=position,
            status="built" if position < 4 else "failed",
        )

    # Workflow A's batch closes when all four of its entries terminate; B is
    # untouched.
    assert strategy_cache_counts(db) == {"queued": 4, "building": 0, "completed": 4}
    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[batch_a, "status"] == "complete"
    assert batches.loc[batch_b, "status"] == "active"


def test_a_short_batch_is_kept_at_the_size_supply_allowed(tmp_path):
    # Thin supply used to be fatal: anything under expected_count was refused,
    # which discarded strategies the research call had already been paid for and
    # left the lane idle. A short batch is now recorded at its real size.
    db = str(tmp_path / "results.db")
    batch = begin_strategy_cache_batch(db, workflow_id="A", expected_count=4)
    store_strategy_cache_batch(
        db,
        batch_id=batch,
        entries=[
            {
                "position": position,
                "workflow_id": "A",
                "source_doc_hash": f"hash-A-{position}",
                "source_url": f"https://example.com/A/{position}",
                "source_title": f"Article A{position}",
                "spec": {"id": f"sA{position}", "name": f"Strategy A{position}"},
            }
            for position in range(1, 3)
        ],
    )

    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[batch, "status"] == "ready"
    assert int(batches.loc[batch, "expected_count"]) == 2
    assert pending_cache_strategy_count(db, workflow_id="A") == 2

    # And the shortened batch still closes normally once its entries terminate.
    for position in (1, 2):
        mark_cached_strategy_started(db, batch_id=batch, position=position)
        mark_cached_strategy_complete(db, batch_id=batch, position=position, status="built")
    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[batch, "status"] == "complete"


def test_cache_depth_lets_a_lane_hold_a_second_ready_batch_but_never_two_fills(
    tmp_path, monkeypatch
):
    # A builder fast enough to drain a cache before research can refill it needs
    # more than one batch of buffer. Two batches may be HELD; only one may be
    # FILLING, or a lane would spend two research calls at once.
    db = str(tmp_path / "results.db")
    monkeypatch.setenv("STRATEGY_CACHE_DEPTH", "2")

    first = begin_strategy_cache_batch(db, workflow_id="A", expected_count=2)
    assert first
    # A second batch cannot start while the first is still filling.
    assert begin_strategy_cache_batch(db, workflow_id="A", expected_count=2) is None

    store_strategy_cache_batch(
        db,
        batch_id=first,
        entries=[
            {
                "position": position,
                "workflow_id": "A",
                "source_doc_hash": f"hash-A-{position}",
                "source_url": f"https://example.com/A/{position}",
                "source_title": f"Article A{position}",
                "spec": {"id": f"sA{position}", "name": f"Strategy A{position}"},
            }
            for position in range(1, 3)
        ],
    )
    # Now that it is ready (not filling), the lane may research one batch ahead.
    second = begin_strategy_cache_batch(db, workflow_id="A", expected_count=2)
    assert second and second != first
    # But not a third: depth is the cap on unbuilt batches held.
    assert begin_strategy_cache_batch(db, workflow_id="A", expected_count=2) is None


def test_cache_depth_of_one_preserves_the_single_batch_invariant(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    monkeypatch.setenv("STRATEGY_CACHE_DEPTH", "1")
    first = begin_strategy_cache_batch(db, workflow_id="A", expected_count=1)
    store_strategy_cache_batch(
        db,
        batch_id=first,
        entries=[{
            "position": 1,
            "workflow_id": "A",
            "source_doc_hash": "hash-A-1",
            "source_url": "https://example.com/A/1",
            "source_title": "Article A1",
            "spec": {"id": "sA1", "name": "Strategy A1"},
        }],
    )
    assert begin_strategy_cache_batch(db, workflow_id="A", expected_count=1) is None


def test_triaged_status_retires_cache_row_and_does_not_respin(tmp_path):
    # Regression: the proxy-triage skip path retires a cache row with the terminal
    # status "triaged". mark_cached_strategy_complete used to reject anything but
    # built/failed, so the row stayed 'building', claim_cached_strategies reopened
    # it every cycle, and the lane re-triaged the same untradeable spec forever
    # (never draining its cache, never researching anything new).
    db = str(tmp_path / "results.db")
    batch = begin_strategy_cache_batch(db, workflow_id="A", expected_count=2)
    store_strategy_cache_batch(
        db,
        batch_id=batch,
        entries=[
            {
                "position": position,
                "workflow_id": "A",
                "source_doc_hash": f"hash-A-{position}",
                "source_url": f"https://example.com/A/{position}",
                "source_title": f"Article A{position}",
                "spec": {"id": f"sA{position}", "name": f"Strategy A{position}"},
            }
            for position in range(1, 3)
        ],
    )

    # Cycle 1: claim both, position 1 is judged untradeable and retired as triaged.
    claimed = claim_cached_strategies(db, workflow_id="A", count=2)
    assert len(claimed) == 2
    mark_cached_strategy_started(db, batch_id=batch, position=1)
    mark_cached_strategy_complete(db, batch_id=batch, position=1, status="triaged")

    # The triaged row is terminal: it is no longer pending and is never reopened.
    counts = strategy_cache_counts(db)
    assert counts["building"] == 0
    assert counts["completed"] == 1  # the triaged row counts as done
    reclaimed = claim_cached_strategies(db, workflow_id="A", count=2)
    assert [item["position"] for item in reclaimed] == [2]  # position 1 stays retired

    # Finishing position 2 closes the batch (triaged rows count toward completion).
    mark_cached_strategy_started(db, batch_id=batch, position=2)
    mark_cached_strategy_complete(db, batch_id=batch, position=2, status="built")
    assert pending_cache_strategy_count(db, workflow_id="A") == 0
    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[batch, "status"] == "complete"


def test_claim_resumes_stale_active_batch_with_unfinished_entries(tmp_path, monkeypatch):
    # A worker that dies mid-batch leaves the batch 'active' with queued entries.
    # The next claim must resume those instead of orphaning them.
    db = str(tmp_path / "results.db")
    batch = begin_strategy_cache_batch(db, workflow_id="B", expected_count=4)
    store_strategy_cache_batch(
        db,
        batch_id=batch,
        entries=[
            {
                "position": position,
                "workflow_id": "B",
                "source_doc_hash": f"hash-B-{position}",
                "source_url": f"https://example.com/B/{position}",
                "source_title": f"Article B{position}",
                "spec": {"id": f"sB{position}", "name": f"Strategy B{position}"},
            }
            for position in range(1, 5)
        ],
    )
    # Simulate a partially-processed batch killed mid-flight: positions 1-2 built,
    # position 3 still 'building', position 4 untouched.
    claimed = claim_strategy_cache_batch(db, workflow_id="B")
    assert len(claimed) == 4
    for position in (1, 2):
        mark_cached_strategy_started(db, batch_id=batch, position=position)
        mark_cached_strategy_complete(db, batch_id=batch, position=position, status="built")
    mark_cached_strategy_started(db, batch_id=batch, position=3)  # interrupted

    # Without aging, the batch looks like it belongs to a live worker -> not stolen.
    assert claim_strategy_cache_batch(db, workflow_id="B") == []

    # Once stale, the same batch is resumed with only its unfinished positions,
    # and the interrupted 'building' entry is reopened as queued.
    monkeypatch.setenv("STRATEGY_CACHE_ACTIVE_STALE_MINUTES", "0")
    resumed = claim_strategy_cache_batch(db, workflow_id="B")
    assert [item["position"] for item in resumed] == [3, 4]
    assert {item["batch_id"] for item in resumed} == {batch}

    for position in (3, 4):
        mark_cached_strategy_started(db, batch_id=batch, position=position)
        mark_cached_strategy_complete(db, batch_id=batch, position=position, status="built")
    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[batch, "status"] == "complete"


def test_cache_first_claim_consolidates_stranded_active_batches(tmp_path):
    # Several cycles died mid-build, leaving a workflow with multiple 'active'
    # batches that together hold cached strategies no later cycle ever resumed.
    # The cycle-start claim must surface that cached work and build it instead of
    # researching new strategies.
    db = str(tmp_path / "results.db")

    def _fill(batch_label: str) -> str:
        batch_id = begin_strategy_cache_batch(db, workflow_id="B", expected_count=4)
        store_strategy_cache_batch(
            db,
            batch_id=batch_id,
            entries=[
                {
                    "position": position,
                    "workflow_id": "B",
                    "source_doc_hash": f"hash-{batch_label}-{position}",
                    "source_url": f"https://example.com/{batch_label}/{position}",
                    "source_title": f"Article {batch_label}{position}",
                    "spec": {"id": f"s{batch_label}{position}", "name": f"Strategy {batch_label}{position}"},
                }
                for position in range(1, 5)
            ],
        )
        # Simulate a worker that claimed the batch (ready -> active) then died
        # before building anything, stranding all four queued entries.
        claim_strategy_cache_batch(db, workflow_id="B")
        return batch_id

    first = _fill("one")
    second = _fill("two")

    # Eight cached strategies are stranded across two active batches.
    assert pending_cache_strategy_count(db, workflow_id="B") == 8

    # The cycle-start claim drains exactly one cycle's worth (4), oldest first.
    claimed = claim_cached_strategies(db, workflow_id="B", count=4)
    assert len(claimed) == 4
    assert {item["batch_id"] for item in claimed} == {first}
    assert [item["position"] for item in claimed] == [1, 2, 3, 4]

    # Build that batch; the next cycle picks up the second stranded batch.
    for position in range(1, 5):
        mark_cached_strategy_started(db, batch_id=first, position=position)
        mark_cached_strategy_complete(db, batch_id=first, position=position, status="built")
    assert pending_cache_strategy_count(db, workflow_id="B") == 4

    nxt = claim_cached_strategies(db, workflow_id="B", count=4)
    assert {item["batch_id"] for item in nxt} == {second}
    assert [item["position"] for item in nxt] == [1, 2, 3, 4]


def test_startup_recovery_clears_orphaned_filling_batch_only(tmp_path):
    # A 'filling' batch left by a dead process blocks begin_strategy_cache_batch
    # (and so the lane's refill) until it ages out. Startup recovery must clear it
    # while leaving an 'active' backlog batch — the durable, claimable work —
    # completely untouched.
    db = str(tmp_path / "results.db")

    # Workflow A: an orphaned fill in progress (filling, no stored entries).
    orphan = begin_strategy_cache_batch(db, workflow_id="A", expected_count=4)

    # Workflow B: a ready batch that gets claimed -> active with queued entries.
    backlog = begin_strategy_cache_batch(db, workflow_id="B", expected_count=4)
    store_strategy_cache_batch(
        db,
        batch_id=backlog,
        entries=[
            {
                "position": position,
                "workflow_id": "B",
                "source_doc_hash": f"hash-B-{position}",
                "source_url": f"https://example.com/B/{position}",
                "source_title": f"Article B{position}",
                "spec": {"id": f"sB{position}", "name": f"Strategy B{position}"},
            }
            for position in range(1, 5)
        ],
    )
    claim_strategy_cache_batch(db, workflow_id="B")  # ready -> active

    recovered = recover_orphaned_fill_batches(db)

    assert recovered == 1
    batches = table_dataframe(db, "strategy_cache_batches").set_index("batch_id")
    assert batches.loc[orphan, "status"] == "error"  # orphan cleared
    assert batches.loc[backlog, "status"] == "active"  # backlog untouched
    # The backlog is still fully claimable after recovery.
    assert pending_cache_strategy_count(db, workflow_id="B") == 4


def test_system_telemetry_logs_rolling_rpm_tpm(tmp_path):
    db = str(tmp_path / "results.db")
    log_system_telemetry(
        db,
        workflow_id="A",
        agent_role="builder",
        model="gemini-3.1-flash-lite",
        prompt_tokens=100,
        candidate_tokens=25,
        duration_ms=1200,
    )
    log_system_telemetry(
        db,
        workflow_id="A",
        agent_role="builder",
        model="gemini-3.1-flash-lite",
        prompt_tokens=50,
        candidate_tokens=10,
        duration_ms=800,
    )

    telemetry = table_dataframe(db, "system_telemetry")
    assert list(telemetry["rolling_rpm"]) == [1, 2]
    assert list(telemetry["rolling_tpm"]) == [125, 185]
    assert list(telemetry["daily_rpd"]) == [1, 2]
    assert list(telemetry["duration_ms"]) == [1200, 800]

    log_runtime_observation(db, stage="testing_after_builder_1", seconds=2.0, workflow_id="A")
    log_runtime_observation(db, stage="testing_after_builder_1", seconds=4.0, workflow_id="A")
    log_runtime_observation(db, stage="testing_after_builder_1", seconds=3.0, workflow_id="B")
    averages = table_dataframe(db, "runtime_averages")
    by_stage = {row["stage"]: row for _, row in averages.iterrows()}
    assert by_stage["A:testing_after_builder_1"]["count"] == 2
    assert by_stage["A:testing_after_builder_1"]["total_seconds"] == 6.0
    assert by_stage["B:testing_after_builder_1"]["count"] == 1
    assert by_stage["B:testing_after_builder_1"]["total_seconds"] == 3.0


def test_strategy_failure_log_is_durable(tmp_path):
    db = str(tmp_path / "results.db")
    log_strategy_failure(
        db,
        spec={"id": "s1", "name": "Broken Strategy", "source_url": "https://example.com"},
        stage="baton_pipeline",
        status="Failed to Converge",
        error="sandbox deadlock",
    )
    failures = table_dataframe(db, "strategy_failures")
    assert failures.iloc[0]["status"] == "Failed to Converge"
    assert failures.iloc[0]["error"] == "sandbox deadlock"


def _source_doc(n: int) -> SourceDoc:
    return SourceDoc(
        url=f"https://example.com/article-{n}",
        title=f"Article {n}",
        source="test",
        fetched_at="2026-01-01T00:00:00+00:00",
        text=f"strategy text {n}",
    )


def test_source_claims_prevent_workflow_duplication(tmp_path):
    db = str(tmp_path / "results.db")
    docs = [_source_doc(1), _source_doc(2)]
    conn = connect(db)
    try:
        log_source_docs(conn, docs)
    finally:
        conn.close()

    claimed_a = claim_source_docs(db, docs=docs, workflow_id="A", count=1)
    claimed_b = claim_source_docs(db, docs=docs, workflow_id="B", count=2)

    assert [doc.url for doc in claimed_a] == ["https://example.com/article-1"]
    assert [doc.url for doc in claimed_b] == ["https://example.com/article-2"]

    mark_source_docs_used(db, docs=claimed_a + claimed_b, workflow_id="A", notes="done")
    table = table_dataframe(db, "source_docs")
    assert set(table["status"]) == {"used"}


def test_mirrored_article_content_cannot_be_claimed_by_both_workflows(tmp_path):
    db = str(tmp_path / "results.db")
    first = _source_doc(1)
    mirror = SourceDoc(
        url="https://mirror.example.com/same-article",
        title="Republished Article",
        source="mirror",
        fetched_at=first.fetched_at,
        text=first.text,
    )
    conn = connect(db)
    try:
        log_source_docs(conn, [first, mirror])
    finally:
        conn.close()

    assert claim_source_docs(db, docs=[first], workflow_id="A", count=1) == [first]
    assert claim_source_docs(db, docs=[mirror], workflow_id="B", count=1) == []


def test_source_claim_retries_once_then_errors(tmp_path):
    db = str(tmp_path / "results.db")
    docs = [_source_doc(1)]
    conn = connect(db)
    try:
        log_source_docs(conn, docs)
    finally:
        conn.close()

    first = claim_source_docs(db, docs=docs, workflow_id="A", count=1)
    release_source_docs_after_error(db, docs=first, workflow_id="A", error="research failed")
    second = claim_source_docs(db, docs=docs, workflow_id="B", count=1)
    release_source_docs_after_error(db, docs=second, workflow_id="B", error="research failed again")
    third = claim_source_docs(db, docs=docs, workflow_id="A", count=1)

    table = table_dataframe(db, "source_docs")
    assert third == []
    assert table.iloc[0]["status"] == "error"
    assert table.iloc[0]["attempts"] == 2
