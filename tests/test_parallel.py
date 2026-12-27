"""
Parallel-processing acceptance test.

Spawn 3 strategy-improvement loops on ES=F with the same trivial (template)
strategy, then confirm:
  * all 3 return valid metrics,
  * the SQLite DB ends up with exactly 3 rows,
  * no corruption (every required column is populated for all 3 rows).

The same assertions must hold when ``PARALLEL_OK`` is forced False, proving the
sequential fallback is behaviourally identical. The offline template builder is
used so the test needs no Gemini key, no network, and no backtesting.py.
"""
from __future__ import annotations

import parallel
import harness
from builder_agent import improve_strategies
from research_agent import propose_strategy
from store import runs_dataframe
from tests._strategies import synthetic_ohlcv

REQUIRED_COLS = ("oos_sharpe", "oos_trades", "decision", "strategy_id", "symbol")


def _es_jobs(n: int = 3):
    """Three independent ES=F jobs, each its own spec + synthetic price history."""
    jobs = []
    for i in range(n):
        spec = propose_strategy("trend following momentum", use_gemini=False)
        spec["id"] = f"es-parallel-{i}"
        spec["name"] = f"ES Parallel {i}"
        spec["universe"] = ["ES=F"]
        spec["asset_class"] = "futures"
        # This test exercises concurrency, not long-horizon embargo sizing.
        spec["params"]["max_hold"] = 20
        spec["param_grid"]["max_hold"] = [20]
        df = synthetic_ohlcv(n=700, seed=11 + i)
        jobs.append((spec, df))
    return jobs


def _assert_three_valid(results, db):
    assert len(results) == 3
    for r in results:
        assert r["ok"], r
        assert isinstance(r["oos_sharpe"], float)
        assert r["symbol"] == "ES=F"

    runs = runs_dataframe(db)
    assert len(runs) == 3, f"expected 3 rows, got {len(runs)}"
    # No corruption: every required column is populated for every row.
    for col in REQUIRED_COLS:
        assert col in runs.columns
        assert runs[col].notna().all(), f"null in {col}"
    assert set(runs["strategy_id"]) == {f"es-parallel-{i}" for i in range(3)}


def test_three_parallel_backtests(tmp_path):
    db = str(tmp_path / "results.db")
    results = improve_strategies(_es_jobs(), db, use_templates=True, max_trials=4)
    _assert_three_valid(results, db)


def test_sequential_fallback_when_parallel_disabled(tmp_path, monkeypatch):
    # Force the sequential path; the lock is None and no process pool is created.
    monkeypatch.setattr(parallel, "PARALLEL_OK", False)
    db = str(tmp_path / "results.db")
    results = improve_strategies(_es_jobs(), db, use_templates=True, max_trials=4)
    _assert_three_valid(results, db)


def test_codegen_universe_defaults_to_single_gemini_lane(monkeypatch):
    captured = {}

    def fake_map(fn, items, pool_size):
        captured["pool_size"] = pool_size
        return [{"ok": True, "spec": item["spec"], "result": {}} for item in items]

    monkeypatch.delenv("CODEGEN_POOL_SIZE", raising=False)
    monkeypatch.setattr(parallel, "run_parallel_or_sequential", fake_map)

    jobs = [{"df": synthetic_ohlcv(n=300), "spec": _es_jobs(1)[0][0]}]
    harness.evaluate_universe(jobs, use_templates=False, max_trials=1)

    assert captured["pool_size"] == 1


def test_workflow_defaults_to_two_baton_lanes(monkeypatch):
    monkeypatch.delenv("WORKFLOW_POOL_SIZE", raising=False)
    assert parallel.workflow_pool_size() == 2


def test_codegen_rate_error_retries_failed_job_sequentially(monkeypatch):
    spec = _es_jobs(1)[0][0]
    job = {"df": synthetic_ohlcv(n=300), "spec": spec}
    retries = []

    def fake_pool(fn, items, pool_size):
        return [{"ok": False, "spec": spec, "error": "RuntimeError('429 quota exceeded')"}]

    def fake_evaluate_one(item):
        retries.append(item)
        return {"ok": True, "spec": item["spec"], "result": {"retried": True}}

    monkeypatch.setattr(parallel, "run_parallel_or_sequential", fake_pool)
    monkeypatch.setattr(harness, "_evaluate_one", fake_evaluate_one)

    outcomes = harness.evaluate_universe([job], use_templates=False, max_trials=1, pool_size=2)

    assert outcomes == [{"ok": True, "spec": spec, "result": {"retried": True}}]
    assert len(retries) == 1
    assert retries[0]["spec"] == spec
    assert retries[0]["use_templates"] is False
    assert retries[0]["max_trials"] == 1
