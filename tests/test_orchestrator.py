"""Workflow A/B scheduling and unique source selection."""
from __future__ import annotations

from types import SimpleNamespace

import pandas as pd

import orchestrator
from source_scanner import SourceDoc


def _capture_asset_jobs_interval(monkeypatch, *, spec, cli_interval):
    """Run ``_asset_jobs`` for one asset and return the interval it fetched with."""
    captured: dict[str, str] = {}

    def fake_get_market_data(symbol, *, period, interval, start, end, offline):
        captured["interval"] = interval
        df = pd.DataFrame(
            {"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]},
            index=pd.to_datetime(["2020-01-01"]),
        )
        market = SimpleNamespace(symbol=symbol, asset_class="etf", data_provider="test")
        return df, market

    monkeypatch.setattr(orchestrator, "research_batch", lambda *a, **k: ["SPY"])
    monkeypatch.setattr(orchestrator, "get_market_data", fake_get_market_data)
    monkeypatch.setattr(orchestrator, "get_sp500_benchmark", lambda *a, **k: pd.DataFrame())
    monkeypatch.setattr(
        orchestrator, "resolve_lookback_start", lambda *a, **k: (None, "7y", 365 * 7)
    )

    jobs = orchestrator._asset_jobs(
        dict(spec), None, 0, "7y", cli_interval, None, None, False,
    )
    return captured["interval"], jobs


def test_asset_jobs_routes_daily_spec_to_daily_bars(monkeypatch):
    interval, jobs = _capture_asset_jobs_interval(
        monkeypatch, spec={"name": "S", "timeframe": "Daily"}, cli_interval=None,
    )
    assert interval == "1d"
    # The interval actually used is recorded on the per-asset spec.
    assert jobs[0]["spec"]["timeframe"] == "1d"


def test_asset_jobs_forces_intraday_spec_onto_daily_bars(monkeypatch):
    # Every backtest runs on 1-day candles, whatever cadence the source used.
    interval, jobs = _capture_asset_jobs_interval(
        monkeypatch, spec={"name": "S", "timeframe": "4-hour"}, cli_interval=None,
    )
    assert interval == "1d"
    assert jobs[0]["spec"]["timeframe"] == "1d"
    assert jobs[0]["spec"]["data_interval"] == "1d"


def test_asset_jobs_ignores_non_daily_cli_interval(monkeypatch):
    # --interval 1h can no longer pin hourly bars: daily is the only timeframe.
    interval, jobs = _capture_asset_jobs_interval(
        monkeypatch, spec={"name": "S", "timeframe": "Daily"}, cli_interval="1h",
    )
    assert interval == "1d"
    assert jobs[0]["spec"]["timeframe"] == "1d"


class _Future:
    def result(self):
        return []


class _Executor:
    submitted: list[dict] = []

    def __init__(self, max_workers: int):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def submit(self, _fn, job):
        self.submitted.append(job)
        return _Future()


def _doc(number: int) -> SourceDoc:
    return SourceDoc(
        url=f"https://example.com/{number}", title=f"Article {number}",
        source="test", fetched_at="2026-06-27T00:00:00+00:00", text=f"strategy article {number}",
    )


class _RunningExecutor:
    """Executor stub that actually runs the submitted worker synchronously.

    The per-lane claim/research now lives inside ``_workflow_worker``, so a stub
    that only records the job (like ``_Executor``) would never exercise it. This
    one runs the worker so tests see what each independent lane actually does.
    """

    def __init__(self, max_workers: int):
        self.max_workers = max_workers

    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False

    def submit(self, fn, job):
        class _F:
            def __init__(self, result):
                self._result = result

            def result(self):
                return self._result

        return _F(fn(job))


def test_both_lanes_launch_concurrently_each_building_its_own_cache(tmp_path, monkeypatch):
    # Both lanes launch at once and each claims its OWN four-strategy cache inside
    # its own worker — neither lane waits on the other.
    db = str(tmp_path / "results.db")
    cache = {
        wid: [
            {
                "batch_id": f"batch-{wid}", "position": position,
                "workflow_id": wid, "spec": {"name": f"{wid} Strategy {position}"},
            }
            for position in range(1, 5)
        ]
        for wid in ("A", "B")
    }
    seen: dict[str, list] = {}
    import runtime_status
    import source_discovery

    def fake_baton(**kwargs):
        seen[kwargs["workflow_id"]] = kwargs.get("cached_items")
        return []

    monkeypatch.setattr(source_discovery, "top_up_discovered_sources", lambda **_kwargs: [])
    monkeypatch.setattr(orchestrator, "_fill_workflow_cache", lambda **_kwargs: None)
    monkeypatch.setattr(
        orchestrator, "claim_cached_strategies",
        lambda _db, *, workflow_id, count: cache[workflow_id],
    )
    monkeypatch.setattr(orchestrator, "run_baton_cycle", fake_baton)
    monkeypatch.setattr(runtime_status, "finish_workflow", lambda *_a, **_k: None)
    monkeypatch.setattr(runtime_status, "set_runtime_stage", lambda *_a, **_k: None)
    monkeypatch.setattr(orchestrator, "ProcessPoolExecutor", _RunningExecutor)
    monkeypatch.setattr(orchestrator, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(orchestrator, "export_xlsx", lambda _db, path: path)
    monkeypatch.setattr(orchestrator, "pick_best", lambda _db: pd.DataFrame())
    monkeypatch.setattr(orchestrator, "_cleanup_runtime_artifacts", lambda: None)

    orchestrator.run_parallel_baton_cycle(
        db=db, max_strategies=4, max_sources_per_cycle=1, export=str(tmp_path / "results.xlsx"),
    )

    # Both lanes ran; each built its own four-strategy cache (positions 1..4).
    assert set(seen) == {"A", "B"}
    assert [item["position"] for item in seen["A"]] == [1, 2, 3, 4]
    assert [item["position"] for item in seen["B"]] == [1, 2, 3, 4]
    assert {item["workflow_id"] for item in seen["A"]} == {"A"}
    assert {item["workflow_id"] for item in seen["B"]} == {"B"}


def test_idle_lane_runs_independently_without_blocking_the_other(tmp_path, monkeypatch):
    # Workflow A's cache is empty and its own fresh research finds nothing, so A is
    # idle. Workflow B has cached strategies. Both lanes launch concurrently: A's
    # empty lane must NOT delay or block B building its cache.
    db = str(tmp_path / "results.db")
    b_cache = [
        {
            "batch_id": "batch-B", "position": position,
            "workflow_id": "B", "spec": {"name": f"B Strategy {position}"},
        }
        for position in range(1, 5)
    ]
    claimed = {"A": [], "B": b_cache}
    seen: dict[str, list] = {}
    finished: list[str] = []
    import runtime_status
    import source_discovery

    def fake_baton(**kwargs):
        seen[kwargs["workflow_id"]] = kwargs.get("cached_items")
        return []

    monkeypatch.setattr(source_discovery, "top_up_discovered_sources", lambda **_kwargs: [])
    # A's research finds nothing, so its cache stays empty across both claims.
    monkeypatch.setattr(orchestrator, "_fill_workflow_cache", lambda **_kwargs: None)
    monkeypatch.setattr(
        orchestrator, "claim_cached_strategies",
        lambda _db, *, workflow_id, count: claimed[workflow_id],
    )
    monkeypatch.setattr(orchestrator, "run_baton_cycle", fake_baton)
    monkeypatch.setattr(
        runtime_status, "finish_workflow",
        lambda workflow_id, **_kwargs: finished.append(workflow_id),
    )
    monkeypatch.setattr(runtime_status, "set_runtime_stage", lambda *_args, **_kwargs: None)
    monkeypatch.setattr(orchestrator, "ProcessPoolExecutor", _RunningExecutor)
    monkeypatch.setattr(orchestrator, "as_completed", lambda futures: list(futures))
    monkeypatch.setattr(orchestrator, "export_xlsx", lambda _db, path: path)
    monkeypatch.setattr(orchestrator, "pick_best", lambda _db: pd.DataFrame())
    monkeypatch.setattr(orchestrator, "_cleanup_runtime_artifacts", lambda: None)

    orchestrator.run_parallel_baton_cycle(
        db=db, max_strategies=4, max_sources_per_cycle=1, export=str(tmp_path / "results.xlsx"),
    )

    # Both lanes launched independently. A ran with an empty cache (idle) and B
    # built its full batch — A never blocked B.
    assert set(seen) == {"A", "B"}
    assert seen["A"] == []
    assert [item["position"] for item in seen["B"]] == [1, 2, 3, 4]
    assert finished == ["A", "B"]


def test_research_fills_separate_non_overlapping_caches_per_workflow(tmp_path, monkeypatch):
    from store import claim_strategy_cache_batch

    db = str(tmp_path / "results.db")
    docs = [_doc(number) for number in range(1, 9)]
    monkeypatch.setattr(orchestrator, "scan_sources", lambda **_kwargs: docs)

    def fake_batch(source_docs, count, **_kwargs):
        from research_agent import propose_strategy

        specs = []
        for doc in source_docs[:count]:
            spec = propose_strategy("trend following momentum", use_gemini=False)
            spec["name"] = f"Cached {doc.title}"
            spec["entry_rules"] += f" Source variant: {doc.title}."
            specs.append(spec)
        return specs

    monkeypatch.setattr(orchestrator, "propose_strategy_batch", fake_batch)
    batch_a = orchestrator._fill_workflow_cache(
        db=db, workflow_id="A", sources=None, max_pages_per_source=1,
        max_sources_per_cycle=1, model="test", use_gemini=False,
    )
    batch_b = orchestrator._fill_workflow_cache(
        db=db, workflow_id="B", sources=None, max_pages_per_source=1,
        max_sources_per_cycle=1, model="test", use_gemini=False,
    )
    cached_a = claim_strategy_cache_batch(db, workflow_id="A")
    cached_b = claim_strategy_cache_batch(db, workflow_id="B")

    assert batch_a and batch_b and batch_a != batch_b
    assert len(cached_a) == 4 and len(cached_b) == 4
    assert [item["position"] for item in cached_a] == [1, 2, 3, 4]
    assert [item["position"] for item in cached_b] == [1, 2, 3, 4]
    assert {item["workflow_id"] for item in cached_a} == {"A"}
    assert {item["workflow_id"] for item in cached_b} == {"B"}
    # The two workflows never research the same article: their caches are disjoint.
    hashes_a = {item["source_doc_hash"] for item in cached_a}
    hashes_b = {item["source_doc_hash"] for item in cached_b}
    assert len(hashes_a) == 4 and len(hashes_b) == 4
    assert hashes_a.isdisjoint(hashes_b)


def test_retry_pending_backlog_is_reclaimed_before_fresh_scan(tmp_path, monkeypatch):
    """A doc parked at retry_pending must be re-fetched and re-claimed.

    The forward-only article cursor will not re-surface a failed article's URL,
    so without the backlog drain these docs are orphaned forever. The claim path
    must re-fetch the URL directly and give it its second attempt even when the
    fresh scan yields nothing new.
    """
    import source_scanner
    from store import (
        claim_source_docs,
        connect,
        log_source_docs,
        release_source_docs_after_error,
    )

    db = str(tmp_path / "results.db")
    doc = _doc(1)
    # Drive the doc into retry_pending (attempts=1) the way production does:
    # scanned -> claimed (in_use) -> released after a transient research error.
    conn = connect(db)
    try:
        log_source_docs(conn, [doc], status="scanned")
    finally:
        conn.close()
    assert claim_source_docs(db, docs=[doc], workflow_id="A", count=1) == [doc]
    release_source_docs_after_error(db, docs=[doc], workflow_id="A", error="429 quota")

    row = connect(db).execute(
        "SELECT status, attempts FROM source_docs WHERE doc_hash=?",
        (orchestrator.source_doc_hash(doc),),
    ).fetchone()
    assert row[0] == "retry_pending" and row[1] == 1

    # The fresh scan finds nothing new; only the backlog re-fetch surfaces the doc.
    monkeypatch.setattr(orchestrator, "_scan_new_source_docs", lambda **_kwargs: [])
    monkeypatch.setattr(source_scanner, "refetch_articles", lambda specs: [doc] if specs else [])

    claimed = orchestrator._claim_workflow_source_docs(
        db=db, workflow_id="B", sources=None, max_pages_per_source=1,
        max_sources_per_cycle=1, count=1,
    )
    assert claimed == [doc]
    row = connect(db).execute(
        "SELECT status, attempts, workflow_id FROM source_docs WHERE doc_hash=?",
        (orchestrator.source_doc_hash(doc),),
    ).fetchone()
    assert row[0] == "in_use" and row[1] == 2 and row[2] == "B"


def test_saturated_pool_stops_scanning_after_one_rotation(tmp_path, monkeypatch):
    """A dry source pool must not burn the whole amplified scan budget.

    When every scan through the pool yields no new claimable article, the
    configured back-catalogue is exhausted for this cycle. _scan_new_source_docs
    must bail after roughly one full rotation instead of re-walking the same used
    URLs scan_attempts times (~2 rotations), which -- multiplied by the caller's
    retry loop -- wedged a lane for hours in production.
    """
    db = str(tmp_path / "results.db")
    calls = {"n": 0}

    def fake_scan(**_kwargs):
        calls["n"] += 1
        return []

    monkeypatch.setattr(orchestrator, "scan_sources", fake_scan)
    sources = ["https://s1.example", "https://s2.example", "https://s3.example"]
    docs = orchestrator._scan_new_source_docs(
        db=db, sources=sources, max_pages_per_source=1,
        max_sources_per_cycle=1, count=4,
    )
    assert docs == []
    # scans_per_rotation == len(sources) == 3; the default budget is
    # max(12, 3 * 2) == 12 attempts. Saturation must stop within a rotation.
    assert calls["n"] <= len(sources) + 1


def test_saturated_scan_does_not_retry_every_claim_attempt(tmp_path, monkeypatch):
    """An empty (saturated) scan must break the claim loop, not re-scan 6x.

    _scan_new_source_docs already exhausts a full rotation before returning
    empty, so the outer claim loop retrying it only re-walks the dry pool.
    """
    db = str(tmp_path / "results.db")
    calls = {"n": 0}

    def fake_scan(**_kwargs):
        calls["n"] += 1
        return []

    monkeypatch.setattr(orchestrator, "_scan_new_source_docs", fake_scan)
    claimed = orchestrator._claim_workflow_source_docs(
        db=db, workflow_id="B", sources=["https://s.example"],
        max_pages_per_source=1, max_sources_per_cycle=1, count=4,
    )
    assert claimed == []
    # sources is not None here, so the retry backlog is skipped; a single empty
    # scan must end the loop rather than exhausting WORKFLOW_CLAIM_TOPUP_ATTEMPTS.
    assert calls["n"] == 1


def test_last_cached_strategy_starts_next_cache_at_builder_one(tmp_path, monkeypatch):
    from store import (
        begin_strategy_cache_batch,
        claim_strategy_cache_batch,
        mark_cached_strategy_complete,
        mark_cached_strategy_started,
        store_strategy_cache_batch,
    )
    import codegen_builder

    db = str(tmp_path / "results.db")
    batch_id = begin_strategy_cache_batch(db, workflow_id="A", expected_count=4)
    store_strategy_cache_batch(
        db,
        batch_id=batch_id,
        entries=[
            {
                "position": position,
                "workflow_id": "A",
                "source_doc_hash": f"source-{position}",
                "source_url": f"https://example.com/{position}",
                "source_title": f"Article {position}",
                "spec": {"id": f"s{position}", "name": f"Strategy {position}"},
            }
            for position in range(1, 5)
        ],
    )
    # Realistic state when the final cached strategy reaches Builder 1: the
    # earlier cached strategies in the lane are already built, so there is no
    # cached backlog and the next-cache prefetch is allowed to fire.
    claimed = claim_strategy_cache_batch(db, workflow_id="A")
    for item in claimed[:3]:
        mark_cached_strategy_started(db, batch_id=item["batch_id"], position=item["position"])
        mark_cached_strategy_complete(
            db, batch_id=item["batch_id"], position=item["position"], status="built"
        )
    item_last = claimed[3]
    refill_calls = []

    def fake_baton(_jobs, _spec, **kwargs):
        assert kwargs["on_architect_start"] is not None
        kwargs["on_architect_start"]()
        raise RuntimeError("stop after Builder 1 trigger")

    monkeypatch.setattr(codegen_builder, "evaluate_baton", fake_baton)
    monkeypatch.setattr(orchestrator, "write_qualified_handoff", lambda *_args: tmp_path / "cached.json")
    monkeypatch.setattr(orchestrator, "_asset_jobs", lambda *_args, **_kwargs: [{"cached": True}])
    monkeypatch.setattr(
        orchestrator,
        "_fill_workflow_cache",
        lambda **kwargs: refill_calls.append(kwargs) or "next-batch",
    )

    orchestrator.run_baton_cycle(
        db=db,
        cached_items=[item_last],
        workflow_id="A",
        export=None,
        cleanup_after_strategy=False,
    )

    assert len(refill_calls) == 1
    # The lane refills only its OWN cache.
    assert refill_calls[0]["workflow_id"] == "A"


def test_builder_one_prefetch_deferred_while_cache_backlog_remains(tmp_path, monkeypatch):
    # Cached strategies are top priority: when the final cached strategy of one
    # batch reaches Builder 1 but the workflow still has cached strategies queued
    # elsewhere (a batch stranded by an interrupted cycle), the next-cache
    # prefetch must NOT research — the next cycle drains the backlog first.
    from store import (
        begin_strategy_cache_batch,
        claim_strategy_cache_batch,
        mark_cached_strategy_complete,
        mark_cached_strategy_started,
        store_strategy_cache_batch,
    )
    import codegen_builder

    db = str(tmp_path / "results.db")

    def _fill(label: str) -> str:
        batch_id = begin_strategy_cache_batch(db, workflow_id="A", expected_count=4)
        store_strategy_cache_batch(
            db,
            batch_id=batch_id,
            entries=[
                {
                    "position": position,
                    "workflow_id": "A",
                    "source_doc_hash": f"hash-{label}-{position}",
                    "source_url": f"https://example.com/{label}/{position}",
                    "source_title": f"Article {label}{position}",
                    "spec": {"id": f"s{label}{position}", "name": f"Strategy {label}{position}"},
                }
                for position in range(1, 5)
            ],
        )
        return batch_id

    # Batch one is the lane's current work: claim it and finish its first three
    # cached strategies so only the final one is left for this run.
    _fill("active")
    claimed = claim_strategy_cache_batch(db, workflow_id="A")
    for item in claimed[:3]:
        mark_cached_strategy_started(db, batch_id=item["batch_id"], position=item["position"])
        mark_cached_strategy_complete(
            db, batch_id=item["batch_id"], position=item["position"], status="built"
        )
    item_last = claimed[3]
    # A second batch is left as a stranded backlog (four queued strategies).
    _fill("backlog")
    refill_calls: list = []

    def fake_baton(_jobs, _spec, **kwargs):
        if kwargs.get("on_architect_start") is not None:
            kwargs["on_architect_start"]()
        raise RuntimeError("stop after Builder 1 trigger")

    monkeypatch.setattr(codegen_builder, "evaluate_baton", fake_baton)
    monkeypatch.setattr(orchestrator, "write_qualified_handoff", lambda *_args: tmp_path / "cached.json")
    monkeypatch.setattr(orchestrator, "_asset_jobs", lambda *_args, **_kwargs: [{"cached": True}])
    monkeypatch.setattr(
        orchestrator,
        "_fill_workflow_cache",
        lambda **kwargs: refill_calls.append(kwargs) or "next-batch",
    )

    orchestrator.run_baton_cycle(
        db=db,
        cached_items=[item_last],
        workflow_id="A",
        export=None,
        cleanup_after_strategy=False,
    )

    # The backlog batch (4 queued) means no new research is started.
    assert refill_calls == []


def test_prefetch_starts_at_the_low_water_mark_not_only_the_last_strategy(
    tmp_path, monkeypatch
):
    # Research takes ~1-2 minutes no matter how fast the builders are. Waiting
    # for the very last cached strategy to start means a fast builder finishes
    # the batch and then sits idle on the fill; the low-water mark overlaps them.
    from store import (
        begin_strategy_cache_batch,
        claim_strategy_cache_batch,
        mark_cached_strategy_complete,
        mark_cached_strategy_started,
        store_strategy_cache_batch,
    )
    import codegen_builder

    db = str(tmp_path / "results.db")
    monkeypatch.setenv("STRATEGY_CACHE_LOW_WATER", "2")
    batch_id = begin_strategy_cache_batch(db, workflow_id="A", expected_count=3)
    store_strategy_cache_batch(
        db,
        batch_id=batch_id,
        entries=[
            {
                "position": position,
                "workflow_id": "A",
                "source_doc_hash": f"source-{position}",
                "source_url": f"https://example.com/{position}",
                "source_title": f"Article {position}",
                "spec": {"id": f"s{position}", "name": f"Strategy {position}"},
            }
            for position in range(1, 4)
        ],
    )
    claimed = claim_strategy_cache_batch(db, workflow_id="A")
    # Strategy 1 is already built; 2 and 3 are this run's work.
    mark_cached_strategy_started(db, batch_id=batch_id, position=1)
    mark_cached_strategy_complete(db, batch_id=batch_id, position=1, status="built")

    triggered_at: list[int] = []

    def fake_baton(_jobs, spec, **kwargs):
        if kwargs.get("on_architect_start") is not None:
            kwargs["on_architect_start"]()
            triggered_at.append(int(spec["name"].removeprefix("Strategy ")))
        raise RuntimeError("stop after Builder 1 trigger")

    refill_calls: list = []
    monkeypatch.setattr(codegen_builder, "evaluate_baton", fake_baton)
    monkeypatch.setattr(orchestrator, "write_qualified_handoff", lambda *_args: tmp_path / "cached.json")
    monkeypatch.setattr(orchestrator, "_asset_jobs", lambda *_args, **_kwargs: [{"cached": True}])
    monkeypatch.setattr(
        orchestrator,
        "_fill_workflow_cache",
        lambda **kwargs: refill_calls.append(kwargs) or "next-batch",
    )

    orchestrator.run_baton_cycle(
        db=db,
        cached_items=claimed[1:],
        workflow_id="A",
        export=None,
        cleanup_after_strategy=False,
    )

    # Fired on strategy 2 of 3 — one strategy of runway left, not zero — and
    # only once for the cycle.
    assert triggered_at[0] == 2
    assert len(refill_calls) == 1


def test_count_strategies_folds_per_asset_rows():
    # One strategy backtested on 5 assets = 5 rows, but ONE distinct strategy.
    rows = [
        {"strategy_id": "abc", "name": "Trend Follow", "symbol": s}
        for s in ("SPY", "QQQ", "IWM", "TLT", "GLD")
    ]
    rows += [
        {"strategy_id": "xyz", "name": "Mean Reversion", "symbol": s}
        for s in ("SPY", "QQQ")
    ]
    assert orchestrator._count_strategies(rows) == 2
    assert orchestrator._tested_summary(rows) == "2 strategies (7 batch row(s))"


def test_count_strategies_falls_back_to_name_without_id():
    rows = [
        {"name": "Donchian Breakout", "symbol": "SPY"},
        {"name": "Donchian Breakout", "symbol": "QQQ"},
    ]
    assert orchestrator._count_strategies(rows) == 1
    assert orchestrator._tested_summary(rows) == "1 strategy (2 batch row(s))"


def test_strategy_fingerprint_keeps_same_mechanics_in_different_markets_distinct():
    base = {
        "template": "ma_crossover",
        "entry_rules": "fast crosses slow",
        "exit_rules": "reverse cross",
        "params": {"fast": 10, "slow": 30},
    }
    assert orchestrator._strategy_fingerprint({**base, "asset_class": "stock"}) != (
        orchestrator._strategy_fingerprint({**base, "asset_class": "future"})
    )


def test_qualified_baton_result_persists_handoff_and_sheets(tmp_path, monkeypatch):
    """Production baton consumers all receive the same qualified result."""
    import codegen_builder
    import handoff
    from research_agent import propose_strategy

    db = str(tmp_path / "results.db")
    spec = propose_strategy("trend following momentum", use_gemini=False)
    spec["id"] = "qualified-batch"
    code_path = tmp_path / "best_strategy.py"
    code_path.write_text("class Strategy_impl: pass\n", encoding="utf-8")
    result = {
        "strategy_id": spec["id"],
        "name": spec["name"],
        "family": spec["family"],
        "template": "codegen",
        "symbol": "SPY, QQQ",
        "timeframe": "1d",
        "asset_class": "etf",
        "asset_batch": ["SPY", "QQQ"],
        "batch_size": 2,
        "data_provider": "test",
        "params": {},
        "trials": 12,
        "max_trials": 12,
        "trial_records": [],
        "is_sharpe": 1.1,
        "is_return_pct": 11.0,
        "is_max_drawdown_pct": -7.0,
        "is_trades": 35,
        "oos_sharpe": 1.0,
        "oos_return_pct": 9.0,
        "oos_max_drawdown_pct": -8.0,
        "oos_win_rate_pct": 58.0,
        "oos_trades": 30,
        "oos_expectancy_pct": 0.5,
        "holdout_sharpe": 0.8,
        "holdout_return_pct": 4.0,
        "holdout_max_drawdown_pct": -6.0,
        "holdout_win_rate_pct": 55.0,
        "holdout_trades": 20,
        "holdout_expectancy_pct": 0.3,
        "market_return": 5.0,
        "beats_market": True,
        "passed_alpha_gate": True,
        "completed_iterations": 12,
        "cycle_number": 3,
        "early_stop_reason": "",
        "degradation": 0.1,
        "score": 1.0,
        "passes_filters": True,
        "decision": "keep",
        "code_path": str(code_path),
    }
    ideas_dir = tmp_path / "strategy_ideas"
    sheet_calls = []

    monkeypatch.setattr(codegen_builder, "evaluate_baton", lambda *_args, **_kwargs: [result])
    monkeypatch.setattr(orchestrator, "_asset_jobs", lambda *_args, **_kwargs: [{"ready": True}])
    monkeypatch.setattr(
        orchestrator,
        "write_qualified_handoff",
        lambda saved_spec, saved_result: handoff.write_qualified_handoff(
            saved_spec, saved_result, directory=ideas_dir
        ),
    )
    monkeypatch.setattr(
        orchestrator.gsheets,
        "upsert_winner",
        lambda workflow_id, saved_result: sheet_calls.append(
            (workflow_id, saved_result)
        ) or True,
    )

    returned = orchestrator.run_baton_cycle(
        db=db,
        cached_items=[{
            "batch_id": "batch-A",
            "position": 1,
            "workflow_id": "A",
            "spec": spec,
        }],
        workflow_id="A",
        export=None,
        cleanup_after_strategy=False,
    )

    conn = orchestrator.connect(db)
    try:
        stored = conn.execute(
            "SELECT passed_alpha_gate, beats_market, code_path FROM runs"
        ).fetchone()
    finally:
        conn.close()
    assert returned == [result]
    assert stored == (1, 1, str(code_path))
    assert len(list(ideas_dir.glob("*.json"))) == 1
    assert sheet_calls == [("A", result)]


# --------------------------------------------------------------------------- #
# Persistent, fully independent lanes (_lane_loop_worker).                     #
# --------------------------------------------------------------------------- #
def test_lane_loop_worker_runs_max_iterations(monkeypatch):
    # A bounded lane runs exactly max_iterations units then returns.
    import store

    calls: list[str] = []
    monkeypatch.setattr(orchestrator, "_workflow_worker", lambda kw: calls.append(kw["workflow_id"]))
    monkeypatch.setattr(store, "termination_requested", lambda _db: False)

    completed = orchestrator._lane_loop_worker(
        {"workflow_id": "B", "db": "x.db", "max_iterations": 3}
    )
    assert completed == 3
    assert calls == ["B", "B", "B"]


def test_lane_loop_worker_stops_on_termination(monkeypatch):
    # Termination requested after the first unit stops the loop promptly, even
    # though the lane was allowed many more iterations.
    import store

    calls: list[str] = []

    def worker(kw):
        calls.append(kw["workflow_id"])

    # False on the entry check, then True so the loop exits after unit 1.
    flags = iter([False, True, True, True, True])
    monkeypatch.setattr(orchestrator, "_workflow_worker", worker)
    monkeypatch.setattr(store, "termination_requested", lambda _db: next(flags))

    completed = orchestrator._lane_loop_worker(
        {"workflow_id": "A", "db": "x.db", "max_iterations": 10}
    )
    assert completed == 1
    assert calls == ["A"]


def test_lane_loop_worker_survives_failing_units(monkeypatch):
    # A lane whose units keep failing fast (empty cache, model 503) still runs
    # its full iteration budget — one bad unit never ends the lane. This is what
    # lets a fast-failing lane keep retrying independently of the other lane.
    import store

    attempts = {"n": 0}

    def always_fails(_kw):
        attempts["n"] += 1
        raise RuntimeError("cache fill failed (503)")

    monkeypatch.setattr(orchestrator, "_workflow_worker", always_fails)
    monkeypatch.setattr(store, "termination_requested", lambda _db: False)

    completed = orchestrator._lane_loop_worker(
        {"workflow_id": "B", "db": "x.db", "max_iterations": 4}
    )
    assert completed == 4
    assert attempts["n"] == 4


def test_lane_loop_worker_start_delay_only_first_unit(monkeypatch):
    # The initial start stagger must apply only to the first unit; subsequent
    # units must not re-sleep the delay.
    import store

    seen_delays: list[float] = []
    monkeypatch.setattr(
        orchestrator, "_workflow_worker",
        lambda kw: seen_delays.append(kw.get("start_delay_seconds")),
    )
    monkeypatch.setattr(store, "termination_requested", lambda _db: False)

    orchestrator._lane_loop_worker(
        {"workflow_id": "B", "db": "x.db", "max_iterations": 3, "start_delay_seconds": 30.0}
    )
    assert seen_delays == [30.0, 0.0, 0.0]


# --------------------------------------------------------------------------- #
# Duplicate mechanical strategy repair (_dedupe_strategy_specs).               #
# --------------------------------------------------------------------------- #
def test_dedupe_repairs_identical_specs_instead_of_discarding():
    # The historical failure: several invalid model slots collapse to the same
    # curated fallback, so all four share one fingerprint. The batch must be
    # repaired into four distinct specs, never discarded.
    dup = {
        "asset_class": "etf", "template": "rsi_reversion",
        "entry_rules": ["rsi<30"], "exit_rules": ["rsi>70"],
        "params": {"n": 2}, "name": "Dup", "source_url": "u",
    }
    out = orchestrator._dedupe_strategy_specs([dict(dup) for _ in range(4)], workflow_id="B")
    fingerprints = [orchestrator._strategy_fingerprint(spec) for spec in out]
    assert len(out) == 4
    assert len(set(fingerprints)) == 4  # all mechanically distinct now


def test_dedupe_leaves_distinct_specs_untouched():
    import research_agent

    specs = [dict(spec) for spec in research_agent.curated_alternatives()[:4]]
    before = [orchestrator._strategy_fingerprint(spec) for spec in specs]
    out = orchestrator._dedupe_strategy_specs(specs, workflow_id="A")
    assert [orchestrator._strategy_fingerprint(spec) for spec in out] == before


def test_dedupe_preserves_slot_provenance_on_replacement():
    # A replaced (collided) slot keeps its article linkage so the result sheet
    # still points at the source the lane claimed for that position.
    dup = {
        "asset_class": "etf", "template": "rsi_reversion",
        "entry_rules": ["a"], "exit_rules": ["b"], "params": {"n": 2},
        "source_url": "http://example.com/two", "source_title": "Article Two",
    }
    out = orchestrator._dedupe_strategy_specs([{**dup, "source_url": "u1"}, dict(dup)], workflow_id="B")
    assert out[1]["source_url"] == "http://example.com/two"
    assert out[1]["source_title"] == "Article Two"
    assert out[1].get("source_evidence")


# --------------------------------------------------------------------------- #
# Starved lanes back off; prefetch fires on multi-batch claims; safe cleanup.  #
# --------------------------------------------------------------------------- #
def test_starved_lane_backs_off_exponentially_instead_of_spinning(monkeypatch):
    import store

    monkeypatch.setenv("LANE_IDLE_BACKOFF_SECONDS", "30")
    monkeypatch.setenv("LANE_IDLE_BACKOFF_MAX_SECONDS", "100")
    monkeypatch.setattr(orchestrator, "_workflow_worker", lambda _kw: orchestrator._IdleUnit())
    monkeypatch.setattr(store, "termination_requested", lambda _db: False)
    slept: list[float] = []
    monkeypatch.setattr(orchestrator.time, "sleep", slept.append)

    orchestrator._lane_loop_worker({"workflow_id": "A", "db": "x.db", "max_iterations": 4})
    # Waits follow units 1-3 (none after the last): 30s, 60s, then capped at 100s.
    assert sum(slept) == 30 + 60 + 100


def test_lane_with_real_work_does_not_back_off(monkeypatch):
    import store

    monkeypatch.setenv("LANE_IDLE_BACKOFF_SECONDS", "30")
    monkeypatch.setattr(orchestrator, "_workflow_worker", lambda _kw: [])
    monkeypatch.setattr(store, "termination_requested", lambda _db: False)
    slept: list[float] = []
    monkeypatch.setattr(orchestrator.time, "sleep", slept.append)

    orchestrator._lane_loop_worker({"workflow_id": "A", "db": "x.db", "max_iterations": 3})
    assert slept == []


def test_prefetch_fires_when_a_claim_spans_two_batches(tmp_path, monkeypatch):
    # claim_cached_strategies drains the older batch's tail first, then the next
    # batch ([X3, X4, Y1, Y2]). The position-based mark fired on X3, deferred on
    # the backlog, and never fired again; it must fire inside the unit's tail.
    import codegen_builder

    monkeypatch.setenv("STRATEGY_CACHE_LOW_WATER", "2")
    items = [
        {"batch_id": "X", "position": 3, "spec": {"id": "x3", "name": "X3"}},
        {"batch_id": "X", "position": 4, "spec": {"id": "x4", "name": "X4"}},
        {"batch_id": "Y", "position": 1, "spec": {"id": "y1", "name": "Y1"}},
        {"batch_id": "Y", "position": 2, "spec": {"id": "y2", "name": "Y2"}},
    ]
    built: list[str] = []
    prefetch_offered: list[str] = []

    def fake_baton(_jobs, spec, **kwargs):
        built.append(spec["name"])
        if kwargs.get("on_architect_start") is not None:
            prefetch_offered.append(spec["name"])
        raise RuntimeError("stop after Builder 1")

    monkeypatch.setattr(codegen_builder, "evaluate_baton", fake_baton)
    monkeypatch.setattr(orchestrator, "_asset_jobs", lambda *_args, **_kwargs: [{"cached": True}])
    for name in ("mark_cached_strategy_started", "mark_cached_strategy_complete", "log_strategy_failure"):
        monkeypatch.setattr(orchestrator, name, lambda *_args, **_kwargs: None)
    monkeypatch.setattr(orchestrator.triage, "triage_enabled", lambda: False)

    orchestrator.run_baton_cycle(
        db=str(tmp_path / "results.db"), cached_items=items, workflow_id="A",
        export=None, cleanup_after_strategy=False,
    )
    assert built == ["X3", "X4", "Y1", "Y2"]       # claim order, not position order
    assert prefetch_offered == ["Y1", "Y2"]          # the last low-water items


def test_periodic_cleanup_keeps_fresh_cache_files(tmp_path, monkeypatch):
    import os

    monkeypatch.chdir(tmp_path)
    cache = tmp_path / ".data_cache"
    cache.mkdir()
    fresh = cache / "ohlcv_yf_SPY_today.csv"
    stale = cache / "ohlcv_yf_SPY_lastweek.csv"
    fresh.write_text("x")
    stale.write_text("x")
    old = os.path.getmtime(stale) - 3 * 24 * 3600
    os.utime(stale, (old, old))

    orchestrator._cleanup_runtime_artifacts(24 * 3600)
    assert fresh.exists() and not stale.exists() and cache.is_dir()
    orchestrator._cleanup_runtime_artifacts()
    assert not cache.exists()
