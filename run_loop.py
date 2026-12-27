"""Orchestration for the research/build/evaluate/export cycle."""
from __future__ import annotations

from pathlib import Path
import hashlib
import json
import os
import shlex
import shutil
import tempfile
import time
from typing import Any, Iterable

import gsheets
from builder_agent import STRATEGY_TIMEFRAME, canonical_signal_timeframe, resolve_lookback_start
from data import get_market_data, get_sp500_benchmark
from handoff import list_handoffs, read_handoff, write_handoff, write_qualified_handoff
from market_universe import (
    basket_for_asset,
    classify_symbol,
    research_batch,
    resolve_asset_class,
)
from research_agent import DEFAULT_THEMES, propose_strategy
from selection import pick_best, printable_columns
from source_scanner import DEFAULT_SOURCES, load_latest_corpus, scan_sources
from store import (
    clear_skip_wait,
    clear_termination,
    connect,
    consume_skip_wait,
    export_xlsx,
    log_run,
    log_source_docs,
    log_strategy_failure,
    mark_termination,
    recover_orphaned_fill_batches,
    reconcile_stale_runtime_processes,
    termination_requested,
    update_source_doc_status,
)

PROCESSED_DOCS = Path("research_corpus/processed_docs.json")


def _seed_spec_from_requested(
    spec: dict[str, Any],
    symbols: list[str] | None,
    index: int,
) -> None:
    """Rotate seeds only within the strategy's intended asset class."""
    intended_class = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
    matches = [
        classify_symbol(symbol).symbol
        for symbol in symbols or []
        if classify_symbol(symbol).asset_class == intended_class
    ]
    if matches:
        spec["universe"] = [matches[index % len(matches)]]
        spec["asset_class"] = intended_class


def _check_builder(use_templates: bool) -> None:
    """
    Validate the selected builder up front so a worker does not discover a
    missing key or sandbox after the research cycle has already started.
    """
    if use_templates:
        print("[builder] template parameter-search (parallel universe)")
        return
    sandbox_cmd = os.environ.get("SANDBOX_CMD", "").strip()
    if not sandbox_cmd:
        raise SystemExit(
            "[builder] --use-codegen requires SANDBOX_CMD with network and file-system isolation. "
            "On Linux set SANDBOX_CMD=bwrap (run deploy/setup-ubuntu.sh first) or configure "
            "firejail. On Windows and macOS set SANDBOX_CMD=docker. Otherwise re-run with --use-templates."
        )
    if sandbox_cmd.lower() in {"bwrap", "builtin:bwrap"}:
        # The built-in profile is selected by name, not a generic prefix, so
        # PATH-resolve and functionally probe it (catches the Ubuntu 24.04
        # unprivileged-userns lockdown) instead of treating it as an executable.
        from sandbox.runner import bwrap_selftest

        ok, message = bwrap_selftest()
        if not ok:
            raise SystemExit(f"[builder] SANDBOX_CMD=bwrap is not usable here: {message}")
    elif sandbox_cmd.lower() in {"docker", "builtin:docker"}:
        # Container profile for any OS: also a first-class named profile, so
        # probe that the daemon is up and the sandbox image is built rather than
        # treating "docker" as a bare executable.
        from sandbox.runner import docker_selftest

        ok, message = docker_selftest()
        if not ok:
            raise SystemExit(f"[builder] SANDBOX_CMD=docker is not usable here: {message}")
    else:
        try:
            sandbox_executable = shlex.split(sandbox_cmd)[0]
        except (ValueError, IndexError) as exc:
            raise SystemExit(f"[builder] SANDBOX_CMD is invalid: {exc}") from exc
        if shutil.which(sandbox_executable) is None:
            raise SystemExit(
                f"[builder] SANDBOX_CMD executable {sandbox_executable!r} was not found on PATH."
            )
    import llm
    missing = []
    for workflow_id in ("A", "B"):
        missing.extend(llm.missing_agent_keys(workflow_id=workflow_id))
    if missing:
        raise SystemExit(
            "[builder] Parallel baton pipeline needs Workflow A and Workflow B Gemini keys: "
            + ", ".join(missing)
        )
    roles = ("research", "architect", "debugger", "tuner", "optimizer")
    if not all(llm.available(workflow_id=workflow_id, agent_role=role) for workflow_id in ("A", "B") for role in roles):
        raise SystemExit(
            "[builder] Parallel baton pipeline needs google-genai plus Workflow A/B research and Builder 1-4 keys. "
            "Re-run with --use-templates for the offline template search.")
    print("[builder] LLM codegen (parallel Workflow A/B baton pipelines)")


def _doc_key(doc) -> str:
    material = f"{getattr(doc, 'url', '')}|{getattr(doc, 'title', '')}"
    return hashlib.sha256(material.encode("utf-8")).hexdigest()[:16]


def _load_processed_docs() -> dict:
    if not PROCESSED_DOCS.exists():
        return {}
    try:
        return json.loads(PROCESSED_DOCS.read_text(encoding="utf-8"))
    except Exception:
        return {}


def _save_processed_docs(data: dict) -> None:
    PROCESSED_DOCS.parent.mkdir(exist_ok=True)
    PROCESSED_DOCS.write_text(json.dumps(data, indent=2, sort_keys=True), encoding="utf-8")


def _processed_entry_done(entry: dict | None) -> bool:
    if not entry:
        return False
    if entry.get("status") == "built":
        return True
    if entry.get("status") == "error":
        return int(entry.get("attempts", 2)) >= 2
    existing = Path(entry.get("handoff_path", ""))
    return bool(entry.get("handoff_path") and existing.exists())


def _source_workflow(job: dict[str, Any]) -> dict[str, Any]:
    """
    One autonomous lane: one source document -> one strategy handoff -> one
    asset-basket build -> SQLite results. Never raises; callers aggregate.
    """
    doc = job["doc"]
    idx = int(job["idx"])
    symbols = job.get("symbols") or []
    db = job["db"]
    lock = job.get("lock")
    try:
        os.environ["TELEMETRY_DB"] = db
        from runtime_status import set_runtime_stage

        set_runtime_stage(
            "research",
            detail=getattr(doc, "title", ""),
            workflow_id=job.get("workflow_id", "A"),
        )
        spec = propose_strategy(
            getattr(doc, "title", "source strategy"),
            use_gemini=bool(job.get("use_gemini")),
            model=job.get("model", "gemini-3.8-flash"),
            source_doc=doc,
            allow_fallback=not bool(job.get("use_gemini")),
            workflow_id=job.get("workflow_id", "A"),
        )
        _seed_spec_from_requested(spec, symbols, idx)
        spec["source_url"] = spec.get("source_url") or getattr(doc, "url", "")
        spec["source_title"] = spec.get("source_title") or getattr(doc, "title", "")
        # The builder still consumes the handoff contract, but the pre-gate copy
        # is temporary. strategy_ideas/ is reserved for qualified survivors.
        with tempfile.TemporaryDirectory(prefix="tradingbot-handoff-") as temp_dir:
            path = write_handoff(spec, directory=Path(temp_dir))
            # write_handoff validates a copy and assigns its deterministic ID;
            # reload that canonical spec so the source-workflow outcome links the
            # source document to the same strategy_id that build_existing logs.
            spec = read_handoff(path)
            set_runtime_stage(
                "backtest",
                detail=spec.get("name", ""),
                workflow_id=job.get("workflow_id", "A"),
            )
            results = build_existing(
                db=db,
                period=job.get("period", "7y"),
                interval=job.get("interval", "1d"),
                start=job.get("start"),
                end=job.get("end"),
                max_trials=int(job.get("max_trials", 4)),
                assets_per_strategy=int(job.get("assets_per_strategy", 0)),
                offline=bool(job.get("offline")),
                export=None,
                handoff_paths=[path],
                symbols=symbols,
                use_templates=bool(job.get("use_templates")),
                db_lock=lock,
                check_builder=False,
                asset_pool_size=1,
                workflow_id=job.get("workflow_id", "A"),
            )
        if not results:
            raise RuntimeError("source workflow produced 0 successful asset run(s)")
        qualified = next(
            (
                result for result in results
                if result.get("passed_alpha_gate") and result.get("beats_market")
            ),
            None,
        )
        saved_path = write_qualified_handoff(spec, qualified) if qualified else None
        return {
            "ok": True,
            "attempt": int(job.get("attempt", 1)),
            "doc_key": _doc_key(doc),
            "handoff_path": str(saved_path or ""),
            "source_url": spec.get("source_url", ""),
            "source_title": spec.get("source_title", ""),
            "strategy_id": spec.get("id"),
            "strategy_name": spec.get("name", ""),
            "runs": len(results),
        }
    except Exception as exc:  # noqa: BLE001 - one lane must not kill the system
        msg = repr(exc)
        deferred = "daily request budget" in str(exc).lower()
        return {
            "ok": False,
            "deferred": deferred,
            "attempt": int(job.get("attempt", 1)),
            "doc_key": _doc_key(doc),
            "source_url": getattr(doc, "url", ""),
            "source_title": getattr(doc, "title", ""),
            "error": msg,
        }


def research(
    themes: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    use_gemini: bool = False,
    model: str = "gemini-3.8-flash",
    source_docs: list | None = None,
    max_docs: int | None = None,
    *,
    handoff_directory: Path | str,
) -> list[Path]:
    paths: list[Path] = []
    processed = _load_processed_docs()
    docs = list(source_docs or [])
    if max_docs is not None:
        docs = docs[:max_docs]

    if docs:
        work_items = [(doc.title, doc) for doc in docs]
        print(f"[research] Processing {len(work_items)} source document(s), one strategy handoff at a time")
    else:
        work_items = [(theme, None) for theme in list(themes or DEFAULT_THEMES)]

    for idx, (theme, doc) in enumerate(work_items):
        key = _doc_key(doc) if doc is not None else ""
        if key and _processed_entry_done(processed.get(key)):
            print(f"[research] already processed: {getattr(doc, 'title', theme)}")
            continue
        if doc is not None:
            print(f"[research] source -> strategy: {getattr(doc, 'title', theme)}")
        spec = propose_strategy(
            theme,
            use_gemini=use_gemini,
            model=model,
            source_doc=doc,
            allow_fallback=not bool(doc and use_gemini),
        )
        _seed_spec_from_requested(spec, symbols, idx)
        if doc is not None:
            spec["source_url"] = spec.get("source_url") or getattr(doc, "url", "")
            spec["source_title"] = spec.get("source_title") or getattr(doc, "title", "")
        path = write_handoff(spec, directory=handoff_directory)
        if key:
            processed[key] = {
                "status": "built",
                "handoff_path": str(path),
                "source_url": spec.get("source_url", ""),
                "source_title": spec.get("source_title", ""),
                "strategy_name": spec.get("name", ""),
            }
            _save_processed_docs(processed)
        paths.append(path)
    return paths


def scan(
    sources: Iterable[str] | None = None,
    max_pages_per_source: int = 3,
    max_sources: int | None = None,
    db: str = "results.db",
) -> list:
    if sources is None:
        import web_search

        if web_search.tavily_only():
            # The default-pool site crawl is kept but inactive: Tavily is the only
            # active web search method (TAVILY_ONLY=0 restores this scan).
            print("[scan] skipped: TAVILY_ONLY is on; set TAVILY_ONLY=0 to crawl DEFAULT_SOURCES")
            return []
    return scan_sources(sources=sources or DEFAULT_SOURCES, max_pages_per_source=max_pages_per_source, max_sources=max_sources, db=db)


def research_from_latest_sources(
    symbols: list[str] | None = None,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    max_docs: int = 4,
    *,
    handoff_directory: Path | str,
) -> list[Path]:
    docs = load_latest_corpus(limit=max_docs)
    if not docs:
        docs = scan(max_pages_per_source=2)
    paths = research(
        symbols=symbols,
        use_gemini=use_gemini,
        model=model,
        source_docs=docs,
        max_docs=max_docs,
        handoff_directory=handoff_directory,
    )
    print(f"[research] Wrote {len(paths)} source-derived handoff file(s)")
    return paths


def build_existing(
    db: str = "results.db",
    period: str = "7y",
    interval: str | None = "1d",
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    offline: bool = False,
    export: str = "results.xlsx",
    handoff_paths: list[Path] | None = None,
    symbols: list[str] | None = None,
    assets_per_strategy: int = 0,
    use_templates: bool = True,
    db_lock: Any | None = None,
    check_builder: bool = True,
    asset_pool_size: int | None = None,
    workflow_id: str = "A",
) -> list[dict]:
    import harness
    import parallel

    parallel.log_startup()
    import os

    os.environ["TELEMETRY_DB"] = db
    if check_builder:
        _check_builder(use_templates)
    conn = connect(db)
    results: list[dict] = []
    try:
        paths = handoff_paths or list_handoffs()
        # Process one handoff/strategy at a time. For that strategy, build its
        # requested asset basket and evaluate the basket; only then rotate to
        # the next strategy. Workers return result dicts; the PARENT logs them,
        # so no DB write ever crosses a process boundary here.
        for path in paths:
            try:
                spec = read_handoff(path)
            except Exception as exc:  # noqa: BLE001
                print(f"[build] skipped invalid handoff {path}: {exc!r}")
                log_strategy_failure(
                    db,
                    spec={"id": None, "name": path.stem, "source_url": ""},
                    stage="handoff_validation",
                    status="error",
                    error=repr(exc),
                )
                continue
            # Test the batch the source actually implied: its own tickers when it
            # named them, the whole class when it spoke class-wide, or a blind
            # cross-asset sampler when it named no market at all.
            basket = research_batch(spec, cli_symbols=symbols, max_assets=assets_per_strategy)
            if not basket:
                intended_class = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
                basket = basket_for_asset(intended_class, max_assets=assets_per_strategy)
            print(f"[build] Strategy {spec['name']} -> testing {len(basket)} asset(s): {', '.join(basket)}")
            # Size the lookback to the strategy's own trade-holding period rather
            # than one flat default, unless the operator explicitly pinned a
            # start/period on the CLI.
            eff_start, eff_period, lookback_days = resolve_lookback_start(
                spec.get("holding_period_days"), start, period, end=end,
            )
            print(
                f"[build] {spec['name']} -> lookback {lookback_days}d "
                f"(holding_period_days={spec.get('holding_period_days')}, source={spec.get('holding_period_source')})"
            )
            # Set on the shared spec (not just each asset_spec copy) so the
            # codegen path -- which logs the strategy-level spec, not the
            # per-asset copy -- also records the lookback actually used.
            spec["lookback_days"] = lookback_days
            # Every backtest runs on 1-day candlesticks (same rule as the
            # codegen orchestrator path); --interval cannot override it.
            if interval and canonical_signal_timeframe(interval) != STRATEGY_TIMEFRAME:
                print(f"[build] ignoring --interval {interval}: all backtests run on {STRATEGY_TIMEFRAME} candles")
            eff_interval = STRATEGY_TIMEFRAME
            jobs: list[dict] = []
            for symbol in basket:
                try:
                    df, market = get_market_data(symbol, period=eff_period, interval=eff_interval, start=eff_start, end=end, offline=offline)
                    asset_spec = dict(spec)
                    asset_spec["universe"] = [market.symbol]
                    asset_spec["asset_class"] = market.asset_class
                    asset_spec["data_provider"] = market.data_provider
                    # Record the interval actually tested rather than the research
                    # spec's suggested label (CLI defaults can override it).
                    asset_spec["timeframe"] = eff_interval
                    jobs.append({"df": df, "spec": asset_spec})
                except Exception as exc:  # noqa: BLE001
                    print(f"[build] {spec['name']} / {symbol}: DATA ERROR {exc!r}")
                    log_strategy_failure(
                        db,
                        spec=spec,
                        stage="market_data",
                        status="error",
                        error=f"{symbol}: {exc!r}",
                    )
            if not jobs:
                continue
            if len(jobs) != len(basket):
                message = f"full asset batch unavailable: loaded {len(jobs)}/{len(basket)} assets"
                print(f"[build] {spec['name']}: {message}")
                log_strategy_failure(
                    db,
                    spec=spec,
                    stage="market_data_batch",
                    status="error",
                    error=message,
                )
                continue

            if not use_templates:
                # The S&P 500 is secondary context (SPY return columns, chart
                # overlay); codegen qualification compares each asset against its
                # own buy-and-hold, so a ^GSPC hiccup must not discard the
                # strategy. Same rule as orchestrator._asset_jobs.
                try:
                    combined_index = jobs[0]["df"].index
                    for job in jobs[1:]:
                        combined_index = combined_index.union(job["df"].index)
                    benchmark_df = get_sp500_benchmark(combined_index, offline=offline)
                except Exception as exc:  # noqa: BLE001
                    print(
                        f"[build] {spec['name']}: S&P 500 reference unavailable ({exc!r}); "
                        "continuing without the SPY overlay"
                    )
                    benchmark_df = None
                for job in jobs:
                    job["benchmark_df"] = benchmark_df

            if use_templates:
                outcomes = harness.evaluate_universe(
                    jobs,
                    use_templates=True,
                    max_trials=max_trials,
                    pool_size=asset_pool_size,
                )
            else:
                try:
                    from codegen_builder import evaluate_baton

                    batch_results = evaluate_baton(
                        jobs,
                        spec,
                        max_trials=max_trials,
                        workflow_id=workflow_id,
                    )
                    outcomes = [
                        {
                            "ok": True,
                            "spec": spec,
                            "result": result,
                        }
                        for result in batch_results
                    ]
                except Exception as exc:  # noqa: BLE001
                    outcomes = [
                        {"ok": False, "spec": job["spec"], "error": repr(exc)}
                        for job in jobs
                    ]
            for outcome in outcomes:
                asset_spec = outcome["spec"]
                symbol = asset_spec["universe"][0]
                if not outcome.get("ok"):
                    print(f"[build] {asset_spec['name']} / {symbol}: ERROR {outcome.get('error')}")
                    log_strategy_failure(
                        db,
                        spec=asset_spec,
                        stage="strategy_evaluation",
                        status="error",
                        error=str(outcome.get("error", "unknown error")),
                    )
                    continue
                result = outcome["result"]
                log_run(conn, asset_spec, result, lock=db_lock)
                results.append(result)
                # Mirror benchmark-beating winners into this workflow's own Google
                # Sheets tab, overwriting the strategy's row only when this
                # iteration's OOS Sharpe is the best seen. No-op without creds.
                if gsheets.upsert_winner(workflow_id, result):
                    print(f"[gsheets {workflow_id}] saved best code for {result['name']} / {symbol}")
                print(
                    f"[build] {result['name']} / {result.get('asset_class', 'unknown')} "
                    f"batch ({result.get('batch_size', 1)} assets) via {result['data_provider']}, "
                    f"average OOS Sharpe {result['oos_sharpe']:.2f}, "
                    f"DD {result['oos_max_drawdown_pct']:.1f}%, "
                    f"trades {result['oos_trades']} -> {result['decision']}"
                )
    finally:
        conn.close()

    if export:
        out = export_xlsx(db, export)
        print(f"[store] Exported {out}")
    return results


def cycle(
    db: str = "results.db",
    themes: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    period: str = "7y",
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    assets_per_strategy: int = 0,
    offline: bool = False,
    use_gemini: bool = False,
    model: str = "gemini-3.8-flash",
    export: str = "results.xlsx",
    source_docs: list | None = None,
    max_docs: int | None = None,
    use_templates: bool = True,
) -> None:
    with tempfile.TemporaryDirectory(prefix="tradingbot-cycle-") as temp_dir:
        paths = research(
            themes=themes,
            symbols=symbols,
            use_gemini=use_gemini,
            model=model,
            source_docs=source_docs,
            max_docs=max_docs,
            handoff_directory=temp_dir,
        )
        print(f"[research] Prepared {len(paths)} temporary handoff file(s)")
        if not paths:
            print("[research] No new handoffs this cycle.")
            export_xlsx(db, export)
            return
        specs = [read_handoff(path) for path in paths]
        results = build_existing(
            db=db,
            period=period,
            interval=interval,
            start=start,
            end=end,
            max_trials=max_trials,
            assets_per_strategy=assets_per_strategy,
            offline=offline,
            export=export,
            handoff_paths=paths,
            symbols=symbols,
            use_templates=use_templates,
        )
        specs_by_id = {spec.get("id"): spec for spec in specs}
        for result in results:
            spec = specs_by_id.get(result.get("strategy_id"))
            if spec:
                write_qualified_handoff(spec, result)
    best = pick_best(db)
    if best.empty:
        # Same wording as the loop's report: runs were just logged, so an empty
        # shortlist means none qualified, not that there is nothing to show.
        print("[select] No runs pass the risk/robustness gates.")
    else:
        print("\n[select] Current shortlist")
        print(best[printable_columns(best)].to_string(index=False))


def learn_cycle(
    db: str = "results.db",
    sources: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    period: str = "7y",
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    assets_per_strategy: int = 0,
    max_pages_per_source: int = 2,
    max_sources_per_cycle: int | None = 1,
    max_docs: int = 4,
    offline: bool = False,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    export: str = "results.xlsx",
    use_templates: bool = True,
) -> None:
    if not use_templates:
        _check_builder(use_templates)
        from orchestrator import run_parallel_baton_cycle

        run_parallel_baton_cycle(
            db=db,
            sources=sources,
            symbols=symbols,
            period=period,
            interval=interval,
            start=start,
            end=end,
            max_trials=max_trials,
            assets_per_strategy=assets_per_strategy,
            max_pages_per_source=max_pages_per_source,
            max_sources_per_cycle=max_sources_per_cycle,
            max_strategies=max_docs,
            offline=offline,
            use_gemini=use_gemini,
            model=model,
            export=export,
        )
        return

    import multiprocessing
    from concurrent.futures import ProcessPoolExecutor, as_completed

    import parallel

    parallel.log_startup()
    import os

    os.environ["TELEMETRY_DB"] = db
    _check_builder(use_templates)
    workflows = ["A", "B"]
    docs = scan(sources=sources, max_pages_per_source=max_pages_per_source, max_sources=max_sources_per_cycle, db=db)
    conn = connect(db)
    try:
        log_source_docs(conn, docs, status="scanned")
    finally:
        conn.close()

    selected_docs = list(docs[:max_docs] if max_docs is not None else docs)
    processed = _load_processed_docs()
    jobs: list[dict[str, Any]] = []
    queued: set[str] = set()
    for idx, doc in enumerate(selected_docs):
        key = _doc_key(doc)
        prior = processed.get(key, {})
        if key in queued:
            print(f"[research] duplicate in scan batch: {getattr(doc, 'title', '')}")
            continue
        if _processed_entry_done(prior):
            print(f"[research] already processed: {getattr(doc, 'title', '')}")
            continue
        attempt = int(prior.get("attempts", 0)) + 1
        if attempt > 1:
            print(f"[research] retrying source once: {getattr(doc, 'title', '')} (attempt {attempt}/2)")
        queued.add(key)
        jobs.append(
            {
                "idx": idx,
                "doc": doc,
                "attempt": attempt,
                "workflow_id": workflows[len(jobs) % len(workflows)],
                "db": db,
                "symbols": symbols or [],
                "period": period,
                "interval": interval,
                "start": start,
                "end": end,
                "max_trials": max_trials,
                "assets_per_strategy": assets_per_strategy,
                "offline": offline,
                "use_gemini": use_gemini,
                "model": model,
                "use_templates": use_templates,
            }
        )

    if not jobs:
        print("[research] No new source document workflows this cycle.")
        out = export_xlsx(db, export)
        print(f"[store] Exported {out}")
        return

    print(f"[workflow] Running {len(jobs)} source workflow(s)")
    pool_size = parallel.effective_pool_size(parallel.workflow_pool_size())
    outcomes: list[dict[str, Any]] = []

    def _sequential(lock=None) -> list[dict[str, Any]]:
        out = []
        for job in jobs:
            if lock is not None:
                job = {**job, "lock": lock}
            out.append(_source_workflow(job))
        return out

    manager = None
    try:
        if pool_size <= 1 or len(jobs) <= 1:
            outcomes = _sequential()
        else:
            manager = multiprocessing.Manager()
            lock = manager.Lock()
            with ProcessPoolExecutor(max_workers=pool_size) as executor:
                futures = {
                    executor.submit(_source_workflow, {**job, "lock": lock}): job
                    for job in jobs
                }
                for future in as_completed(futures):
                    try:
                        outcomes.append(future.result())
                    except Exception as exc:  # noqa: BLE001
                        job = futures[future]
                        outcomes.append(
                            {
                                "ok": False,
                                "doc_key": _doc_key(job["doc"]),
                                "source_url": getattr(job["doc"], "url", ""),
                                "source_title": getattr(job["doc"], "title", ""),
                                "error": repr(exc),
                            }
                        )
    except Exception as exc:  # noqa: BLE001 - parallel layer is optional
        print(f"[workflow] pool failed ({exc!r}); sequential fallback")
        outcomes = _sequential()
    finally:
        if manager is not None:
            manager.shutdown()

    conn = connect(db)
    try:
        for outcome in outcomes:
            key = outcome.get("doc_key", "")
            doc = next((j["doc"] for j in jobs if _doc_key(j["doc"]) == key), None)
            if outcome.get("ok"):
                processed[key] = {
                    "status": "built",
                    "attempts": int(outcome.get("attempt", 1)),
                    "handoff_path": outcome.get("handoff_path", ""),
                    "source_url": outcome.get("source_url", ""),
                    "source_title": outcome.get("source_title", ""),
                    "strategy_name": outcome.get("strategy_name", ""),
                }
                if doc is not None:
                    update_source_doc_status(
                        conn,
                        doc,
                        status="built",
                        strategy_id=outcome.get("strategy_id"),
                        notes=f"runs={outcome.get('runs', 0)}",
                    )
                print(
                    f"[workflow] OK {outcome.get('source_title') or outcome.get('source_url')}: "
                    f"{outcome.get('runs', 0)} run(s)"
                )
            else:
                deferred = bool(outcome.get("deferred"))
                attempt = int(outcome.get("attempt", 1))
                final_error = attempt >= 2
                if deferred:
                    final_error = False
                    attempt = max(0, attempt - 1)
                processed[key] = {
                    "status": "deferred" if deferred else "error" if final_error else "retry_pending",
                    "attempts": attempt,
                    "source_url": outcome.get("source_url", ""),
                    "source_title": outcome.get("source_title", ""),
                    "error": str(outcome.get("error", ""))[-2000:],
                }
                if doc is not None:
                    update_source_doc_status(
                        conn,
                        doc,
                        status="deferred" if deferred else "error" if final_error else "retry_pending",
                        notes=outcome.get("error", ""),
                    )
                print(
                    f"[workflow] {'DEFERRED' if deferred else 'ERROR' if final_error else 'RETRY PENDING'} "
                    f"{outcome.get('source_title') or outcome.get('source_url')}: {outcome.get('error')}"
                )
    finally:
        conn.close()
    _save_processed_docs(processed)

    out = export_xlsx(db, export)
    print(f"[store] Exported {out}")
    best = pick_best(db)
    if best.empty:
        print("[select] No runs pass the risk/robustness gates.")
    else:
        print("\n[select] Current shortlist")
        print(best[printable_columns(best)].to_string(index=False))


def _sleep_or_terminate(
    db: str, seconds: float, poll: float = 3.0, *, countdown: bool = False
) -> bool:
    """Sleep up to ``seconds`` but wake early if termination is requested.

    When ``countdown`` is set, refresh the runtime "waiting" detail every ~20s so
    the dashboard shows a live countdown instead of a value frozen at the start
    of the idle wait.

    Returns True if a termination request was observed during the wait.
    """
    from runtime_status import set_runtime_stage

    waited = 0.0
    last_countdown_update = 0.0
    while waited < seconds:
        if termination_requested(db):
            return True
        if consume_skip_wait(db):
            print("[loop] Skip-wait signal received — ending inter-cycle wait early.")
            set_runtime_stage("waiting", detail="skip-wait requested — starting next cycle now")
            return termination_requested(db)
        if countdown and waited - last_countdown_update >= 20.0:
            remaining = seconds - waited
            set_runtime_stage("waiting", detail=f"next cycle in {remaining / 60.0:.1f} minutes")
            last_countdown_update = waited
        step = min(poll, seconds - waited)
        time.sleep(step)
        waited += step
    return termination_requested(db)


def _finalize_termination(db: str, export: str) -> None:
    """Store/export every result, then mark the backend deactivated."""
    from runtime_status import set_runtime_stage

    print("[terminate] Finishing termination sequence: storing results and exporting.")
    set_runtime_stage("terminating", detail="storing results and exporting the spreadsheet")
    mark_termination(db, state="draining", detail="storing results and exporting the spreadsheet")
    try:
        out = export_xlsx(db, export)
        print(f"[store] Exported {out}")
    except Exception as export_exc:  # noqa: BLE001
        print(f"[store] Final export failed: {export_exc!r}")
    try:
        best = pick_best(db)
        if best.empty:
            print("[select] No runs pass the risk/robustness gates.")
        else:
            print("\n[select] Final shortlist")
            print(best[printable_columns(best)].to_string(index=False))
    except Exception as select_exc:  # noqa: BLE001
        print(f"[select] Final shortlist failed: {select_exc!r}")
    mark_termination(db, state="completed", detail="backend deactivated after graceful termination")
    set_runtime_stage("deactivated", detail="backend deactivated after graceful termination")
    print("[terminate] Backend deactivated. The dashboard stays available for review.")


def continuous_learn_loop(
    minutes: float = 60.0,
    cycles: int | None = None,
    **kwargs,
) -> None:
    db = kwargs.get("db", "results.db")
    export = kwargs.get("export", "results.xlsx")
    # Drop any stale termination flag from a previous run so a fresh backend is
    # not deactivated the moment it starts. Likewise clear any stale skip-wait
    # request so the first inter-cycle wait is not skipped by a leftover signal.
    clear_termination(db)
    clear_skip_wait(db)
    # Recover any 'filling' cache batch orphaned by a previous process's crash or
    # restart. This loop is now the sole process, so no fill is truly in
    # progress; leaving the orphan would block a workflow from refilling its
    # cache (and thus from building) for up to 30 minutes.
    recovered = recover_orphaned_fill_batches(db)
    if recovered:
        print(f"[loop] Recovered {recovered} orphaned cache fill batch(es) from a prior run")
    # Reap any 'running' process rows left behind by a prior hard kill / crash so
    # the dashboard does not keep drawing phantom backend lanes for dead PIDs.
    reaped = reconcile_stale_runtime_processes(db)
    if reaped:
        print(f"[loop] Reconciled {reaped} stale runtime process row(s) from a prior run")

    # Codegen baton path: run Workflow A and Workflow B as persistent, fully
    # independent lanes. Each loops research->build->refill on its own cadence,
    # so a lane that fails fast (empty cache, a Gemini 503 on its refill) never
    # idles behind the other lane's long run — the old per-cycle join is gone.
    # Gated so an operator can fall back to the per-cycle join at any time with
    # INDEPENDENT_LANES=0.
    use_templates = kwargs.get("use_templates", True)
    if not use_templates and os.environ.get("INDEPENDENT_LANES", "1") != "0":
        _check_builder(use_templates)
        from orchestrator import run_independent_baton_lanes

        lane_kwargs = {
            key: value
            for key, value in kwargs.items()
            if key not in ("use_templates", "max_docs")
        }
        lane_kwargs["max_strategies"] = kwargs.get("max_docs", 4)
        try:
            run_independent_baton_lanes(
                **lane_kwargs,
                max_iterations=cycles,
                report_interval_seconds=max(60.0, minutes * 60.0),
            )
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - unattended loop should not crash out
            print(f"[loop] Independent-lane run failed: {exc!r}")
        if termination_requested(db):
            _finalize_termination(db, export)
        return

    completed = 0
    terminated = False
    while cycles is None or completed < cycles:
        if termination_requested(db):
            print("[terminate] Termination requested — not starting a new cycle.")
            terminated = True
            break
        completed += 1
        print(f"[loop] Starting learn cycle {completed}")
        try:
            learn_cycle(**kwargs)
        except KeyboardInterrupt:
            raise
        except Exception as exc:  # noqa: BLE001 - unattended loop should continue
            print(f"[loop] Cycle {completed} failed but loop will continue: {exc!r}")
            try:
                out = export_xlsx(db, export)
                print(f"[store] Exported {out} after failed cycle")
            except Exception as export_exc:  # noqa: BLE001
                print(f"[store] Export after failed cycle also failed: {export_exc!r}")
        # The current full cycle just finished; honor a request that arrived
        # while it was running before scheduling another one.
        if termination_requested(db):
            print("[terminate] Termination requested — current cycle finished; deactivating.")
            terminated = True
            break
        if cycles is not None and completed >= cycles:
            break
        sleep_seconds = max(60.0, minutes * 60.0)
        print(f"[loop] Sleeping {sleep_seconds / 60.0:.1f} minute(s)")
        from runtime_status import set_runtime_stage

        set_runtime_stage("waiting", detail=f"next cycle in {sleep_seconds / 60.0:.1f} minutes")
        if _sleep_or_terminate(db, sleep_seconds, countdown=True):
            print("[terminate] Termination requested during idle wait — deactivating.")
            terminated = True
            break

    if terminated:
        _finalize_termination(db, export)
