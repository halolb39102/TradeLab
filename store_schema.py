"""SQLite schema creation and lightweight column migrations for the results store.

Split out of ``store.py`` so the schema/DDL lives in one place, separate from the
run-logging, selection and reporting logic. ``store.connect`` calls ``init`` so
callers receive current tables and lightweight column migrations automatically.
"""
from __future__ import annotations

import os
import sqlite3


def init(conn: sqlite3.Connection) -> None:
    timeout_ms = int(float(os.environ.get("SQLITE_TIMEOUT_SECONDS", "120")) * 1000)
    conn.execute(f"PRAGMA busy_timeout = {timeout_ms}")
    conn.execute("PRAGMA foreign_keys = ON")
    try:
        conn.execute("PRAGMA journal_mode = WAL")
    except sqlite3.DatabaseError:
        pass
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            strategy_id TEXT,
            name TEXT NOT NULL,
            family TEXT NOT NULL,
            template TEXT NOT NULL,
            symbol TEXT NOT NULL,
            asset_class TEXT DEFAULT 'unknown',
            asset_batch_json TEXT DEFAULT '[]',
            batch_size INTEGER DEFAULT 1,
            data_provider TEXT DEFAULT 'unknown',
            timeframe TEXT NOT NULL,
            source_url TEXT DEFAULT '',
            source_title TEXT DEFAULT '',
            code_path TEXT DEFAULT '',
            best_attempt_iteration INTEGER,
            best_attempt_oos_sharpe REAL,
            best_attempt_oos_return_pct REAL,
            worst_attempt_iteration INTEGER,
            worst_attempt_oos_sharpe REAL,
            worst_attempt_oos_return_pct REAL,
            params_json TEXT NOT NULL,
            spec_json TEXT NOT NULL,
            trials INTEGER NOT NULL,
            max_trials INTEGER NOT NULL,
            is_sharpe REAL NOT NULL,
            is_return_pct REAL NOT NULL,
            is_max_drawdown_pct REAL NOT NULL,
            is_trades INTEGER NOT NULL,
            oos_sharpe REAL NOT NULL,
            oos_return_pct REAL NOT NULL,
            oos_max_drawdown_pct REAL NOT NULL,
            oos_win_rate_pct REAL NOT NULL,
            oos_trades INTEGER NOT NULL,
            oos_expectancy_pct REAL NOT NULL,
            holdout_sharpe REAL DEFAULT 0,
            holdout_return_pct REAL DEFAULT 0,
            holdout_max_drawdown_pct REAL DEFAULT 0,
            holdout_win_rate_pct REAL DEFAULT 0,
            holdout_trades INTEGER DEFAULT 0,
            holdout_expectancy_pct REAL DEFAULT 0,
            market_return REAL DEFAULT 0,
            market_sharpe REAL DEFAULT 0,
            beats_market INTEGER DEFAULT 0,
            passed_alpha_gate INTEGER DEFAULT 0,
            completed_iterations INTEGER DEFAULT 0,
            cycle_number INTEGER DEFAULT 1,
            early_stop_reason TEXT DEFAULT '',
            degradation REAL NOT NULL,
            score REAL NOT NULL,
            passes_filters INTEGER NOT NULL,
            decision TEXT NOT NULL
        )
        """
    )
    _ensure_columns(
        conn,
        "runs",
        {
            "asset_class": "TEXT DEFAULT 'unknown'",
            "asset_batch_json": "TEXT DEFAULT '[]'",
            "batch_size": "INTEGER DEFAULT 1",
            "data_provider": "TEXT DEFAULT 'unknown'",
            "source_url": "TEXT DEFAULT ''",
            "source_title": "TEXT DEFAULT ''",
            "code_path": "TEXT DEFAULT ''",
            "backtest_start": "TEXT DEFAULT ''",
            "backtest_end": "TEXT DEFAULT ''",
            "best_attempt_iteration": "INTEGER",
            "best_attempt_oos_sharpe": "REAL",
            "best_attempt_oos_return_pct": "REAL",
            "worst_attempt_iteration": "INTEGER",
            "worst_attempt_oos_sharpe": "REAL",
            "worst_attempt_oos_return_pct": "REAL",
            "holdout_sharpe": "REAL DEFAULT 0",
            "holdout_return_pct": "REAL DEFAULT 0",
            "holdout_max_drawdown_pct": "REAL DEFAULT 0",
            "holdout_win_rate_pct": "REAL DEFAULT 0",
            "holdout_trades": "INTEGER DEFAULT 0",
            "holdout_expectancy_pct": "REAL DEFAULT 0",
            "market_return": "REAL DEFAULT 0",
            "market_sharpe": "REAL DEFAULT 0",
            "beats_market": "INTEGER DEFAULT 0",
            "passed_alpha_gate": "INTEGER DEFAULT 0",
            "completed_iterations": "INTEGER DEFAULT 0",
            "cycle_number": "INTEGER DEFAULT 1",
            "early_stop_reason": "TEXT DEFAULT ''",
            "analysis_status": "TEXT DEFAULT 'not_evaluated'",
            "robustness_mode": "TEXT DEFAULT 'shadow'",
            "robustness_pass": "INTEGER",
            "approval_status": "TEXT DEFAULT 'not_evaluated'",
            "robustness_rejection_reasons_json": "TEXT DEFAULT '[]'",
            "robustness_json": "TEXT DEFAULT '{}'",
            "primary_benchmark_return": "REAL DEFAULT 0",
            "spy_return": "REAL DEFAULT 0",
            "oos_sortino": "REAL DEFAULT 0",
            "oos_cagr_pct": "REAL DEFAULT 0",
            "oos_calmar": "REAL DEFAULT 0",
            "oos_profit_factor": "REAL DEFAULT 0",
            "oos_var_95_pct": "REAL DEFAULT 0",
            "oos_cvar_95_pct": "REAL DEFAULT 0",
            "oos_ulcer_index": "REAL DEFAULT 0",
            "psr": "REAL DEFAULT 0",
            "dsr": "REAL DEFAULT 0",
            "pbo": "REAL",
            "mc_probability_loss": "REAL",
            "mc_probability_drawdown_25": "REAL",
            "purge_bars": "INTEGER DEFAULT 0",
            "global_lockbox_status": "TEXT DEFAULT 'not_evaluated'",
            "global_lockbox_start": "TEXT DEFAULT ''",
            "global_lockbox_end": "TEXT DEFAULT ''",
            "global_lockbox_pass": "INTEGER",
            "global_lockbox_sharpe": "REAL DEFAULT 0",
            "global_lockbox_return_pct": "REAL DEFAULT 0",
            "global_lockbox_max_drawdown_pct": "REAL DEFAULT 0",
            "global_lockbox_trades": "INTEGER DEFAULT 0",
            "global_lockbox_json": "TEXT DEFAULT '{}'",
            "mc_probability_ruin_50": "REAL",
            "break_even_cost_multiplier": "REAL",
            "oos_bull_trades": "INTEGER DEFAULT 0",
            "oos_bear_trades": "INTEGER DEFAULT 0",
            "oos_unknown_mood_trades": "INTEGER DEFAULT 0",
            "oos_bull_pnl": "REAL DEFAULT 0",
            "oos_bear_pnl": "REAL DEFAULT 0",
            "oos_bull_return_pct": "REAL DEFAULT 0",
            "oos_bear_return_pct": "REAL DEFAULT 0",
            "oos_bull_bear_profitable": "INTEGER DEFAULT 0",
            # Provenance fidelity of the strategy relative to its source article:
            # 'article_grounded' (rules stated by the article), 'inferred' (model
            # fabricated the rules -- article disclosed no codifiable mechanism),
            # or 'curated_fallback' (a curated template was substituted for an
            # invalid model spec). Lets the results sheet visibly separate
            # article-validated strategies from fabricated/inferred ones.
            "source_fidelity": "TEXT DEFAULT 'unknown'",
            "source_fidelity_note": "TEXT DEFAULT ''",
        },
    )
    _ensure_oos_total_trades(conn)
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS robustness_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL UNIQUE,
            analysis_status TEXT NOT NULL, mode TEXT NOT NULL, passed INTEGER,
            rejection_reasons_json TEXT DEFAULT '[]', confidence_json TEXT DEFAULT '{}',
            pbo_json TEXT DEFAULT '{}', monte_carlo_json TEXT DEFAULT '{}',
            stress_json TEXT DEFAULT '{}', verdict_json TEXT DEFAULT '{}'
        );
        CREATE TABLE IF NOT EXISTS run_metric_sets (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            symbol TEXT DEFAULT '', split TEXT NOT NULL, scenario TEXT DEFAULT 'base',
            metrics_json TEXT NOT NULL,
            UNIQUE(run_id, symbol, split, scenario)
        );
        CREATE TABLE IF NOT EXISTS walk_forward_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            fold INTEGER NOT NULL, metrics_json TEXT NOT NULL,
            UNIQUE(run_id, fold)
        );
        CREATE TABLE IF NOT EXISTS parameter_stability_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            point INTEGER NOT NULL, params_json TEXT NOT NULL, metrics_json TEXT NOT NULL,
            UNIQUE(run_id, point)
        );
        CREATE TABLE IF NOT EXISTS monte_carlo_bins (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            distribution TEXT NOT NULL, bin_number INTEGER NOT NULL,
            left_value REAL NOT NULL, right_value REAL NOT NULL, count INTEGER NOT NULL,
            UNIQUE(run_id, distribution, bin_number)
        );
        CREATE TABLE IF NOT EXISTS run_equity_points (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            symbol TEXT DEFAULT '', split TEXT DEFAULT 'oos', point INTEGER NOT NULL,
            ts TEXT NOT NULL, equity REAL NOT NULL, drawdown_pct REAL DEFAULT 0,
            benchmark REAL, spy REAL,
            UNIQUE(run_id, symbol, split, point)
        );
        CREATE TABLE IF NOT EXISTS run_trades (
            id INTEGER PRIMARY KEY AUTOINCREMENT, run_id INTEGER NOT NULL,
            symbol TEXT DEFAULT '', split TEXT DEFAULT 'oos', trade_number INTEGER NOT NULL,
            entry_ts TEXT DEFAULT '', exit_ts TEXT DEFAULT '', return_pct REAL DEFAULT 0,
            pnl REAL DEFAULT 0, bars_held INTEGER DEFAULT 0, reason TEXT DEFAULT '',
            market_mood TEXT DEFAULT 'Unknown',
            UNIQUE(run_id, symbol, split, trade_number)
        );
        CREATE INDEX IF NOT EXISTS idx_robustness_run ON robustness_results(run_id);
        CREATE INDEX IF NOT EXISTS idx_equity_run ON run_equity_points(run_id, split, point);
        CREATE INDEX IF NOT EXISTS idx_trades_run ON run_trades(run_id, split, trade_number);
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS source_docs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            doc_hash TEXT UNIQUE,
            ts TEXT NOT NULL,
            url TEXT NOT NULL,
            title TEXT,
            source TEXT,
            fetched_at TEXT,
            content_hash TEXT DEFAULT '',
            text_chars INTEGER DEFAULT 0,
            status TEXT NOT NULL,
            strategy_id TEXT,
            notes TEXT,
            workflow_id TEXT DEFAULT '',
            attempts INTEGER DEFAULT 0,
            claimed_at TEXT DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS strategy_cache_batches (
            batch_id TEXT PRIMARY KEY,
            status TEXT NOT NULL,
            workflow_id TEXT NOT NULL DEFAULT '',
            expected_count INTEGER NOT NULL DEFAULT 4,
            created_ts TEXT NOT NULL,
            ready_ts TEXT DEFAULT '',
            activated_ts TEXT DEFAULT '',
            completed_ts TEXT DEFAULT '',
            error TEXT DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS strategy_cache (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            batch_id TEXT NOT NULL,
            position INTEGER NOT NULL,
            workflow_id TEXT NOT NULL,
            strategy_id TEXT,
            source_doc_hash TEXT NOT NULL,
            source_url TEXT DEFAULT '',
            source_title TEXT DEFAULT '',
            spec_json TEXT NOT NULL,
            status TEXT NOT NULL DEFAULT 'queued',
            created_ts TEXT NOT NULL,
            started_ts TEXT DEFAULT '',
            completed_ts TEXT DEFAULT '',
            error TEXT DEFAULT '',
            UNIQUE(batch_id, position),
            UNIQUE(source_doc_hash)
        )
        """
    )
    _ensure_columns(
        conn,
        "strategy_cache_batches",
        {"workflow_id": "TEXT NOT NULL DEFAULT ''"},
    )
    _ensure_columns(
        conn,
        "source_docs",
        {
            "workflow_id": "TEXT DEFAULT ''",
            "attempts": "INTEGER DEFAULT 0",
            "claimed_at": "TEXT DEFAULT ''",
            "content_hash": "TEXT DEFAULT ''",
            "text_chars": "INTEGER DEFAULT 0",
        },
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS builder_iterations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            strategy_id TEXT,
            name TEXT,
            family TEXT,
            template TEXT,
            symbol TEXT,
            asset_class TEXT,
            asset_batch_json TEXT DEFAULT '[]',
            batch_size INTEGER DEFAULT 1,
            source_url TEXT,
            code_path TEXT DEFAULT '',
            iteration INTEGER,
            hypothesis TEXT,
            params_json TEXT,
            is_return_pct REAL,
            is_sharpe REAL,
            is_sortino REAL,
            is_max_drawdown_pct REAL,
            is_win_rate_pct REAL,
            is_trades INTEGER,
            is_expectancy_pct REAL,
            oos_return_pct REAL,
            oos_sharpe REAL,
            oos_sortino REAL,
            oos_max_drawdown_pct REAL,
            oos_win_rate_pct REAL,
            oos_trades INTEGER,
            oos_expectancy_pct REAL,
            market_return REAL DEFAULT 0,
            beats_market INTEGER DEFAULT 0,
            cycle_number INTEGER DEFAULT 1,
            gate_name TEXT DEFAULT '',
            termination_reason TEXT DEFAULT '',
            degradation REAL,
            score REAL,
            accepted INTEGER,
            test_reused INTEGER DEFAULT 0,
            error TEXT
        )
        """
    )
    conn.executescript(
        """
        CREATE TABLE IF NOT EXISTS gemini_assumption_clusters (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            canonical_text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            tokens_json TEXT NOT NULL DEFAULT '[]',
            assumption_type TEXT NOT NULL DEFAULT 'general',
            status TEXT NOT NULL DEFAULT 'open',
            resolution_notes TEXT NOT NULL DEFAULT '',
            occurrence_count INTEGER NOT NULL DEFAULT 0,
            first_seen_ts TEXT NOT NULL,
            last_seen_ts TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS gemini_assumption_observations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            observation_key TEXT NOT NULL UNIQUE,
            cluster_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            assumption_type TEXT NOT NULL,
            raw_text TEXT NOT NULL,
            normalized_text TEXT NOT NULL,
            similarity REAL NOT NULL DEFAULT 1.0,
            workflow_id TEXT NOT NULL DEFAULT '',
            agent_role TEXT NOT NULL DEFAULT '',
            strategy_id TEXT NOT NULL DEFAULT '',
            source_url TEXT NOT NULL DEFAULT '',
            context_json TEXT NOT NULL DEFAULT '{}',
            FOREIGN KEY(cluster_id) REFERENCES gemini_assumption_clusters(id)
        );
        CREATE INDEX IF NOT EXISTS idx_gemini_assumption_clusters_count
        ON gemini_assumption_clusters (status, occurrence_count DESC);
        CREATE INDEX IF NOT EXISTS idx_gemini_assumption_observations_cluster
        ON gemini_assumption_observations (cluster_id, ts);
        CREATE INDEX IF NOT EXISTS idx_gemini_assumption_observations_strategy
        ON gemini_assumption_observations (strategy_id, assumption_type);
        """
    )
    _ensure_columns(
        conn,
        "builder_iterations",
        {
            "code_path": "TEXT DEFAULT ''",
            "asset_batch_json": "TEXT DEFAULT '[]'",
            "batch_size": "INTEGER DEFAULT 1",
            "market_return": "REAL DEFAULT 0",
            "beats_market": "INTEGER DEFAULT 0",
            "cycle_number": "INTEGER DEFAULT 1",
            "gate_name": "TEXT DEFAULT ''",
            "termination_reason": "TEXT DEFAULT ''",
            "test_reused": "INTEGER DEFAULT 0",
        },
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS run_asset_results (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            run_id INTEGER NOT NULL,
            ts TEXT NOT NULL,
            strategy_id TEXT,
            symbol TEXT NOT NULL,
            asset_class TEXT DEFAULT 'unknown',
            data_provider TEXT DEFAULT 'unknown',
            is_sharpe REAL DEFAULT 0,
            is_return_pct REAL DEFAULT 0,
            is_max_drawdown_pct REAL DEFAULT 0,
            is_trades INTEGER DEFAULT 0,
            oos_sharpe REAL DEFAULT 0,
            oos_return_pct REAL DEFAULT 0,
            oos_max_drawdown_pct REAL DEFAULT 0,
            oos_win_rate_pct REAL DEFAULT 0,
            oos_trades INTEGER DEFAULT 0,
            oos_expectancy_pct REAL DEFAULT 0,
            holdout_sharpe REAL DEFAULT 0,
            holdout_return_pct REAL DEFAULT 0,
            holdout_max_drawdown_pct REAL DEFAULT 0,
            holdout_win_rate_pct REAL DEFAULT 0,
            holdout_trades INTEGER DEFAULT 0,
            holdout_expectancy_pct REAL DEFAULT 0,
            market_return REAL DEFAULT 0,
            beats_market INTEGER DEFAULT 0,
            optimized_params_json TEXT DEFAULT '{}',
            UNIQUE(run_id, symbol)
        )
        """
    )
    _ensure_columns(
        conn,
        "run_asset_results",
        {
            "primary_benchmark_return": "REAL DEFAULT 0",
            "spy_return": "REAL DEFAULT 0",
            "oos_sortino": "REAL DEFAULT 0",
            "oos_cagr_pct": "REAL DEFAULT 0",
            "oos_calmar": "REAL DEFAULT 0",
            "oos_profit_factor": "REAL DEFAULT 0",
            "oos_var_95_pct": "REAL DEFAULT 0",
            "oos_cvar_95_pct": "REAL DEFAULT 0",
            "oos_ulcer_index": "REAL DEFAULT 0",
            "psr": "REAL DEFAULT 0",
            "dsr": "REAL DEFAULT 0",
            "oos_bull_trades": "INTEGER DEFAULT 0",
            "oos_bear_trades": "INTEGER DEFAULT 0",
            "oos_unknown_mood_trades": "INTEGER DEFAULT 0",
            "oos_bull_pnl": "REAL DEFAULT 0",
            "oos_bear_pnl": "REAL DEFAULT 0",
            "oos_bull_return_pct": "REAL DEFAULT 0",
            "oos_bear_return_pct": "REAL DEFAULT 0",
            "oos_bull_bear_profitable": "INTEGER DEFAULT 0",
            "purge_bars": "INTEGER DEFAULT 0",
            "global_lockbox_status": "TEXT DEFAULT 'not_evaluated'",
            "global_lockbox_start": "TEXT DEFAULT ''",
            "global_lockbox_end": "TEXT DEFAULT ''",
            "global_lockbox_pass": "INTEGER",
            "global_lockbox_sharpe": "REAL DEFAULT 0",
            "global_lockbox_return_pct": "REAL DEFAULT 0",
            "global_lockbox_max_drawdown_pct": "REAL DEFAULT 0",
            "global_lockbox_trades": "INTEGER DEFAULT 0",
            "global_lockbox_json": "TEXT DEFAULT '{}'",
        },
    )
    _ensure_columns(conn, "run_trades", {"market_mood": "TEXT DEFAULT 'Unknown'"})
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS system_telemetry (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            workflow_id TEXT,
            agent_role TEXT,
            model TEXT,
            prompt_tokens INTEGER DEFAULT 0,
            candidate_tokens INTEGER DEFAULT 0,
            total_tokens INTEGER DEFAULT 0,
            rolling_rpm INTEGER DEFAULT 0,
            rolling_tpm INTEGER DEFAULT 0,
            daily_rpd INTEGER DEFAULT 0,
            duration_ms REAL DEFAULT 0,
            status TEXT DEFAULT 'ok',
            error TEXT DEFAULT ''
        )
        """
    )
    _ensure_columns(
        conn,
        "system_telemetry",
        {
            "daily_rpd": "INTEGER DEFAULT 0",
            "duration_ms": "REAL DEFAULT 0",
        },
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runtime_averages (
            stage TEXT PRIMARY KEY,
            workflow_id TEXT DEFAULT '',
            count INTEGER NOT NULL,
            total_seconds REAL NOT NULL,
            updated_ts TEXT NOT NULL
        )
        """
    )
    _ensure_columns(
        conn,
        "runtime_averages",
        {
            "workflow_id": "TEXT DEFAULT ''",
        },
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS strategy_failures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            strategy_id TEXT,
            name TEXT,
            source_url TEXT DEFAULT '',
            stage TEXT,
            status TEXT,
            error TEXT
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS fetch_failures (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            ts TEXT NOT NULL,
            url TEXT NOT NULL,
            domain TEXT DEFAULT '',
            status INTEGER,
            error TEXT,
            permanent INTEGER DEFAULT 0
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_fetch_failures_ts
        ON fetch_failures (ts)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS runtime_processes (
            process_id TEXT PRIMARY KEY,
            pid INTEGER NOT NULL,
            hostname TEXT DEFAULT '',
            command TEXT NOT NULL,
            workflow_id TEXT DEFAULT '',
            stage TEXT DEFAULT 'starting',
            detail TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'running',
            started_ts TEXT NOT NULL,
            heartbeat_ts TEXT NOT NULL,
            stopped_ts TEXT DEFAULT ''
        )
        """
    )
    _ensure_columns(conn, "runtime_processes", {"hostname": "TEXT DEFAULT ''"})
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS workflow_status (
            process_id TEXT NOT NULL,
            workflow_id TEXT NOT NULL,
            stage TEXT NOT NULL DEFAULT 'research',
            builder_number INTEGER DEFAULT 0,
            detail TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'running',
            started_ts TEXT NOT NULL,
            updated_ts TEXT NOT NULL,
            completed_ts TEXT DEFAULT '',
            PRIMARY KEY (process_id, workflow_id)
        )
        """
    )
    # One bounded, overwrite-only evidence snapshot per live workflow. This is
    # deliberately not an event log: Builder 1-4 replace their lane's row after
    # a meaningful test boundary, so the dashboard can show real code/metrics
    # without unbounded database growth or per-bar writes.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS workflow_live_snapshots (
            workflow_id TEXT PRIMARY KEY,
            process_id TEXT DEFAULT '',
            updated_ts TEXT NOT NULL,
            strategy_id TEXT DEFAULT '',
            strategy_name TEXT DEFAULT '',
            stage TEXT DEFAULT '',
            iteration INTEGER DEFAULT 0,
            payload_json TEXT NOT NULL DEFAULT '{}'
        )
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS control_flags (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            detail TEXT DEFAULT '',
            requested_ts TEXT NOT NULL,
            updated_ts TEXT NOT NULL
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_system_telemetry_rollup
        ON system_telemetry (workflow_id, agent_role, model, ts)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_runs_score_ts
        ON runs (score DESC, ts DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_runs_strategy_symbol_ts
        ON runs (strategy_id, symbol, ts DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_builder_iterations_strategy_ts
        ON builder_iterations (strategy_id, iteration, ts)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_run_asset_results_run
        ON run_asset_results (run_id, symbol)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_runtime_processes_heartbeat
        ON runtime_processes (status, heartbeat_ts DESC)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_strategy_cache_batch_status
        ON strategy_cache_batches (status, created_ts)
        """
    )
    # The overview refreshes rolling fully-processed counts frequently. Keep the
    # successful terminal-strategy timestamp query indexed as the cache grows.
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_strategy_cache_status_completed
        ON strategy_cache (status, completed_ts)
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_workflow_status_updated
        ON workflow_status (process_id, status, updated_ts DESC)
        """
    )
    # Search-first discovery frontier (article_search.py): a queue of candidate
    # article URLs surfaced by grounded search / GitHub repo search / link-graph
    # harvesting, consumed through the same source_scanner gates as the legacy
    # site-crawl path. frontier_yield tracks per-query survival so pick_query()
    # can weight the deterministic query grid toward what actually pans out.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS frontier (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            url TEXT NOT NULL,
            url_key TEXT UNIQUE,
            producer TEXT NOT NULL,
            query TEXT DEFAULT '',
            status TEXT NOT NULL DEFAULT 'pending',
            discovered_at TEXT NOT NULL,
            consumed_at TEXT DEFAULT ''
        )
        """
    )
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_frontier_status
        ON frontier (status)
        """
    )
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS frontier_yield (
            producer TEXT NOT NULL,
            query TEXT NOT NULL,
            urls_added INTEGER DEFAULT 0,
            urls_survived INTEGER DEFAULT 0,
            last_used TEXT DEFAULT '',
            PRIMARY KEY (producer, query)
        )
        """
    )
    # Latest known GitHub API rate-limit snapshot per resource bucket ("search"
    # for produce_github's repo search, "core" for README/article-expansion
    # fetches). GitHub returns the full bucket state (limit/remaining/reset) on
    # every response, so one upserted row per resource is enough -- no history
    # is needed to know how close the token is to tripping.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS github_rate_limit (
            resource TEXT PRIMARY KEY,
            ts TEXT NOT NULL,
            limit_val INTEGER DEFAULT 0,
            remaining INTEGER DEFAULT 0,
            used INTEGER DEFAULT 0,
            reset_ts TEXT DEFAULT '',
            authenticated INTEGER DEFAULT 0
        )
        """
    )
    # Billed API calls per provider per UTC day (Tavily today). Persisting the
    # count is what makes TAVILY_DAILY_CAP a real cap: an in-process counter gave
    # each workflow process its own cap and reset on every loop restart.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS provider_daily_usage (
            provider TEXT NOT NULL,
            day TEXT NOT NULL,
            calls INTEGER NOT NULL DEFAULT 0,
            exhausted INTEGER NOT NULL DEFAULT 0,
            updated_ts TEXT NOT NULL DEFAULT '',
            PRIMARY KEY (provider, day)
        )
        """
    )
    # Keyless web discovery (web_discovery.py). `score` is the pre-fetch quality
    # estimate the ranker assigned a candidate; pulls drain the frontier best-
    # first instead of FIFO, so a cheap high-confidence URL is fetched before a
    # speculative one that has been queued longer.
    _ensure_columns(conn, "frontier", {"score": "REAL DEFAULT 0"})
    conn.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_frontier_status_score
        ON frontier (status, score DESC, id ASC)
        """
    )
    # Per-domain discovery reputation, the memory that makes keyless discovery
    # compound: how many candidates a domain supplied, how many cleared the
    # content gate, how many became documents, and (joined back from `runs`)
    # how many produced strategies that cleared the alpha gate. Feeds the
    # candidate ranker as a prior and drives auto-promotion (poll its feed) and
    # auto-demotion (`muted_until`).
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS domain_reputation (
            domain TEXT PRIMARY KEY,
            candidates INTEGER DEFAULT 0,
            gate_pass INTEGER DEFAULT 0,
            gate_reject INTEGER DEFAULT 0,
            docs_used INTEGER DEFAULT 0,
            strategies INTEGER DEFAULT 0,
            alpha_passes INTEGER DEFAULT 0,
            best_oos_sharpe REAL DEFAULT 0,
            avg_quality REAL DEFAULT 0,
            first_seen TEXT DEFAULT '',
            last_seen TEXT DEFAULT '',
            muted_until TEXT DEFAULT ''
        )
        """
    )
    # When this domain's XML sitemap was last harvested. Sitemap harvesting is
    # the bulk producer (one fetch enumerates a whole back-catalogue), so it must
    # not re-walk the same domain every pass -- the cursor is what makes it
    # rotate across proven domains instead.
    _ensure_columns(conn, "domain_reputation", {"sitemap_polled": "TEXT DEFAULT ''"})
    # Conditional-GET state for the RSS/Atom producer. Storing the ETag and
    # Last-Modified turns a feed poll into a 304 (a few hundred bytes) whenever
    # nothing was published since the previous poll.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS feed_state (
            url TEXT PRIMARY KEY,
            domain TEXT DEFAULT '',
            etag TEXT DEFAULT '',
            last_modified TEXT DEFAULT '',
            last_polled TEXT DEFAULT '',
            last_status INTEGER DEFAULT 0,
            items_added INTEGER DEFAULT 0,
            failures INTEGER DEFAULT 0
        )
        """
    )
    # Near-duplicate memory: 64-bit simhash of every document that reached the
    # content gate, so syndicated/scraped copies of an article already consumed
    # are dropped before they cost a summarizer call.
    conn.execute(
        """
        CREATE TABLE IF NOT EXISTS doc_simhash (
            url_key TEXT PRIMARY KEY,
            simhash TEXT NOT NULL,
            ts TEXT NOT NULL
        )
        """
    )
    conn.commit()


def _ensure_columns(conn: sqlite3.Connection, table: str, columns: dict[str, str]) -> None:
    existing = {row[1] for row in conn.execute(f"PRAGMA table_info({table})")}
    for name, ddl in columns.items():
        if name not in existing:
            try:
                conn.execute(f"ALTER TABLE {table} ADD COLUMN {name} {ddl}")
            except sqlite3.OperationalError as exc:
                # Multiple processes (loop workflows / parallel pool workers) can
                # race this check-then-act on first connect after a schema change;
                # a concurrent ALTER winning first is not an error, just a no-op.
                if "duplicate column name" not in str(exc):
                    raise


def _ensure_oos_total_trades(conn: sqlite3.Connection) -> None:
    """Add ``runs.oos_total_trades`` and backfill it once, when it is first added.

    ``runs.oos_trades`` is the per-asset AVERAGE for a batch row; the trade-count
    gates judge the batch TOTAL. Codegen rows already carry that total in
    ``params_json.batch_oos_total_trades``; older rows fall back to
    ``oos_trades * batch_size`` (single-asset rows: the count itself).
    """
    existing = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    if "oos_total_trades" in existing:
        return
    _ensure_columns(conn, "runs", {"oos_total_trades": "INTEGER"})
    if "oos_trades" not in existing:
        return  # a minimal legacy schema with nothing to backfill from
    estimate = (
        "oos_trades * MAX(COALESCE(batch_size, 1), 1)" if "batch_size" in existing else "oos_trades"
    )
    stored = (
        "CAST(json_extract(params_json, '$.batch_oos_total_trades') AS INTEGER)"
        if "params_json" in existing else "NULL"
    )
    try:
        conn.execute(
            f"UPDATE runs SET oos_total_trades = COALESCE({stored}, {estimate}) "
            "WHERE oos_total_trades IS NULL"
        )
    except sqlite3.OperationalError:
        # No JSON1 in this SQLite build: the per-asset average times the batch
        # size is within rounding of the stored total.
        conn.execute(
            f"UPDATE runs SET oos_total_trades = {estimate} WHERE oos_total_trades IS NULL"
        )
    conn.commit()
