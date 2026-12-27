"""Command-line entrypoint for the two-agent trading research system."""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile

from handoff import list_handoffs
from research_agent import DEFAULT_THEMES
from run_loop import build_existing, continuous_learn_loop, cycle, learn_cycle, research, research_from_latest_sources, scan
from selection import pick_best, printable_columns

DEFAULT_SYMBOLS = ["SPY", "QQQ", "IWM", "TLT", "GLD", "ES=F", "NQ=F", "BTC/USDT", "ETH/USDT"]


def _add_common(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--db", default="results.db")
    # None (flag omitted) means "size the lookback from each strategy's own
    # holding_period_days estimate" (see builder_agent.resolve_lookback_start);
    # passing --period is an explicit operator override pinning every strategy
    # to that exact window regardless of its source article's trade duration.
    parser.add_argument("--period", default=None)
    # Every strategy and backtest runs on 1-day candles
    # (builder_agent.STRATEGY_TIMEFRAME). The flag is kept for compatibility, but
    # any value other than 1d is ignored with a warning.
    parser.add_argument("--interval", default=None, help="ignored unless 1d: all backtests use daily candles")
    parser.add_argument("--start")
    parser.add_argument("--end")
    # None (flag omitted) means "let each strategy's own research_symbols/asset_class
    # pick its batch"; passing --symbols is an explicit operator override that pins
    # every strategy to that exact list regardless of what its source article named.
    parser.add_argument("--symbols", nargs="+", default=None)
    parser.add_argument(
        "--max-trials",
        type=int,
        default=4,
        help=(
            "Template mode (default) runs EXACTLY this many bounded parameter "
            "tweaks per strategy x asset and finalizes -- there is NO viability "
            "gate or multi-cycle iteration, so each strategy is 'processed' after "
            "this many fast deterministic backtests (default 4). The gated "
            "12-iteration, three-cycle Builder 1-4 pipeline (Gate 1 'early grave' "
            "after iteration 4, Gate 2 after iteration 8) runs ONLY under "
            "--use-codegen, which ignores this budget."
        ),
    )
    parser.add_argument(
        "--assets-per-strategy",
        type=int,
        default=0,
        help=(
            "Cap on a class-wide batch. The batch follows the source: its own named "
            "tickers plus two class peers, the full class universe (50 stocks, 45 "
            "ETFs, 25 futures, 20 crypto, 20 forex) when it spoke class-wide, or a "
            "small in-class sampler when it named no market. 0 (default) = no cap."
        ),
    )
    parser.add_argument("--offline", action="store_true", help="Use cache/synthetic data only.")
    parser.add_argument("--export", default="results.xlsx")
    parser.add_argument("--robustness-mode", choices=("off", "shadow", "enforce"),
                        default=os.environ.get("ROBUSTNESS_GATE_MODE", "shadow"))
    parser.add_argument("--mc-paths", type=int,
                        default=int(os.environ.get("ROBUSTNESS_MC_PATHS", "10000")))
    parser.add_argument(
        "--global-lockbox-start",
        default=os.environ.get("GLOBAL_LOCKBOX_START"),
        help=(
            "Immutable ISO date for the final global lockbox. Pin this before "
            "production research; when omitted, the newest six calendar months are used."
        ),
    )
    parser.add_argument(
        "--global-lockbox-months",
        type=int,
        default=int(os.environ.get("GLOBAL_LOCKBOX_MONTHS", "6")),
        help="Rolling lockbox size when --global-lockbox-start is omitted (default 6).",
    )


def _add_builder_choice(parser: argparse.ArgumentParser) -> None:
    group = parser.add_mutually_exclusive_group()
    group.add_argument(
        "--use-templates",
        dest="use_templates",
        action="store_true",
        help="Use the audited bounded-template search (default).",
    )
    group.add_argument(
        "--use-codegen",
        dest="use_templates",
        action="store_false",
        help="Allow LLM-written Python; requires a configured SANDBOX_CMD.",
    )
    parser.set_defaults(use_templates=True)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Research, build, backtest, and rank strategy templates."
    )
    sub = parser.add_subparsers(dest="command", required=True)

    cycle_parser = sub.add_parser("cycle", help="Research ideas, evaluate them, export results, and print shortlist.")
    _add_common(cycle_parser)
    cycle_parser.add_argument("--themes", nargs="+", default=DEFAULT_THEMES)
    cycle_parser.add_argument("--use-gemini", action="store_true")
    cycle_parser.add_argument("--model", default="gemini-3.8-flash")
    _add_builder_choice(cycle_parser)
    cycle_parser.add_argument("--sequential", action="store_true",
                              help="Force sequential evaluation (disable the multiprocessing fan-out).")
    cycle_parser.add_argument("--max-strategies", type=int, default=None,
                              help="Cap the number of strategy ideas (themes) evaluated this cycle.")
    cycle_parser.add_argument("--max-iters", type=int, default=None,
                              help="Alias for --max-trials.")

    research_parser = sub.add_parser("research", help="Preview candidate handoff specs without archiving them.")
    research_parser.add_argument("--themes", nargs="+", default=DEFAULT_THEMES)
    research_parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    research_parser.add_argument("--use-gemini", action="store_true")
    research_parser.add_argument("--model", default="gemini-3.8-flash")

    scan_parser = sub.add_parser("scan", help="Scan public trading research sources into research_corpus/latest.jsonl.")
    scan_parser.add_argument("--max-pages-per-source", type=int, default=2)
    scan_parser.add_argument("--max-sources-per-cycle", type=int)
    scan_parser.add_argument("--sources", nargs="+")

    source_research_parser = sub.add_parser("source-research", help="Preview source-derived handoff specs without archiving them.")
    source_research_parser.add_argument("--symbols", nargs="+", default=DEFAULT_SYMBOLS)
    source_research_parser.add_argument("--max-docs", type=int, default=4)
    source_research_parser.add_argument("--no-gemini", action="store_true")
    source_research_parser.add_argument("--model", default="gemini-3.8-flash")

    learn_parser = sub.add_parser("learn", help="Scan sources, generate specs, build/backtest, export, and rank.")
    _add_common(learn_parser)
    learn_parser.add_argument("--sources", nargs="+")
    learn_parser.add_argument("--max-pages-per-source", type=int, default=2)
    # Fan out across several domains per scan. The fetch politeness limit is
    # per-domain, so visiting more distinct sources at once raises new-article
    # yield per attempt without raising the request rate against any one site.
    learn_parser.add_argument("--max-sources-per-cycle", type=int, default=4)
    learn_parser.add_argument(
        "--max-docs",
        type=int,
        default=4,
        help="Template-mode document cap; codegen always caches four unique strategies per workflow (eight total).",
    )
    learn_parser.add_argument("--no-gemini", action="store_true")
    learn_parser.add_argument("--model", default="gemini-3.8-flash")
    _add_builder_choice(learn_parser)

    loop_parser = sub.add_parser("loop", help="Continuously run source scan + Gemini research + build every N minutes.")
    _add_common(loop_parser)
    loop_parser.add_argument("--sources", nargs="+")
    loop_parser.add_argument("--max-pages-per-source", type=int, default=2)
    # See learn_parser: fan out across domains; per-domain rate limit is unchanged.
    loop_parser.add_argument("--max-sources-per-cycle", type=int, default=4)
    loop_parser.add_argument(
        "--max-docs",
        type=int,
        default=4,
        help="Template-mode document cap; codegen always caches four unique strategies per workflow (eight total).",
    )
    loop_parser.add_argument(
        "--minutes",
        type=float,
        default=1.0,
        help="Inter-cycle wait in minutes; the loop floors this at 60 seconds (default: 1.0 = 60s).",
    )
    loop_parser.add_argument("--cycles", type=int)
    loop_parser.add_argument("--no-gemini", action="store_true")
    loop_parser.add_argument("--model", default="gemini-3.8-flash")
    _add_builder_choice(loop_parser)
    # The continuous loop defaults to codegen (Builders 1-4): `_add_builder_choice`
    # leaves use_templates=True for the safe one-shot subcommands, but the loop is
    # the always-on research engine and must exercise the LLM builders. Codegen
    # still fails closed in `_check_builder` if SANDBOX_CMD/keys are missing, so
    # this never silently runs model code without OS isolation. Pass
    # --use-templates to opt back into the offline template search.
    loop_parser.set_defaults(use_templates=False)

    build_parser = sub.add_parser("build", help="Evaluate existing strategy_ideas/*.json handoffs.")
    _add_common(build_parser)
    _add_builder_choice(build_parser)

    select_parser = sub.add_parser("select", help="Print the current strategy shortlist.")
    select_parser.add_argument("--db", default="results.db")
    select_parser.add_argument("--limit", type=int, default=5)
    select_parser.add_argument("--min-trades", type=int, default=30)

    doctor_parser = sub.add_parser("doctor", help="Check local packages, files, keys, and optional live connections.")
    doctor_parser.add_argument("--online", action="store_true", help="Test Gemini and yfinance.")

    gates_parser = sub.add_parser("gates", help="Print the gate funnel, trade<->Sharpe frontier, and nearest near-miss.")
    gates_parser.add_argument("--db", default="results.db")

    robustness_parser = sub.add_parser("robustness", help="Deterministically re-analyze stored finalist evidence.")
    robustness_parser.add_argument("--db", default="results.db")
    robustness_parser.add_argument("--run-id", type=int, required=True)
    robustness_parser.add_argument("--mc-paths", type=int, default=10000)

    wake_parser = sub.add_parser(
        "wake",
        help="Skip the running loop's inter-cycle wait once and start the next cycle now (does not terminate).",
    )
    wake_parser.add_argument("--db", default="results.db")

    terminate_parser = sub.add_parser(
        "terminate",
        help="Gracefully stop the running backend: finish the current cycle, store results, then deactivate.",
    )
    terminate_parser.add_argument("--db", default="results.db")
    terminate_parser.add_argument(
        "--wait",
        action="store_true",
        help="Block until the backend confirms it has finished the cycle and deactivated.",
    )
    terminate_parser.add_argument(
        "--timeout",
        type=float,
        default=0.0,
        help="With --wait, stop waiting after this many seconds (0 = wait indefinitely).",
    )

    return parser


def _use_utf8_output() -> None:
    """Print UTF-8 on every OS.

    A redirected Windows console defaults to a legacy code page, where printing an
    article title or an arrow raises UnicodeEncodeError and kills the run.
    PYTHONUTF8 covers the worker processes this one spawns.
    """
    os.environ.setdefault("PYTHONUTF8", "1")
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(encoding="utf-8", errors="replace")


def main(argv: list[str] | None = None) -> None:
    _use_utf8_output()
    # Load .env up front so settings like SANDBOX_CMD and the Gemini keys are in
    # os.environ before any command's pre-flight checks read them. Without this,
    # .env is only loaded later (at `import llm`), so the --use-codegen guard
    # fires before the configured SANDBOX_CMD is visible. setdefault semantics
    # keep real exported env vars winning over .env.
    from llm import load_dotenv

    load_dotenv()

    # Docker often runs inside a VM (colima, Docker Desktop on macOS/Linux) that
    # only shares the home directory. The default temp dir (/var/folders, /tmp) is
    # invisible there, so the sandbox's bind-mounted work/data dirs would appear EMPTY
    # inside the container ("python: can't open /work/runner_*.py"). Point all
    # tempfiles at a home-based dir BEFORE anything calls tempfile, so both the
    # runner workdir and the data slices land on a shared path. Only for
    # the docker profile; Windows temp dirs already live under the shared home.
    if (os.name != "nt"
            and os.environ.get("SANDBOX_CMD", "").strip().lower()
            in {"docker", "builtin:docker"}
            and not os.environ.get("TMPDIR_SANDBOX_DISABLE")):
        _sbtmp = os.path.expanduser(
            os.environ.get("SANDBOX_TMPDIR")
            or "~/.cache/tradingbot-sandbox/tmp")
        try:
            os.makedirs(_sbtmp, exist_ok=True)
            os.environ.setdefault("GEMINI_RATELIMIT_DIR", tempfile.gettempdir())
            os.environ["TMPDIR"] = _sbtmp
            tempfile.tempdir = None  # clear any cached default so TMPDIR is re-read
        except OSError:
            pass

    argv = list(sys.argv[1:] if argv is None else argv)
    commands = {"cycle", "research", "scan", "source-research", "learn", "loop", "build", "select", "doctor", "gates", "robustness", "wake", "terminate"}
    if not argv or argv[0] not in commands:
        argv = ["cycle", *argv]

    parser = make_parser()
    args = parser.parse_args(argv)
    if hasattr(args, "robustness_mode"):
        os.environ["ROBUSTNESS_GATE_MODE"] = args.robustness_mode
    if hasattr(args, "mc_paths"):
        if args.mc_paths <= 0:
            parser.error("--mc-paths must be positive")
        os.environ["ROBUSTNESS_MC_PATHS"] = str(args.mc_paths)
    if hasattr(args, "global_lockbox_months"):
        if args.global_lockbox_months <= 0:
            parser.error("--global-lockbox-months must be positive")
        os.environ["GLOBAL_LOCKBOX_MONTHS"] = str(args.global_lockbox_months)
    if getattr(args, "global_lockbox_start", None):
        os.environ["GLOBAL_LOCKBOX_START"] = str(args.global_lockbox_start)

    monitored_commands = {"cycle", "research", "scan", "source-research", "learn", "loop", "build"}
    if args.command in monitored_commands:
        from runtime_status import start_runtime_monitor

        start_runtime_monitor(getattr(args, "db", "results.db"), args.command)

    if args.command == "cycle":
        themes = args.themes
        if args.max_strategies is not None:
            themes = list(themes)[: max(0, args.max_strategies)]
        if args.sequential:
            # Optimization layer only -- forcing it off makes every fan-out fall
            # back to the identical sequential computation (see parallel.py).
            import parallel
            parallel.PARALLEL_OK = False
        max_trials = args.max_iters if args.max_iters is not None else args.max_trials
        cycle(
            db=args.db,
            themes=themes,
            symbols=args.symbols,
            period=args.period,
            interval=args.interval,
            start=args.start,
            end=args.end,
            max_trials=max_trials,
            assets_per_strategy=args.assets_per_strategy,
            offline=args.offline,
            use_gemini=args.use_gemini,
            model=args.model,
            export=args.export,
            use_templates=args.use_templates,
        )
    elif args.command == "research":
        with tempfile.TemporaryDirectory(prefix="tradingbot-preview-") as temp_dir:
            paths = research(
                themes=args.themes,
                symbols=args.symbols,
                use_gemini=args.use_gemini,
                model=args.model,
                handoff_directory=temp_dir,
            )
            print(f"[research] Generated {len(paths)} candidate spec(s); not archived:")
            for path in paths:
                print(path.read_text(encoding="utf-8").rstrip())
    elif args.command == "scan":
        docs = scan(
            sources=args.sources,
            max_pages_per_source=args.max_pages_per_source,
            max_sources=args.max_sources_per_cycle,
        )
        print(f"[scan] Ready: {len(docs)} source document(s) in research_corpus/latest.jsonl")
    elif args.command == "robustness":
        from store import reanalyze_stored_run
        summary = reanalyze_stored_run(args.db, args.run_id, mc_paths=args.mc_paths)
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif args.command == "source-research":
        with tempfile.TemporaryDirectory(prefix="tradingbot-source-preview-") as temp_dir:
            paths = research_from_latest_sources(
                symbols=args.symbols,
                use_gemini=not args.no_gemini,
                model=args.model,
                max_docs=args.max_docs,
                handoff_directory=temp_dir,
            )
            print(f"[research] Generated {len(paths)} candidate spec(s); not archived:")
            for path in paths:
                print(path.read_text(encoding="utf-8").rstrip())
    elif args.command == "learn":
        learn_cycle(
            db=args.db,
            sources=args.sources,
            symbols=args.symbols,
            period=args.period,
            interval=args.interval,
            start=args.start,
            end=args.end,
            max_trials=args.max_trials,
            assets_per_strategy=args.assets_per_strategy,
            max_pages_per_source=args.max_pages_per_source,
            max_sources_per_cycle=args.max_sources_per_cycle,
            max_docs=args.max_docs,
            offline=args.offline,
            use_gemini=not args.no_gemini,
            model=args.model,
            export=args.export,
            use_templates=args.use_templates,
        )
    elif args.command == "loop":
        continuous_learn_loop(
            minutes=args.minutes,
            cycles=args.cycles,
            db=args.db,
            sources=args.sources,
            symbols=args.symbols,
            period=args.period,
            interval=args.interval,
            start=args.start,
            end=args.end,
            max_trials=args.max_trials,
            assets_per_strategy=args.assets_per_strategy,
            max_pages_per_source=args.max_pages_per_source,
            max_sources_per_cycle=args.max_sources_per_cycle,
            max_docs=args.max_docs,
            offline=args.offline,
            use_gemini=not args.no_gemini,
            model=args.model,
            export=args.export,
            use_templates=args.use_templates,
        )
    elif args.command == "build":
        if not list_handoffs():
            print("[build] No handoff files found. Run `python bot.py research` first.")
            return
        build_existing(
            db=args.db,
            period=args.period,
            interval=args.interval,
            start=args.start,
            end=args.end,
            max_trials=args.max_trials,
            offline=args.offline,
            export=args.export,
            symbols=args.symbols,
            assets_per_strategy=args.assets_per_strategy,
            use_templates=args.use_templates,
        )
    elif args.command == "select":
        best = pick_best(args.db, limit=args.limit, min_trades=args.min_trades)
        if best.empty:
            from store import runs_dataframe

            runs = runs_dataframe(args.db)
            if runs.empty:
                print("[select] No runs found. Run `python bot.py cycle` first.")
            else:
                print("[select] No runs pass the risk/robustness gates.")
        else:
            print(best[printable_columns(best)].to_string(index=False))
    elif args.command == "doctor":
        from doctor import print_doctor

        print_doctor(online=args.online)
    elif args.command == "gates":
        import gate_telemetry

        print(gate_telemetry.format_summary(args.db))
    elif args.command == "wake":
        _wake(db=args.db)
    elif args.command == "terminate":
        _terminate(db=args.db, wait=args.wait, timeout=args.timeout)


def _wake(db: str = "results.db") -> None:
    """Signal a sleeping loop to end its inter-cycle wait and start the next cycle now."""
    from store import active_runtime_processes, request_skip_wait

    request_skip_wait(db, detail="wake command issued from CLI")
    active = active_runtime_processes(db)
    if not active:
        print("[wake] Skip-wait flag set, but no active backend process was detected.")
        print("[wake] A loop started later will skip its first inter-cycle wait unless it clears the flag at startup.")
        return
    waiting = [proc for proc in active if proc.get("stage") == "waiting"]
    print("[wake] Skip-wait requested. The loop will cut its inter-cycle wait short and start the next cycle immediately.")
    for proc in active:
        print(f"  PID {proc['pid']} · bot.py {proc['command']} · stage={proc['stage']}")
    if not waiting:
        print("[wake] No lane is currently 'waiting' — the signal will be consumed at the next inter-cycle wait.")


def _terminate(db: str = "results.db", wait: bool = False, timeout: float = 0.0) -> None:
    """Signal the running backend to finish the current cycle, then deactivate."""
    import time

    from store import active_runtime_processes, get_termination, request_termination

    active = active_runtime_processes(db)
    if not active:
        print("[terminate] No active backend process found.")
        print("[terminate] Nothing to terminate. Start one with `python bot.py loop ...` first.")
        return

    print(f"[terminate] Found {len(active)} active backend process(es):")
    for proc in active:
        print(f"  PID {proc['pid']} · bot.py {proc['command']} · stage={proc['stage']} · {proc['hostname'] or 'local'}")

    request_termination(db, detail="terminate command issued from CLI")
    print(
        "[terminate] Termination requested. The backend will FINISH the current full cycle, "
        "store every result in the spreadsheet, then deactivate."
    )
    print("[terminate] Watch the dashboard's shutdown banner for live progress.")

    if not wait:
        print("[terminate] Re-run with --wait to block until the backend confirms it has deactivated.")
        return

    print("[terminate] Waiting for the backend to deactivate (Ctrl-C to stop waiting)...")
    started = time.monotonic()
    last_state = ""
    try:
        while True:
            term = get_termination(db)
            state = term.get("state", "")
            if state != last_state:
                detail = term.get("detail", "")
                print(f"[terminate] state={state}" + (f" · {detail}" if detail else ""))
                last_state = state
            if state == "completed":
                print("[terminate] Backend deactivated. Done.")
                return
            if not active_runtime_processes(db):
                print("[terminate] Backend process has exited.")
                return
            if timeout and (time.monotonic() - started) >= timeout:
                print(f"[terminate] Timed out after {timeout:.0f}s; backend is still draining (state={state}).")
                return
            time.sleep(3.0)
    except KeyboardInterrupt:
        print("\n[terminate] Stopped waiting; the backend continues draining in the background.")


if __name__ == "__main__":
    main()
