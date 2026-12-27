"""Autonomous source-workflow orchestration."""
from pathlib import Path

import pandas as pd

import data
import codegen_builder
import parallel
import run_loop
from market_universe import classify_symbol
from source_scanner import SourceDoc
from store import runs_dataframe, table_dataframe
from tests._strategies import synthetic_ohlcv


def test_cli_defaults_to_audited_template_builder():
    from bot import make_parser

    parser = make_parser()
    assert parser.parse_args(["learn"]).use_templates is True
    assert parser.parse_args(["learn", "--use-codegen"]).use_templates is False
    assert parser.parse_args(["learn"]).assets_per_strategy == 0
    assert parser.parse_args(["learn"]).model == "gemini-3.8-flash"
    assert parser.parse_args(["loop"]).model == "gemini-3.8-flash"


def _doc(n: int) -> SourceDoc:
    return SourceDoc(
        url=f"https://example.com/strategy-{n}",
        title=f"Strategy article {n}",
        source="test",
        fetched_at="2026-01-01T00:00:00+00:00",
        text="A trend following strategy with moving averages and risk controls.",
    )


def test_learn_cycle_processes_source_docs_as_isolated_workflows(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(parallel, "PARALLEL_OK", False)
    monkeypatch.setattr(run_loop, "scan", lambda **_kwargs: [_doc(1), _doc(2)])

    db = str(tmp_path / "results.db")
    export = str(tmp_path / "results.xlsx")
    run_loop.learn_cycle(
        db=db,
        symbols=["SPY", "QQQ"],
        max_trials=1,
        assets_per_strategy=1,
        max_docs=2,
        offline=True,
        use_gemini=False,
        use_templates=True,
        export=export,
    )

    runs = runs_dataframe(db)
    sources = table_dataframe(db, "source_docs")
    assert len(runs) == 2
    # Research symbols do not select test assets; the declared ETF class maps
    # both deliberately capped workflows to the operator batch's first ETF.
    assert set(runs["symbol"]) == {"SPY"}
    assert set(runs["asset_class"]) == {"etf"}
    assert set(sources["status"]) == {"built"}
    assert Path(export).exists()


def test_learn_cycle_skips_previously_processed_source(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc = _doc(1)
    processed = run_loop._doc_key(doc)
    run_loop.PROCESSED_DOCS.parent.mkdir(exist_ok=True)
    run_loop.PROCESSED_DOCS.write_text(
        f'{{"{processed}": {{"status": "error", "source_url": "{doc.url}"}}}}',
        encoding="utf-8",
    )
    monkeypatch.setattr(run_loop, "scan", lambda **_kwargs: [doc])

    db = str(tmp_path / "results.db")
    export = str(tmp_path / "results.xlsx")
    run_loop.learn_cycle(
        db=db,
        symbols=["SPY"],
        max_trials=1,
        assets_per_strategy=1,
        max_docs=1,
        offline=True,
        use_gemini=False,
        use_templates=True,
        export=export,
    )

    assert runs_dataframe(db).empty
    assert Path(export).exists()


def test_built_source_is_done_after_one_successful_attempt():
    assert run_loop._processed_entry_done({"status": "built", "attempts": 1})


def test_source_workflow_with_zero_asset_runs_is_failure(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(run_loop, "build_existing", lambda **_kwargs: [])
    doc = _doc(1)

    outcome = run_loop._source_workflow({
        "idx": 0,
        "doc": doc,
        "attempt": 1,
        "db": str(tmp_path / "results.db"),
        "symbols": ["SPY"],
        "use_gemini": False,
        "use_templates": True,
    })

    assert outcome["ok"] is False
    assert "0 successful asset run" in outcome["error"]


def test_source_workflow_returns_the_canonical_handoff_strategy_id(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    captured = {}

    def fake_build(**kwargs):
        built_spec = run_loop.read_handoff(kwargs["handoff_paths"][0])
        captured["id"] = built_spec["id"]
        return [{"strategy_id": built_spec["id"], "passed_alpha_gate": False, "beats_market": False}]

    monkeypatch.setattr(run_loop, "build_existing", fake_build)
    outcome = run_loop._source_workflow({
        "idx": 0,
        "doc": _doc(1),
        "attempt": 1,
        "db": str(tmp_path / "results.db"),
        "symbols": ["SPY"],
        "use_gemini": False,
        "use_templates": True,
    })

    assert outcome["ok"] is True
    assert outcome["strategy_id"] == captured["id"]


def test_codegen_build_attaches_benchmark_and_daily_interval(tmp_path, monkeypatch):
    spec = run_loop.propose_strategy("trend following momentum", use_gemini=False)
    benchmark = synthetic_ohlcv(n=400)
    captured = {}

    monkeypatch.setattr(run_loop, "read_handoff", lambda _path: spec)
    monkeypatch.setattr(
        run_loop,
        "get_market_data",
        lambda symbol, **_kwargs: (synthetic_ohlcv(n=400), classify_symbol(symbol)),
    )
    monkeypatch.setattr(run_loop, "get_sp500_benchmark", lambda *_args, **_kwargs: benchmark)

    def fake_baton(jobs, _spec, **_kwargs):
        captured["jobs"] = jobs
        return []

    monkeypatch.setattr(codegen_builder, "evaluate_baton", fake_baton)
    run_loop.build_existing(
        db=str(tmp_path / "results.db"),
        handoff_paths=[tmp_path / "handoff.json"],
        symbols=["SPY"],
        assets_per_strategy=1,
        interval="1h",
        offline=True,
        use_templates=False,
        check_builder=False,
        export=None,
    )

    assert captured["jobs"][0]["benchmark_df"] is benchmark
    # interval="1h" is ignored: every backtest runs on daily candles.
    assert captured["jobs"][0]["spec"]["timeframe"] == "1d"


def test_failed_source_gets_one_retry_then_moves_on(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc = _doc(1)
    monkeypatch.setattr(run_loop, "scan", lambda **_kwargs: [doc])

    def failed_workflow(job):
        return {
            "ok": False,
            "attempt": job["attempt"],
            "doc_key": run_loop._doc_key(job["doc"]),
            "source_url": job["doc"].url,
            "source_title": job["doc"].title,
            "error": "boom",
        }

    monkeypatch.setattr(run_loop, "_source_workflow", failed_workflow)
    db = str(tmp_path / "results.db")
    export = str(tmp_path / "results.xlsx")
    kwargs = dict(
        db=db,
        symbols=["SPY"],
        max_trials=1,
        assets_per_strategy=1,
        max_docs=1,
        offline=True,
        use_gemini=False,
        use_templates=True,
        export=export,
    )

    run_loop.learn_cycle(**kwargs)
    processed = run_loop._load_processed_docs()
    entry = processed[run_loop._doc_key(doc)]
    assert entry["status"] == "retry_pending"
    assert entry["attempts"] == 1

    run_loop.learn_cycle(**kwargs)
    processed = run_loop._load_processed_docs()
    entry = processed[run_loop._doc_key(doc)]
    assert entry["status"] == "error"
    assert entry["attempts"] == 2

    run_loop.learn_cycle(**kwargs)
    processed = run_loop._load_processed_docs()
    assert processed[run_loop._doc_key(doc)]["attempts"] == 2


def test_daily_quota_defers_without_consuming_retry(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    doc = _doc(1)
    monkeypatch.setattr(run_loop, "scan", lambda **_kwargs: [doc])

    def quota_deferred(job):
        return {
            "ok": False,
            "deferred": True,
            "attempt": job["attempt"],
            "doc_key": run_loop._doc_key(job["doc"]),
            "source_url": job["doc"].url,
            "source_title": job["doc"].title,
            "error": "Gemini daily request budget reached",
        }

    monkeypatch.setattr(run_loop, "_source_workflow", quota_deferred)
    db = str(tmp_path / "results.db")
    export = str(tmp_path / "results.xlsx")
    run_loop.learn_cycle(
        db=db,
        symbols=["SPY"],
        max_trials=1,
        assets_per_strategy=1,
        max_docs=1,
        offline=True,
        use_gemini=False,
        use_templates=True,
        export=export,
    )

    entry = run_loop._load_processed_docs()[run_loop._doc_key(doc)]
    assert entry["status"] == "deferred"
    assert entry["attempts"] == 0


def test_market_cache_write_is_atomic(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    df = pd.DataFrame({"Open": [1.0], "High": [1.0], "Low": [1.0], "Close": [1.0], "Volume": [1.0]})
    path = data.CACHE_DIR / "sample.csv"

    data._atomic_to_csv(df, path)

    assert path.exists()
    assert not list(data.CACHE_DIR.glob("*.tmp"))
