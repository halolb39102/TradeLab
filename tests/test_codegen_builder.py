"""
The optional codegen builder (LLM writes Strategy_impl -> sandbox -> OOS gate),
driven by an injected `transport=` (a fake LLM) so it runs offline. Also asserts
it refuses to run with no key and no transport.
"""
import pytest
from pathlib import Path
import json
import pandas as pd

import codegen_builder
from store import table_dataframe
from tests._strategies import VALID_SMA, synthetic_ohlcv

SPEC = {
    "name": "Codegen SMA", "family": "trend", "universe": ["SPY"], "timeframe": "1d",
}
_REAL_GLOBAL_LOCKBOX_BATCH = codegen_builder._global_lockbox_batch


def test_warmup_extended_slice_prepends_capped_prior_bars():
    idx = pd.date_range("2020-01-01", periods=800, freq="D")
    frame = pd.DataFrame({"Close": range(800)}, index=idx)
    prior, window = frame.iloc[:700], frame.iloc[700:]
    slice_df, warmup = codegen_builder._warmup_extended_slice(prior, window)
    # Warmup is capped at _CONFIRM_WARMUP_BARS and taken from the tail of prior.
    assert warmup == codegen_builder._CONFIRM_WARMUP_BARS
    assert len(slice_df) == warmup + len(window)
    # The measured window is preserved verbatim as the tail of the slice, and the
    # prepended bars are exactly the ones immediately preceding it (continuous).
    assert slice_df.iloc[warmup:].equals(window)
    assert slice_df.index[warmup - 1] == prior.index[-1]


def test_warmup_extended_slice_handles_short_or_empty_prior():
    idx = pd.date_range("2020-01-01", periods=140, freq="D")
    frame = pd.DataFrame({"Close": range(140)}, index=idx)
    window = frame.iloc[100:]
    slice_df, warmup = codegen_builder._warmup_extended_slice(frame.iloc[:100], window)
    assert warmup == 100 and slice_df.iloc[warmup:].equals(window)
    empty = frame.iloc[:0]
    slice_df, warmup = codegen_builder._warmup_extended_slice(empty, window)
    assert warmup == 0 and slice_df.equals(window)


def test_beats_market_risk_adjusted_unblocks_bull_market(monkeypatch):
    monkeypatch.delenv("BEATS_MARKET_LEGACY", raising=False)
    # Lower raw return than a bull benchmark, but higher Sharpe -> beats it.
    assert codegen_builder._beats_market(15.0, 30.0, 0.9, 0.6)
    # Lower return AND lower Sharpe -> does not beat.
    assert not codegen_builder._beats_market(15.0, 30.0, 0.5, 0.6)
    # Higher raw return -> beats regardless of Sharpe.
    assert codegen_builder._beats_market(35.0, 30.0, 0.2, 0.9)
    # Benchmark Sharpe unavailable (0.0): risk-adjusted path disabled -> raw only.
    assert not codegen_builder._beats_market(15.0, 30.0, 0.9, 0.0)


def test_beats_market_legacy_flag_restores_raw_only(monkeypatch):
    monkeypatch.setenv("BEATS_MARKET_LEGACY", "1")
    assert not codegen_builder._beats_market(15.0, 30.0, 0.9, 0.6)  # Sharpe ignored
    assert codegen_builder._beats_market(35.0, 30.0, 0.1, 0.9)


def test_oos_fitness_ranks_floor_clearing_above_trade_starved():
    # The Builder-3 head-to-head picker must NOT prefer a 4-trade Sharpe-0.8
    # candidate (unshippable at the >=30 gate) over a 44-trade Sharpe-0.34 one
    # that can actually pass. This is the core of the observed trade<->Sharpe
    # bifurcation.
    starved = {"oos_sharpe": 0.80, "oos_m": {
        "return_pct": 6.0, "win_rate_pct": 55.0, "expectancy_pct": 0.5, "num_trades": 4}}
    viable = {"oos_sharpe": 0.34, "oos_m": {
        "return_pct": 20.0, "win_rate_pct": 52.0, "expectancy_pct": 0.4, "num_trades": 44}}
    assert codegen_builder._oos_fitness(viable) > codegen_builder._oos_fitness(starved)


def _fake_llm(model, system, prompt):
    """Every call returns the same valid Strategy_impl code block."""
    return VALID_SMA


def _mock_candidate(assets, *, is_sharpe=1.2, oos_sharpe=1.0, beats_market=True, market_sharpe=None):
    # Default market_sharpe is consistent with the beats_market flag (below the
    # strategy's OOS Sharpe when it "beats" the market, comfortably above it --
    # outside the near-miss rescue corridor -- when it does not), so tests that
    # don't care about the Sharpe-vs-benchmark gap keep their existing behavior.
    if market_sharpe is None:
        market_sharpe = oos_sharpe - 0.2 if beats_market else oos_sharpe + 1.0

    def metrics(sharpe, return_pct, trades):
        return {
            "return_pct": return_pct, "cagr_pct": 0.0, "sharpe": sharpe,
            "sortino": sharpe, "max_drawdown_pct": -8.0, "win_rate_pct": 58.0,
            "num_trades": trades, "profit_factor": 0.0, "avg_win_pct": 0.0,
            "avg_loss_pct": 0.0, "expectancy_pct": 0.5, "ending_equity": 0.0,
            "market_return_pct": 5.0, "market_sharpe": market_sharpe,
            "beats_market": beats_market,
            # A realistic finalist exits in both regimes; the final gate's risk
            # filters require it before the holdout is touched.
            "bull_trades": trades // 2, "bear_trades": trades - trades // 2,
        }
    is_m = metrics(is_sharpe, 10.0, 20)
    oos_m = metrics(oos_sharpe, 9.0 if beats_market else 2.0, 30)
    return {
        "error": None,
        "is": codegen_builder._to_sandbox_metrics(is_m),
        "oos": codegen_builder._to_sandbox_metrics(oos_m),
        "is_m": is_m, "oos_m": oos_m,
        "is_sharpe": is_sharpe, "oos_sharpe": oos_sharpe,
        "oos_trades": 30,
        "per_asset": [
            {
                "spec": asset["spec"], "is_m": dict(is_m), "oos_m": dict(oos_m),
                "optimized_params": {"n1": 10, "n2": 30},
            }
            for asset in assets
        ],
    }


@pytest.fixture(autouse=True)
def _successful_global_lockbox(monkeypatch):
    """Existing finalist tests model a successful final confirmation by default."""
    monkeypatch.setattr(
        codegen_builder,
        "_global_lockbox_batch",
        lambda _code, assets, *_args, **_kwargs: {
            asset["spec"]["universe"][0]: _mock_candidate([asset])["oos_m"]
            for asset in assets
        },
    )


def test_semantic_code_key_ignores_formatting_but_not_logic():
    formatted = "\n# harmless comment\n" + VALID_SMA.replace("class Strategy_impl", "class  Strategy_impl")
    changed = VALID_SMA.replace("n1 = 10", "n1 = 11")
    assert codegen_builder._semantic_code_key(VALID_SMA, False) == (
        codegen_builder._semantic_code_key(formatted, False)
    )
    assert codegen_builder._semantic_code_key(VALID_SMA, False) != (
        codegen_builder._semantic_code_key(changed, False)
    )
    assert codegen_builder._semantic_code_key(VALID_SMA, False) != (
        codegen_builder._semantic_code_key(VALID_SMA, True)
    )


def test_commission_for_asset_class_maps_equities_crypto_and_default():
    # Equities/ETFs: modern zero-commission-broker-appropriate rate.
    for label in ("stock", "stocks", "equity", "equities", "etf", "etfs", "ETF", " Stock "):
        assert codegen_builder.commission_for_asset_class(label) == codegen_builder.COMMISSION_EQUITY

    # Crypto and anything unrecognized/missing stay at the conservative default.
    for label in ("crypto", "future", "forex", "unknown", "", None):
        assert codegen_builder.commission_for_asset_class(label) == codegen_builder.COMMISSION_DEFAULT

    assert codegen_builder.COMMISSION_EQUITY < codegen_builder.COMMISSION_CRYPTO
    assert codegen_builder.COMMISSION_CRYPTO == codegen_builder.COMMISSION_DEFAULT


def test_backtest_is_oos_uses_same_commission_for_is_and_oos(monkeypatch, tmp_path):
    seen_commissions = []

    def fake_run_strategy(code, path, **kwargs):
        seen_commissions.append(kwargs.get("commission"))
        return {
            "return_pct": 1.0, "sharpe": 0.5, "sortino": 0.5, "max_dd_pct": -2.0,
            "win_rate_pct": 55.0, "num_trades": 10, "expectancy_pct": 0.2,
            "optimized_params": {},
        }

    monkeypatch.setattr(codegen_builder, "run_strategy", fake_run_strategy)
    cand = codegen_builder._backtest_is_oos(
        "code", "is-path", "oos-path", timeout=5,
        commission=codegen_builder.COMMISSION_EQUITY,
    )
    assert cand["error"] is None
    assert cand["commission"] == codegen_builder.COMMISSION_EQUITY
    # Both the IS and OOS sandbox calls for one asset must share the same rate.
    assert seen_commissions == [codegen_builder.COMMISSION_EQUITY, codegen_builder.COMMISSION_EQUITY]


def test_backtest_is_oos_defaults_commission_when_not_specified(monkeypatch):
    seen_commissions = []
    monkeypatch.setattr(
        codegen_builder,
        "run_strategy",
        lambda code, path, **kwargs: seen_commissions.append(kwargs.get("commission")) or {
            "return_pct": 0.0, "sharpe": 0.0, "sortino": 0.0, "max_dd_pct": 0.0,
            "win_rate_pct": 0.0, "num_trades": 0, "expectancy_pct": 0.0,
            "optimized_params": {},
        },
    )
    cand = codegen_builder._backtest_is_oos("code", "is-path", "oos-path", timeout=5)
    assert cand["commission"] == codegen_builder.COMMISSION_DEFAULT
    assert seen_commissions == [codegen_builder.COMMISSION_DEFAULT, codegen_builder.COMMISSION_DEFAULT]


def test_unchanged_builder_code_reuses_full_batch_result(monkeypatch):
    assets = [{"spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}}]
    manifest = codegen_builder._asset_batch_manifest(assets)
    candidate = _mock_candidate(assets)
    cache = {codegen_builder._semantic_code_key(VALID_SMA, False): candidate}
    monkeypatch.setattr(
        codegen_builder.reflect,
        "revise",
        lambda *_args, **_kwargs: {
            "hypothesis": "comment only",
            "code": "# formatting only\n" + VALID_SMA,
            "edits": [],
        },
    )
    monkeypatch.setattr(
        codegen_builder,
        "_timed_backtest_batch",
        lambda *_args, **_kwargs: pytest.fail("unchanged executable code must not rerun the batch"),
    )
    records = []
    result = codegen_builder._single_builder_pass(
        spec=SPEC,
        role="debugger",
        label="Builder 2",
        best=candidate,
        best_code=VALID_SMA,
        active_code=VALID_SMA,
        active_error=None,
        assets=assets,
        trial_records=records,
        history=[],
        timeout=1,
        guard=codegen_builder.WorkflowCircuitBreaker("A"),
        transport=lambda *_args: VALID_SMA,
        workflow_id="A",
        batch_manifest=manifest,
        evaluation_cache=cache,
    )
    assert result[0] is candidate
    assert len(records) == 1
    assert records[0]["test_reused"] is True


def test_batch_result_records_commission_per_asset(monkeypatch):
    assets = [
        {"spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}},
        {"spec": {**SPEC, "universe": ["BTC/USDT"], "asset_class": "crypto"}},
    ]
    aggregate = _mock_candidate(assets)
    # One row already carries a commission (as a real _backtest_is_oos result
    # would); the other omits it, exercising the asset-class-derived fallback.
    aggregate["per_asset"][0]["commission"] = codegen_builder.COMMISSION_EQUITY

    result = codegen_builder._batch_result(
        SPEC, aggregate, {}, [{"iteration": 0}], "", 4, True,
    )
    by_symbol = {row["symbol"]: row["commission"] for row in result["asset_results"]}
    assert by_symbol == {
        "SPY": codegen_builder.COMMISSION_EQUITY,
        "BTC/USDT": codegen_builder.COMMISSION_CRYPTO,
    }
    assert result["params"]["commission_by_asset"] == by_symbol


def test_broken_code_preflight_does_not_queue_the_whole_batch(monkeypatch):
    assets = [
        {
            "spec": {**SPEC, "universe": [f"S{i}"], "asset_class": "stock"},
            "is_path": f"S{i}-is",
            "oos_path": f"S{i}-oos",
        }
        for i in range(50)
    ]
    calls = []
    monkeypatch.setattr(codegen_builder, "_backtest_pool_size", lambda _count: 2)
    monkeypatch.setattr(
        codegen_builder,
        "_backtest_is_oos",
        lambda _code, is_path, *_args, **_kwargs: calls.append(is_path) or {"error": "syntax"},
    )
    result = codegen_builder._backtest_batch("broken", assets, timeout=1)
    assert result["error"]
    assert 1 <= len(calls) <= 2
    assert set(calls).issubset({"S0-is", "S1-is"})


def test_baton_rejects_asset_class_mismatch_before_calling_gemini():
    jobs = [{
        "df": synthetic_ohlcv(n=700),
        "spec": {**SPEC, "universe": ["AAPL"], "asset_class": "stock"},
    }]
    with pytest.raises(ValueError, match="does not match local batch class"):
        codegen_builder.evaluate_baton(
            jobs,
            {**SPEC, "asset_class": "etf"},
            transport=lambda *_args: pytest.fail("Gemini must not run for a mismatched batch"),
        )


def test_healthy_code_is_locally_tested_on_every_batch_asset(monkeypatch):
    assets = [
        {
            "spec": {**SPEC, "universe": [symbol], "asset_class": "etf"},
            "is_path": f"{symbol}-is",
            "oos_path": f"{symbol}-oos",
        }
        for symbol in ("SPY", "QQQ", "IWM", "DIA")
    ]
    calls = []
    base = _mock_candidate(assets[:1])

    def successful_backtest(_code, is_path, *_args, **_kwargs):
        calls.append(is_path.removesuffix("-is"))
        return {key: deepcopy(base[key]) for key in ("is", "oos", "is_m", "oos_m")}

    from copy import deepcopy

    monkeypatch.setattr(codegen_builder, "_backtest_pool_size", lambda _count: 2)
    monkeypatch.setattr(codegen_builder, "_backtest_is_oos", successful_backtest)
    result = codegen_builder._backtest_batch(VALID_SMA, assets, timeout=1)
    assert result["error"] is None
    assert set(calls) == {"SPY", "QQQ", "IWM", "DIA"}
    assert [row["spec"]["universe"][0] for row in result["per_asset"]] == [
        "SPY", "QQQ", "IWM", "DIA",
    ]


def test_injected_transport_does_not_record_production_strategy_time(monkeypatch):
    observations = []
    monkeypatch.setattr(
        codegen_builder,
        "_log_runtime_stage",
        lambda stage, seconds, workflow_id="": observations.append((stage, workflow_id)),
    )

    @codegen_builder._time_strategy
    def measured(*, transport=None, workflow_id="A"):
        return [{"ok": True}]

    measured(transport=lambda *_args: VALID_SMA, workflow_id="A")
    assert observations == []

    measured(transport=None, workflow_id="B")
    assert observations == [(codegen_builder.STRATEGY_TOTAL_STAGE, "B")]


def test_codegen_builder_returns_main_result_shape():
    df = synthetic_ohlcv(n=700)
    result = codegen_builder.evaluate(df, SPEC, max_trials=2, transport=_fake_llm)
    assert result["template"] == "codegen"
    assert result["decision"] in {"keep", "discard"}
    for k in ("is_sharpe", "oos_sharpe", "oos_trades", "oos_max_drawdown_pct",
              "degradation", "passes_filters", "score", "trial_records", "code_path"):
        assert k in result
    # The initial codegen + reflects are all logged as trial records.
    assert len(result["trial_records"]) >= 1
    # Code is archived only when it clears the Alpha Gate and beats the S&P 500;
    # otherwise code_path is empty (the run still records its metrics).
    assert result["code_path"] == "" or result["code_path"].endswith(".py")
    if result["code_path"]:
        assert Path(result["code_path"]).exists()
    # Per-iteration code is no longer persisted to disk.
    assert result["trial_records"][0]["code_path"] == ""


def test_evaluate_records_commission_for_asset_class_in_params():
    df = synthetic_ohlcv(n=700)

    etf_result = codegen_builder.evaluate(
        df, {**SPEC, "asset_class": "etf"}, max_trials=1, transport=_fake_llm,
    )
    assert etf_result["params"]["commission"] == codegen_builder.COMMISSION_EQUITY

    crypto_result = codegen_builder.evaluate(
        df, {**SPEC, "asset_class": "crypto"}, max_trials=1, transport=_fake_llm,
    )
    assert crypto_result["params"]["commission"] == codegen_builder.COMMISSION_CRYPTO

    # No declared asset_class: falls back to the conservative default, not 0.
    default_result = codegen_builder.evaluate(df, SPEC, max_trials=1, transport=_fake_llm)
    assert default_result["params"]["commission"] == codegen_builder.COMMISSION_DEFAULT


def test_live_equity_preview_uses_real_median_asset_and_normalizes_return():
    candidate = {
        "per_asset": [
            {
                "spec": {"universe": [symbol]},
                "oos_m": {
                    "return_pct": result,
                    "equity_points": [
                        {"ts": "start", "equity": 100_000},
                        {"ts": "end", "equity": 100_000 * (1 + result / 100)},
                    ],
                },
            }
            for symbol, result in (("LOW", -4.0), ("MID", 6.0), ("HIGH", 20.0))
        ]
    }

    preview = codegen_builder._live_equity_preview(candidate)

    assert preview["symbol"] == "MID"
    assert preview["points"][0]["returnPct"] == 0.0
    assert preview["points"][-1]["returnPct"] == pytest.approx(6.0)


def test_live_evidence_publishes_one_real_snapshot_for_monitored_runtime(monkeypatch, tmp_path):
    db = tmp_path / "live.db"
    monkeypatch.setenv("TRADINGBOT_RUNTIME_ID", "root-test")
    monkeypatch.setenv("TELEMETRY_DB", str(db))
    monkeypatch.setenv("DASHBOARD_EXPOSE_GENERATED_CODE", "1")
    metrics = {
        "return_pct": 4.0, "sharpe": 1.1, "max_drawdown_pct": -3.0,
        "win_rate_pct": 55.0, "num_trades": 20, "expectancy_pct": 0.4,
        "equity_points": [{"ts": "a", "equity": 100_000}, {"ts": "b", "equity": 104_000}],
    }
    candidate = {"is_m": metrics, "oos_m": metrics}
    records = [{
        "iteration": 0, "cycle_number": 1, "builder_role": "architect",
        "hypothesis": "baseline", "accepted": True, "oos_return_pct": 4.0,
    }]

    codegen_builder._publish_live_evidence(
        "A", {**SPEC, "id": "live-1"}, "class Strategy_impl: pass",
        candidate, records, stage="builder_complete",
    )

    row = table_dataframe(db, "workflow_live_snapshots").iloc[0]
    payload = json.loads(row["payload_json"])
    assert row["process_id"] == "root-test"
    assert payload["codeHash"]
    assert payload["latestCode"] == "class Strategy_impl: pass"
    assert payload["metrics"]["oos"]["return_pct"] == 4.0
    assert payload["equity"]["points"][-1]["returnPct"] == pytest.approx(4.0)


def test_single_evaluate_freezes_is_params_for_oos_holdout_and_lockbox(monkeypatch):
    seen: list[tuple[str, dict]] = []

    def fake_run_strategy(_code, data_path, **kwargs):
        split = next(
            (name for name in ("global_lockbox", "holdout", "oos", "is") if name in str(data_path)),
            "unknown",
        )
        seen.append((split, dict(kwargs.get("params") or {})))
        return {
            "return_pct": 8.0,
            "sharpe": 1.3,
            "sortino": 1.4,
            "max_dd_pct": -6.0,
            "win_rate_pct": 57.0,
            "num_trades": 40,
            "expectancy_pct": 0.6,
            "optimized_params": {"n1": 12, "n2": 30} if split == "is" else {},
        }

    monkeypatch.setattr(codegen_builder, "run_strategy", fake_run_strategy)
    monkeypatch.setattr(codegen_builder, "_archive_code", lambda *_args, **_kwargs: "")

    result = codegen_builder.evaluate(
        synthetic_ohlcv(n=900), SPEC, max_trials=0, transport=_fake_llm,
    )

    frozen = {"n1": 12, "n2": 30}
    assert result["decision"] == "keep"
    assert [(split, params) for split, params in seen if split != "is"] == [
        ("oos", frozen),
        ("holdout", frozen),
        ("global_lockbox", frozen),
    ]


def test_archive_code_only_stores_qualifying_best(monkeypatch, tmp_path):
    monkeypatch.setattr(codegen_builder, "STRATEGY_ARCHIVE", tmp_path)
    spec = {"id": "abc123", "name": "x", "family": "trend"}
    best = tmp_path / "abc123" / "best_strategy.py"

    # Fails the Alpha Gate (Sharpe < 0.5) and does not beat the market: not stored.
    losing = {"return_pct": 1.0, "sharpe": 0.2, "beats_market": False}
    assert codegen_builder._archive_code(spec, "code-losing", losing) == ""
    assert not best.exists()

    # Clears the Alpha Gate and beats the market: stored.
    winner = {"return_pct": 5.0, "sharpe": 0.9, "num_trades": 30, "beats_market": True}
    path = codegen_builder._archive_code(spec, "code-v1", winner)
    assert Path(path).read_text() == "code-v1"
    assert Path(path) != best
    assert best.read_text() == "code-v1"

    # A weaker-but-qualifying version must not clobber the stored better one.
    weaker = {"return_pct": 2.0, "sharpe": 0.6, "num_trades": 30, "beats_market": True}
    weaker_path = codegen_builder._archive_code(spec, "code-weaker", weaker)
    assert best.read_text() == "code-v1"
    assert Path(weaker_path).read_text() == "code-weaker"
    assert Path(weaker_path) != best

    # A strictly better version overwrites the old code.
    better = {"return_pct": 9.0, "sharpe": 1.5, "num_trades": 30, "beats_market": True}
    better_path = codegen_builder._archive_code(spec, "code-v2", better)
    assert Path(better_path).read_text() == "code-v2"
    assert best.read_text() == "code-v2"
    # Updating the mutable best pointer never changes an older run's source.
    assert Path(path).read_text() == "code-v1"

    # Beating the S&P 500 alone does not qualify.
    monkeypatch.setattr(codegen_builder, "STRATEGY_ARCHIVE", tmp_path / "other")
    market_beater = {"return_pct": 0.3, "sharpe": 0.1, "beats_market": True}
    assert codegen_builder._archive_code(
        {"id": "z", "name": "z", "family": "t"}, "mb", market_beater
    ) == ""

    # An untrusted/persisted handoff ID cannot escape the configured archive.
    monkeypatch.setattr(codegen_builder, "STRATEGY_ARCHIVE", tmp_path / "safe")
    safe_path = Path(codegen_builder._archive_code(
        {"id": "../../escape", "name": "x"}, "safe-code", winner
    )).resolve()
    assert (tmp_path / "safe").resolve() in safe_path.parents


def test_sp500_return_matches_exact_split_window():
    window = synthetic_ohlcv(n=10)
    benchmark = pd.DataFrame(
        {"Close": [100.0 + i for i in range(10)]},
        index=window.index,
    )
    expected = (109.0 / 100.0 - 1.0) * 100.0
    assert codegen_builder._market_return_for_window(benchmark, window) == pytest.approx(expected)


def test_spy_equity_curve_uses_exact_window_and_normalizes_to_starting_equity():
    window = synthetic_ohlcv(n=10)
    benchmark = pd.DataFrame(
        {"Close": [100.0 + i for i in range(10)]},
        index=window.index,
    )
    curve = codegen_builder._market_equity_curve_for_window(benchmark, window)
    assert len(curve) == len(window)
    assert curve[0]["equity"] == pytest.approx(100_000.0)
    assert curve[-1]["equity"] == pytest.approx(109_000.0)
    assert curve[0]["ts"] != curve[-1]["ts"]


def test_market_sharpe_for_window_flat_benchmark_is_zero():
    window = synthetic_ohlcv(n=30)
    benchmark = pd.DataFrame({"Close": [100.0] * 30}, index=window.index)
    assert codegen_builder._market_sharpe_for_window(benchmark, window) == 0.0


def test_market_sharpe_for_window_rising_benchmark_is_positive():
    window = synthetic_ohlcv(n=30)
    benchmark = pd.DataFrame(
        {"Close": [100.0 + i * 0.5 for i in range(30)]},
        index=window.index,
    )
    assert codegen_builder._market_sharpe_for_window(benchmark, window) > 0.0


def test_market_sharpe_for_window_none_or_empty_benchmark_is_zero():
    window = synthetic_ohlcv(n=30)
    assert codegen_builder._market_sharpe_for_window(None, window) == 0.0
    assert codegen_builder._market_sharpe_for_window(pd.DataFrame(), window) == 0.0


def test_aggregate_metrics_beats_market_is_return_or_risk_adjusted(monkeypatch):
    # Track D: "beats market" is now return-OR-risk-adjusted so a lower-exposure,
    # lower-vol long-only strategy isn't auto-failed against a raging bull it
    # can't out-return outright.
    monkeypatch.delenv("BEATS_MARKET_LEGACY", raising=False)

    def _row(*, return_pct, market_return_pct, sharpe, market_sharpe):
        return {
            "return_pct": return_pct, "market_return_pct": market_return_pct,
            "sharpe": sharpe, "market_sharpe": market_sharpe,
            "num_trades": 30, "max_drawdown_pct": -5.0, "win_rate_pct": 55.0,
            "expectancy_pct": 0.3, "cagr_pct": 0.0, "sortino": 0.0,
        }

    # Below-market return but above-market Sharpe -> beats on RISK-ADJUSTED terms.
    agg = codegen_builder._aggregate_metrics([_row(
        return_pct=2.0, market_return_pct=10.0, sharpe=1.5, market_sharpe=0.5)])
    assert agg["return_pct"] < agg["market_return_pct"]
    assert agg["beats_market"] is True

    # Above-market return but below-market Sharpe -> beats on RAW return.
    agg = codegen_builder._aggregate_metrics([_row(
        return_pct=20.0, market_return_pct=10.0, sharpe=0.3, market_sharpe=1.0)])
    assert agg["beats_market"] is True

    # Below on BOTH return and Sharpe -> does not beat.
    agg = codegen_builder._aggregate_metrics([_row(
        return_pct=2.0, market_return_pct=10.0, sharpe=0.3, market_sharpe=1.0)])
    assert agg["beats_market"] is False

    # Above Sharpe but benchmark Sharpe unavailable (0.0) -> raw-return only.
    agg = codegen_builder._aggregate_metrics([_row(
        return_pct=2.0, market_return_pct=10.0, sharpe=1.5, market_sharpe=0.0)])
    assert agg["beats_market"] is False


def test_codegen_requires_a_key_without_transport(monkeypatch):
    monkeypatch.setattr("llm.available", lambda *_args, **_kwargs: False)
    df = synthetic_ohlcv(n=700)
    with pytest.raises(RuntimeError, match="GEMINI_BUILDER_AGENT_API_KEY1|template"):
        codegen_builder.evaluate(df, SPEC, max_trials=1)  # no transport, no key


def test_production_codegen_requires_os_level_sandbox(monkeypatch):
    monkeypatch.setattr("llm.available", lambda *_args, **_kwargs: True)
    monkeypatch.delenv("SANDBOX_CMD", raising=False)
    with pytest.raises(RuntimeError, match="SANDBOX_CMD"):
        codegen_builder.evaluate(synthetic_ohlcv(n=700), SPEC, max_trials=1)


def test_codegen_builder_logs_failed_rewrite_attempts():
    calls = 0

    def fake_llm_then_bad_rewrite(model, system, prompt):
        nonlocal calls
        calls += 1
        if calls == 1:
            return VALID_SMA
        return "this is not valid strategy code"

    df = synthetic_ohlcv(n=700)
    result = codegen_builder.evaluate(df, SPEC, max_trials=1, transport=fake_llm_then_bad_rewrite)

    assert len(result["trial_records"]) == 2
    assert result["trial_records"][0]["accepted"] is True
    assert result["trial_records"][1]["accepted"] is False
    assert result["trial_records"][1]["error"]
    # Per-iteration code is no longer persisted to disk.
    assert result["trial_records"][0]["code_path"] == ""


def test_baton_pipeline_runs_one_pass_per_builder(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = []
    optimization_flags = []

    def transport(model, system, prompt):
        calls.append("architect")
        return VALID_SMA

    def fake_revise(code, current, history, transport=None, model=None, error=None,
                    workflow_id="BATON", agent_role="debugger", **_kwargs):
        calls.append(agent_role)
        return {"hypothesis": agent_role, "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", fake_revise)
    def fake_backtest(_code, assets, *_args, optimize=False, **_kwargs):
        optimization_flags.append(optimize)
        return _mock_candidate(assets)

    monkeypatch.setattr(codegen_builder, "_timed_backtest_batch", fake_backtest)
    # Walk-forward is a final-acceptance sandbox check; stub it so the pipeline
    # test stays Docker-free and deterministic (its own gate math is tested
    # separately). A clean pass keeps the strategy on the acceptance path.
    monkeypatch.setattr(
        codegen_builder,
        "_walk_forward_batch",
        lambda *_args, **_kwargs: {
            "passed": True, "positive_folds": 3, "total_folds": 3, "folds": [],
        },
    )
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda _code, assets, *_args, **_kwargs: {
            asset["spec"]["universe"][0]: _mock_candidate([asset])["oos_m"]
            for asset in assets
        },
    )
    monkeypatch.setattr(
        codegen_builder.reflect,
        "gatekeep",
        lambda *args, **kwargs: pytest.fail("fast baton must not spend Gemini calls on gatekeepers"),
    )

    jobs = [
        {"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}},
        {"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["QQQ"], "asset_class": "etf"}},
    ]
    results = codegen_builder.evaluate_baton(
        jobs,
        SPEC,
        max_trials=20,
        transport=transport,
        on_architect_start=lambda: calls.append("cache_prefetch"),
    )

    # Builder 3 (tuner) now runs a deterministic local sweep AND a Gemini code
    # edit every pass, so it appears once per cycle in the LLM-call log. The
    # 12-iteration trial-record contract is still met (see completed_iterations).
    assert calls == [
        "cache_prefetch", "architect",
        "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner", "optimizer",
    ]
    assert calls.count("tuner") == 3
    assert len(results) == 1
    assert results[0]["asset_batch"] == ["SPY", "QQQ"]
    assert len(results[0]["params"]["asset_batch_hash"]) == 16
    assert results[0]["completed_iterations"] == 12
    assert results[0]["cycle_number"] == 3
    assert results[0]["passed_alpha_gate"] is True
    # Regression: an incumbent selected by Builder 3 carries IS-selected
    # parameters in its result, not in the source text. Every later challenger
    # must therefore run the same bounded IS selection or it is unfairly tested
    # at class defaults against an optimized incumbent.
    assert optimization_flags
    assert all(optimization_flags)
    assert Path(results[0]["code_path"]).exists()
    assert [row["symbol"] for row in results[0]["asset_results"]] == ["SPY", "QQQ"]
    assert all(row["holdout_metrics"]["return_pct"] == 9.0 for row in results[0]["asset_results"])

    # Regression for the production batch contract: the exact aggregate result
    # returned by evaluate_baton must carry qualification through store.log_run.
    from store import connect, log_run

    conn = connect(tmp_path / "results.db")
    try:
        log_run(conn, SPEC, results[0])
        stored = conn.execute(
            "SELECT passed_alpha_gate, beats_market, code_path FROM runs"
        ).fetchone()
        reuse_audit = conn.execute(
            "SELECT COALESCE(SUM(test_reused), 0), COUNT(*) FROM builder_iterations"
        ).fetchone()
    finally:
        conn.close()
    assert stored == (1, 1, results[0]["code_path"])
    # 12 iterations. The architect's raw draft is no longer backtested (its
    # baseline sandbox sim is deferred to Builder 2), so the DEBUGGER now runs the
    # first backtest and seeds the evaluation cache. The 3 tuner passes each run a real
    # optimize=True local sweep AND a Gemini edit; the sweep ties the edit on this
    # mock and wins the tie, so the tuner records a non-reused sweep result. The
    # seven non-tuner passes after the debugger reuse that same optimized result.
    assert reuse_audit == (7, 12)


def test_restoring_runnable_incumbent_clears_failed_proposal_error(monkeypatch):
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
    }]
    best = _mock_candidate(assets)
    seen_errors = []

    def revise(code, current, history, *, error=None, agent_role="debugger", **_kwargs):
        seen_errors.append(error)
        if len(seen_errors) == 1:
            raise RuntimeError("proposal-only failure")
        return {"hypothesis": agent_role, "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", revise)
    backtest_calls = {"count": 0}

    def backtest(_code, batch, *_args, **_kwargs):
        backtest_calls["count"] += 1
        if backtest_calls["count"] == 1:
            return {"error": "proposal backtest failure"}
        return _mock_candidate(batch)

    monkeypatch.setattr(
        codegen_builder,
        "_timed_backtest_batch",
        backtest,
    )
    records = []
    guard = codegen_builder.WorkflowCircuitBreaker("A")
    first = codegen_builder._single_builder_pass(
        spec=SPEC, role="debugger", label="Builder 2", best=best,
        best_code=VALID_SMA, active_code=VALID_SMA, active_error=None,
        assets=assets, trial_records=records, history=[], timeout=1,
        guard=guard, transport=lambda *_args: VALID_SMA, workflow_id="A",
    )
    assert first[3] is None
    second = codegen_builder._single_builder_pass(
        spec=SPEC, role="tuner", label="Builder 3", best=first[0],
        best_code=first[1], active_code=first[2], active_error=first[3],
        assets=assets, trial_records=records, history=first[4], timeout=1,
        guard=guard, transport=lambda *_args: VALID_SMA, workflow_id="A",
    )

    assert second[0] is best
    assert second[3] is None
    third = codegen_builder._single_builder_pass(
        spec=SPEC, role="optimizer", label="Builder 4", best=second[0],
        best_code=second[1], active_code=second[2], active_error=second[3],
        assets=assets, trial_records=records, history=second[4], timeout=1,
        guard=guard, transport=lambda *_args: VALID_SMA, workflow_id="A",
    )
    assert third[0] is best
    assert seen_errors == [None, None, None]


def test_baton_pipeline_records_best_and_worst_test_summary(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def transport(model, system, prompt):
        return VALID_SMA

    def fake_revise(code, current, history, transport=None, model=None, error=None,
                    workflow_id="BATON", agent_role="debugger", **_kwargs):
        return {"hypothesis": agent_role, "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", fake_revise)

    jobs = [
        {"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}},
        {"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["QQQ"], "asset_class": "etf"}},
    ]
    results = codegen_builder.evaluate_baton(jobs, SPEC, max_trials=3, transport=transport)

    assert len(results) == 1
    params = results[0]["params"]
    assert "best_test_iteration" in params
    assert "worst_test_iteration" in params


def test_baton_pipeline_lets_builder2_repair_bad_architect_draft(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)

    def transport(model, system, prompt):
        return "```python\nclass Wrong: pass\n```"

    monkeypatch.setattr(
        codegen_builder.reflect,
        "revise",
        lambda code, *_args, **_kwargs: {"hypothesis": "repair", "code": VALID_SMA, "edits": []},
    )

    jobs = [
        {"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}},
    ]
    results = codegen_builder.evaluate_baton(jobs, SPEC, max_trials=3, transport=transport)

    assert len(results) == 1
    assert results[0]["trial_records"][0]["hypothesis"] == "architect draft failed contract"
    assert results[0]["trial_records"][1]["accepted"] is True


def test_weak_in_sample_strategy_stops_after_cycle_one_at_gate_one(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = ["architect"]

    def revise(code, current, history, *, agent_role="debugger", **_kwargs):
        calls.append(agent_role)
        return {"hypothesis": agent_role, "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", revise)
    monkeypatch.setattr(
        codegen_builder,
        "_timed_backtest_batch",
        lambda _code, assets, *_args, **_kwargs: _mock_candidate(
            assets, is_sharpe=-0.2, oos_sharpe=0.8,
        ),
    )
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda *_args, **_kwargs: pytest.fail("holdout must not run after a failed check"),
    )
    jobs = [{
        "df": synthetic_ohlcv(n=700),
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
    }]

    results = codegen_builder.evaluate_baton(
        jobs, SPEC, transport=lambda *_args: VALID_SMA,
    )

    # Gate 1 (viability) fails at the end of Cycle 1, so Cycle 2 never runs.
    assert calls == ["architect", "debugger", "tuner", "optimizer"]
    assert len(results[0]["trial_records"]) == 4
    assert results[0]["trial_records"][-1]["gate_name"] == "viability"
    assert [row["gate_name"] for row in results[0]["trial_records"][:-1]] == [""] * 3
    assert results[0]["cycle_number"] == 1
    assert results[0]["passed_alpha_gate"] is False
    assert results[0]["code_path"] == ""


def test_alpha_gate_failure_stops_after_cycle_two_without_holdout_or_archive(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    calls = ["architect"]

    def revise(code, *_args, agent_role="debugger", **_kwargs):
        calls.append(agent_role)
        return {"hypothesis": agent_role, "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", revise)
    monkeypatch.setattr(
        codegen_builder,
        "_timed_backtest_batch",
        lambda _code, assets, *_args, **_kwargs: _mock_candidate(
            assets, is_sharpe=1.0, oos_sharpe=0.8, beats_market=False,
        ),
    )
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda *_args, **_kwargs: pytest.fail("holdout must not run after a failed alpha gate"),
    )
    jobs = [{
        "df": synthetic_ohlcv(n=700),
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
    }]

    result = codegen_builder.evaluate_baton(
        jobs, SPEC, transport=lambda *_args: VALID_SMA,
    )[0]

    # Gate 1 holds after Cycle 1; Gate 2 fails after Cycle 2, so Cycle 3
    # never runs.
    assert calls == ["architect", "debugger", "tuner", "optimizer"] * 2
    assert result["completed_iterations"] == 8
    assert result["cycle_number"] == 2
    assert result["passed_alpha_gate"] is False
    assert result["code_path"] == ""
    assert result["trial_records"][-1]["gate_name"] == "alpha_gate"


def _late_bloomer_setup(monkeypatch, tmp_path):
    """Cycles 1-2 yield a strategy that fails the Gate-2 alpha bar; Cycle 3
    (if it ran) would yield a fully-qualifying candidate. Keyed on ``cycle_number`` (not backtest call count) so it stays
    robust to Builder 3 now making two backtest calls per pass -- a deterministic
    sweep plus a Gemini code edit."""
    monkeypatch.chdir(tmp_path)
    calls = {"n": 0}

    def fake_revise(code, *_args, agent_role="debugger", **_kwargs):
        calls["n"] += 1
        unique_code = VALID_SMA.replace("n1 = 10", f"n1 = {10 + calls['n']}")
        return {"hypothesis": agent_role, "code": unique_code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", fake_revise)

    backtest_calls = {"n": 0}

    def fake_backtest(_code, assets, *_args, cycle_number=1, **_kwargs):
        backtest_calls["n"] += 1
        if cycle_number <= 2:
            # Structural alpha-gate conditions all hold (positive OOS return,
            # >5 trades, majority of assets positive); only the Sharpe lags
            # the benchmark within the rescue corridor.
            return _mock_candidate(
                assets, is_sharpe=1.2, oos_sharpe=0.40, beats_market=False,
                market_sharpe=0.70,
            )
        # Cycle 3 produces a clearly better, fully-qualifying candidate.
        return _mock_candidate(
            assets, is_sharpe=1.2, oos_sharpe=1.0, beats_market=True,
        )

    monkeypatch.setattr(codegen_builder, "_timed_backtest_batch", fake_backtest)
    monkeypatch.setattr(
        codegen_builder,
        "_walk_forward_batch",
        lambda *_args, **_kwargs: {
            "passed": True, "positive_folds": 3, "total_folds": 3, "folds": [],
        },
    )
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda _code, assets, *_args, **_kwargs: {
            asset["spec"]["universe"][0]: _mock_candidate([asset])["oos_m"]
            for asset in assets
        },
    )
    return calls, backtest_calls


def test_strategy_failing_alpha_gate_after_cycle_two_never_reaches_cycle_three(monkeypatch, tmp_path):
    _late_bloomer_setup(monkeypatch, tmp_path)
    jobs = [{
        "df": synthetic_ohlcv(n=700),
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
    }]

    result = codegen_builder.evaluate_baton(
        jobs, SPEC, transport=lambda *_args: VALID_SMA,
    )[0]

    # Cycle 3 would have produced a qualifying candidate, but a strategy only
    # earns Cycle 3 by clearing Gate 2 at the end of Cycle 2.
    assert result["completed_iterations"] == 8
    assert result["cycle_number"] == 2
    assert result["passed_alpha_gate"] is False
    assert result["trial_records"][-1]["gate_name"] == "alpha_gate"


def test_final_gate_rejects_code_failing_alpha_gate(monkeypatch):
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
    }]
    best = _mock_candidate(assets)
    # The final incumbent does not clear the Alpha Gate.
    best["oos_m"]["sharpe"] = 0.2
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda *_args, **_kwargs: pytest.fail("unqualified final code must not touch holdout"),
    )
    monkeypatch.setattr(
        codegen_builder,
        "_archive_code",
        lambda *_args, **_kwargs: pytest.fail("unqualified final code must not be archived"),
    )

    result = codegen_builder._finalize_batch_results(
        SPEC,
        best,
        VALID_SMA,
        assets,
        [{"iteration": iteration} for iteration in range(12)],
        12,
        1,
    )[0]

    assert result["passed_alpha_gate"] is False
    assert result["code_path"] == ""


# --------------------------------------------------------------------------- #
# Task 1: majority-of-assets robustness gate                                  #
# --------------------------------------------------------------------------- #
def _asset_row(return_pct):
    """A per-asset breakdown row carrying only the OOS return the gate reads."""
    return {"oos_m": {"return_pct": return_pct}}


# An aggregate that clears the OOS Alpha Gate on its own (positive return, Sharpe
# >= 0.5, > 5 trades, beats the market), so any qualification failure below is due
# solely to the majority-of-assets gate.
_GOOD_AGG = {"return_pct": 5.0, "sharpe": 1.0, "num_trades": 30, "beats_market": True}


def test_majority_of_assets_gate_math():
    # Exactly 3-of-5 profitable is NOT a strict > 60% super-majority: fails.
    three_of_five = [_asset_row(r) for r in (2.0, 1.0, 0.5, -1.0, -2.0)]
    assert codegen_builder._majority_of_assets_positive(_GOOD_AGG, three_of_five) is False
    assert codegen_builder._qualifies_for_archive(_GOOD_AGG, three_of_five) is False

    # 4-of-5 clears the > 60% bar: passes.
    four_of_five = [_asset_row(r) for r in (2.0, 1.0, 0.5, 0.1, -2.0)]
    assert codegen_builder._majority_of_assets_positive(_GOOD_AGG, four_of_five) is True
    assert codegen_builder._qualifies_for_archive(_GOOD_AGG, four_of_five) is True

    # Single-asset batch: passes iff its own OOS return is positive.
    assert codegen_builder._qualifies_for_archive(_GOOD_AGG, [_asset_row(3.0)]) is True
    assert codegen_builder._qualifies_for_archive(_GOOD_AGG, [_asset_row(-3.0)]) is False

    # No per-asset breakdown: fall back to the aggregate OOS return sign.
    assert codegen_builder._qualifies_for_archive(_GOOD_AGG, None) is True

    # The fraction is surfaced for auditability.
    positive, total, fraction = codegen_builder._positive_oos_asset_stats(
        _GOOD_AGG, four_of_five
    )
    assert (positive, total) == (4, 5)
    assert fraction == pytest.approx(0.8)

    # A strong per-asset majority cannot rescue an aggregate that fails the
    # Alpha Gate (Sharpe too low): both conditions are required.
    weak_agg = {**_GOOD_AGG, "sharpe": 0.2}
    assert codegen_builder._qualifies_for_archive(weak_agg, four_of_five) is False


# --------------------------------------------------------------------------- #
# Task 2: walk-forward fold evaluation at final acceptance                    #
# --------------------------------------------------------------------------- #
def test_walk_forward_batch_requires_a_majority_of_positive_folds(monkeypatch):
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
        "fold_test_paths": ["f0", "f1", "f2"],
    }]

    def fake_run(returns):
        return lambda _code, path, **_kw: {"return_pct": returns[path]}

    # 2-of-3 folds positive -> majority holds.
    monkeypatch.setattr(codegen_builder, "run_strategy",
                        fake_run({"f0": 5.0, "f1": -3.0, "f2": 4.0}))
    summary = codegen_builder._walk_forward_batch("code", assets, timeout=1)
    assert summary["total_folds"] == 3
    assert summary["positive_folds"] == 2
    assert summary["passed"] is True

    # 1-of-3 positive -> minority, gate fails.
    monkeypatch.setattr(codegen_builder, "run_strategy",
                        fake_run({"f0": 5.0, "f1": -3.0, "f2": -4.0}))
    summary = codegen_builder._walk_forward_batch("code", assets, timeout=1)
    assert summary["positive_folds"] == 1
    assert summary["passed"] is False


def test_walk_forward_batch_fails_closed_when_any_asset_errors(monkeypatch):
    assets = [
        {
            "spec": {**SPEC, "universe": [symbol], "asset_class": "etf"},
            "fold_test_paths": [f"{symbol}-f0", f"{symbol}-f1", f"{symbol}-f2"],
        }
        for symbol in ("SPY", "QQQ")
    ]

    def fake_run(_code, path, **_kwargs):
        if path.startswith("QQQ"):
            return {"error": "sandbox failed"}
        return {"return_pct": 5.0}

    monkeypatch.setattr(codegen_builder, "run_strategy", fake_run)
    summary = codegen_builder._walk_forward_batch("code", assets, timeout=1)

    assert summary["positive_folds"] == 0
    assert summary["complete_folds"] == 0
    assert summary["passed"] is False
    assert all(fold["assets_evaluated"] == 1 for fold in summary["folds"])


def test_walk_forward_gate_discards_strategy_failing_majority_of_folds(monkeypatch):
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
        "fold_test_paths": ["f0", "f1", "f2"],
    }]
    best = _mock_candidate(assets)  # clears the OOS alpha gate
    fold_returns = {"f0": 6.0, "f1": -5.0, "f2": -4.0}  # 1-of-3 positive
    monkeypatch.setattr(codegen_builder, "run_strategy",
                        lambda _code, path, **_kw: {"return_pct": fold_returns[path]})
    monkeypatch.setattr(
        codegen_builder, "_holdout_batch",
        lambda *_a, **_k: pytest.fail("holdout must not run when walk-forward fails"),
    )
    monkeypatch.setattr(
        codegen_builder, "_archive_code",
        lambda *_a, **_k: pytest.fail("a failed walk-forward must not archive code"),
    )

    result = codegen_builder._finalize_batch_results(
        SPEC, best, VALID_SMA, assets,
        [{"iteration": i} for i in range(12)], 12, 1,
    )[0]

    assert result["passed_alpha_gate"] is False
    assert result["code_path"] == ""
    assert result["trial_records"][-1]["gate_name"] == "walk_forward"
    wf = result["params"]["walk_forward"]
    assert wf["passed"] is False
    assert (wf["positive_folds"], wf["total_folds"]) == (1, 3)


def test_walk_forward_gate_admits_strategy_passing_majority_of_folds(monkeypatch, tmp_path):
    monkeypatch.setattr(codegen_builder, "STRATEGY_ARCHIVE", tmp_path)
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
        "fold_test_paths": ["f0", "f1", "f2"],
    }]
    best = _mock_candidate(assets)
    fold_returns = {"f0": 6.0, "f1": 5.0, "f2": -1.0}  # 2-of-3 positive
    monkeypatch.setattr(codegen_builder, "run_strategy",
                        lambda _code, path, **_kw: {"return_pct": fold_returns[path]})

    holdout_calls = {"n": 0}

    def fake_holdout(_code, batch, *_a, **_k):
        holdout_calls["n"] += 1
        return {
            asset["spec"]["universe"][0]: _mock_candidate([asset])["oos_m"]
            for asset in batch
        }

    monkeypatch.setattr(codegen_builder, "_holdout_batch", fake_holdout)

    result = codegen_builder._finalize_batch_results(
        SPEC, best, VALID_SMA, assets,
        [{"iteration": i} for i in range(12)], 12, 1,
    )[0]

    assert result["passed_alpha_gate"] is True
    assert holdout_calls["n"] == 1  # holdout is confirmed exactly once
    assert result["params"]["walk_forward"]["passed"] is True
    assert result["params"]["oos_positive_asset_fraction"] == pytest.approx(1.0)
    assert result["code_path"].endswith(".py")


def test_failed_holdout_never_unlocks_global_lockbox(monkeypatch):
    assets = [{
        "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"},
        "fold_test_paths": ["f0", "f1", "f2"],
    }]
    best = _mock_candidate(assets)
    monkeypatch.setattr(
        codegen_builder, "_walk_forward_batch",
        lambda *_a, **_k: {"passed": True, "positive_folds": 3, "total_folds": 3, "folds": []},
    )
    monkeypatch.setattr(
        codegen_builder, "_holdout_batch", lambda *_a, **_k: {
            "SPY": {**_mock_candidate(assets)["oos_m"], "return_pct": -1.0}
        },
    )
    monkeypatch.setattr(
        codegen_builder, "_global_lockbox_batch",
        lambda *_a, **_k: pytest.fail("lockbox must remain sealed after a failed holdout"),
    )
    result = codegen_builder._finalize_batch_results(
        SPEC, best, VALID_SMA, assets,
        [{"iteration": i} for i in range(12)], 12, 1,
    )[0]
    assert result["passed_alpha_gate"] is False
    assert result["global_lockbox_status"] == "not_evaluated"
    assert result["trial_records"][-1]["gate_name"] == "holdout"


def test_missing_lockbox_asset_fails_closed(monkeypatch):
    assets = [
        {"spec": {**SPEC, "universe": [symbol], "asset_class": "etf"},
         "fold_test_paths": ["f0", "f1", "f2"]}
        for symbol in ("SPY", "QQQ")
    ]
    best = _mock_candidate(assets)
    monkeypatch.setattr(
        codegen_builder, "_walk_forward_batch",
        lambda *_a, **_k: {"passed": True, "positive_folds": 3, "total_folds": 3, "folds": []},
    )
    monkeypatch.setattr(
        codegen_builder, "_holdout_batch",
        lambda *_a, **_k: {symbol: _mock_candidate([asset])["oos_m"]
                           for symbol, asset in zip(("SPY", "QQQ"), assets)},
    )
    monkeypatch.setattr(
        codegen_builder, "_global_lockbox_batch",
        lambda *_a, **_k: {"SPY": _mock_candidate([assets[0]])["oos_m"], "QQQ": {}},
    )
    result = codegen_builder._finalize_batch_results(
        SPEC, best, VALID_SMA, assets,
        [{"iteration": i} for i in range(12)], 12, 1,
    )[0]
    assert result["passed_alpha_gate"] is False
    assert result["global_lockbox_status"] == "unavailable"
    assert result["global_lockbox_pass"] is False


def test_global_lockbox_batch_runs_frozen_params_once_per_asset(monkeypatch):
    calls = []
    assets = [
        {"spec": {**SPEC, "universe": [symbol], "asset_class": "etf"},
         "global_lockbox_path": f"{symbol}-lockbox",
         "global_lockbox_market_return_pct": 2.0}
        for symbol in ("SPY", "QQQ")
    ]
    monkeypatch.setattr(codegen_builder, "_backtest_pool_size", lambda _n: 1)
    monkeypatch.setattr(
        codegen_builder, "run_strategy",
        lambda code, path, **kwargs: calls.append((code, path, kwargs.get("params"))) or {
            "return_pct": 5.0, "sharpe": 1.0, "max_drawdown_pct": -5.0,
            "num_trades": 4, "expectancy_pct": 0.2,
        },
    )
    outcomes = _REAL_GLOBAL_LOCKBOX_BATCH(
        VALID_SMA, assets, 1, selected_params={"SPY": {"n": 10}, "QQQ": {"n": 20}}
    )
    assert len(calls) == 2
    assert calls[0][2] == {"n": 10} and calls[1][2] == {"n": 20}
    assert all(row["beats_market"] for row in outcomes.values())


def test_baton_passes_cumulative_audit_trail_between_builders(monkeypatch, tmp_path):
    """Each builder must see every prior iteration's record (role + outcome)."""
    monkeypatch.chdir(tmp_path)
    trails_seen = []

    def fake_revise(code, current, history, transport=None, model=None, error=None,
                    workflow_id="BATON", agent_role="debugger", trials=None, **_kwargs):
        # Snapshot what THIS builder was shown: the roles of all prior iterations.
        trails_seen.append((agent_role, [row.get("builder_role") for row in (trials or [])]))
        return {"hypothesis": f"{agent_role} edit", "code": code, "edits": []}

    monkeypatch.setattr(codegen_builder.reflect, "revise", fake_revise)
    monkeypatch.setattr(
        codegen_builder,
        "_timed_backtest_batch",
        lambda _code, assets, *_args, **_kwargs: _mock_candidate(assets),
    )
    monkeypatch.setattr(
        codegen_builder,
        "_walk_forward_batch",
        lambda *_args, **_kwargs: {
            "passed": True, "positive_folds": 3, "total_folds": 3, "folds": [],
        },
    )
    monkeypatch.setattr(
        codegen_builder,
        "_holdout_batch",
        lambda _code, assets, *_args, **_kwargs: {
            asset["spec"]["universe"][0]: _mock_candidate([asset])["oos_m"]
            for asset in assets
        },
    )

    jobs = [{"df": synthetic_ohlcv(n=700), "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}}]
    results = codegen_builder.evaluate_baton(jobs, SPEC, max_trials=20, transport=_fake_llm)

    # Cycle 1's debugger already sees the architect's baseline record; every
    # later builder sees the full trail so far. The tuner now makes a Gemini
    # revise call too, so it appears in the trail before appending its own record.
    assert trails_seen[0] == ("debugger", ["architect"])
    assert trails_seen[1] == ("tuner", ["architect", "debugger"])
    assert trails_seen[2] == ("optimizer", ["architect", "debugger", "tuner"])
    assert trails_seen[-1][0] == "optimizer"
    assert trails_seen[-1][1] == [
        "architect", "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner",
    ]

    # The persisted trial records carry the producing builder for the DB audit.
    roles = [row["builder_role"] for row in results[0]["trial_records"]]
    assert roles == [
        "architect", "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner", "optimizer",
        "architect", "debugger", "tuner", "optimizer",
    ]


def test_summarize_optimized_params_majority_vote():
    per_asset = [
        {"optimized_params": {"fast": 10, "slow": 100}},
        {"optimized_params": {"fast": 20, "slow": 100}},
        {"optimized_params": {"fast": 20, "slow": 50}},
        {"optimized_params": {}},
    ]
    assert codegen_builder._summarize_optimized_params(per_asset) == {"fast": 20, "slow": 100}
    assert codegen_builder._summarize_optimized_params([]) == {}


# --- finalist chart evidence -------------------------------------------------
# The blended portfolio equity curve is built from the sandbox's per-bar RETURN
# lists, which carry no index, and for warmup-prefixed windows the sandbox
# rebuilds stats from a numpy array so the DatetimeIndex is gone by the time it
# reaches us. Every stored chart point therefore used to carry ts "0", "1", "2",
# which the dashboard rendered as Jan 1 2000 over and over -- and the SPY series
# was never persisted at all. The calendar is now rebuilt on the trusted side
# from the OOS slices we wrote ourselves.

def _write_oos_slice(tmp_path, symbol, periods, start="2024-01-02"):
    import pandas as pd

    index = pd.bdate_range(start, periods=periods)
    frame = pd.DataFrame(
        {
            "Open": 100.0, "High": 101.0, "Low": 99.0,
            "Close": [100.0 + i * 0.1 for i in range(periods)],
            "Volume": 1_000_000,
        },
        index=index,
    )
    path = str(tmp_path / f"{symbol}_oos.parquet")
    frame.to_parquet(path)
    return path, index


def test_portfolio_equity_index_uses_the_shortest_oos_slice(tmp_path):
    import numpy as np

    long_path, _ = _write_oos_slice(tmp_path, "AAA", 300)
    short_path, short_index = _write_oos_slice(tmp_path, "BBB", 250)
    assets = [
        {"spec": {"universe": ["AAA"], "asset_class": "equity"}, "oos_path": long_path},
        {"spec": {"universe": ["BBB"], "asset_class": "equity"}, "oos_path": short_path},
    ]
    series = [
        ({"spec": {"universe": ["AAA"]}, "oos_m": {}}, np.zeros(300)),
        ({"spec": {"universe": ["BBB"]}, "oos_m": {}}, np.zeros(250)),
    ]
    index = codegen_builder._portfolio_equity_index(series, assets, 250)
    assert index is not None and len(index) == 250
    assert list(index) == list(short_index)

    # No readable slice anywhere -> no calendar, rather than a fabricated one.
    blind = [{"spec": {"universe": ["AAA"]}, "oos_path": ""}]
    assert codegen_builder._portfolio_equity_index(series, blind, 250) is None


def test_buy_and_hold_curve_is_the_equal_weight_batch(tmp_path):
    path_a, index = _write_oos_slice(tmp_path, "AAA", 60)
    path_b, _ = _write_oos_slice(tmp_path, "BBB", 60)
    assets = [
        {"spec": {"universe": ["AAA"]}, "oos_path": path_a},
        {"spec": {"universe": ["BBB"]}, "oos_path": path_b},
    ]
    curve = codegen_builder._buy_and_hold_curve(assets, index)
    assert curve is not None and len(curve) == 60
    assert float(curve.iloc[0]) == pytest.approx(100_000.0)
    # Both legs rise identically, so the mean tracks either one.
    assert float(curve.iloc[-1]) == pytest.approx(100_000.0 * (100.0 + 59 * 0.1) / 100.0)
    assert codegen_builder._buy_and_hold_curve(assets, None) is None


def test_market_curve_aligns_by_date_when_a_calendar_exists(tmp_path):
    import pandas as pd

    _path, index = _write_oos_slice(tmp_path, "AAA", 30)
    # SPY quotes only a subset of the strategy's bars; date alignment must
    # forward-fill onto the strategy axis rather than stretch positionally.
    spy = [
        {"ts": ts.isoformat(), "equity": 100_000.0 + i * 500.0}
        for i, ts in enumerate(index[::3])
    ]
    values, _stamps = codegen_builder._align_market_curve(spy, index, len(index))
    assert len(values) == len(index)
    assert values[0] == pytest.approx(100_000.0)
    assert values[1] == pytest.approx(100_000.0)  # forward-filled, not interpolated
    assert values[3] == pytest.approx(100_500.0)

    # Without a calendar it degrades to proportional mapping, still full length.
    fallback, _ = codegen_builder._align_market_curve(spy, None, len(index))
    assert len(fallback) == len(index)
    assert codegen_builder._align_market_curve([], index, len(index)) == ([], [])


def test_stored_equity_points_carry_real_dates_spy_and_benchmark(tmp_path, monkeypatch):
    import numpy as np

    path_a, index = _write_oos_slice(tmp_path, "AAA", 120)
    assets = [{
        "spec": {"universe": ["AAA"], "asset_class": "equity"},
        "oos_path": path_a,
        "oos_spy_equity_curve": [
            {"ts": ts.isoformat(), "equity": 100_000.0 + i * 100.0}
            for i, ts in enumerate(index)
        ],
    }]
    rng = np.random.default_rng(7)
    returns = list(rng.normal(0.0005, 0.004, 120))
    best = {
        "oos_sharpe": 1.0,
        "oos_m": {"market_return_pct": 4.0, "spy_return_pct": 12.0, "return_pct": 9.0},
        "per_asset": [{
            "spec": {"universe": ["AAA"]},
            "oos_m": {"equity_returns": returns, "trades": [], "equity_points": []},
        }],
    }
    # The sandbox is never invoked in this test; neighbor/stress replays return
    # a fixed, obviously-synthetic metric set.
    monkeypatch.setattr(
        codegen_builder, "run_strategy",
        lambda *a, **k: {"return_pct": 1.0, "sharpe": 0.6, "expectancy_pct": 0.5, "num_trades": 12},
    )
    monkeypatch.setenv("ROBUSTNESS_MC_PATHS", "200")

    analysis = codegen_builder._codegen_robustness(
        "code", best, assets, {"AAA": {"fast": 10}}, [], {}, 5, "A",
    )
    assert analysis["analysis_status"] == "complete"
    points = analysis["equity_points"]
    assert points, "expected stored chart points"
    stamps = [p["ts"] for p in points]
    # Real ISO dates, not bar ordinals, and more than the one or two distinct
    # values the broken index produced.
    assert all(s.startswith("2024-") for s in stamps)
    assert len({s[:10] for s in stamps}) > 2
    assert stamps == sorted(stamps)
    assert all("spy" in p for p in points)
    assert all("benchmark" in p for p in points)
    assert points[0]["spy"] == pytest.approx(100_000.0)


# --------------------------------------------------------------------------- #
# Batch trade floor, warm OOS windows, final-gate risk filters, benchmark      #
# --------------------------------------------------------------------------- #
def _per_asset_metrics(trades, **overrides):
    base = {
        "return_pct": 4.0, "sharpe": 0.9, "sortino": 0.9, "max_drawdown_pct": -6.0,
        "win_rate_pct": 55.0, "num_trades": trades, "expectancy_pct": 0.4,
        "market_return_pct": 2.0, "market_sharpe": 0.3,
        "bull_trades": trades // 2, "bear_trades": trades - trades // 2,
    }
    base.update(overrides)
    return base


def test_batch_aggregate_gates_on_total_trades_not_per_asset_average():
    agg = codegen_builder._aggregate_metrics([_per_asset_metrics(12) for _ in range(3)])
    assert agg["num_trades"] == 12          # display basis: per-asset average
    assert agg["total_trades"] == 36
    assert codegen_builder._gate_trades(agg) == 36
    # Single-asset metrics carry no total and gate on their own count.
    assert codegen_builder._gate_trades({"num_trades": 7}) == 7


def test_backtest_batch_reports_total_trades_so_later_builders_can_be_accepted(monkeypatch):
    def fake_is_oos(_code, _is_path, _oos_path, _timeout, **_kwargs):
        return {
            "error": None, "is": {}, "oos": {},
            "is_m": _per_asset_metrics(15, sharpe=1.0), "oos_m": _per_asset_metrics(12),
            "is_sharpe": 1.0, "oos_sharpe": 0.9, "oos_trades": 12, "optimized_params": {},
        }

    monkeypatch.setattr(codegen_builder, "_backtest_is_oos", fake_is_oos)
    assets = [
        {"spec": {**SPEC, "universe": [symbol], "asset_class": "etf"}, "is_path": "", "oos_path": ""}
        for symbol in ("SPY", "QQQ", "IWM")
    ]
    cand = codegen_builder._backtest_batch(VALID_SMA, assets, timeout=1)
    assert cand["oos_trades"] == 36
    assert cand["oos_m"]["num_trades"] == 12
    assert cand["oos"]["total_trades"] == 36
    incumbent = {
        **cand, "oos_sharpe": 0.5,
        "oos_m": {**cand["oos_m"], "sharpe": 0.5, "return_pct": 1.0},
    }
    # Holding each asset's 12 trades to the 30 floor rejected every candidate
    # after the first runnable draft; the batch total clears it.
    assert codegen_builder.accept_candidate(cand, incumbent)


def test_prepare_assets_warms_the_oos_window_and_walk_forward_folds(tmp_path):
    jobs = [{"df": synthetic_ohlcv(n=1200), "spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}}]
    asset = codegen_builder._prepare_assets(jobs, str(tmp_path))[0]
    warmup = asset["oos_eval_start"]
    assert warmup == codegen_builder._CONFIRM_WARMUP_BARS
    oos_slice = pd.read_parquet(asset["oos_path"])
    is_slice = pd.read_parquet(asset["is_path"])
    measured = oos_slice.iloc[warmup:]
    # The warmup is the history right before the window and never overlaps it.
    assert oos_slice.index[warmup - 1] < measured.index[0]
    assert measured.index[0] > is_slice.index[-1]
    assert asset["fold_eval_starts"] and all(start > 0 for start in asset["fold_eval_starts"])


def test_final_gate_checks_risk_filters_before_touching_the_holdout(monkeypatch):
    assets = [{"spec": {**SPEC, "universe": ["SPY"], "asset_class": "etf"}}]
    best = _mock_candidate(assets)
    # Clears viability and the alpha gate, but not the drawdown risk filter.
    best["oos_m"]["max_drawdown_pct"] = -31.0
    monkeypatch.setattr(
        codegen_builder, "_walk_forward_batch",
        lambda *_args, **_kwargs: pytest.fail("walk-forward must wait for the risk filters"),
    )
    monkeypatch.setattr(
        codegen_builder, "_holdout_batch",
        lambda *_args, **_kwargs: pytest.fail("a strategy that cannot be kept must not touch the holdout"),
    )
    result = codegen_builder._finalize_batch_results(
        SPEC, best, VALID_SMA, assets, [{"iteration": i} for i in range(12)], 12, 1,
    )[0]
    assert result["trial_records"][-1]["gate_name"] == "risk_filters"
    assert "drawdown better than -25%" in result["trial_records"][-1]["termination_reason"]
    assert result["decision"] == "discard"


def test_market_sharpe_uses_the_strategy_sharpe_definition():
    from backtesting import Backtest, Strategy

    class BuyHold(Strategy):
        def init(self):
            pass

        def next(self):
            if not self.position:
                self.buy()

    rng = __import__("numpy").random.default_rng(3)
    index = pd.bdate_range("2021-01-01", periods=500)
    close = 100.0 * (1.0 + pd.Series(rng.normal(0.0012, 0.03, len(index)), index=index)).cumprod()
    df = pd.DataFrame({"Open": close, "High": close, "Low": close, "Close": close, "Volume": 1.0})
    stats = Backtest(df, BuyHold, cash=10_000_000, commission=0.0, finalize_trades=True).run()
    # Holding the asset must score (almost exactly) the benchmark's own Sharpe;
    # the old arithmetic x sqrt(252) figure ran ~0.3 higher on volatile assets.
    assert codegen_builder._market_sharpe_for_window(df, df) == pytest.approx(
        float(stats["Sharpe Ratio"]), abs=0.06
    )


def test_aggregate_trade_digest_merges_per_asset_evidence():
    first = {
        "exit_reasons": {"stop": 2, "signal": 2}, "avg_bars_held": 4.0,
        "avg_win_pct": 2.0, "avg_loss_pct": -1.0, "win_count": 2, "loss_count": 2,
        "worst_trades": [{"return_pct": -3.0, "bars_held": 2}],
    }
    second = {
        "exit_reasons": {"stop": 6}, "avg_bars_held": 2.0,
        "avg_win_pct": 0.0, "avg_loss_pct": -2.0, "win_count": 0, "loss_count": 6,
        "worst_trades": [{"return_pct": -5.0, "bars_held": 1}],
    }
    merged = codegen_builder._aggregate_trade_digest([first, second, None])
    assert merged["exit_reasons"] == {"stop": 8, "signal": 2}
    assert merged["avg_bars_held"] == pytest.approx((4.0 * 4 + 2.0 * 6) / 10)
    assert merged["avg_loss_pct"] == pytest.approx((-1.0 * 2 + -2.0 * 6) / 8)
    assert merged["worst_trades"][0]["return_pct"] == -5.0
    assert codegen_builder._aggregate_trade_digest([None, {}]) is None
