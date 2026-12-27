"""Asset-basket routing for large research batches."""

import pandas as pd
import pytest

import data
import orchestrator
from market_universe import (
    DEFAULT_ASSET_BASKETS,
    basket_for_asset,
    blind_batch,
    canonical_asset_batch,
    classify_symbol,
    research_batch,
)


def test_default_baskets_support_large_batches():
    assert {key: len(value) for key, value in DEFAULT_ASSET_BASKETS.items()} == {
        "stock": 50,
        "etf": 45,
        "future": 25,
        "crypto": 20,
        "forex": 20,
    }


def test_uncapped_runtime_baskets_use_every_configured_asset():
    for asset_class, configured in DEFAULT_ASSET_BASKETS.items():
        assert basket_for_asset(asset_class) == list(configured)


def test_canonical_batches_cannot_be_mutated():
    with pytest.raises(TypeError):
        DEFAULT_ASSET_BASKETS["stock"] = ("MUTATED",)
    with pytest.raises(TypeError):
        DEFAULT_ASSET_BASKETS["stock"][0] = "MUTATED"


def test_full_batch_ignores_requested_symbols():
    expected = list(canonical_asset_batch("stock"))
    assert basket_for_asset("stock", requested_symbols=["BRK.B", "SPY"], max_assets=0) == expected


def test_class_scope_tests_the_full_canonical_batch():
    # A source that speaks class-wide (no specific tickers) tests the whole class.
    for asset_class, configured in DEFAULT_ASSET_BASKETS.items():
        spec = {"asset_class": asset_class, "asset_scope": "class", "universe": []}
        assert research_batch(spec, max_assets=0) == list(configured)


def test_specific_scope_tests_named_tickers_plus_class_peers():
    # A source about SPY/QQQ is tested on SPY/QQQ, plus a couple peers as a hedge.
    spec = {
        "asset_class": "etf",
        "asset_scope": "specific",
        "research_symbols": ["SPY", "QQQ"],
        "universe": ["SPY"],
    }
    basket = research_batch(spec, peer_count=2)
    assert basket[:2] == ["SPY", "QQQ"]
    assert len(basket) == 4
    assert {classify_symbol(symbol).asset_class for symbol in basket} == {"etf"}
    assert "SPY" not in basket[2:] and "QQQ" not in basket[2:]


def test_specific_scope_drops_out_of_class_benchmark_and_falls_back_to_class():
    # A crypto strategy that only cites SPY as a benchmark must not be tested on SPY.
    spec = {
        "asset_class": "crypto",
        "asset_scope": "specific",
        "research_symbols": ["SPY"],
        "universe": ["SPY"],
    }
    assert research_batch(spec, max_assets=0) == list(canonical_asset_batch("crypto"))


def test_any_scope_uses_an_in_class_blind_sampler():
    # The builder tests one asset class per batch, so an asset-agnostic source
    # is sampled within its declared class; the old cross-asset sampler made
    # every such strategy fail before a single backtest ran.
    spec = {"asset_class": "etf", "asset_scope": "any", "universe": []}
    basket = research_batch(spec)
    assert basket == blind_batch("etf") == ["SPY", "QQQ", "GLD", "TLT"]
    assert {classify_symbol(symbol).asset_class for symbol in basket} == {"etf"}
    for asset_class in ("stock", "future", "crypto", "forex"):
        sampled = research_batch({"asset_class": asset_class, "asset_scope": "any", "universe": []})
        assert sampled and {classify_symbol(s).asset_class for s in sampled} == {asset_class}


def test_scope_is_inferred_for_legacy_specs_without_an_explicit_field():
    # Named symbols -> specific; declared class only -> class; neither -> any.
    named = {"asset_class": "etf", "universe": ["SPY", "QQQ"]}
    assert research_batch(named)[:2] == ["SPY", "QQQ"]
    class_only = {"asset_class": "stock", "universe": []}
    assert research_batch(class_only, max_assets=0) == list(canonical_asset_batch("stock"))
    bare = {"universe": []}
    assert research_batch(bare) == blind_batch()


def test_operator_cli_symbols_override_source_scope():
    # An explicit --symbols seed is a manual override that wins over source scope.
    spec = {"asset_class": "stock", "asset_scope": "any", "universe": []}
    basket = research_batch(spec, cli_symbols=["AAPL", "MSFT", "NVDA"], max_assets=2)
    assert basket == ["AAPL", "MSFT"]


def test_legacy_research_symbol_is_ignored_in_favor_of_declared_class(monkeypatch):
    loaded = []
    frame = data._synthetic_ohlcv("AAPL", "2024-01-01", "2025-01-01")

    def fake_market_data(symbol, **_kwargs):
        loaded.append(symbol)
        return frame, classify_symbol(symbol)

    monkeypatch.setattr(orchestrator, "get_market_data", fake_market_data)
    monkeypatch.setattr(orchestrator, "get_sp500_benchmark", lambda *_args, **_kwargs: frame)
    jobs = orchestrator._asset_jobs(
        {"name": "Legacy mismatch", "universe": ["SPY"], "asset_class": "stock"},
        symbols=None,
        assets_per_strategy=0,
        period="7y",
        interval="1d",
        start=None,
        end=None,
        offline=False,
    )
    assert loaded == list(canonical_asset_batch("stock"))
    assert len(jobs) == 50
    assert {job["spec"]["asset_class"] for job in jobs} == {"stock"}


def test_orchestrator_refuses_to_evaluate_a_partial_asset_batch(monkeypatch):
    frame = data._synthetic_ohlcv("AAPL", "2024-01-01", "2025-01-01")

    def fake_market_data(symbol, **_kwargs):
        if symbol == "MSFT":
            raise RuntimeError("temporary provider failure")
        return frame, classify_symbol(symbol)

    monkeypatch.setattr(orchestrator, "get_market_data", fake_market_data)
    jobs = orchestrator._asset_jobs(
        {"name": "Full-batch test", "universe": ["AAPL"], "asset_class": "stock"},
        symbols=["AAPL", "MSFT"],
        assets_per_strategy=2,
        period="1y",
        interval="1d",
        start=None,
        end=None,
        offline=True,
    )

    assert jobs == []


def test_offline_data_is_labeled_synthetic_and_reproducible(tmp_path, monkeypatch):
    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    first, market = data.get_market_data("SPY", period="1y", offline=True)
    second, second_market = data.get_market_data("SPY", period="1y", offline=True)
    assert market.data_provider == second_market.data_provider == "synthetic"
    pd.testing.assert_frame_equal(first, second, check_freq=False)


def test_online_data_failure_does_not_silently_use_synthetic(tmp_path, monkeypatch):
    import yfinance as yf

    monkeypatch.setattr(data, "CACHE_DIR", tmp_path)
    monkeypatch.setattr(yf, "download", lambda **_kwargs: pd.DataFrame())
    with pytest.raises(RuntimeError, match="refusing to backtest synthetic"):
        data.get_market_data("SPY", period="1y", offline=False)
