"""main's research agent: offline curated specs carry a valid template."""
import json

import pytest

from handoff import write_qualified_handoff
from research_agent import DEFAULT_THEMES, propose_strategy, propose_strategy_batch, validate_spec
from strategy_templates import TEMPLATES


def test_offline_propose_returns_template_spec():
    spec = propose_strategy("mean reversion liquid ETFs",
                            use_gemini=False)
    assert spec["template"] in TEMPLATES
    assert isinstance(spec["universe"], list) and spec["universe"]
    assert spec["name"] and spec["family"]


def test_default_themes_all_resolve_offline():
    for theme in DEFAULT_THEMES:
        spec = propose_strategy(theme, use_gemini=False)
        assert spec["template"] in TEMPLATES


def test_handoff_archive_requires_alpha_gate_and_market_outperformance(tmp_path):
    spec = propose_strategy("trend following", use_gemini=False)
    assert write_qualified_handoff(
        spec, {"passed_alpha_gate": True, "beats_market": False}, tmp_path,
    ) is None
    assert write_qualified_handoff(
        spec, {"passed_alpha_gate": False, "beats_market": True}, tmp_path,
    ) is None
    assert not list(tmp_path.glob("*.json"))

    path = write_qualified_handoff(
        spec, {"passed_alpha_gate": True, "beats_market": True}, tmp_path,
    )
    assert path is not None and path.exists()


def test_validate_spec_sanitizes_llm_params_to_template_controls():
    spec = validate_spec({
        "name": "Messy RSI",
        "family": "mean_reversion",
        "universe": ["SPY"],
        "timeframe": "daily",
        "template": "rsi_reversion",
        "entry_rules": "Buy RSI dips.",
        "exit_rules": "Sell on recovery.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": [],
        "rationale": "Mean reversion.",
        "risk_notes": "Can trend lower.",
        "expected_profile": "frequent small trades",
        "params": {"rsi_period": "bad", "reward_risk": 50, "unknown": 123},
        "param_grid": {"rsi_period": [2, "bad", 5], "unknown": [1, 2]},
    })
    assert "unknown" not in spec["params"]
    assert spec["params"]["rsi_period"] == TEMPLATES["rsi_reversion"]["defaults"]["rsi_period"]
    assert spec["params"]["reward_risk"] == 2.0
    assert spec["reward_risk_source"] == "default"
    assert spec["param_grid"] == {"rsi_period": [2, 5]}


def test_missing_holding_basis_uses_signal_exit_not_template_max_hold():
    spec = validate_spec(_brief_spec([]))
    assert spec["holding_period_days"] is None
    assert spec["holding_period_source"] == "signal"
    assert spec["params"]["use_time_exit"] is False
    assert "max_hold" not in spec["param_grid"]


def test_source_time_exit_enables_only_the_required_template_time_stop():
    raw = _brief_spec([])
    raw.update({
        "exit_rules": "Exit after 6 bars if the reversal signal has not fired.",
        "holding_period_days": 6,
        "holding_period_source": "source",
    })
    spec = validate_spec(raw)
    assert spec["holding_period_days"] == 6
    assert spec["holding_period_source"] == "source"
    assert spec["params"]["use_time_exit"] is True
    assert spec["params"]["max_hold"] == 6
    assert spec["time_exit_bars"] == 6
    assert "max_hold" not in spec["param_grid"]


def test_source_day_exit_is_converted_to_daily_bars():
    raw = _brief_spec([])
    raw.update({
        "timeframe": "4h",
        "timeframe_source": "source",
        "exit_rules": "Exit after 2 days if the reversal signal has not fired.",
        "holding_period_days": 2,
        "holding_period_source": "source",
    })
    spec = validate_spec(raw)
    # The 4h source cadence is recorded, but the strategy runs on daily candles,
    # so a 2-day exit is 2 bars.
    assert spec["timeframe"] == "1d"
    assert spec["source_timeframe"] == "4h"
    assert spec["params"]["use_time_exit"] is True
    assert spec["params"]["max_hold"] == 2
    assert spec["time_exit_bars"] == 2


def test_vague_time_stop_never_uses_template_default():
    raw = _brief_spec([])
    raw["exit_rules"] = "Use a time stop if the setup becomes stale."
    spec = validate_spec(raw)
    assert spec["params"]["use_time_exit"] is False
    assert "time_exit_bars" not in spec


def test_every_spec_runs_on_daily_candles_and_keeps_source_cadence():
    intraday = validate_spec(_brief_spec([]) | {
        "timeframe": "4-hour",
        "timeframe_source": "source",
    })
    weekly = validate_spec(_brief_spec([]) | {
        "timeframe": "1d",
        "source_timeframe": "weekly",
        "timeframe_source": "source",
    })
    inferred = validate_spec(_brief_spec([]))
    assert intraday["timeframe"] == weekly["timeframe"] == inferred["timeframe"] == "1d"
    assert intraday["source_timeframe"] == "4h"
    assert intraday["timeframe_source"] == "source"
    assert weekly["source_timeframe"] == "1w"


def test_validate_spec_normalizes_string_indicators_from_gemini():
    spec = validate_spec({
        "name": "Simple Trend",
        "family": "trend",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Buy when fast MA crosses above slow MA.",
        "exit_rules": "Sell on opposite cross.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": ["SMA", "ATR"],
        "rationale": "Trend following.",
        "risk_notes": "Whipsaw risk.",
        "expected_profile": "lower win rate, larger wins",
    })
    assert spec["indicators"] == [
        {"name": "SMA", "params": {}},
        {"name": "ATR", "params": {}},
    ]


def _brief_spec(builder_brief):
    return {
        "name": "Brief Test",
        "family": "mean_reversion",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "rsi_reversion",
        "entry_rules": "Buy RSI dips.",
        "exit_rules": "Sell on recovery.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": [],
        "rationale": "Mean reversion.",
        "risk_notes": "Can trend lower.",
        "expected_profile": "frequent small trades",
        "builder_brief": builder_brief,
    }


def test_validate_spec_bounds_builder_brief():
    spec = validate_spec(_brief_spec(
        ["  stated: stop below the low  ", "", 42, "x" * 500] + [f"item {i}" for i in range(20)]
    ))
    brief = spec["builder_brief"]
    assert brief[0] == "stated: stop below the low"
    assert brief[1] == "42"
    assert len(brief[2]) == 240
    assert len(brief) == 10


def test_validate_spec_defaults_builder_brief_and_evidence():
    spec = validate_spec(_brief_spec("a single string, not a list"))
    assert spec["builder_brief"] == ["a single string, not a list"]
    assert spec["source_evidence"] == ""

    spec = validate_spec(_brief_spec({"not": "a list"}))
    assert spec["builder_brief"] == []


def test_validate_spec_ignores_research_symbols_when_asset_class_is_declared():
    spec = validate_spec({
        "name": "ETF-only Trend",
        "family": "trend",
        "asset_class": "etfs",
        "universe": ["SPY", "ES=F", "AAPL"],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Buy a moving-average cross.",
        "exit_rules": "Sell on the reverse cross.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": ["SMA"],
        "rationale": "ETF trend persistence.",
        "risk_notes": "Whipsaw risk.",
        "expected_profile": "trend following",
    })
    assert spec["asset_class"] == "etf"
    assert spec["universe"] == ["SPY"]
    assert spec["research_symbols"] == ["SPY", "ES=F", "AAPL"]


def test_validate_spec_tests_a_mixed_universe_on_its_majority_class():
    mixed = {
        "name": "Ambiguous Trend",
        "family": "trend",
        "universe": ["SPY", "ES=F"],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Buy a moving-average cross.",
        "exit_rules": "Sell on the reverse cross.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": ["SMA"],
        "rationale": "Trend persistence.",
        "risk_notes": "Whipsaw risk.",
        "expected_profile": "trend following",
    }
    # An undeclared class over a mixed universe used to discard the article's
    # spec for an unrelated curated fallback. It is now tested on the class most
    # of its tickers belong to (ties: the first ticker's), and says so.
    tie = validate_spec(mixed)
    assert tie["asset_class"] == "etf"
    assert tie["research_symbols"] == ["SPY", "ES=F"]
    assert "not supported" in tie["asset_class_note"]
    majority = validate_spec({**mixed, "asset_class": "multi-asset", "universe": ["SPY", "ES=F", "NQ=F"]})
    assert majority["asset_class"] == "future"


def test_validate_spec_reads_a_loose_class_label_only_without_tickers():
    base = {
        "name": "Commodity carry", "family": "trend", "timeframe": "1d",
        "template": "ma_crossover", "entry_rules": "Buy a cross.", "exit_rules": "Sell a cross.",
        "stop_loss": "ATR stop.", "position_sizing": "Risk 1%.", "indicators": ["SMA"],
        "rationale": "Carry.", "risk_notes": "Crowding.", "expected_profile": "trend",
    }
    assert validate_spec({**base, "asset_class": "commodities", "universe": []})["asset_class"] == "future"
    # Named tickers still decide the class: "commodities" over ETFs stays ETF.
    assert validate_spec({**base, "asset_class": "commodities", "universe": ["GLD", "USO"]})["asset_class"] == "etf"
    with pytest.raises(ValueError, match="recognized asset_class"):
        validate_spec({**base, "asset_class": "everything", "universe": []})


def test_batch_reply_with_too_few_specs_keeps_the_ones_it_has(monkeypatch):
    import llm
    from source_scanner import SourceDoc

    docs = [
        SourceDoc(url=f"https://example.com/article-{n}", title=f"Article {n}",
                  source="https://example.com", fetched_at="", text="RSI pullback rules " * 20)
        for n in range(3)
    ]
    one_spec = [{
        "name": "Article RSI", "family": "mean_reversion", "universe": ["SPY"], "timeframe": "1d",
        "template": "rsi_reversion", "entry_rules": "Buy RSI(2) < 10.", "exit_rules": "Sell RSI > 70.",
        "stop_loss": "ATR stop.", "position_sizing": "Risk 1%.", "indicators": ["RSI"],
        "rationale": "Mean reversion.", "risk_notes": "Crash risk.", "expected_profile": "many trades",
        "asset_class": "etf", "source_evidence": "Article 0 buys SPY when RSI(2) drops below 10.",
    }]
    monkeypatch.setattr(llm, "generate", lambda *_args, **_kwargs: json.dumps(one_spec))
    specs = propose_strategy_batch(docs, count=3, use_gemini=True)
    # The reply answered one of three documents. That spec survives; the two
    # unanswered slots get curated fallbacks instead of the whole paid batch
    # being voided by zip(strict=True).
    assert len(specs) == 3
    assert specs[0]["name"] == "Article RSI"
    assert [spec["source_fidelity"] for spec in specs[1:]] == ["curated_fallback"] * 2
    assert [spec["source_url"] for spec in specs] == [doc.url for doc in docs]


def _spec_without_universe(**overrides):
    spec = {
        "name": "Conceptual momentum from a paper",
        "family": "trend",
        "asset_class": "etf",
        "universe": [],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Buy a moving-average cross.",
        "exit_rules": "Sell on the reverse cross.",
        "stop_loss": "ATR stop.",
        "position_sizing": "Risk 1%.",
        "indicators": ["SMA"],
        "rationale": "Cross-sectional momentum.",
        "risk_notes": "Whipsaw risk.",
        "expected_profile": "trend following",
    }
    spec.update(overrides)
    return spec


def test_validate_spec_defaults_empty_universe_from_asset_class():
    # A research-article strategy that names an asset_class but no tickers must
    # default to a liquid seed of that class instead of failing the batch.
    spec = validate_spec(_spec_without_universe(asset_class="etf"))
    assert spec["asset_class"] == "etf"
    assert isinstance(spec["universe"], list) and spec["universe"]
    from market_universe import classify_symbol

    assert classify_symbol(spec["universe"][0]).asset_class == "etf"


def test_validate_spec_still_rejects_when_no_universe_and_no_asset_class():
    with pytest.raises(ValueError):
        validate_spec(_spec_without_universe(asset_class=""))


def test_source_stated_reward_risk_is_preserved():
    base = {
        "name": "Explicit ratio",
        "family": "trend",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Buy the trend.",
        "exit_rules": "Exit at target or reversal.",
        "stop_loss": "One ATR.",
        "position_sizing": "Risk 1%.",
        "indicators": ["SMA"],
        "rationale": "Source strategy.",
        "risk_notes": "Whipsaw.",
        "expected_profile": "profitable trend trades",
        "reward_risk_source": "source",
        "params": {"reward_risk": 1.6},
    }
    spec = validate_spec(base)
    assert spec["params"]["reward_risk"] == 1.6
    assert spec["reward_risk_source"] == "source"


def test_source_gemini_failure_can_refuse_curated_fallback(monkeypatch):
    def fail_gemini(*_args, **_kwargs):
        raise ValueError("bad gemini json")

    monkeypatch.setattr("research_agent._propose_with_gemini", fail_gemini)

    try:
        propose_strategy("source title", use_gemini=True, allow_fallback=False)
    except RuntimeError as exc:
        assert "refusing curated fallback" in str(exc)
    else:
        raise AssertionError("expected source workflow to reject curated fallback")


def test_offline_strategy_batch_returns_exactly_four_specs():
    specs = propose_strategy_batch([], count=4, use_gemini=False)
    assert len(specs) == 4
    assert all(spec["template"] in TEMPLATES for spec in specs)


def test_gemini_batch_requires_specific_article_and_source_evidence(monkeypatch):
    import json
    import llm
    from source_scanner import SourceDoc

    spec = propose_strategy("trend following momentum", use_gemini=False)
    spec["source_evidence"] = "The article defines a moving-average entry and reversal exit."
    monkeypatch.setattr(llm, "generate", lambda *_args, **_kwargs: json.dumps([spec]))
    homepage = SourceDoc(
        url="https://example.com",
        title="Example homepage",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text="moving average trading strategy entry exit " * 30,
    )

    # The requirement is that a homepage/index never yields a MODEL-WRITTEN
    # strategy. This used to be enforced by raising, which voided the whole batch
    # -- and did so AFTER the Gemini call was already paid for, discarding the
    # other three specs with it. Index docs are now filtered at claim time
    # (orchestrator._claim_workflow_source_docs); if one still reaches here the
    # slot is substituted with a curated spec, so the guarantee holds without the
    # collateral loss. See tests/test_index_doc_guard.py.
    specs = propose_strategy_batch([homepage], count=1, use_gemini=True)

    assert len(specs) == 1
    assert specs[0]["name"] != spec["name"]  # the model's spec was NOT used
    assert "Curated fallback" in specs[0]["source_evidence"]


def test_gemini_batch_uses_source_summary_model_ladder(monkeypatch):
    import json
    import llm
    from source_scanner import SourceDoc

    spec = propose_strategy("trend following momentum", use_gemini=False)
    spec["source_evidence"] = "The article defines a moving-average entry and reversal exit."
    captured = {}

    def fake_generate(*_args, **kwargs):
        captured["model_chain"] = kwargs.get("model_chain")
        return json.dumps([spec])

    monkeypatch.setattr(llm, "generate", fake_generate)
    article = SourceDoc(
        url="https://example.com/moving-average-strategy",
        title="Moving-average strategy",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text="moving average trading strategy entry exit " * 30,
    )

    result = propose_strategy_batch([article], count=1, use_gemini=True)

    assert len(result) == 1
    assert captured["model_chain"] == [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
    ]
