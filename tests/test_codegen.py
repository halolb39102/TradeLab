"""codegen extraction + contract validation (offline, pure functions)."""
from codegen import (
    GOLDEN_EXAMPLE,
    draft,
    extract_code,
    is_mean_reversion,
    spec_to_prompt,
    validate_contract,
    write,
)

GOOD = '''```python
from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self):
        pass
    def next(self):
        pass
```'''


def test_extract_code_pulls_python_block():
    code = extract_code(GOOD)
    assert code.startswith("from backtesting") and "Strategy_impl" in code


def test_validate_accepts_good_contract():
    ok, reason = validate_contract(extract_code(GOOD))
    assert ok, reason


def test_validate_rejects_missing_class():
    ok, reason = validate_contract("def init(self):\n    pass\n")
    assert not ok and "Strategy_impl" in reason


def test_validate_rejects_banned_import():
    bad = ("import os\nfrom backtesting import Strategy\n"
           "class Strategy_impl(Strategy):\n"
           "    def init(self): pass\n    def next(self): pass\n")
    ok, reason = validate_contract(bad)
    assert not ok and "banned" in reason


def test_validate_requires_reward_risk_class_attribute():
    code = ("from backtesting import Strategy\n"
            "class Strategy_impl(Strategy):\n"
            "    def init(self): pass\n    def next(self): pass\n")
    ok, reason = validate_contract(code)
    assert not ok and "reward_risk" in reason


def test_write_uses_transport_and_retries(monkeypatch):
    calls = {"n": 0}

    def transport(model, system, prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return "```python\nclass Wrong: pass\n```"     # fails contract
        return GOOD                                          # repaired

    code = write({"name": "t"}, transport=transport)
    assert "Strategy_impl" in code and calls["n"] == 2


def test_draft_uses_one_call_and_returns_contract_error():
    calls = {"n": 0}

    def transport(model, system, prompt):
        calls["n"] += 1
        return "```python\nclass Wrong: pass\n```"

    code, reason = draft({"name": "t"}, transport=transport)
    assert "class Wrong" in code
    assert "Strategy_impl" in reason
    assert calls["n"] == 1


def test_spec_to_prompt_includes_rules():
    p = spec_to_prompt({
        "name": "S",
        "entry_rules": "buy dips",
        "params": {"reward_risk": 2.5},
        "asset_class": "stock",
        "universe": ["DO_NOT_EXPOSE"],
    })
    assert "buy dips" in p and "Strategy_impl" in p
    assert "reward_risk = 2.5" in p
    assert "do not pass `tp=`" in p
    assert "immutable asset batch" in p
    assert "Commission for this asset class" in p
    assert "DO_NOT_EXPOSE" not in p
    assert "asset_class" not in p


def test_codegen_system_prompt_blocks_lookahead_and_requires_class_params():
    from codegen import SYSTEM_PROMPT

    assert "Never use indicators or calculations that look ahead" in SYSTEM_PROMPT
    assert "top of `Strategy_impl`" in SYSTEM_PROMPT
    assert "param_ranges" in SYSTEM_PROMPT


def test_validate_rejects_missing_parameter_ranges():
    code = extract_code(GOOD).replace('    param_ranges = {"n": [8, 10, 12]}\n', "")
    ok, reason = validate_contract(code)
    assert not ok and "param_ranges" in reason


def test_spec_to_prompt_accepts_string_indicators():
    p = spec_to_prompt({"name": "S", "indicators": ["SMA", "ATR"]})
    assert "Indicators: SMA, ATR" in p


def test_spec_to_prompt_carries_research_context_to_builder():
    p = spec_to_prompt({
        "name": "S",
        "entry_rules": "buy dips",
        "source_evidence": "article buys 2-day RSI dips below 10 on index ETFs",
        "builder_brief": [
            "stated: stop goes one ATR below the signal candle low",
            "inferred: daily bars; signal evaluated at the close",
        ],
        "holding_period_days": 5,
        "holding_period_source": "source",
        "rationale": "panic dips revert",
        "risk_notes": "fails in sustained downtrends",
    })
    assert "article buys 2-day RSI dips" in p
    assert "stop goes one ATR below the signal candle low" in p
    assert "stated:" in p and "inferred:" in p
    assert "~5 calendar days" in p
    assert "panic dips revert" in p
    assert "fails in sustained downtrends" in p


def test_spec_to_prompt_omits_empty_research_context():
    p = spec_to_prompt({"name": "S", "builder_brief": [], "source_evidence": ""})
    assert "Builder brief" not in p
    assert "Source article mechanics" not in p


def test_golden_example_passes_contract():
    ok, reason = validate_contract(GOLDEN_EXAMPLE)
    assert ok, reason


def test_golden_example_is_embedded_in_system_prompt():
    from codegen import SYSTEM_PROMPT

    assert "class Strategy_impl(Strategy)" in SYSTEM_PROMPT
    assert "WORKED EXAMPLE" in SYSTEM_PROMPT


def test_is_mean_reversion_detects_family_label():
    assert is_mean_reversion({"family": "mean_reversion"})
    assert is_mean_reversion({"family": "Mean Reversion"})
    assert not is_mean_reversion({"family": "momentum"})
    assert not is_mean_reversion({"family": "breakout"})
    assert not is_mean_reversion({"family": "trend"})


def test_is_mean_reversion_detects_from_exit_rules():
    assert is_mean_reversion(
        {"family": "n/a", "exit_rules": "close when price reverts back to the mean"}
    )
    assert is_mean_reversion(
        {"family": "systematic", "exit_rules": "exit on a time stop after 5 bars"}
    )
    assert not is_mean_reversion(
        {"family": "momentum", "exit_rules": "trail the stop as the trend extends"}
    )


def test_mean_reversion_spec_prompt_uses_requirement_driven_exit():
    p = spec_to_prompt({
        "name": "Band Fade",
        "family": "mean_reversion",
        "exit_rules": "exit at the middle band",
        "params": {"reward_risk": 2.0},
    })
    assert "REQUIREMENT-DRIVEN" in p
    assert "do not pass `tp=`" in p
    assert "do not add max_hold" in p
    assert "protective stop-loss is still REQUIRED" in p


def test_signal_exit_does_not_gain_an_artificial_bracket():
    p = spec_to_prompt({
        "name": "Trend Rider",
        "family": "momentum",
        "exit_rules": "exit on opposite crossover or stop",
        "params": {"reward_risk": 2.5},
    })
    assert "REQUIREMENT-DRIVEN" in p
    assert "do not pass `tp=`" in p
    assert "do not add max_hold" in p


def test_explicit_target_and_time_exit_are_preserved():
    p = spec_to_prompt({
        "name": "Defined exit",
        "family": "momentum",
        "exit_rules": "Take-profit at a 2.5:1 reward/risk target or exit after 12 bars.",
        "params": {"reward_risk": 2.5},
        "reward_risk_source": "source",
    })
    assert "explicitly require a target" in p
    assert "explicitly require a time exit" in p


def test_validate_contract_accepts_mean_reversion_mode_without_take_profit():
    # Mean-reversion strategy: protective stop-loss + reward_risk attribute but
    # NO take-profit bracket. validate_contract (called with one positional arg,
    # as reflect.py does) must still accept it -- backward compatible.
    code = (
        "from backtesting import Strategy\n"
        "class Strategy_impl(Strategy):\n"
        "    n = 10\n"
        "    reward_risk = 2.0\n"
        "    param_ranges = {'n': [8, 10, 12]}\n"
        "    def init(self):\n"
        "        pass\n"
        "    def next(self):\n"
        "        if not self.position:\n"
        "            self.buy(sl=self.data.Close[-1] * 0.98)\n"
    )
    ok, reason = validate_contract(code)
    assert ok, reason


def test_system_prompt_requires_layered_foundation():
    from codegen import SYSTEM_PROMPT

    assert "FOUNDATIONAL ARCHITECTURE" in SYSTEM_PROMPT
    # The four required layers must be spelled out.
    assert "confirmation" in SYSTEM_PROMPT
    assert "REGIME" in SYSTEM_PROMPT
    assert "VOLATILITY-BASED" in SYSTEM_PROMPT
    # A bare ~20-line single-signal draft is explicitly rejected.
    assert "20-line" in SYSTEM_PROMPT


def test_spec_to_prompt_requires_layered_foundation():
    p = spec_to_prompt({"name": "S", "entry_rules": "buy dips"})
    assert "COMPLETE, LAYERED system" in p
    assert "market-regime/trend filter" in p
    assert "not a bare one-indicator rule" in p


def test_golden_example_is_layered():
    # The few-shot must demonstrate all four layers so drafts imitate the depth,
    # not a bare crossover.
    for marker in ("Layer 1", "Layer 2", "Layer 3", "Layer 4"):
        assert marker in GOLDEN_EXAMPLE
    assert "ema_trend" in GOLDEN_EXAMPLE          # regime filter
    assert "adx" in GOLDEN_EXAMPLE                # independent confirmation
    assert "atr" in GOLDEN_EXAMPLE                # volatility risk
    # Entry requires every layer to agree.
    assert "trigger and in_uptrend and trend_strong" in GOLDEN_EXAMPLE


def test_spec_brief_summarizes_idea_for_revisers():
    from codegen import spec_brief

    brief = spec_brief({
        "name": "Dip Buyer",
        "family": "mean_reversion",
        "entry_rules": "buy dips",
        "exit_rules": "sell strength",
        "stop_loss": "ATR stop",
        "source_evidence": "mechanics paraphrase",
        "builder_brief": ["stated: watch the daily close"],
    })
    assert "Dip Buyer" in brief and "buy dips" in brief
    assert "mechanics paraphrase" in brief
    assert "stated: watch the daily close" in brief
    assert len(brief) <= 1500
