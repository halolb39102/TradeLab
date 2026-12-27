"""Reflection delta parsing."""

import json

import reflect


def test_reflect_applies_delta_edits_with_truncated_history():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    rsi_window = 14
    reward_risk = 2.0
    param_ranges = {"rsi_window": [10, 14, 18]}
    def init(self):
        pass
    def next(self):
        if not self.position:
            self.buy()
"""
    seen = {}

    def transport(model, system, prompt):
        seen["model"] = model
        seen["system"] = system
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "add position guard",
            "edits": [{"find": "if not self.position:\n            self.buy()", "replace": "if not self.position and len(self.data) > self.rsi_window:\n            self.buy()"}],
        })

    out = reflect.revise(current, {"is": {}, "oos": {}}, [], transport=transport)

    assert out["hypothesis"] == "add position guard"
    assert "len(self.data) > self.rsi_window" in out["code"]
    assert "edits" in seen["system"]
    assert "immutable asset-class batch" in seen["system"]
    assert "Immediate last failed attempt only" in seen["prompt"]
    # Without a spec the prompt shape is unchanged.
    assert "Source strategy idea" not in seen["prompt"]


def test_reflect_prompt_shows_source_strategy_idea_from_spec():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    spec = {
        "name": "Dip Buyer",
        "entry_rules": "buy 2-day RSI dips",
        "exit_rules": "sell on RSI recovery",
        "stop_loss": "ATR stop below entry",
        "source_evidence": "article trades index ETF pullbacks",
        "builder_brief": ["stated: stop below the signal candle low"],
    }
    reflect.revise(current, {"is": {}, "oos": {}}, [], transport=transport, spec=spec)

    assert "Source strategy idea" in seen["prompt"]
    assert "buy 2-day RSI dips" in seen["prompt"]
    assert "article trades index ETF pullbacks" in seen["prompt"]
    assert "stated: stop below the signal candle low" in seen["prompt"]
    # The idea block leads the prompt; the code block still follows.
    assert seen["prompt"].index("Source strategy idea") < seen["prompt"].index("Current strategy code")


def test_reflect_rejects_manual_numeric_tuning():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    response = json.dumps({
        "hypothesis": "guess a faster number",
        "edits": [{"find": "n = 10", "replace": "n = 8"}],
    })
    try:
        reflect.revise(current, {"is": {}, "oos": {}}, [], transport=lambda *_args: response)
        assert False, "manual numeric edits must be rejected"
    except ValueError as exc:
        assert "manual numeric tuning" in str(exc)


_TUNABLE = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self):
        self.x = self.I(lambda c: c, self.data.Close.s)
    def next(self):
        if not self.position and self.data.Close[-1] > self.x[-1]:
            self.buy()
"""


def test_reflect_allows_widening_param_ranges_grid():
    # Expanding the sandbox sweep grid is the tuner's actual job; the old
    # whole-file literal check rejected it. param_ranges lives in the class body.
    response = json.dumps({
        "hypothesis": "widen the sweep",
        "edits": [{"find": '"n": [8, 10, 12]', "replace": '"n": [6, 12, 18]'}],
    })
    out = reflect.revise(_TUNABLE, {"is": {}, "oos": {}}, [], transport=lambda *_a: response)
    assert "[6, 12, 18]" in out["code"]


def test_reflect_allows_new_tunable_class_attribute():
    # The prompt tells builders to add a new threshold as a class attribute with
    # a param_ranges entry — that must not be rejected as "numeric tuning".
    response = json.dumps({
        "hypothesis": "add a confirmation lookback",
        "edits": [{
            "find": '    param_ranges = {"n": [8, 10, 12]}',
            "replace": '    confirm = 3\n    param_ranges = {"n": [8, 10, 12], "confirm": [2, 3, 4]}',
        }],
    })
    out = reflect.revise(_TUNABLE, {"is": {}, "oos": {}}, [], transport=lambda *_a: response)
    assert "confirm = 3" in out["code"]


def test_reflect_rejects_new_inline_magic_number():
    # A hand-picked threshold buried in next() logic is still forbidden.
    response = json.dumps({
        "hypothesis": "sneak in a magic threshold",
        "edits": [{
            "find": "self.data.Close[-1] > self.x[-1]",
            "replace": "self.data.Close[-1] > self.x[-1] * 1.05",
        }],
    })
    try:
        reflect.revise(_TUNABLE, {"is": {}, "oos": {}}, [], transport=lambda *_a: response)
        assert False, "inline magic numbers must be rejected"
    except ValueError as exc:
        assert "inline numeric literal" in str(exc)


def test_reflect_retries_once_and_recovers_from_a_rejected_edit():
    # A first edit that hard-codes a magic number is rejected, but the bounded
    # in-call retry re-prompts and a clean second edit is accepted — no ValueError,
    # and the retry prompt carries the exact rejection reason back to the model.
    bad = json.dumps({
        "hypothesis": "sneak in a magic threshold",
        "edits": [{
            "find": "self.data.Close[-1] > self.x[-1]",
            "replace": "self.data.Close[-1] > self.x[-1] * 1.05",
        }],
    })
    good = json.dumps({
        "hypothesis": "add a tunable confirmation margin",
        "edits": [{
            "find": '    param_ranges = {"n": [8, 10, 12]}',
            "replace": '    margin = 1\n    param_ranges = {"n": [8, 10, 12], "margin": [1, 2, 3]}',
        }],
    })
    calls: list[str] = []

    def transport(_model, _system, prompt):
        calls.append(prompt)
        return good if len(calls) > 1 else bad

    out = reflect.revise(_TUNABLE, {"is": {}, "oos": {}}, [], transport=transport)
    assert "margin = 1" in out["code"]
    assert len(calls) == 2
    assert "PREVIOUS EDIT WAS REJECTED" in calls[1]
    assert "inline numeric literal" in calls[1]


def test_reflect_retry_is_bounded_to_one_extra_attempt():
    # Two consecutive rejected edits still raise, and the model is asked at most
    # twice (one retry), so a stubborn key never burns unbounded quota.
    bad = json.dumps({
        "hypothesis": "sneak in a magic threshold",
        "edits": [{
            "find": "self.data.Close[-1] > self.x[-1]",
            "replace": "self.data.Close[-1] > self.x[-1] * 1.05",
        }],
    })
    calls: list[str] = []

    def transport(_model, _system, prompt):
        calls.append(prompt)
        return bad

    try:
        reflect.revise(_TUNABLE, {"is": {}, "oos": {}}, [], transport=transport)
        assert False, "a persistently bad edit must still be rejected"
    except ValueError as exc:
        assert "inline numeric literal" in str(exc)
    assert len(calls) == 2


def test_fmt_trade_digest_renders_exit_reasons_and_worst_trades():
    metrics = {
        "sharpe": 0.1,
        "trade_digest": {
            "exit_reasons": {"stop": 8, "tp": 1, "signal": 1},
            "avg_bars_held": 3.2,
            "avg_win_pct": 2.5,
            "avg_loss_pct": -3.1,
            "win_count": 3, "loss_count": 7,
            "worst_trades": [
                {"return_pct": -6.2, "bars_held": 1},
                {"return_pct": -5.1, "bars_held": 2},
            ],
        },
    }
    line = reflect._fmt_trade_digest(metrics)
    assert "80% stop-outs" in line
    assert "10% take-profit" in line
    assert "avg win +2.50%" in line
    assert "avg loss -3.10%" in line
    assert "noise band" in line  # stop-dominant hint
    assert "-6.20% over 1 bars" in line


def test_fmt_trade_digest_empty_without_digest_or_trades():
    assert reflect._fmt_trade_digest({}) == ""
    assert reflect._fmt_trade_digest({"trade_digest": {}}) == ""
    assert reflect._fmt_trade_digest({"trade_digest": {"exit_reasons": {}}}) == ""


def test_reflect_prompt_includes_oos_trade_digest_evidence():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    oos_metrics = {
        "sharpe": -0.2,
        "trade_digest": {
            "exit_reasons": {"stop": 9, "tp": 0, "signal": 1},
            "avg_bars_held": 1.5,
            "avg_win_pct": 1.0,
            "avg_loss_pct": -2.0,
            "win_count": 1, "loss_count": 9,
            "worst_trades": [{"return_pct": -4.0, "bars_held": 0}],
        },
    }
    reflect.revise(current, {"is": {}, "oos": oos_metrics}, [], transport=transport)

    assert "Exit reasons: 90% stop-outs" in seen["prompt"]
    assert "noise band" in seen["prompt"]
    # The digest evidence must accompany, not replace, the aggregate metrics line.
    assert "Out-of-sample metrics:" in seen["prompt"]
    assert seen["prompt"].index("Out-of-sample metrics:") < seen["prompt"].index("Exit reasons:")


def test_reflect_prompt_omits_digest_line_when_absent():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    reflect.revise(current, {"is": {}, "oos": {"sharpe": 0.5}}, [], transport=transport)
    assert "Exit reasons" not in seen["prompt"]


def test_gatekeeper_parses_strict_routing_status():
    out = reflect.gatekeep(
        "from backtesting import Strategy\nclass Strategy_impl(Strategy):\n    def init(self): pass\n    def next(self): pass\n",
        {"is": {}, "oos": {}},
        transport=lambda *_args: '{"status": "ROUTE_TO_TUNER", "reason": "needs numeric tuning"}',
    )
    assert out == {"status": "ROUTE_TO_TUNER", "reason": "needs numeric tuning"}


def test_reflect_prompt_shows_cumulative_builder_audit_trail():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    trials = [
        {"iteration": 0, "builder_role": "architect", "cycle_number": 1,
         "hypothesis": "architect baseline", "accepted": True, "error": "",
         "oos_sharpe": 0.42, "oos_return_pct": 3.1, "oos_trades": 24, "params": {}},
        {"iteration": 1, "builder_role": "debugger", "cycle_number": 1,
         "hypothesis": "widen entry filter", "accepted": False, "error": "",
         "oos_sharpe": 0.31, "oos_return_pct": 2.0, "oos_trades": 19, "params": {}},
        {"iteration": 2, "builder_role": "tuner", "cycle_number": 1,
         "hypothesis": "local parameter sweep", "accepted": True, "error": "",
         "oos_sharpe": 0.55, "oos_return_pct": 4.0, "oos_trades": 27,
         "params": {"fast": 20, "slow": 100}},
        {"iteration": 3, "builder_role": "optimizer", "cycle_number": 1,
         "hypothesis": "bad edit", "accepted": False,
         "error": "OOS: KeyError 'BBU_20_2.0'", "params": {}},
    ]
    reflect.revise(current, {"is": {}, "oos": {}}, [], transport=transport, trials=trials)

    prompt = seen["prompt"]
    assert "Audit trail" in prompt
    # Each builder's outcome is visible to the next one, accepted AND rejected.
    assert "[architect c1] architect baseline -> ACCEPTED" in prompt
    assert "[debugger c1] widen entry filter -> rejected by OOS gate" in prompt
    assert "sandbox-selected params: fast=20, slow=100" in prompt
    assert "ERROR: OOS: KeyError 'BBU_20_2.0'" in prompt
    # The trail supersedes the single-failure line.
    assert "Immediate last failed attempt only" not in prompt


def test_reflect_prompt_keeps_last_failure_shape_without_trials():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    reflect.revise(current, {"is": {}, "oos": {}}, [], transport=transport, trials=[])
    assert "Immediate last failed attempt only" in seen["prompt"]
    assert "Audit trail" not in seen["prompt"]


def test_reflect_prompt_shows_alpha_gate_targets_from_cycle_two_only():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    oos = {"sharpe": 0.4, "return_pct": 2.0, "num_trades": 20, "market_sharpe": 0.83}

    # Cycle 1: no gate-targets block yet.
    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=1)
    assert "Alpha gate" not in seen["prompt"]

    # Cycle 2+: the gate-targets block appears and carries the benchmark Sharpe.
    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=2)
    assert "Alpha gate" in seen["prompt"]
    assert "OOS Sharpe >= 0.5" in seen["prompt"]
    # The benchmark is buy-and-hold of the same assets (not the S&P 500), beaten
    # on return OR, when its Sharpe is positive, on Sharpe.
    assert "a higher Sharpe (benchmark 0.83)" in seen["prompt"]
    assert "S&P 500" not in seen["prompt"]

    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=3)
    assert "Alpha gate" in seen["prompt"]


def test_reflect_prompt_shows_current_standing_with_benchmark_gap():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    # Sharpe clears the 0.5 floor but trails the benchmark's 0.67 AND the
    # strategy under-returns buy-and-hold, so neither benchmark path passes.
    oos = {"return_pct": 2.2, "sharpe": 0.54, "num_trades": 27, "market_sharpe": 0.67,
           "market_return_pct": 5.0}
    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=2)
    prompt = seen["prompt"]
    assert "Current standing" in prompt
    assert "OOS return +2.2% (PASS)" in prompt
    assert "OOS Sharpe 0.54 vs 0.5 floor (PASS)" in prompt
    assert "buy-and-hold benchmark (FAIL" in prompt
    assert "out-Sharpe it by 0.13" in prompt  # the Sharpe gap, to 2 decimals
    assert "out-return it by 2.8 pts" in prompt
    assert "OOS trades 27 per asset (PASS)" in prompt


def test_reflect_benchmark_passes_on_return_even_when_sharpe_trails():
    # beats_market is return OR Sharpe: out-returning buy-and-hold clears the
    # gate, so the prompt must not tell the builder it is failing it.
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    oos = {"return_pct": 9.0, "sharpe": 0.54, "num_trades": 27, "market_sharpe": 0.67,
           "market_return_pct": 5.0, "beats_market": True}
    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=2)
    assert "buy-and-hold benchmark (PASS)" in seen["prompt"]
    assert "[x] Beats its buy-and-hold benchmark" in seen["prompt"]


def test_reflect_prompt_current_standing_has_no_fail_when_all_conditions_pass():
    current = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""
    seen = {}

    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })

    oos = {"return_pct": 5.0, "sharpe": 1.2, "num_trades": 30, "market_sharpe": 0.5}
    reflect.revise(current, {"is": {}, "oos": oos}, [], transport=transport, cycle_number=2)
    prompt = seen["prompt"]
    assert "Current standing" in prompt
    standing_line = next(line for line in prompt.splitlines() if "Current standing" in line)
    assert "FAIL" not in standing_line


_LADDER_CODE = """from backtesting import Strategy
class Strategy_impl(Strategy):
    n = 10
    reward_risk = 2.0
    param_ranges = {"n": [8, 10, 12]}
    def init(self): pass
    def next(self): pass
"""


def _noop_transport(seen):
    def transport(model, system, prompt):
        seen["prompt"] = prompt
        return json.dumps({
            "hypothesis": "noop",
            "edits": [{"find": "def next(self): pass", "replace": "def next(self):\n        pass"}],
        })
    return transport


def test_reflect_cycle_focus_aligns_each_cycle_with_its_gate():
    seen = {}
    transport = _noop_transport(seen)

    reflect.revise(_LADDER_CODE, {"is": {}, "oos": {}}, [], transport=transport, cycle_number=1)
    c1 = seen["prompt"]
    assert "Cycle 1 — Foundational Edge" in c1
    assert "Gate 1" in c1
    assert "positive OOS return" in c1
    # Cycle 1 must not surface the Cycle-2 alpha-gate discard warning.
    assert "Alpha gate" not in c1

    reflect.revise(_LADDER_CODE, {"is": {}, "oos": {}}, [], transport=transport, cycle_number=2)
    c2 = seen["prompt"]
    assert "Cycle 2 — Strategic Metrics" in c2
    assert "Gate 2 · Alpha Gate" in c2
    assert "decay DOWN" in c2 and "decay < 0.75" in c2

    reflect.revise(_LADDER_CODE, {"is": {}, "oos": {}}, [], transport=transport, cycle_number=3)
    c3 = seen["prompt"]
    assert "Cycle 3 — Fine-Tuning to Pass Every Gate" in c3
    assert "Gate 3" in c3
    assert "drawdown better than -25%" in c3


def test_reflect_gate_ladder_names_next_two_unmet_gates():
    seen = {}
    # Return passes; Sharpe and trade-count fail; benchmark fails. Drawdown/decay/
    # expectancy/regime rows are absent (no metric) and must be skipped, not shown
    # as false PASSes.
    oos = {"return_pct": 3.0, "sharpe": 0.3, "num_trades": 12, "market_sharpe": 0.4}
    reflect.revise(_LADDER_CODE, {"is": {}, "oos": oos}, [],
                   transport=_noop_transport(seen), cycle_number=1)
    prompt = seen["prompt"]
    assert "OOS gate ladder" in prompt
    assert "[x] Positive OOS return" in prompt
    assert "[ ] OOS Sharpe >= 0.5" in prompt
    assert "[ ] At least 30 OOS trades" in prompt
    # Absent metrics are skipped, not rendered as passing.
    assert "Drawdown better than -25%" not in prompt
    assert "Positive OOS expectancy" not in prompt
    # The next two unmet rungs are named in pipeline order.
    assert "Your next two gates to clear" in prompt
    assert "(1) OOS Sharpe >= 0.5" in prompt
    assert "then (2) At least 30 OOS trades" in prompt


def test_reflect_gate_ladder_all_met_switches_to_widen_margin():
    seen = {}
    oos = {
        "return_pct": 5.0, "sharpe": 1.2, "max_dd_pct": -10.0, "num_trades": 35,
        "expectancy_pct": 0.5, "bull_trades": 5, "bear_trades": 3, "market_sharpe": 0.5,
    }
    reflect.revise(_LADDER_CODE, {"is": {"sharpe": 1.4}, "oos": oos}, [],
                   transport=_noop_transport(seen), cycle_number=3)
    prompt = seen["prompt"]
    assert "OOS gate ladder" in prompt
    assert "Every listed gate is met" in prompt
    assert "WIDEN the margin" in prompt
    # No unmet rungs, so no "next gate" directive.
    assert "next two gates to clear" not in prompt
    assert "[ ]" not in prompt.split("OOS gate ladder")[1].split("Every listed gate")[0]


def test_reflect_gate_ladder_absent_during_crash_repair():
    seen = {}
    oos = {"return_pct": 3.0, "sharpe": 0.3, "num_trades": 12, "market_sharpe": 0.4}
    reflect.revise(_LADDER_CODE, {"is": {}, "oos": oos}, [],
                   transport=_noop_transport(seen), error="boom: it crashed",
                   cycle_number=2)
    prompt = seen["prompt"]
    # A crash-repair pass fixes the bug; it must not be cluttered with a stale ladder.
    assert "OOS gate ladder" not in prompt
    assert "FAILED to backtest" in prompt


def test_reflect_prompt_shows_per_asset_breakdown_weakest_first():
    seen = {}
    oos = {"return_pct": 3.0, "sharpe": 0.6, "num_trades": 40, "market_sharpe": 0.4}
    current = {
        "is": {}, "oos": oos,
        "per_asset": [
            {"symbol": "SPY", "return_pct": 12.0, "sharpe": 0.9, "num_trades": 22},
            {"symbol": "QQQ", "return_pct": -4.0, "sharpe": -0.1, "num_trades": 18},
            {"symbol": "IWM", "return_pct": 1.0, "sharpe": 0.2, "num_trades": 2},
        ],
    }
    reflect.revise(_LADDER_CODE, current, [], transport=_noop_transport(seen),
                   cycle_number=2)
    prompt = seen["prompt"]
    assert "Per-asset OOS breakdown" in prompt
    assert "2/3 positive" in prompt  # SPY (+12%) and IWM (+1%) positive; QQQ (-4%) not
    # Weakest-first ordering: the -4% QQQ line precedes the +12% SPY line.
    assert prompt.index("QQQ:") < prompt.index("SPY:")
    # The losing asset and the too-few-trades asset are both flagged as dragging.
    assert "QQQ: OOS return -4.0%" in prompt and "dragging the batch gate" in prompt
    # IWM has only 2 trades (< 5 floor) -> flagged even though its return is positive.
    iwm_line = next(ln for ln in prompt.splitlines() if ln.strip().startswith("IWM:"))
    assert "dragging the batch gate" in iwm_line


def test_reflect_prompt_omits_per_asset_block_for_single_asset():
    seen = {}
    current = {"is": {}, "oos": {"return_pct": 3.0, "sharpe": 0.6, "num_trades": 40},
               "per_asset": [{"symbol": "SPY", "return_pct": 12.0, "sharpe": 0.9, "num_trades": 22}]}
    reflect.revise(_LADDER_CODE, current, [], transport=_noop_transport(seen), cycle_number=2)
    assert "Per-asset OOS breakdown" not in seen["prompt"]
