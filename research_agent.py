"""
Research Agent.

By default this produces deterministic, codifiable strategy specs from a small
curated library. It can also ask Gemini for strict JSON specs, using
public source snippets gathered by source_scanner.py.
"""
from __future__ import annotations

import json
import hashlib
import math
import re
import time
from copy import deepcopy
from pathlib import Path
from typing import Any

from builder_agent import STRATEGY_TIMEFRAME, canonical_signal_timeframe
from lessons import lessons_digest
from market_universe import (
    ASSET_CLASSES,
    ASSET_SCOPES,
    canonical_asset_batch,
    classify_symbol,
    resolve_asset_class,
    resolve_asset_scope,
)
from site_profiles import focused_excerpt, reading_hint
from strategy_templates import TEMPLATES, default_grid, default_params

SYSTEM_PROMPT = """You are a quantitative research analyst.
Extract ONE concrete, fully specified trading strategy from the supplied source.
Use only the specific supplied article. Do not treat a homepage, category page,
repository README, or link collection as a strategy source. Do not invent a
generic benchmark strategy when the article lacks mechanical trading content.

Rules MUST be mechanical and codifiable.
Use one of these templates only: ma_crossover, rsi_reversion, bollinger_reversion,
donchian_breakout, volume_momentum.
Return a conservative long-only strategy with explicit entry, exit,
stop-loss, position-sizing, reward:risk, rationale, and risk notes.
Every strategy runs on 1-day (daily) candlesticks: set `timeframe` to `1d` and
express all rules, lookbacks, holds and exits in daily bars. When the source
states a different cadence (intraday, hourly, weekly, monthly), translate its
mechanics faithfully onto daily bars and record the source's own cadence in
`source_timeframe`; set `timeframe_source` to `source` when stated, otherwise
`inferred` and explain the inference in source_evidence.
Seek strategies with strong profitability and a high win rate, but never chase
win rate alone: preserve positive expectancy, enough OOS trades, controlled
drawdown, and the strategy's reward:risk structure.
For academic or institutional empirical research, prefer a source-defined
signal, predictor, ranking, portfolio-formation, rebalance, risk, or execution
rule. Pure theory is also allowed when it describes a financial mechanism or a
transferable time-series/statistical method that can motivate a falsifiable
trading hypothesis. Translate it conservatively into the closest allowed
template. Mark every theory-derived signal, threshold, market choice, direction,
and trade-management rule as `inferred:` in builder_brief; never claim the source
tested, stated, or profited from an inferred rule. Use default bounded parameters
when theory supplies no values, and say so in source_evidence.
If the source explicitly states a reward:risk ratio, preserve it and set
`reward_risk_source` to `source`. If it does not, use at least 2.0 reward for
1.0 risk and set `reward_risk_source` to `default`.
Do not copy source code from the source material. Extract the trading idea only.
Return STRICT JSON only, no prose."""

GEMINI_CACHE_DIR = Path("research_corpus/gemini_cache")
GEMINI_MIN_SECONDS_BETWEEN_CALLS = 7.0
_LAST_GEMINI_CALL_AT: dict[str, float] = {}

# The source scanner already caps stored article text at 16k chars
# (source_scanner._clean_text max_chars=16_000). Reading the whole stored
# article -- not a head-biased excerpt -- is what keeps mid/late-article
# mechanics (rule tables, exit logic, stated parameters) from being truncated
# away before the model ever sees them. `focused_excerpt` returns the text
# unchanged once the budget >= len(text), so this makes it a full-article
# pass-through for every normal doc while still degrading gracefully on a
# pathologically long one. gemini flash-lite's ~1M-token window makes even a
# multi-doc batch at full length trivially in-context; the binding free-tier
# limit here is requests/day, not tokens.
FULL_ARTICLE_CHARS = 16_000

REQUIRED_KEYS = {
    "name",
    "family",
    "universe",
    "timeframe",
    "template",
    "entry_rules",
    "exit_rules",
    "stop_loss",
    "position_sizing",
    "indicators",
    "rationale",
    "risk_notes",
    "expected_profile",
}
CURATED_SPECS: dict[str, dict[str, Any]] = {
    "mean reversion liquid ETFs": {
        "name": "RSI Pullback in Uptrend",
        "family": "mean_reversion",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "rsi_reversion",
        "entry_rules": "Enter long when RSI is oversold while price remains above the long-term trend filter.",
        "exit_rules": "Exit when RSI normalizes, the ATR stop/target is hit, or max hold expires.",
        "stop_loss": "Initial stop at ATR multiple below entry; no averaging down.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "RSI", "params": {"period": 5}}, {"name": "SMA", "params": {"period": 200}}],
        "rationale": "Liquid ETFs often mean-revert after short-term panic moves when the long-term trend remains intact.",
        "risk_notes": "Can fail during regime shifts when pullbacks become sustained downtrends.",
        "expected_profile": "moderate return, moderate risk, many small trades",
    },
    "trend following momentum": {
        "name": "Moving Average Trend Crossover",
        "family": "trend",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "ma_crossover",
        "entry_rules": "Enter long when the fast moving average crosses above the slow moving average.",
        "exit_rules": "Exit when the fast moving average crosses below the slow average or risk exits fire.",
        "stop_loss": "ATR stop with optional trailing stop.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "SMA", "params": {"fast": 20, "slow": 100}}, {"name": "ATR", "params": {"period": 14}}],
        "rationale": "Trend persistence can compensate for lower win rates through larger average wins.",
        "risk_notes": "Whipsaws in sideways markets can create strings of small losses.",
        "expected_profile": "lower win rate, higher payoff skew, moderate drawdown",
    },
    "rsi reversal": {
        "name": "Fast RSI Reversal",
        "family": "mean_reversion",
        "universe": ["QQQ"],
        "timeframe": "1d",
        "template": "rsi_reversion",
        "entry_rules": "Enter long after a fast RSI oversold print inside a long-term uptrend.",
        "exit_rules": "Exit on RSI recovery, ATR stop/target, or max hold.",
        "stop_loss": "ATR stop below entry; no martingale or position averaging.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "RSI", "params": {"period": 2}}, {"name": "SMA", "params": {"period": 200}}],
        "rationale": "Large-cap growth ETFs often snap back after short volatility shocks.",
        "risk_notes": "High historical win rate can hide crash exposure; OOS drawdown is critical.",
        "expected_profile": "high trade frequency, moderate risk",
    },
    "breakout with volume filter": {
        "name": "Volume Confirmed Momentum",
        "family": "momentum",
        "universe": ["QQQ"],
        "timeframe": "1d",
        "template": "volume_momentum",
        "entry_rules": "Enter long when lookback momentum is positive, price is above trend, and volume expands.",
        "exit_rules": "Exit when momentum turns negative, trend weakens, or ATR risk exits fire.",
        "stop_loss": "ATR stop with trailing stop.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "Momentum", "params": {"lookback": 20}}, {"name": "Volume ratio", "params": {"window": 20}}],
        "rationale": "Breakouts with participation have better odds than price-only breakouts.",
        "risk_notes": "False breakouts are common around earnings or macro event gaps.",
        "expected_profile": "medium return, medium/high risk",
    },
    "donchian breakout": {
        "name": "Donchian Channel Breakout",
        "family": "breakout",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "donchian_breakout",
        "entry_rules": "Enter long on a close above the prior upper Donchian channel.",
        "exit_rules": "Exit on a close below the lower exit channel or risk exits.",
        "stop_loss": "Wide ATR stop with trailing stop to let winners run.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "Donchian channel", "params": {"entry": 55, "exit": 20}}],
        "rationale": "Simple breakout systems can capture persistent directional moves.",
        "risk_notes": "Long flat periods and false starts can degrade Sharpe.",
        "expected_profile": "low win rate, larger average wins, moderate/high drawdown",
    },
    "bollinger reversion": {
        "name": "Bollinger Band Reversion",
        "family": "mean_reversion",
        "universe": ["SPY"],
        "timeframe": "1d",
        "template": "bollinger_reversion",
        "entry_rules": "Enter long below the lower Bollinger band while above the trend filter.",
        "exit_rules": "Exit near the moving average, at the ATR stop/target, or max hold.",
        "stop_loss": "ATR stop below entry; no averaging down.",
        "position_sizing": "Risk 1% of equity per trade, capped at 100% notional exposure.",
        "indicators": [{"name": "Bollinger Bands", "params": {"window": 20, "std": 2.0}}],
        "rationale": "Oversold deviations inside broad uptrends can revert toward the local mean.",
        "risk_notes": "Band breaks can become persistent trend breakdowns.",
        "expected_profile": "moderate win rate, moderate drawdown",
    },
}

DEFAULT_THEMES = [
    "mean reversion liquid ETFs",
    "trend following momentum",
    "breakout with volume filter",
    "donchian breakout",
    "bollinger reversion",
]


def _extract_json(text: str) -> dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("No JSON object found in model response.")
    return json.loads(text[start : end + 1])


def _extract_json_payload(text: str) -> Any:
    object_start = text.find("{")
    array_start = text.find("[")
    starts = [idx for idx in (object_start, array_start) if idx >= 0]
    if not starts:
        raise ValueError("No JSON payload found in model response.")
    start = min(starts)
    end_char = "}" if text[start] == "{" else "]"
    end = text.rfind(end_char)
    if end <= start:
        raise ValueError("Incomplete JSON payload in model response.")
    return json.loads(text[start : end + 1])


# Keys the model must return beyond REQUIRED_KEYS (which validate_spec enforces
# for every spec, curated ones included). The batch validator rejects a spec
# without article-specific source_evidence, so it has to appear in the schema the
# model sees: leaving it out of `required_keys` made models drop it, and 223
# logged research specs were replaced by curated fallbacks for that alone.
MODEL_REQUIRED_KEYS = REQUIRED_KEYS | {
    "asset_class", "asset_scope", "source_evidence", "builder_brief",
    "params", "reward_risk_source", "holding_period_source", "source_url", "source_title",
}


def _schema_hint() -> dict[str, Any]:
    return {
        "required_keys": sorted(MODEL_REQUIRED_KEYS),
        "asset_classes": sorted(ASSET_CLASSES),
        "asset_scopes": sorted(ASSET_SCOPES),
        "reward_risk_source_values": ["source", "default"],
        "holding_period_source_values": ["source", "signal"],
        "timeframe_values": [STRATEGY_TIMEFRAME],
        "timeframe_source_values": ["source", "inferred"],
        "templates": sorted(TEMPLATES),
        "example_params": {name: TEMPLATES[name]["defaults"] for name in TEMPLATES},
        "example_param_grid": {name: TEMPLATES[name]["grid"] for name in TEMPLATES},
        "allowed_symbols": [
            "SPY",
            "QQQ",
            "IWM",
            "TLT",
            "GLD",
            "AAPL",
            "MSFT",
            "NVDA",
            "ES=F",
            "NQ=F",
            "CL=F",
            "GC=F",
            "BTC/USDT",
            "ETH/USDT",
            "SOL/USDT",
            "EURUSD=X",
            "GBPUSD=X",
            "USDJPY=X",
            "AUDUSD=X",
        ],
    }


def _coerce_param_value(value: Any, default: Any) -> Any:
    if isinstance(default, bool):
        return value if isinstance(value, bool) else default
    if isinstance(default, int) and not isinstance(default, bool):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return max(1, int(round(value)))
        return default
    if isinstance(default, float):
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            out = float(value)
            if not (-1_000_000.0 < out < 1_000_000.0):
                return default
            if out <= 0 and default > 0:
                return default
            return out
        return default
    return value if isinstance(value, type(default)) else default


def _duration_to_signal_bars(value: float, unit: str, timeframe: str) -> int | None:
    """Translate a source-stated duration to bars at its required signal cadence."""
    unit_minutes = {
        "minute": 1,
        "minutes": 1,
        "min": 1,
        "mins": 1,
        "hour": 60,
        "hours": 60,
        "hr": 60,
        "hrs": 60,
        "day": 24 * 60,
        "days": 24 * 60,
        "week": 7 * 24 * 60,
        "weeks": 7 * 24 * 60,
        "month": 30 * 24 * 60,
        "months": 30 * 24 * 60,
    }
    cadence_minutes: int | None = None
    minute_match = re.fullmatch(r"(\d+)m", timeframe)
    hour_match = re.fullmatch(r"(\d+)h", timeframe)
    if minute_match:
        cadence_minutes = int(minute_match.group(1))
    elif hour_match:
        cadence_minutes = int(hour_match.group(1)) * 60
    else:
        cadence_minutes = {
            "1d": 24 * 60,
            "1w": 7 * 24 * 60,
            "1mo": 30 * 24 * 60,
            "3mo": 90 * 24 * 60,
        }.get(timeframe)
    duration_minutes = unit_minutes.get(unit)
    if not cadence_minutes or not duration_minutes or value <= 0:
        return None
    return max(1, math.ceil(value * duration_minutes / cadence_minutes))


def _sanitize_template_controls(template: str, spec: dict[str, Any]) -> None:
    defaults = default_params(template)
    merged = deepcopy(defaults)
    incoming = spec.get("params") or {}
    if isinstance(incoming, dict):
        for key, value in incoming.items():
            if key in defaults:
                merged[key] = _coerce_param_value(value, defaults[key])
    reward_risk_source = str(spec.get("reward_risk_source", "default")).strip().lower()
    if reward_risk_source in {"source", "explicit", "research"}:
        merged["reward_risk"] = min(10.0, max(0.5, float(merged.get("reward_risk", 2.0))))
        spec["reward_risk_source"] = "source"
    else:
        merged["reward_risk"] = 2.0
        spec["reward_risk_source"] = "default"
    exit_requirements = " ".join(str(spec.get(key) or "") for key in (
        "exit_rules", "stop_loss", "source_evidence",
    )).lower()
    # The bounded template runner supports safety stops universally, but profit
    # targets and time exits only when the strategy requirements actually call
    # for them. Template defaults may size an enabled rule; they may not invent it.
    time_exit_match = re.search(
        r"\b(?:time stop|max(?:imum)? hold|after \d+(?:\.\d+)? "
        r"(?:bars?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?)|"
        r"hold for \d+(?:\.\d+)?|fixed holding)\b",
        exit_requirements,
    )
    merged["use_profit_target"] = bool(re.search(
        r"\b(?:take[- ]?profit|profit target|price target|target at|target or|"
        r"reward\s*[:/-]\s*risk|risk\s*[:/-]\s*reward)\b",
        exit_requirements,
    ))
    required_bars: int | None = None
    supplied_bars = spec.get("time_exit_bars")
    try:
        supplied = int(float(supplied_bars))
        if supplied > 0:
            required_bars = supplied
    except (TypeError, ValueError):
        pass
    explicit_duration = re.search(
        r"\b(?:after|hold for|max(?:imum)? hold(?: of)?|time stop(?: of)?)\s+"
        r"(\d+(?:\.\d+)?)\s+"
        r"(bars?|minutes?|mins?|hours?|hrs?|days?|weeks?|months?)\b",
        exit_requirements,
    )
    if required_bars is None and explicit_duration:
        value = float(explicit_duration.group(1))
        unit = explicit_duration.group(2)
        if unit.startswith("bar"):
            required_bars = max(1, int(round(value)))
        else:
            required_bars = _duration_to_signal_bars(
                value,
                unit,
                str(spec.get("timeframe") or "1d"),
            )
    if required_bars is None and time_exit_match:
        # A source-derived typical holding estimate may size an explicitly
        # required time stop, but it never creates a time stop by itself.
        try:
            holding_days = float(spec.get("holding_period_days"))
        except (TypeError, ValueError):
            holding_days = 0.0
        if spec.get("holding_period_source") == "source" and holding_days > 0:
            required_bars = _duration_to_signal_bars(
                holding_days,
                "days",
                str(spec.get("timeframe") or "1d"),
            )
    # A vague "time stop" with no duration is not executable evidence. Most
    # importantly, never fill it with a template's historical max_hold default.
    merged["use_time_exit"] = bool(time_exit_match and required_bars)
    if merged["use_time_exit"] and required_bars is not None:
        merged["max_hold"] = max(1, required_bars)
        spec["time_exit_bars"] = merged["max_hold"]
    else:
        spec.pop("time_exit_bars", None)
    spec["params"] = merged

    default_grid_values = default_grid(template)
    # A stated exit duration is a requirement, not an optimization knob; and
    # when no time exit exists max_hold is irrelevant. Never sweep it.
    default_grid_values.pop("max_hold", None)
    sanitized_grid: dict[str, list[Any]] = {}
    incoming_grid = spec.get("param_grid") or {}
    if isinstance(incoming_grid, dict):
        for key, values in incoming_grid.items():
            if key not in default_grid_values or key not in defaults or not isinstance(values, list):
                continue
            cleaned = [_coerce_param_value(value, defaults[key]) for value in values[:5]]
            deduped = []
            for value in cleaned:
                if value not in deduped:
                    deduped.append(value)
            if deduped:
                sanitized_grid[key] = deduped
    sanitized_grid.pop("max_hold", None)
    spec["param_grid"] = sanitized_grid or default_grid_values


def _sanitize_builder_brief(spec: dict[str, Any]) -> None:
    """Bound the builder_brief to a small list of short strings (or [])."""
    brief = spec.get("builder_brief")
    if isinstance(brief, str):
        brief = [brief]
    if not isinstance(brief, list):
        brief = []
    cleaned: list[str] = []
    for item in brief:
        text = str(item).strip()
        if text:
            cleaned.append(text[:240])
        if len(cleaned) >= 10:
            break
    spec["builder_brief"] = cleaned


def _timeframe_from_requirements(spec: dict[str, Any]) -> str:
    """Infer cadence from recorded mechanics only when the source did not state it."""
    brief = " ".join(str(item) for item in (spec.get("builder_brief") or []))
    text = " ".join(str(spec.get(key) or "") for key in (
        "entry_rules", "exit_rules", "source_evidence", "rationale",
    )) + " " + brief
    lowered = text.lower()
    patterns = (
        (r"\b(\d+)\s*(?:minute|min|m)\b", "m"),
        (r"\b(\d+)\s*(?:hour|hr|h)\b", "h"),
    )
    for pattern, suffix in patterns:
        match = re.search(pattern, lowered)
        if match:
            return canonical_signal_timeframe(f"{match.group(1)}{suffix}")
    if any(word in lowered for word in ("intraday", "day trade", "session close", "opening range")):
        return "1h"
    if any(word in lowered for word in ("weekly", "each week", "week close", "weekly rebalance")):
        return "1w"
    if any(word in lowered for word in ("monthly", "each month", "month end", "monthly rebalance")):
        return "1mo"
    if any(word in lowered for word in ("quarterly", "each quarter", "quarter end")):
        return "3mo"
    return "1d"


def _sanitize_indicators(spec: dict[str, Any]) -> None:
    indicators = spec.get("indicators") or []
    if not isinstance(indicators, list):
        indicators = [indicators]
    normalized: list[dict[str, Any]] = []
    for indicator in indicators:
        if isinstance(indicator, dict):
            name = str(indicator.get("name") or indicator.get("indicator") or "").strip()
            params = indicator.get("params") if isinstance(indicator.get("params"), dict) else {}
            if name:
                normalized.append({"name": name, "params": params})
        elif isinstance(indicator, str):
            name = indicator.strip()
            if name:
                normalized.append({"name": name, "params": {}})
    spec["indicators"] = normalized


def classify_source_fidelity(spec: dict[str, Any]) -> tuple[str, str]:
    """Label how faithfully a spec reflects its source article.

    Returns ``(fidelity, note)`` where fidelity is one of:
      * ``article_grounded`` -- the source itself states the entry/exit mechanism.
      * ``inferred`` -- the researcher fabricated the core rules because the
        source disclosed no codifiable mechanism (paywalled/marketing/theory).

    Curated-template substitutions are tagged ``curated_fallback`` by the caller
    (see :func:`_curated_for_theme`), not here. The signal is the
    ``stated:``/``inferred:`` prefixes the research prompt requires on every
    builder_brief item (and often on entry/exit rules). When provenance is
    unclear we default to ``inferred`` so nothing is over-credited as
    article-validated.
    """
    def _pref(text: Any, tag: str) -> bool:
        return str(text or "").strip().lower().startswith(tag)

    brief = [str(item) for item in (spec.get("builder_brief") or [])]
    stated = sum(_pref(item, "stated:") for item in brief)
    inferred = sum(_pref(item, "inferred:") for item in brief)
    entry_inferred = _pref(spec.get("entry_rules"), "inferred:")
    exit_inferred = _pref(spec.get("exit_rules"), "inferred:")
    entry_stated = _pref(spec.get("entry_rules"), "stated:")
    exit_stated = _pref(spec.get("exit_rules"), "stated:")

    if entry_inferred or exit_inferred or (inferred and inferred >= stated):
        return "inferred", (
            "Core entry/exit rules are researcher-inferred; the source disclosed no "
            f"codifiable mechanism ({stated} stated / {inferred} inferred brief items). "
            "NOT article-validated."
        )
    if (entry_stated or exit_stated or stated > 0) and inferred == 0:
        return "article_grounded", (
            f"Entry/exit rules stated by the source ({stated} stated brief items, "
            "no inferred core rules)."
        )
    if stated > inferred:
        return "article_grounded", (
            f"Rules predominantly stated by the source ({stated} stated / {inferred} "
            "inferred brief items)."
        )
    return "inferred", (
        "Provenance unclear; the source's core rules are not clearly stated. "
        "Treated as NOT article-validated."
    )


# Last-resort readings of unsupported class labels. Used only when the source
# names no ticker to infer a class from, so they never override the instruments
# an article actually traded (e.g. "commodities" over GLD/USO stays ETF).
_LOOSE_CLASS_LABELS = {
    "commodity": "future", "commodities": "future",
    "bond": "etf", "bonds": "etf", "fixed income": "etf", "treasuries": "etf",
    "index": "etf", "indices": "etf", "indexes": "etf", "equity index": "etf",
    "share": "stock", "shares": "stock",
    "coin": "crypto", "coins": "crypto", "token": "crypto", "tokens": "crypto",
    "digital assets": "crypto",
}


def _majority_asset_class(universe: list[Any]) -> str | None:
    """The asset class most of ``universe`` belongs to (ties: first symbol's class)."""
    classes = [
        classify_symbol(str(symbol)).asset_class
        for symbol in universe
        if str(symbol).strip()
    ]
    if not classes:
        return None
    counts: dict[str, int] = {}
    for asset_class in classes:
        counts[asset_class] = counts.get(asset_class, 0) + 1
    best = max(counts.values())
    return next(asset_class for asset_class in classes if counts[asset_class] == best)


def validate_spec(spec: dict[str, Any]) -> dict[str, Any]:
    spec = deepcopy(spec)
    if "family" not in spec and spec.get("template") in TEMPLATES:
        spec["family"] = TEMPLATES[spec["template"]]["family"]
    missing = sorted(REQUIRED_KEYS - set(spec))
    if missing:
        raise ValueError(f"Strategy spec missing keys: {missing}")
    template = spec["template"]
    if template not in TEMPLATES:
        raise ValueError(f"Unsupported template {template!r}; choose from {sorted(TEMPLATES)}")
    # A model that proposes a strategy from a research article (e.g. an arXiv
    # paper) often describes the concept and asset_class but omits concrete
    # tickers. Treat a missing/empty/non-list universe as "unspecified". When a
    # class is present it is authoritative; symbols remain research notes and
    # never select or mutate the runtime's code-owned asset batch.
    universe = spec["universe"] if isinstance(spec["universe"], list) else []

    normalized = deepcopy(spec)
    normalized["universe"] = universe
    normalized["family"] = TEMPLATES[template]["family"]
    try:
        intended_class = resolve_asset_class(normalized.get("asset_class"), universe)
    except ValueError:
        # An unsupported declared class ("multi-asset", "commodities") over a
        # universe that names several classes used to discard the spec for a
        # curated fallback (236 logged times). Keep the article's idea and test
        # it on the class most of its own tickers belong to.
        declared = str(normalized.get("asset_class") or "").strip().lower().replace("_", " ")
        intended_class = _majority_asset_class(universe) or _LOOSE_CLASS_LABELS.get(declared)
        if intended_class is None:
            raise
        normalized["asset_class_note"] = (
            f"declared asset_class {normalized.get('asset_class')!r} is not supported; "
            f"tested as {intended_class!r}"
            + (", the class most of the source's tickers belong to" if universe else "")
        )
    # Gemini's symbols are research notes only. Persist them for traceability,
    # but give builders a deterministic code-owned seed from the selected class;
    # the runtime later expands that class to its exact canonical full batch.
    previous_research_symbols = normalized.get("research_symbols")
    normalized["research_symbols"] = (
        [str(symbol) for symbol in previous_research_symbols]
        if isinstance(previous_research_symbols, list)
        else [str(symbol) for symbol in universe]
    )
    normalized["universe"] = [canonical_asset_batch(intended_class)[0]]
    normalized["asset_class"] = intended_class
    # How specifically the source named its market drives the test batch: its own
    # tickers, the whole class, or a blind cross-asset sampler. Resolve from the
    # model's declared scope, falling back to inference for legacy specs.
    normalized["asset_scope"] = resolve_asset_scope(normalized)
    # Holding duration is planning metadata, never an invented exit rule. Keep
    # it only when the source supplied a usable basis. Otherwise the strategy's
    # stated signal/stop exit controls the position and the ordinary history
    # fallback is used; do not display a template max_hold as expected behavior.
    holding_source = str(normalized.get("holding_period_source") or "").strip().lower()
    try:
        holding_days = float(normalized.get("holding_period_days"))
        if not holding_days > 0 or holding_source not in {"source", "explicit", "research"}:
            raise ValueError
        normalized["holding_period_source"] = "source"
    except (TypeError, ValueError):
        holding_days = None
        normalized["holding_period_source"] = "signal"
    normalized["holding_period_days"] = holding_days
    timeframe_source = str(normalized.get("timeframe_source") or "").strip().lower()
    supplied_timeframe = str(normalized.get("timeframe") or "").strip()
    supplied_source_timeframe = str(normalized.get("source_timeframe") or "").strip()
    if supplied_source_timeframe:
        source_timeframe = canonical_signal_timeframe(supplied_source_timeframe)
    elif supplied_timeframe:
        source_timeframe = canonical_signal_timeframe(supplied_timeframe)
    else:
        source_timeframe = _timeframe_from_requirements(normalized)
    normalized["timeframe_source"] = "source" if (
        (supplied_timeframe or supplied_source_timeframe)
        and timeframe_source in {"source", "explicit", "research"}
    ) else "inferred"
    # The source's cadence is kept for the record; the strategy itself always
    # trades (and is backtested) on daily candles.
    normalized["source_timeframe"] = source_timeframe
    normalized["timeframe"] = STRATEGY_TIMEFRAME
    _sanitize_template_controls(template, normalized)
    _sanitize_indicators(normalized)
    _sanitize_builder_brief(normalized)
    normalized.setdefault("source_url", "")
    normalized.setdefault("source_title", "")
    normalized.setdefault("source_evidence", "")
    fidelity, fidelity_note = classify_source_fidelity(normalized)
    normalized["source_fidelity"] = fidelity
    normalized["source_fidelity_note"] = fidelity_note
    return normalized


def _source_prompt(theme: str, source_doc: Any | None = None) -> str:
    source_block = ""
    if source_doc is not None:
        title = getattr(source_doc, "title", "") if not isinstance(source_doc, dict) else source_doc.get("title", "")
        url = getattr(source_doc, "url", "") if not isinstance(source_doc, dict) else source_doc.get("url", "")
        text = getattr(source_doc, "text", "") if not isinstance(source_doc, dict) else source_doc.get("text", "")
        hint = reading_hint(url)
        hint_line = f"Reading guide for this site: {hint}\n" if hint else ""
        source_block = f"""
Source title: {title}
Source URL: {url}
{hint_line}Source article (full stored text; read all of it before extracting the rules):
{focused_excerpt(text, FULL_ARTICLE_CHARS, url=url)}
"""
    digest = lessons_digest()
    lessons_block = f"\n{digest}\n" if digest else ""
    return (
        f"Theme: {theme}\n"
        f"Schema hint: {json.dumps(_schema_hint())}\n"
        f"{lessons_block}"
        f"{source_block}\n"
        "Return one JSON object with these additional constraints:\n"
        "- Choose the template that best matches the source idea; do not mix templates.\n"
        "- Include `params` using only parameters from the chosen template defaults.\n"
        "- Include `param_grid` using only small bounded ranges from the chosen template grid.\n"
        "- If the source explicitly states reward:risk, preserve it in params.reward_risk and set reward_risk_source=`source`.\n"
        "- Otherwise set params.reward_risk=2.0 and reward_risk_source=`default`; never infer a lower ratio.\n"
        "- Identify the market actually traded by empirical source rules, not an incidental benchmark. For pure theory with no market, use asset_scope=`any`, leave universe empty, and label the eventual market mapping inferred.\n"
        "- Include `asset_class` as exactly one of stock, etf, future, crypto, or forex for that traded market.\n"
        "- Include `asset_scope`: `specific` if the source's rules target named tickers (list them in `universe`); "
        "`class` if it targets the asset class broadly with no specific tickers; `any` if the source is asset-agnostic / names no market.\n"
        "- `universe` lists the source's own tickers when asset_scope is `specific` (used as the test batch); otherwise [] or incidental examples.\n"
        "- Include `holding_period_days`: your best estimate, in calendar days, of how long the source's own "
        "rules typically hold one trade open (from its stated hold/exit/rebalance logic), and set "
        "holding_period_source=`source`. If the source gives no usable basis, omit it and set holding_period_source=`signal`; "
        "the builder must then exit from the stated signal/stop rules, not an invented time limit.\n"
        "- If and only if the source explicitly requires a fixed-duration exit, include `time_exit_bars` converted "
        "to the strategy's signal timeframe. Otherwise omit it; a typical holding estimate is not an exit deadline.\n"
        "- Set `timeframe` to `1d`: every strategy is built and backtested on 1-day candlesticks. Translate the source's "
        "rules onto daily bars, and record the source's own stated cadence in `source_timeframe` with `timeframe_source` "
        "`source` when stated or `inferred` when derived from the mechanics.\n"
        "- In `source_evidence`, state which instrument/market the source applies to. For pure theory, explicitly say it states no traded market and summarize the theoretical mechanism that motivates the inferred hypothesis.\n"
        "- Include `builder_brief`: 3-10 short strings covering everything a code-writing builder "
        "needs from the source — the exact signal/pattern definition (e.g. the candle pattern), "
        "where stops and targets go, the timeframe the rules watch, confirmation filters, trade "
        "management after entry, any parameter values the source states explicitly, and its known "
        "failure modes. Prefix each item `stated:` when the source itself says it, or `inferred:` "
        "when it is your inference; never present an inference as stated.\n"
        "- Include source_url and source_title fields when source material is supplied."
    )


def _batch_source_prompt(source_docs: list[Any], count: int) -> str:
    docs = []
    for idx, doc in enumerate(source_docs[:count], start=1):
        title = getattr(doc, "title", "") if not isinstance(doc, dict) else doc.get("title", "")
        url = getattr(doc, "url", "") if not isinstance(doc, dict) else doc.get("url", "")
        text = getattr(doc, "text", "") if not isinstance(doc, dict) else doc.get("text", "")
        hint = reading_hint(url)
        hint_line = f"\nReading guide for this site: {hint}" if hint else ""
        docs.append(
            f"Document {idx}\nTitle: {title}\nURL: {url}{hint_line}\n"
            f"Full stored article text (read all of it before extracting the rules):\n"
            f"{focused_excerpt(text, FULL_ARTICLE_CHARS, url=url)}"
        )
    digest = lessons_digest()
    lessons_block = f"{digest}\n\n" if digest else ""
    return (
        f"Create exactly {count} distinct strategy specs for the local hopper queue.\n"
        f"Schema hint: {json.dumps(_schema_hint())}\n\n"
        f"{lessons_block}"
        + "\n\n".join(docs)
        + "\n\nReturn a JSON array of exactly "
        + str(count)
        + " objects. When a document carries a 'Reading guide for this site' line, "
        "follow it to locate and interpret that document's mechanics. "
        "Each object must satisfy the schema, use one allowed template, "
        "include source_url/source_title, declare the asset_class actually traded by the article (not an incidental benchmark), "
        "set asset_scope to `specific` (source names the tickers -> list them in universe), `class` (class-wide, no tickers), or `any` (asset-agnostic), "
        "estimate holding_period_days (calendar days one trade typically stays open per the source's own rules) with "
        "holding_period_source=`source`, or omit it and set holding_period_source=`signal` if the source gives no usable basis, "
        "include time_exit_bars only when the source explicitly requires a fixed-duration exit, "
        "set timeframe to `1d` (all strategies run on 1-day candlesticks), translating each document's rules onto daily "
        "bars and recording its own cadence in source_timeframe/timeframe_source, "
        "state the target instrument/market in source_evidence, "
        "preserve an explicitly stated reward:risk or default it to 2.0 with reward_risk_source=`default`, "
        "and describe a strategy idea extracted from the supplied material. For pure theory with no market, "
        "use asset_scope=`any`, leave universe empty, and label the market mapping inferred. Include `source_evidence` "
        "with a concise paraphrase of the article's actual empirical mechanics or, for theory, the stated mechanism "
        "and an explicit notice that the trading hypothesis is derived rather than tested by the source; never quote it. "
        "Include `builder_brief`: 3-10 short strings covering everything a code-writing builder needs "
        "from that document — exact signal/pattern definition, stop and target placement, the timeframe "
        "the rules watch, confirmation filters, trade management after entry, explicitly stated parameter "
        "values, and known failure modes; prefix each item `stated:` (the document says it) or `inferred:` "
        "(your inference). "
        "Return exactly one strategy for each document, in the same order as the documents."
    )


def _propose_with_gemini(
    theme: str,
    source_doc: Any | None,
    model: str,
    workflow_id: str = "A",
) -> dict[str, Any]:
    prompt = f"{SYSTEM_PROMPT}\n\n{_source_prompt(theme, source_doc)}"
    import llm

    summary_models = llm.research_summary_models()
    GEMINI_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cache_key = hashlib.sha256(
        f"{workflow_id}\n{','.join(summary_models)}\n{prompt}".encode("utf-8")
    ).hexdigest()
    cache_path = GEMINI_CACHE_DIR / f"{cache_key}.txt"
    if cache_path.exists():
        text = cache_path.read_text(encoding="utf-8")
        return validate_spec(_extract_json(text))

    elapsed = time.monotonic() - _LAST_GEMINI_CALL_AT.get(workflow_id, 0.0)
    if elapsed < GEMINI_MIN_SECONDS_BETWEEN_CALLS:
        time.sleep(GEMINI_MIN_SECONDS_BETWEEN_CALLS - elapsed)

    text = llm.generate(
        prompt,
        workflow_id=workflow_id,
        agent_role="research",
        thinking_level="medium",
        model_chain=summary_models,
    )
    _LAST_GEMINI_CALL_AT[workflow_id] = time.monotonic()
    cache_path.write_text(text, encoding="utf-8")
    return validate_spec(_extract_json(text))


def _tag_curated(spec: dict[str, Any]) -> dict[str, Any]:
    """Mark a curated-template spec so runs sourced from it are never counted as
    article-validated (it is a canned strategy, not derived from any source)."""
    spec["source_fidelity"] = "curated_fallback"
    spec["source_fidelity_note"] = (
        "Curated template (not derived from a source article); substituted for an "
        "invalid/absent model spec. NOT article-validated."
    )
    return spec


def _curated_for_theme(theme: str) -> dict[str, Any]:
    key = theme.lower().strip()
    if key in CURATED_SPECS:
        return _tag_curated(validate_spec(deepcopy(CURATED_SPECS[key])))
    for candidate, spec in CURATED_SPECS.items():
        if any(word in key for word in candidate.split()):
            return _tag_curated(validate_spec(deepcopy(spec)))
    return _tag_curated(validate_spec(deepcopy(CURATED_SPECS["mean reversion liquid ETFs"])))


def curated_alternatives() -> list[dict[str, Any]]:
    """Every curated spec, validated, tagged and independent (deep-copied).

    Each has a distinct mechanical fingerprint, so callers can substitute one for
    a duplicated model spec to keep a batch mechanically diverse instead of
    discarding it. Used by the orchestrator's cache de-duplication. Tagged
    ``curated_fallback`` so a substitute is never counted as article-derived.
    """
    return [_tag_curated(validate_spec(deepcopy(spec))) for spec in CURATED_SPECS.values()]


def propose_strategy(
    theme: str = "mean reversion liquid ETFs",
    use_gemini: bool = False,
    model: str = "gemini-3.8-flash",
    source_doc: Any | None = None,
    allow_fallback: bool = True,
    workflow_id: str = "A",
) -> dict[str, Any]:
    """Return one validated strategy spec for the requested theme."""
    if use_gemini:
        try:
            return _propose_with_gemini(theme, source_doc=source_doc, model=model, workflow_id=workflow_id)
        except Exception as exc:  # noqa: BLE001
            if "daily request budget" in str(exc).lower():
                raise
            if not allow_fallback:
                raise RuntimeError(
                    "Gemini source research failed; refusing curated fallback for source-derived learn workflow."
                ) from exc
            print(f"[research] Gemini unavailable or invalid response ({exc!r}); using curated fallback.")

    return _curated_for_theme(theme)


def is_index_doc(doc: Any) -> bool:
    """True when a doc is a site homepage or repository index, not an article.

    ``source_scanner`` expands an index (a GitHub repo root, a blog front page)
    into the article docs it links to; the index itself contains no strategy. It
    is recognisable because its own URL is also its source root.
    """
    url = getattr(doc, "url", "") if not isinstance(doc, dict) else doc.get("url", "")
    source = getattr(doc, "source", "") if not isinstance(doc, dict) else doc.get("source", "")
    if not url or not source:
        return False
    return str(url).rstrip("/") == str(source).rstrip("/")


def propose_strategy_batch(
    source_docs: list[Any],
    count: int = 4,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    workflow_id: str = "A",
) -> list[dict[str, Any]]:
    """Return exactly `count` Gemini-researched strategy specs for the hopper."""
    docs = list(source_docs or [])
    if use_gemini:
        prompt = f"{SYSTEM_PROMPT}\n\n{_batch_source_prompt(docs, count)}"
        import llm

        text = llm.generate(
            prompt,
            workflow_id=workflow_id,
            agent_role="research",
            thinking_level="medium",
            model_chain=llm.research_summary_models(),
        )
        payload = _extract_json_payload(text)
        if isinstance(payload, dict):
            payload = payload.get("strategies") or payload.get("items") or payload.get("specs")
        if not isinstance(payload, list):
            raise ValueError("Research batch response must be a JSON array of strategy specs.")
        specs = []
        # Walk the claimed docs, not the reply: a reply with fewer objects than
        # documents used to raise inside zip(strict=True) and void every spec in
        # the batch the call had already paid for. A missing slot is simply one
        # more invalid spec and gets that slot's curated fallback below.
        for position, doc in enumerate(docs[:count]):
            item = payload[position] if position < len(payload) else None
            doc_url = getattr(doc, "url", "") if not isinstance(doc, dict) else doc.get("url", "")
            # A single malformed spec (e.g. a mixed-asset-class universe with no
            # declared class) must not sink the whole lane's cache batch and leave
            # it idle. Keep the per-spec guardrails, but fall back to a curated
            # spec for that one slot so the lane still fills `count` strategies.
            # An index doc is handled the same way rather than raising: it is
            # filtered at claim time (see orchestrator._claim_workflow_source_docs),
            # and by the time we are here the Gemini call is already PAID FOR, so
            # aborting would void every other spec in the batch for free.
            try:
                if is_index_doc(doc):
                    raise ValueError("Homepage/repository index is not a strategy article.")
                if item is None:
                    raise ValueError("Research reply returned no spec for this document.")
                if not isinstance(item, dict):
                    raise ValueError("Each researched strategy must be a JSON object.")
                evidence = str(item.get("source_evidence", "")).strip()
                if len(evidence) < 20:
                    raise ValueError("Research strategy missing article-specific source_evidence.")
                spec = validate_spec(item)
                spec["source_evidence"] = evidence
            except Exception as exc:  # noqa: BLE001
                doc_title = getattr(doc, "title", "") if not isinstance(doc, dict) else doc.get("title", "")
                print(f"[research] workflow {workflow_id}: invalid spec ({exc!r}); curated fallback for {doc_title or doc_url!r}.")
                spec = _curated_for_theme(str(doc_title) or DEFAULT_THEMES[0])
                spec["source_evidence"] = f"Curated fallback substituted for an invalid model spec sourced from {doc_title or doc_url}."
            specs.append(spec)
        if len(specs) != count:
            raise ValueError(f"Research batch returned {len(specs)} specs; expected exactly {count}.")
        for spec, doc in zip(specs, docs[:count], strict=True):
            # Do not trust a model-hallucinated or cross-assigned URL. The
            # orchestrator claimed these docs atomically, so preserving the
            # known doc order gives the result sheet a reliable source link.
            spec["source_url"] = getattr(doc, "url", "") if not isinstance(doc, dict) else doc.get("url", "")
            spec["source_title"] = getattr(doc, "title", "") if not isinstance(doc, dict) else doc.get("title", "")
        return specs

    themes = DEFAULT_THEMES[:count]
    while len(themes) < count:
        themes.append(DEFAULT_THEMES[len(themes) % len(DEFAULT_THEMES)])
    return [_curated_for_theme(theme) for theme in themes]
