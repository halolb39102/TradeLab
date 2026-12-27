"""
builder/codegen.py
==================
Gemini WRITES the strategy. Given a strategy spec it returns runnable Python
defining a single class named `Strategy_impl` subclassing `backtesting.Strategy`.

The network call lives in llm.py; this module owns:
  * the system prompt + spec->prompt formatting,
  * `extract_code()`  -- pull the python code block out of the model reply,
  * `validate_contract()` -- enforce the Strategy_impl contract and reject
    obviously unsafe code BEFORE it ever reaches the sandbox,
  * `draft(spec)` -- generate + extract + validate status from one LLM call,
  * `write(spec)` -- generate + extract + validate, with one self-repair retry.

`extract_code` and `validate_contract` are pure and unit-tested offline.
"""
from __future__ import annotations

import ast
import re
from typing import Any

import llm
from lessons import lessons_digest
from sandbox.runner import ALLOWED  # authoring-time import allowlist

# --------------------------------------------------------------------------- #
# Per-asset-class commission                                                  #
# --------------------------------------------------------------------------- #
# A flat 0.1% (crypto-appropriate) commission silently over-charges every
# higher-frequency equity/ETF idea by ~10x versus a modern zero-commission
# broker, which kills otherwise-profitable strategies before OOS ever gets to
# judge them. Equities/ETFs get a slippage-inclusive 0.02%; crypto and any
# unrecognized/missing class keep the conservative 0.1% (roughly a spot-
# exchange taker fee) so an unknown class is never silently under-charged.
# Lives here (not in codegen_builder) so the builder prompts can state the rate
# a strategy will actually pay.
COMMISSION_EQUITY = 0.0002
COMMISSION_CRYPTO = 0.001
COMMISSION_DEFAULT = 0.001
_EQUITY_LIKE_ASSET_CLASSES = {
    "stock", "stocks", "equity", "equities", "etf", "etfs", "us_equity",
}


def commission_for_asset_class(asset_class: Any) -> float:
    """Map an asset-class label to the commission rate a backtest should use.

    Equities/ETFs -> 0.0002 (0.02%, covers modern zero-commission brokers plus
    slippage). Crypto and any unrecognized/missing class -> 0.001 (0.1%,
    conservative). Callers must pass the SAME asset_class for a given asset's
    IS, OOS, and holdout runs so the commission -- and therefore the score --
    stays comparable within one evaluation.
    """
    key = str(asset_class or "").strip().lower()
    if key in _EQUITY_LIKE_ASSET_CLASSES:
        return COMMISSION_EQUITY
    return COMMISSION_DEFAULT


def commission_brief(asset_class: Any) -> str:
    """One prompt line stating the commission this strategy's backtests charge."""
    rate = commission_for_asset_class(asset_class) * 100.0
    return (
        f"Commission for this asset class: {rate:.2f}% per fill (~{2 * rate:.2f}% per "
        "round trip), charged on every entry and exit."
    )

# Stdlib the trusted backtest stack pulls in and that strategies may also touch.
_AUTHORING_OK = ALLOWED | {"math", "statistics", "collections", "itertools",
                           "functools", "datetime", "re"}
_IMPORT_RE = re.compile(r"^\s*(?:from\s+([a-zA-Z_][\w.]*)|import\s+([a-zA-Z_][\w.]*))",
                        re.MULTILINE)

SYSTEM_PROMPT = """You are a quantitative developer. Write ONE Python strategy \
for the `backtesting` library and output ONLY a single ```python code block, \
nothing else.

Hard requirements:
- Define exactly one class named `Strategy_impl` that subclasses `Strategy`.
- Implement both `init(self)` and `next(self)`.
- Import Strategy with: from backtesting import Strategy
- You may also `from backtesting.lib import crossover`.
- Allowed imports ONLY: backtesting, pandas, numpy, pandas_ta, math. Nothing else.
- Expose EVERY tunable hyperparameter as a simple class attribute directly at
  the top of `Strategy_impl` before `init()` (e.g. `rsi_window = 14`).
- Define `param_ranges` as a class-level dictionary mapping tunable numeric
  attribute names to 2-4 conventional candidate values. The local sandbox, not
  Gemini, mathematically selects among those values on the in-sample window
  before every out-of-sample test.
- AUTO-VALIDATED param_ranges rules (violating ANY rejects the whole strategy):
  the PRODUCT of all candidate-list lengths must be <= 48 (e.g. 3 keys x 3
  values = 27 is fine; 4 x 4 x 4 = 64 is rejected), each key maps to a list of
  2-4 numeric literals, and `reward_risk` must NEVER be a key in param_ranges.
- Focus on entry/exit LOGIC, structural risk mitigation, and architecture. Do
  not claim that a manually chosen number is optimal and do not tune numeric
  defaults in response to backtest results.
- FOUNDATIONAL ARCHITECTURE (required): the first draft must be a COMPLETE,
  LAYERED strategy, not a bare one-indicator crossover — but the layers must
  COMBINE PERMISSIVELY so the strategy still fires often (see the trade-frequency
  gate below). Build these four dimensions, faithful to the source idea:
  (1) a RECURRING primary entry SIGNAL that re-arms repeatedly (a pullback or
  oscillator reset within the trend, a breakout that re-arms, a periodic setup) —
  NOT a rare one-off long-horizon crossover; (2) a LIGHT INDEPENDENT confirmation
  that rejects only clearly bad setups (or an at-least-one-of-several check) —
  never a second hard gate that must always align and multiplies the trade count
  down; (3) a market-REGIME/trend filter used as a DIRECTIONAL BIAS (which side to
  trade, or how much to risk), not a veto that suppresses most entries;
  (4) structured, VOLATILITY-BASED risk (ATR-scaled stop plus the family exit). A
  trivial ~20-line single-signal strategy is NOT acceptable — but neither is a
  three- or four-hard-AND stack that fires only a handful of times over many
  years; that starved stack is the #1 draft failure. The mental model is ONE
  recurring trigger, refined by a directional bias and ONE light quality filter —
  add DEPTH that sharpens entry QUALITY while keeping a healthy, gate-clearing
  cadence of trades, never unrelated indicators bolted on for their own sake.
- Use only the OHLCV data already provided by backtesting.py; never fetch,
  read, synthesize, or hard-code external market data.
- Use self.I(...) to register indicators in init(); compute signals in next().
- Guard against insufficient history/NaN indicator values before placing orders.
- Keep the strategy family and source idea unchanged; implement it as the
  complete layered system described above rather than either a bare one-signal
  rule or a pile of unrelated filters. Every layer must serve the source edge.
- The performance objective is strong OOS profitability and a high OOS win rate
  together, while retaining positive expectancy, sufficient trades, controlled
  drawdown, and robust IS-to-OOS behavior. Never manufacture a high win rate by
  taking tiny profits against oversized losses.
- TRADE FREQUENCY IS GATED (auto-rejection — read this carefully): the backtest
  is split into an in-sample (~50% of the history) and out-of-sample (~30%)
  window, and the same code runs on every asset in a small batch. A strategy
  averaging FEWER THAN 10 IN-SAMPLE TRADES per asset is DISCARDED before it is
  ever scored, however good those few trades look; out of sample it needs more
  than 5 trades per asset and ~30 across the whole batch. Size your entry logic
  so the strategy fires roughly 40-80 times across the FULL history of each
  asset — that is what lets each split independently clear its minimum. A rare trigger (e.g. a plain long-EMA
  crossover) stacked under a regime filter AND a confirmation typically yields
  only a handful of trades over MANY YEARS and dies instantly at this gate: that
  is the single most common draft failure. Be SELECTIVE, NOT STARVED — filters
  must remove genuinely bad setups, not shrink a multi-decade strategy to under
  ten trades. Prefer a recurring trigger (a pullback/oscillator reset within the
  regime, a breakout that re-arms, a periodic condition) over a one-off crossover.
- COMMISSION IS REAL: every fill pays the asset class's rate (0.02% for stocks
  and ETFs, 0.1% for futures, crypto and forex; the request states this
  strategy's exact rate). Churning on weak/noisy 1-2 bar flips bleeds the
  account, so each trade's expected move must comfortably clear the round-trip
  cost, and prefer multi-bar holds with confirmation (trend + trigger, not a
  single raw crossover). But this is a quality bar, NOT a license to trade
  rarely: you must still clear the gated minimums above. Aim to beat buy-and-hold
  on a risk-adjusted basis with a healthy, confirmed cadence of trades — not to
  sit in cash waiting for one perfect setup.
- Never use indicators or calculations that look ahead into future rows. Do not
  use centered windows, zig-zag/fractal pivots requiring future confirmation,
  future shifts, whole-series future labels, or any future-peeking trend line.
  All indicators must be strictly backward-looking at each bar.
- EXIT FIDELITY IS REQUIRED. The spec's exit rules are authoritative: implement
  its reversal, crossover, channel, mean/band, trailing, target, or time exit
  exactly as described. Never add a fixed `max_hold`, bars-held deadline,
  take-profit, or generic bracket merely because a template/example has one.
  Add a take-profit only when the source/spec explicitly requires a profit or
  price target. Add a time exit only when it explicitly requires a time stop or
  fixed holding duration. A protective stop-loss remains required for safety,
  and stops may never be widened after entry. `reward_risk` must still exist as
  contract/risk metadata, but its presence alone does NOT authorize a target.
  Never average down or martingale.
- AUTO-VALIDATED reward_risk rule (required every time in BOTH modes, even after
  an edit): `Strategy_impl` MUST contain a class attribute assigned to a plain
  numeric literal, written exactly like `reward_risk = 2.0` (a bare number — NOT
  a type annotation like `reward_risk: float = 2.0`, NOT a computed/derived
  value, NOT inside `init`). It is source-defined, so it must NOT appear in
  param_ranges.
- Run long-only and at most one open position unless the spec explicitly says
  otherwise; prefer `if not self.position:` before a buy entry.
- pandas_ta indicators need a pandas Series: pass `self.data.Close.s` (the `.s`
  Series), NOT the raw `self.data.Close` array, into self.I(...). pandas_ta
  returns None for a plain numpy array, which backtesting.py rejects.
- backtesting.py API — use ONLY these members (inventing others crashes at runtime):
  * Strategy (self): self.data, self.position, self.trades, self.closed_trades,
    self.orders, self.equity, self.I(...), self.buy(...), self.sell(...). There is
    NO self.cash (use self.equity) and NO self.broker.
  * `self.position` is a Position with ONLY: .size, .pl, .pl_pct, .is_long,
    .is_short, .close(). It has NO .entry_price / .entry_bar / .sl / .tp /
    .age / .duration — referencing those is the most common crash.
  * Per-trade fields live on a Trade, reached via `self.trades[-1]` (open) or
    `self.closed_trades[-1]` (closed): .entry_price, .entry_bar, .exit_price,
    .exit_bar, .sl, .tp, .pl, .pl_pct, .size, .entry_time. Bars held since entry =
    `len(self.data) - self.trades[-1].entry_bar` (there is NO .age/.duration).
  * `self.buy()` / `self.sell()` accept ONLY size, limit, stop, sl, tp, tag.
    `size` must be a fraction 0 < size < 1 of equity OR a positive WHOLE number of
    units (round with int()) — never 0, negative, or a non-integer >= 1. There is
    NO `risk=` kwarg; size the position via the fraction or compute whole units.
- pandas_ta multi-column outputs (Bollinger, Donchian, etc.) have version-specific
  column names; select by integer position (`.iloc[:, i]`) instead of guessing a
  suffix like 'BBU_20_2.0', which raises KeyError.
- NO network, NO file I/O, NO os/sys/eval/exec/open/subprocess/import of anything else.
- Keep it self-contained and runnable as-is."""

# A known-good requirement-driven strategy that satisfies every rule above. It is the
# few-shot the model imitates and shows the required FOUR LAYERS: (1) a primary
# signal (RSI recovering out of a pullback), (2) an independent confirmation (ADX
# trend strength), (3) a market-regime filter (price above a long trend EMA), and
# (4) volatility-based risk (ATR-scaled protective stop). The primary trigger is a
# RECURRING pullback-in-uptrend entry, NOT a one-off long-EMA crossover, so the
# strategy fires enough times to clear the in-sample (>=10) and out-of-sample
# (~30) trade gates instead of dying at the first gate with a handful of trades.
# Also demonstrates `.s` Series indicators via self.I(lambda: ...), a
# param_ranges grid, a bare-literal `reward_risk`, NaN guarding, a protective
# stop, a signal-defined exit, and no look-ahead.
GOLDEN_EXAMPLE = '''from backtesting import Strategy
from backtesting.lib import crossover
import pandas_ta as ta


class Strategy_impl(Strategy):
    # Tunable hyperparameters: bare-literal class attributes before init().
    trend = 200         # regime filter: only go long above the long-term trend
    rsi_window = 14
    rsi_oversold = 40   # primary trigger: buy the pullback as RSI recovers
    adx_window = 14
    adx_floor = 20      # confirmation: demand a real trend, not chop
    atr_window = 14
    atr_mult = 2.0
    reward_risk = 2.0   # required risk metadata; never in param_ranges
    # The sandbox (not the model) picks from these; product 3*2*2 = 12 <= 48.
    param_ranges = {
        "rsi_oversold": [30, 40, 50],
        "atr_mult": [1.5, 2.0],
        "adx_floor": [15, 20],
    }

    def init(self):
        close = self.data.Close.s  # pandas Series for pandas_ta
        high, low = self.data.High.s, self.data.Low.s
        # Layer 1 - market-regime context filter (long-term trend).
        self.ema_trend = self.I(lambda: ta.ema(close, length=self.trend))
        # Layer 2 - primary signal: RSI climbing back out of a pullback. This
        # re-arms often (unlike a rare long-EMA crossover), keeping trade count
        # above the gates while still buying dips WITHIN the uptrend only.
        self.rsi = self.I(lambda: ta.rsi(close, length=self.rsi_window))
        # Layer 3 - independent confirmation (trend strength via ADX; col 0 = ADX).
        self.adx = self.I(lambda: ta.adx(high, low, close, length=self.adx_window).iloc[:, 0])
        # Layer 4 - volatility for structured risk sizing.
        self.atr = self.I(lambda: ta.atr(high, low, close, length=self.atr_window))

    def next(self):
        if len(self.data) < self.trend + 1:  # need history for the slowest layer
            return
        atr, adx, rsi = self.atr[-1], self.adx[-1], self.rsi[-1]
        if atr != atr or adx != adx or rsi != rsi or self.ema_trend[-1] != self.ema_trend[-1]:  # NaN guard
            return
        price = self.data.Close[-1]
        in_uptrend = price > self.ema_trend[-1]              # regime: directional BIAS (longs only)
        trend_strong = adx > self.adx_floor                 # LIGHT confirmation (rejects only chop)
        trigger = crossover(self.rsi, self.rsi_oversold)     # RECURRING primary signal (re-arms each dip)
        # Requirement-driven exit: this example's RSI pullback thesis is complete
        # when RSI reaches its recovery level. No artificial max-hold or generic
        # take-profit is added.
        if self.position and rsi >= 60:
            self.position.close()
            return
        # Long-only, one position. The recurring trigger drives frequency; the
        # regime is a directional bias and ADX is a light quality filter with a
        # permissive floor -- NOT a stack of rare hard-ANDs that starves trades.
        if not self.position and trigger and in_uptrend and trend_strong:
            risk = self.atr_mult * atr
            sl = price - risk
            if sl < price:
                self.buy(sl=sl)
'''

SYSTEM_PROMPT += (
    "\n\nWORKED EXAMPLE — a valid BRACKET-mode strategy that passes every rule "
    "above and shows the required four layers, signal + confirmation + regime "
    "filter + volatility risk (imitate this shape and depth while implementing "
    "the supplied strategy's own exit requirements):\n"
    "```python\n" + GOLDEN_EXAMPLE + "```"
)

_BANNED = [
    r"\bimport\s+os\b", r"\bimport\s+sys\b", r"\bimport\s+subprocess\b",
    r"\bimport\s+socket\b", r"\bimport\s+requests\b", r"\bimport\s+urllib\b",
    r"\bimport\s+shutil\b", r"\bimport\s+pathlib\b", r"\bimport\s+importlib\b",
    r"\bimport\s+ctypes\b", r"\bfrom\s+os\b", r"\bfrom\s+sys\b",
    r"\b__import__\b", r"\beval\s*\(", r"\bexec\s*\(", r"\bopen\s*\(",
    r"\bcompile\s*\(", r"\bsubprocess\b", r"\bos\.system\b",
]

CODE_BLOCK_RE = re.compile(r"```(?:python)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_code(text: str) -> str:
    """Return the first python code block, or the whole text if unfenced."""
    m = CODE_BLOCK_RE.search(text or "")
    return (m.group(1) if m else (text or "")).strip()


def validate_contract(code: str) -> tuple[bool, str]:
    """
    (ok, reason). Enforces the Strategy_impl contract and screens for unsafe
    tokens. This is a cheap pre-filter; the sandbox is the real boundary.
    """
    if not code.strip():
        return False, "empty code"
    if "class Strategy_impl" not in code:
        return False, "missing class Strategy_impl"
    if not re.search(r"class\s+Strategy_impl\s*\(", code):
        return False, "Strategy_impl must subclass a Strategy base"
    if "def init" not in code:
        return False, "missing init()"
    if "def next" not in code:
        return False, "missing next()"
    for pat in _BANNED:
        if re.search(pat, code):
            return False, f"banned token: {pat}"
    # Authoring-time allowlist: every import root must be permitted.
    for from_mod, import_mod in _IMPORT_RE.findall(code):
        root = (from_mod or import_mod).split(".")[0]
        if root not in _AUTHORING_OK:
            return False, f"import not in allowlist: {root}"
    if not re.search(r"^\s+reward_risk\s*=\s*[0-9]", code, re.MULTILINE):
        return False, "missing numeric reward_risk class attribute"
    try:
        tree = ast.parse(code, "<candidate>", "exec")
    except SyntaxError as exc:
        return False, f"syntax error: {exc.msg} (line {exc.lineno})"
    strategy_class = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Strategy_impl"),
        None,
    )
    ranges_node = None
    numeric_attrs: set[str] = set()
    if strategy_class is not None:
        for node in strategy_class.body:
            if not isinstance(node, ast.Assign) or len(node.targets) != 1:
                continue
            target = node.targets[0]
            if not isinstance(target, ast.Name):
                continue
            if target.id == "param_ranges":
                ranges_node = node.value
            elif isinstance(node.value, ast.Constant) and isinstance(node.value.value, (int, float)):
                numeric_attrs.add(target.id)
    if ranges_node is None:
        return False, "missing class-level param_ranges dictionary"
    try:
        ranges = ast.literal_eval(ranges_node)
    except Exception:
        return False, "param_ranges must contain literal numeric lists"
    if not isinstance(ranges, dict) or not ranges:
        return False, "param_ranges must be a non-empty dictionary"
    combinations = 1
    for name, values in ranges.items():
        if not isinstance(name, str) or name not in numeric_attrs:
            return False, f"param_ranges key is not a numeric class attribute: {name!r}"
        if name == "reward_risk":
            return False, "reward_risk is source-defined and may not be swept"
        if not isinstance(values, (list, tuple)) or not 2 <= len(values) <= 4:
            return False, f"param_ranges[{name!r}] must have 2-4 values"
        if any(isinstance(value, bool) or not isinstance(value, (int, float)) for value in values):
            return False, f"param_ranges[{name!r}] must be numeric"
        combinations *= len(values)
    if combinations > 48:
        return False, "param_ranges exceeds the 48-combination sandbox limit"
    return True, "ok"


def spec_brief(spec: dict, max_chars: int = 1500) -> str:
    """
    Compact article-grounded summary of the strategy idea for builder prompts.

    The reviser prompt (Builders 2/4) demands "preserve the source article's
    strategy idea" but historically never showed that idea; this block is what
    they are asked to stay faithful to.
    """
    lines = [
        f"Name: {spec.get('name', 'unnamed')} "
        f"(family={spec.get('family', 'n/a')}, timeframe={spec.get('timeframe', '1d')})",
        f"Entry: {spec.get('entry_rules', '')}",
        f"Exit: {spec.get('exit_rules', '')}",
        f"Stop loss: {spec.get('stop_loss', '')}",
        "Exit constraint: the recorded exit rules are authoritative. Do not add "
        "a generic take-profit, bracket, max_hold, or bars-held deadline unless "
        "those exit rules explicitly require it.",
    ]
    if spec.get("holding_period_days") and spec.get("holding_period_source") == "source":
        lines.append(
            f"Source-supported typical duration: ~{spec['holding_period_days']} calendar "
            "days (planning metadata, not automatically a time exit)."
        )
    else:
        lines.append("Holding duration: signal-defined; no template duration is authorized.")
    fidelity = str(spec.get("source_fidelity") or "").strip()
    if fidelity == "article_grounded":
        lines.append("Provenance: source-STATED rules — keep edits faithful to them.")
    elif fidelity in {"inferred", "curated_fallback"}:
        lines.append(
            "Provenance: INFERRED/curated rules (source disclosed no mechanism) — "
            "optimize robustly; do not assume the source's claimed performance."
        )
    evidence = str(spec.get("source_evidence") or "").strip()
    if evidence:
        lines.append(f"Article mechanics: {evidence}")
    brief = spec.get("builder_brief") or []
    if isinstance(brief, list):
        items = [str(item).strip() for item in brief[:10] if str(item).strip()]
        if items:
            lines.append(
                "Builder brief (`stated:` = from the article itself, "
                "`inferred:` = researcher's inference):"
            )
            lines.extend(f"- {item}" for item in items)
    return "\n".join(lines)[:max_chars]


_MEAN_REVERSION_FAMILY_RE = re.compile(r"mean|revers|revert", re.IGNORECASE)
# Exit-rule phrasing that signals a revert-to-mean / band-touch / time-stop exit
# even when the family label is generic.
_MEAN_REVERSION_EXIT_RE = re.compile(
    r"revert|reversion|back to (?:the )?mean|to the mean|toward the mean|"
    r"mean[\s-]*revert|middle band|band touch|touch(?:es|ing)? the "
    r"(?:upper|lower|opposite) band|time[\s-]*stop|time[\s-]*based exit|"
    r"exit(?:s)? at the mean",
    re.IGNORECASE,
)


def is_mean_reversion(spec: dict) -> bool:
    """
    True when the spec is a mean-reversion-family idea whose edge is small wins
    back to the mean, so it must NOT be forced into a >=2:1 take-profit bracket.

    Triggers on the `family` label (mean/reversion/revert) or on exit rules that
    clearly describe revert-to-mean, band-touch, or time-stop exits.
    """
    family = str(spec.get("family") or "")
    if _MEAN_REVERSION_FAMILY_RE.search(family):
        return True
    exit_rules = str(spec.get("exit_rules") or "")
    return bool(_MEAN_REVERSION_EXIT_RE.search(exit_rules))


def spec_to_prompt(spec: dict) -> str:
    """Render a strategy spec dict into a concrete codegen instruction."""
    params = spec.get("params") or {}
    reward_risk = params.get("reward_risk", spec.get("reward_risk", 2.0))
    reward_risk_source = spec.get("reward_risk_source", "default")
    exit_rules = str(spec.get("exit_rules") or "")
    explicit_target = bool(re.search(
        r"\b(?:take[- ]?profit|profit target|price target|target at|target or|"
        r"reward\s*[:/-]\s*risk|risk\s*[:/-]\s*reward)\b",
        exit_rules,
        re.IGNORECASE,
    ))
    explicit_time = bool(re.search(
        r"\b(?:time stop|max(?:imum)? hold|after \d+ (?:bars?|days?|hours?)|"
        r"hold for \d+|fixed holding)\b",
        exit_rules,
        re.IGNORECASE,
    ))
    exit_geometry = (
        "Exit fidelity (REQUIREMENT-DRIVEN): implement the Exit rules above as "
        "the primary position close. "
        + (
            f"The rules explicitly require a target; preserve reward:risk {reward_risk} "
            f"({reward_risk_source}) without replacing the stated signal exit. "
            if explicit_target else
            f"The rules do NOT specify a profit target, so do not pass `tp=` and do "
            f"not invent a bracket; keep `reward_risk = {reward_risk}` only as required metadata. "
        )
        + (
            "The rules explicitly require a time exit; implement that stated duration. "
            if explicit_time else
            "The rules do NOT specify a time exit; do not add max_hold or a bars-held deadline. "
        )
        + "A non-widening protective stop-loss is still REQUIRED."
    )
    lines = [
        f"Strategy name: {spec.get('name', 'unnamed')}",
        f"Family: {spec.get('family', 'n/a')}",
        "Timeframe: 1d -- each bar in self.data is ONE DAILY candle; express every "
        "lookback, hold and exit in daily bars.",
        "Asset execution: the host runtime owns an immutable asset batch; "
        "write symbol-agnostic strategy logic and do not select or hard-code instruments.",
        commission_brief(spec.get("asset_class")),
        f"Entry rules: {spec.get('entry_rules', '')}",
        f"Exit rules: {spec.get('exit_rules', '')}",
        f"Stop loss: {spec.get('stop_loss', '')}",
        exit_geometry,
        f"Position sizing: {spec.get('position_sizing', '')}",
    ]
    inds = spec.get("indicators") or []
    if inds:
        rendered_items = []
        for indicator in inds:
            if isinstance(indicator, dict):
                rendered_items.append(f"{indicator.get('name','?')}({indicator.get('params', {})})")
            else:
                rendered_items.append(str(indicator))
        rendered = ", ".join(rendered_items)
        lines.append(f"Indicators: {rendered}")
    holding = spec.get("holding_period_days")
    if holding:
        lines.append(
            f"Source-supported typical holding duration: ~{holding} calendar days per trade "
            f"(source={spec.get('holding_period_source', 'source')}). This is planning "
            "metadata, not permission to add a fixed time exit unless Exit rules require one."
        )
    else:
        lines.append(
            "Holding duration: signal-defined. Exit only from the supplied exit/stop "
            "requirements; do not invent a template max-hold."
        )
    fidelity = str(spec.get("source_fidelity") or "").strip()
    if fidelity == "article_grounded":
        lines.append(
            "Provenance: the SOURCE ARTICLE STATES these entry/exit rules. Implement "
            "them faithfully; do not swap in a generic template or unrelated indicators."
        )
    elif fidelity in {"inferred", "curated_fallback"}:
        lines.append(
            "Provenance: these rules are researcher-INFERRED / a curated template — the "
            "source did NOT disclose a codifiable mechanism. Implement a robust, "
            "cost-aware version; do not assume it reproduces any performance the source "
            "claimed, and prefer conservative, well-confirmed entries."
        )
    evidence = str(spec.get("source_evidence") or "").strip()
    if evidence:
        lines.append(f"Source article mechanics (implement these faithfully): {evidence}")
    brief = spec.get("builder_brief") or []
    if isinstance(brief, list):
        items = [str(item).strip() for item in brief[:10] if str(item).strip()]
        if items:
            lines.append(
                "Builder brief from the research agent (`stated:` = from the "
                "article itself, `inferred:` = researcher's inference; prefer "
                "stated details when they conflict):"
            )
            lines.extend(f"- {item}" for item in items)
    rationale = str(spec.get("rationale") or "").strip()
    if rationale:
        lines.append(f"Rationale: {rationale}")
    risk_notes = str(spec.get("risk_notes") or "").strip()
    if risk_notes:
        lines.append(f"Known risks to guard against: {risk_notes}")
    digest = lessons_digest()
    if digest:
        lines.append(
            "\nLessons from prior local runs (write code that avoids these "
            f"failure modes):\n{digest}"
        )
    lines.append(
        "\nBuild the first draft as a COMPLETE, LAYERED system faithful to the "
        "source idea above — a primary signal PLUS an independent confirmation, a "
        "market-regime/trend filter, and volatility-based risk — not a bare "
        "one-indicator rule. Later builders refine this foundation; they should "
        "not have to invent its structure."
    )
    lines.append("\nReturn ONLY the Strategy_impl code block.")
    return "\n".join(lines)


def draft(spec: dict, transport=None, model: str | None = None,
          workflow_id: str = "BATON", agent_role: str = "architect") -> tuple[str, str | None]:
    """
    Generate one Strategy_impl draft from a single Builder 1 API call.

    Returns ``(code, None)`` when the draft satisfies the authoring contract,
    otherwise ``(code, reason)``. The fast baton path lets Builder 2 repair a
    bad first draft instead of spending a second Builder 1 call.
    """
    prompt = spec_to_prompt(spec)
    text = llm.generate(
        prompt,
        system=SYSTEM_PROMPT,
        model=model,
        transport=transport,
        workflow_id=workflow_id,
        agent_role=agent_role,
        thinking_level="high",
    )
    code = extract_code(text)
    ok, reason = validate_contract(code)
    return code, None if ok else reason


def write(spec: dict, transport=None, model: str | None = None,
          workflow_id: str = "BATON", agent_role: str = "architect") -> str:
    """
    Generate -> extract -> validate a Strategy_impl. One self-repair attempt if
    the first reply violates the contract. Raises ValueError if it still fails.
    """
    prompt = spec_to_prompt(spec)
    code, reason = draft(
        spec,
        transport=transport,
        model=model,
        workflow_id=workflow_id,
        agent_role=agent_role,
    )
    ok = reason is None
    if ok:
        return code

    repair = (f"{prompt}\n\nYour previous answer was rejected: {reason}. "
              f"Fix it and return ONLY the corrected Strategy_impl code block.")
    text = llm.generate(
        repair,
        system=SYSTEM_PROMPT,
        model=model,
        transport=transport,
        workflow_id=workflow_id,
        agent_role=agent_role,
        thinking_level="high",
    )
    code = extract_code(text)
    ok, reason = validate_contract(code)
    if not ok:
        raise ValueError(f"codegen failed contract after repair: {reason}")
    return code
