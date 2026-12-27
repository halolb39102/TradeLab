"""Delta-based reflection for the Gemini builder agent."""
from __future__ import annotations

import ast
import json
import re
from collections import Counter

import llm
from codegen import SYSTEM_PROMPT, commission_brief, extract_code, spec_brief, validate_contract

# Trade fields the model habitually (and wrongly) reads off self.position.
_TRADE_ONLY_ATTRS = {
    "entry_price", "entry_bar", "exit_price", "exit_bar",
    "sl", "tp", "entry_time", "exit_time", "tag", "value",
}


def _targeted_repair_hints(error: str) -> str:
    """Map a known backtesting.py API crash to the EXACT correct fix.

    Without this the debugger only sees the raw traceback and keeps guessing
    (e.g. cycling self.position.age -> .duration -> .entry_bar across cycles and
    exhausting the convergence budget). Returning ground-truth corrections turns
    a blind guess into a one-shot directed repair."""
    e = error or ""
    hints: list[str] = []

    m = re.search(r"'Position' object has no attribute '(\w+)'", e)
    if m:
        attr = m.group(1)
        if attr in _TRADE_ONLY_ATTRS:
            hints.append(
                f"`self.position.{attr}` does not exist — `{attr}` is a Trade "
                f"field. Use `self.trades[-1].{attr}` (open) or "
                f"`self.closed_trades[-1].{attr}` (closed).")
        elif attr in {"age", "duration"}:
            hints.append(
                f"`self.position.{attr}` does not exist. Bars held since entry = "
                f"`len(self.data) - self.trades[-1].entry_bar`.")
        else:
            hints.append(
                f"`self.position` exposes ONLY .size, .pl, .pl_pct, .is_long, "
                f".is_short, .close() — not `.{attr}`.")

    m = re.search(r"'Strategy_impl' object has no attribute '(\w+)'", e)
    if m:
        attr = m.group(1)
        repl = {"cash": "self.equity", "broker": "self.equity / self.position"}.get(attr)
        if repl:
            hints.append(f"`self.{attr}` does not exist — use `{repl}`.")
        else:
            hints.append(
                f"Strategy has no `self.{attr}`; valid members: self.data, "
                f"self.position, self.trades, self.closed_trades, self.orders, "
                f"self.equity, self.I, self.buy, self.sell.")

    if "size must be a positive fraction of equity" in e:
        hints.append(
            "`self.buy(size=...)` / `self.sell(size=...)`: size must be a fraction "
            "0 < size < 1 OR a positive WHOLE number of units — never 0, negative, "
            "or a fractional value >= 1. Wrap unit counts in int().")

    m = re.search(r"buy\(\) got an unexpected keyword argument '(\w+)'", e)
    if m:
        hints.append(
            f"`self.buy()`/`self.sell()` accept ONLY size, limit, stop, sl, tp, "
            f"tag — remove `{m.group(1)}=`. Size via the fraction or whole units.")

    if re.search(r"KeyError: '[A-Z]{2,}_\d", e) or "pandas_ta_classic' has no attribute" in e:
        hints.append(
            "pandas_ta returned different column names than indexed. Select the "
            "multi-column output by integer position (`.iloc[:, i]`) or read the "
            "exact column names instead of guessing a suffix.")

    if "numeric literal" in e or "prohibited manual numeric tuning" in e:
        hints.append(
            "Your edit changed numeric literals — that is rejected outright. Do "
            "NOT alter, add, or delete any inline number or class-attribute "
            "default. Change ONLY logic/structure (how existing class attributes "
            "are combined or compared, the order of conditions). If a new "
            "threshold is truly needed, add it as a NEW class attribute = bare "
            "number WITH a `param_ranges` entry and reference the attribute; the "
            "sandbox, not you, picks its value.")

    if not hints:
        return ""
    return "\n\nTARGETED FIX (ground truth — apply exactly):\n- " + "\n- ".join(hints)

REFLECT_SYSTEM = (
    "You are Builder 1, Builder 2, Builder 3, or Builder 4 in a quantitative strategy "
    "pipeline. After Builder 1 creates the strategy, your job is to debug, tune, "
    "or optimize effectiveness using only bounded source-code edits. Change only "
    "strategy LOGIC, risk mitigation, and architectural rules. Never change an "
    "existing numeric class default or threshold to chase a backtest. Ensure "
    "tunable numeric class attributes are represented in `param_ranges`; the "
    "local sandbox performs the mathematical sweep. You optimize "
    "OUT-OF-SAMPLE (OOS) performance, never in-sample. Propose ONE purposeful, "
    "bounded, testable change to the strategy's logic, structure, or risk rules "
    "— which MAY add a whole new structural layer (an entry-confirmation filter, a "
    "market-regime/trend gate, or a risk/exit module) when the strategy is too thin "
    "— then return ONLY the source-code delta that makes that change. A richer, "
    "well-motivated multi-layer strategy is preferred over a bare one-signal rule; "
    "keep each delta targeted and do not rewrite the full file unless repairing an "
    "unparseable one. Every edit must have a clear purpose: advance the next unmet "
    "OOS gate shown to you, or measurably improve OOS Sharpe/return — never a change "
    "that does neither. Do not change "
    "the strategy family, add unrelated "
    "features or add data access. Seek higher OOS profitability and win rate "
    "together, but never optimize win rate alone or trade tiny wins against "
    "outsized losses. COMMISSION IS REAL (the per-fill rate for this asset class "
    "is stated in the request): overtrading on weak signals bleeds the account, "
    "so each trade's edge must clear costs. BUT trade frequency is GATED: a "
    "candidate below ~30 OOS trades across the whole asset batch is auto-rejected "
    "no matter how clean it looks, so if the OOS trade count is at or below the "
    "floor your priority FLIPS — make the recurring "
    "trigger re-arm more often or loosen an over-tight confirmation to add "
    "qualifying entries, rather than cutting trades. Only trim low-conviction "
    "trades or lengthen holds when you are comfortably ABOVE the floor. "
    "IMPORTANT — you may NOT add, remove, or change ANY numeric literal "
    "(thresholds, lookbacks, multipliers) anywhere in the file; that whole edit "
    "will be rejected. To introduce a new threshold, add it as a NEW class "
    "attribute set to a bare number with a matching `param_ranges` entry and "
    "reference that attribute — never write a bare inline number. Change only "
    "logical/structural rules (which conditions combine, order of checks, which "
    "existing attributes are compared). Preserve positive expectancy, drawdown controls, and the "
    "strategy's reward:risk ratio; never reduce an unspecified/default ratio "
    "below 2 reward for 1 risk. Your edits MUST NOT remove, rename, or annotate "
    "the `reward_risk = <number>` class attribute (it must stay a bare numeric "
    "literal), MUST NOT add `reward_risk` as a param_ranges key, and MUST keep "
    "the product of all param_ranges candidate-list lengths <= 48. Preserve the "
    "source article's strategy idea and its recorded exit requirements. Never "
    "add a generic take-profit, bracket, max_hold, or bars-held deadline unless "
    "the source exit rules explicitly require it. Do not infer or ask for holdout data. "
    "Do not select, add, remove, reorder, or hard-code asset symbols; the host "
    "runtime owns and tests an immutable asset-class batch that is not part of "
    "your editable output. If OOS trades are too few, widen entries or exits only inside the same "
    "strategy family; if drawdown is too deep, tighten risk controls without "
    "widening stops after entry.\n\n"
    "Reply with a JSON object exactly like:\n"
    '{"hypothesis": "<one concrete change and why>", '
    '"edits": [{"find": "<exact existing code text>", "replace": "<replacement text>"}]}\n'
    "Each `find` string must be copied exactly from the current code and each "
    "`replace` must be the smallest mutated line(s) or isolated function block. "
    "The resulting code must still satisfy: " + SYSTEM_PROMPT
)


def _fmt_metrics(m: dict) -> str:
    if not m:
        return "n/a"
    keys = ["return_pct", "market_return_pct", "market_sharpe", "beats_market", "sharpe", "sortino",
            "max_dd_pct", "win_rate_pct", "num_trades"]
    return ", ".join(f"{k}={m.get(k)}" for k in keys if k in m)


def _fmt_trade_digest(m: dict) -> str:
    """Render sandbox/runner.py's per-trade digest (exit-reason histogram,
    bars held, win/loss size, worst trades) as one short evidence line, so the
    reviser sees WHY trades lost instead of only the aggregate Sharpe/return.
    Returns "" if no digest is present (e.g. zero trades, or computation
    failed in the sandbox) -- the caller must omit the line rather than show
    a broken one.
    """
    digest = (m or {}).get("trade_digest")
    if not isinstance(digest, dict):
        return ""
    reasons = digest.get("exit_reasons") or {}
    total = sum(int(v) for v in reasons.values()) if reasons else 0
    if total <= 0:
        return ""

    def _pct(key: str) -> float:
        return round(100.0 * int(reasons.get(key, 0)) / total)

    stop_pct, tp_pct, signal_pct = _pct("stop"), _pct("tp"), _pct("signal")
    avg_bars = digest.get("avg_bars_held", 0.0)
    line = (
        f"Exit reasons: {stop_pct}% stop-outs, {tp_pct}% take-profit, "
        f"{signal_pct}% signal/other — avg {avg_bars:.1f} bars held, "
        f"avg win {digest.get('avg_win_pct', 0.0):+.2f}%, "
        f"avg loss {digest.get('avg_loss_pct', 0.0):+.2f}%"
    )
    # A cheap, actionable nudge -- the reviser otherwise has to guess which
    # lever to pull. Only fires when one exit mode clearly dominates.
    if stop_pct >= 60:
        line += " (stops may be inside the noise band -- consider widening or confirming entries)"
    elif tp_pct >= 60:
        line += " (take-profit dominates -- consider letting winners run longer)"
    worst = digest.get("worst_trades") or []
    if worst:
        worst_str = "; ".join(
            f"{float(w.get('return_pct', 0.0)):+.2f}% over {int(w.get('bars_held', 0))} bars"
            for w in worst
        )
        line += f". Worst trades: {worst_str}."
    return line


def _fmt_num(value, digits: int = 2) -> str:
    try:
        return f"{float(value):.{digits}f}"
    except (TypeError, ValueError):
        return "?"


def _fmt_audit_trail(trials: list[dict], limit: int = 12) -> str:
    """One line per completed builder iteration on THIS strategy, oldest first.

    Rendered from the same trial records the DB stores, so every builder hands
    the next one a cumulative audit: which builder ran, what it hypothesized,
    whether the OOS gate accepted the candidate, and the OOS metrics it scored.
    Without this each builder saw only the immediately preceding failure and
    routinely re-proposed ideas the gate had already rejected.
    """
    lines: list[str] = []
    for row in trials[-limit:]:
        number = int(row.get("iteration") or 0) + 1
        role = str(row.get("builder_role") or "").strip() or "builder"
        cycle = row.get("cycle_number")
        who = f"{role} c{cycle}" if cycle else role
        hypothesis = str(row.get("hypothesis") or "").strip()[:110] or "(no hypothesis)"
        error = str(row.get("error") or "").strip()
        if error:
            outcome = f"ERROR: {error[-150:]}"
        else:
            verdict = "ACCEPTED" if row.get("accepted") else "rejected by OOS gate"
            trades = row.get("oos_trades")
            outcome = (
                f"{verdict} — OOS sharpe={_fmt_num(row.get('oos_sharpe'))}, "
                f"return={_fmt_num(row.get('oos_return_pct'), 1)}%, "
                f"trades={trades if trades is not None else '?'}"
            )
            params = row.get("params") or {}
            if params and row.get("accepted"):
                chosen = ", ".join(f"{k}={v}" for k, v in sorted(params.items()))
                outcome += f"; sandbox-selected params: {chosen}"
        lines.append(f"  {number}. [{who}] {hypothesis} -> {outcome}")
    return "\n".join(lines)


def _small_gate_ladder(current: dict) -> list[dict]:
    """Ordered, builder-controllable OOS gates with pass/fail on the CURRENT best.

    Mirrors the dashboard selection funnel (dashboard/lib/db.ts) and the Python
    acceptance filters (builder_agent._passes_filters + the Cycle-2 alpha gate), in
    the exact order a strategy must clear them. A gate is included only when the
    metric it needs is available, so an aggregate-only or empty-metrics caller
    still renders a clean (shorter) ladder instead of false PASSes.

    This is the machine-readable backbone of "every edit clears the next 2 small
    gates": the caller renders the scoreboard and points the builder at the first
    unmet rungs.
    """
    oos = current.get("oos") or {}
    is_m = current.get("is") or {}
    gates: list[dict] = []

    def add(name: str, available: bool, passed: bool, detail: str) -> None:
        if available:
            gates.append({"name": name, "passed": bool(passed), "detail": detail})

    ret = oos.get("return_pct")
    add("Positive OOS return", ret is not None, float(ret or 0.0) > 0.0,
        f"OOS return {float(ret or 0.0):+.1f}%")

    sharpe = oos.get("sharpe")
    add("OOS Sharpe >= 0.5", sharpe is not None, float(sharpe or 0.0) >= 0.5,
        f"Sharpe {float(sharpe or 0.0):.2f} vs 0.5 floor")

    dd = oos.get("max_dd_pct")
    add("Drawdown better than -25%", dd is not None, float(dd or 0.0) > -25.0,
        f"max drawdown {float(dd or 0.0):.1f}%")

    # The trade floor judges the batch TOTAL; num_trades is the per-asset
    # average, so prefer total_trades whenever the caller supplies it.
    trades = oos.get("total_trades", oos.get("num_trades"))
    add("At least 30 OOS trades across the batch", trades is not None, int(trades or 0) >= 30,
        f"{int(trades or 0)} OOS trades vs 30 target")

    is_sharpe = is_m.get("sharpe")
    if is_sharpe is not None and sharpe is not None:
        decay = float(is_sharpe) - float(sharpe)
        add("IS->OOS Sharpe decay < 0.75", True, decay < 0.75,
            f"decay {decay:.2f} vs 0.75 cap")

    exp = oos.get("expectancy_pct")
    add("Positive OOS expectancy", exp is not None, float(exp or 0.0) > 0.0,
        f"expectancy {float(exp or 0.0):+.2f}%")

    bull = oos.get("bull_trades")
    bear = oos.get("bear_trades")
    add("Bull + bear regime coverage", bull is not None and bear is not None,
        int(bull or 0) > 0 and int(bear or 0) > 0,
        f"{int(bull or 0)} bull / {int(bear or 0)} bear exits")

    # Mirrors the gate itself (beats_market): out-return holding the same assets,
    # OR out-Sharpe them when the benchmark's Sharpe is positive. Requiring BOTH
    # (the old check) told builders they were failing a gate they had cleared.
    mkt_sharpe = oos.get("market_sharpe")
    mkt_return = oos.get("market_return_pct")
    beats = oos.get("beats_market")
    if beats is None and ret is not None:
        beats = float(ret or 0.0) > float(mkt_return or 0.0)
    if beats is not None:
        detail_parts = []
        if ret is not None and mkt_return is not None:
            detail_parts.append(f"return {float(ret or 0.0):+.1f}% vs {float(mkt_return or 0.0):+.1f}%")
        if sharpe is not None and mkt_sharpe is not None:
            detail_parts.append(f"Sharpe {float(sharpe or 0.0):.2f} vs {float(mkt_sharpe or 0.0):.2f}")
        add("Beats its buy-and-hold benchmark", True, bool(beats),
            " · ".join(detail_parts) or "return vs buy-and-hold")
    return gates


def _per_asset_block(current: dict) -> str:
    """Render the per-asset OOS breakdown for a multi-asset batch.

    The alpha gate requires a strict majority (>60%) of the batch's assets to be
    profitable OOS, but the aggregate metrics hide which symbols are dragging.
    This surfaces each asset's OOS return/Sharpe/trade-count (weakest first) and
    flags the ones failing, so the builder can target the laggards without
    breaking the assets that already work. Empty for single-asset runs or when no
    per-asset data was supplied (e.g. crash-repair passes).
    """
    rows = current.get("per_asset") or []
    if len(rows) < 2:
        return ""
    ordered = sorted(rows, key=lambda r: float(r.get("return_pct") or 0.0))
    lines: list[str] = []
    positive = 0
    for r in ordered:
        ret = float(r.get("return_pct") or 0.0)
        sharpe = float(r.get("sharpe") or 0.0)
        trades = int(r.get("num_trades") or 0)
        if ret > 0.0:
            positive += 1
        flag = "" if (ret > 0.0 and trades >= 5) else "  <-- dragging the batch gate"
        lines.append(
            f"  {str(r.get('symbol') or '?')}: OOS return {ret:+.1f}%, "
            f"Sharpe {sharpe:.2f}, {trades} trades{flag}"
        )
    return (
        "Per-asset OOS breakdown (the batch alpha gate needs > 60% of assets "
        f"profitable OOS; currently {positive}/{len(rows)} positive). Fix the "
        "weakest assets with a structural change that does not break the strong "
        "ones:\n" + "\n".join(lines) + "\n\n"
    )


def _gate_ladder_block(current: dict) -> str:
    """Render the small-gate scoreboard and point the builder at the next 2 rungs.

    Empty string when no gate is computable (e.g. an errored candidate or empty
    metrics), so error-repair passes are never cluttered with a stale ladder.
    """
    gates = _small_gate_ladder(current)
    if not gates:
        return ""
    scoreboard = "\n".join(
        f"  [{'x' if g['passed'] else ' '}] {g['name']} — {g['detail']}" for g in gates
    )
    unmet = [g["name"] for g in gates if not g["passed"]]
    if unmet:
        nxt = unmet[:2]
        if len(nxt) == 1:
            target = f"Your next gate to clear is: {nxt[0]}."
        else:
            target = (
                f"Your next two gates to clear, in order, are: (1) {nxt[0]}; "
                f"then (2) {nxt[1]}."
            )
        directive = (
            target
            + " Make ONE bounded, structural change whose explicit purpose is to move "
            "at least one of these from unmet to met. Do not spend this pass on anything "
            "that neither advances a listed gate nor measurably improves OOS Sharpe/return."
        )
    else:
        directive = (
            "Every listed gate is met. Use this pass only to WIDEN the margin — raise OOS "
            "Sharpe/return or cut IS->OOS decay — without breaking any gate above."
        )
    return (
        "OOS gate ladder (hard filters, in pipeline order — each must hold to be "
        "archived; clear them low-to-high):\n" + scoreboard + "\n\n" + directive + "\n\n"
    )


def _build_prompt(code: str, current: dict, history: list[dict],
                  error: str | None = None, cycle_number: int = 1,
                  spec: dict | None = None,
                  trials: list[dict] | None = None) -> str:
    last_failed = next(
        (
            h for h in reversed(history)
            if h.get("error") or h.get("accepted") is False
        ),
        None,
    )
    failure_line = "  (none)"
    if last_failed:
        failure_line = (
            f"  error={str(last_failed.get('error', ''))[-500:]} "
            f"hypothesis={str(last_failed.get('hypothesis', ''))[:120]}"
        )
    cycle_focus = {
        1: (
            "Cycle 1 — Foundational Edge (target Gate 1 · Viability, and lay the groundwork "
            "for Gate 2): the goal of this cycle is a COMPLETE, LAYERED strategy that already "
            "earns money out-of-sample — aim for positive OOS return, OOS Sharpe >= 0.5, and "
            "enough OOS trades (~30 across the asset batch is a HARD gate). A bare single-crossover rule "
            "is not sufficient, but neither is a stack of hard-ANDs that starves the trade count: "
            "the layers must COMBINE PERMISSIVELY — a RECURRING trigger that re-arms often, a "
            "regime filter used as a directional BIAS (not a veto), one LIGHT confirmation, and "
            "structured volatility-based risk. If the strategy trades too rarely, your edit "
            "should make the trigger re-arm more often or relax an over-tight filter — trade "
            "frequency comes FIRST this cycle. Fix any crash first, but do not stop at 'it runs'."
        ),
        2: (
            "Cycle 2 — Strategic Metrics (target Gate 2 · Alpha Gate): the foundation already "
            "trades; now raise the QUALITY of the edge. Push OOS Sharpe UP and IS->OOS Sharpe "
            "decay DOWN (keep decay < 0.75), and beat buy-and-hold of the same assets: a higher "
            "OOS return, or a higher OOS Sharpe when the benchmark's Sharpe is positive. "
            "Prefer edits that make entries more selective and robust across regimes over edits "
            "that trade more often. Modify only structural entry/exit logic, ATR-style risk, "
            "regime filters, volume/trend confirmation, or exits — never numeric defaults or "
            "thresholds."
        ),
        3: (
            "Cycle 3 — Fine-Tuning to Pass Every Gate (target Gate 3 · final acceptance): close "
            "the LAST remaining OOS gates — drawdown better than -25%, positive expectancy, bull "
            "AND bear regime coverage, and beating the benchmark — and make the edge hold up "
            "across walk-forward folds. Harden logic and keep the class-level param_ranges valid "
            "for the local deterministic grid sweep. Do not manually select the winning numeric "
            "values."
        ),
    }.get(cycle_number, "Improve bounded strategy logic without numeric tuning.")
    if error:
        # The current code does not even run -- repairing the crash IS the change.
        task = (
            "The strategy FAILED to backtest with this error:\n"
            f"{error[-800:]}\n\n"
            "Fix the bug so it runs (common cause: passing the raw self.data.* "
            "array instead of the `.s` pandas Series into a pandas_ta indicator). "
            "Return the smallest exact edit object that repairs the crash."
            + _targeted_repair_hints(error)
        )
    else:
        task = (
            "Working from the OOS gate ladder above, make ONE purposeful, bounded change "
            "that targets the next unmet gate(s) — or, if every gate is met, widens the "
            "OOS margin. The change MAY add a whole structural layer (an entry-confirmation "
            "filter, a market-regime gate, or a risk/exit module) as a single delta; a "
            "richer, well-motivated multi-layer strategy is preferred over a thin one-signal "
            "rule — but never at the cost of reward:risk discipline, and never by hard-coding "
            "a numeric literal. Return only the edit JSON object."
        )
    # The system prompt orders "Preserve the source article's strategy idea";
    # this block is that idea. Without it Builders 2/4 fly blind and drift.
    spec_block = ""
    if spec:
        brief = spec_brief(spec)
        if brief:
            spec_block = (
                "Source strategy idea (every edit must stay faithful to this):\n"
                + brief + "\n" + commission_brief(spec.get("asset_class")) + "\n\n"
            )
    oos_digest_line = _fmt_trade_digest(current.get("oos", {}))
    digest_block = f"{oos_digest_line}\n" if oos_digest_line else ""
    gate_block = ""
    if cycle_number >= 2 and current.get("oos"):
        oos = current["oos"]
        return_pct = float(oos.get("return_pct", 0.0) or 0.0)
        sharpe = float(oos.get("sharpe", 0.0) or 0.0)
        num_trades = float(oos.get("num_trades", 0.0) or 0.0)
        market_return = float(oos.get("market_return_pct", 0.0) or 0.0)
        market_sharpe = float(oos.get("market_sharpe", 0.0) or 0.0)
        gate_block = (
            "Alpha gate (this strategy is discarded after Cycle 2 unless ALL hold): "
            "positive OOS return; OOS Sharpe >= 0.5; more than 5 OOS trades per asset; "
            "a beat of buy-and-hold of the same assets over the same window — a higher "
            f"return (benchmark {market_return:+.1f}%) or, when the benchmark's Sharpe is "
            f"positive, a higher Sharpe (benchmark {market_sharpe:.2f}); profitable OOS "
            "on > 60% of batch assets.\n\n"
        )
        return_pass = return_pct > 0
        floor_pass = sharpe >= 0.5
        trades_pass = num_trades > 5
        beats = oos.get("beats_market")
        if beats is None:
            beats = return_pct > market_return or (market_sharpe > 0 and sharpe > market_sharpe)
        if beats:
            benchmark_note = "PASS"
        elif market_sharpe > 0:
            benchmark_note = (
                f"FAIL — out-return it by {market_return - return_pct:.1f} pts or "
                f"out-Sharpe it by {market_sharpe - sharpe:.2f}"
            )
        else:
            benchmark_note = f"FAIL — out-return it by {market_return - return_pct:.1f} pts"
        gate_block += (
            "Current standing: "
            f"OOS return {return_pct:+.1f}% ({'PASS' if return_pass else 'FAIL'}); "
            f"OOS Sharpe {sharpe:.2f} vs 0.5 floor ({'PASS' if floor_pass else 'FAIL'}); "
            f"buy-and-hold benchmark ({benchmark_note}); "
            f"OOS trades {num_trades:.0f} per asset ({'PASS' if trades_pass else 'FAIL'}). "
            "The per-asset profitability condition is checked on the full batch.\n\n"
        )
    # The ordered small-gate scoreboard + "next 2 gates" directive. Only shown when
    # there is a runnable candidate to score (never during crash-repair passes), so
    # every optimizing edit is pointed at a concrete next rung of the funnel.
    per_asset_block = "" if error else _per_asset_block(current)
    ladder_block = "" if error else _gate_ladder_block(current)
    trail = _fmt_audit_trail(trials or [])
    if trail:
        history_block = (
            "Audit trail — every builder iteration so far on THIS strategy "
            "(oldest first). Do NOT re-propose a rejected or errored hypothesis; "
            "build on the ACCEPTED ones:\n" + trail + "\n"
        )
    else:
        history_block = "Immediate last failed attempt only:\n" + failure_line + "\n"
    return (
        spec_block
        + "Current strategy code:\n```python\n" + code + "\n```\n\n"
        + cycle_focus + "\n\n"
        f"In-sample metrics:     {_fmt_metrics(current.get('is', {}))}\n"
        f"Out-of-sample metrics: {_fmt_metrics(current.get('oos', {}))}\n"
        + digest_block + "\n"
        + gate_block
        + per_asset_block
        + ladder_block
        + history_block + "\n"
        + task
    )


def _apply_edits(code: str, edits: list[dict]) -> str:
    revised = code
    if not edits:
        raise ValueError("reflect delta contained no edits")
    for edit in edits:
        find = str(edit.get("find", ""))
        replace = str(edit.get("replace", ""))
        if not find:
            raise ValueError("reflect delta edit missing find text")
        if find not in revised:
            raise ValueError("reflect delta find text not found in current code")
        revised = revised.replace(find, replace, 1)
    return revised


def _parse(text: str, current_code: str) -> dict:
    """Pull a delta edit object out of the model reply and apply it."""
    obj = None
    start, end = text.find("{"), text.rfind("}")
    if start != -1 and end != -1:
        try:
            obj = json.loads(text[start:end + 1])
        except json.JSONDecodeError:
            obj = None
    if isinstance(obj, dict) and "edits" in obj:
        return {
            "hypothesis": str(obj.get("hypothesis", "")).strip(),
            "code": _apply_edits(current_code, obj.get("edits") or []),
            "edits": obj.get("edits") or [],
        }
    # Compatibility fallback for injected tests or emergency model drift.
    if isinstance(obj, dict) and "code" in obj:
        return {"hypothesis": str(obj.get("hypothesis", "")).strip(), "code": extract_code(obj["code"])}
    return {"hypothesis": "", "code": extract_code(text)}


def _numeric_class_defaults(code: str) -> dict[str, int | float]:
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return {}
    strategy = next(
        (node for node in tree.body if isinstance(node, ast.ClassDef) and node.name == "Strategy_impl"),
        None,
    )
    values: dict[str, int | float] = {}
    if strategy is None:
        return values
    for node in strategy.body:
        if not isinstance(node, ast.Assign) or len(node.targets) != 1:
            continue
        target = node.targets[0]
        if (
            isinstance(target, ast.Name)
            and isinstance(node.value, ast.Constant)
            and not isinstance(node.value.value, bool)
            and isinstance(node.value.value, (int, float))
        ):
            values[target.id] = node.value.value
    return values


# Trivial constants that are structure, not tuning: list/array indices, short
# look-back guards (`len(self.data) < 2`), increments. Allowing these inline
# avoids false "magic number" rejections on ordinary logic edits.
_STRUCTURAL_LITERALS = {0.0, 1.0, 2.0}


def _logic_numeric_literals(code: str) -> list[float]:
    """Numeric literals in executable LOGIC, excluding the tunable declarations.

    Class-attribute defaults and the ``param_ranges`` grid are the SANCTIONED
    home for numbers — the sandbox sweeps them and the OOS gate judges the
    result — so a builder is free to add a new tunable or widen the grid there.
    What it must not do is bury a hand-picked threshold in ``init``/``next``.
    We therefore police only literals that live outside Strategy_impl's
    class-body assignments; ``changed_defaults`` separately blocks retuning an
    existing class default.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return []
    excluded: set[int] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "Strategy_impl":
            for stmt in node.body:
                if isinstance(stmt, ast.Assign):
                    for sub in ast.walk(stmt):
                        if isinstance(sub, ast.Constant):
                            excluded.add(id(sub))
    return sorted(
        float(node.value)
        for node in ast.walk(tree)
        if (
            isinstance(node, ast.Constant)
            and not isinstance(node.value, bool)
            and isinstance(node.value, (int, float))
            and id(node) not in excluded
        )
    )


def _check_revision(code: str, out_code: str) -> str | None:
    """Return a rejection reason if the revised code breaks the edit contract, else None.

    Covers the three self-correctable violations the model commits: silently
    changing a numeric class default, hard-coding a new inline literal in logic,
    or emitting code that fails the strategy contract (incl. a `param_ranges`
    key that is not a numeric class attribute). Kept separate from `revise` so a
    bounded retry can re-check without re-issuing the whole validate ladder.
    """
    before_defaults = _numeric_class_defaults(code)
    after_defaults = _numeric_class_defaults(out_code)
    changed_defaults = {
        name: (value, after_defaults[name])
        for name, value in before_defaults.items()
        if name in after_defaults and after_defaults[name] != value
    }
    if changed_defaults:
        names = ", ".join(sorted(changed_defaults))
        return f"reflect attempted prohibited manual numeric tuning: {names}; use param_ranges"
    if validate_contract(code)[0]:
        before_logic = Counter(_logic_numeric_literals(code))
        after_logic = Counter(_logic_numeric_literals(out_code))
        introduced = sorted(
            value
            for value, count in after_logic.items()
            if value not in _STRUCTURAL_LITERALS and count > before_logic.get(value, 0)
        )
        if introduced:
            shown = ", ".join(f"{v:g}" for v in introduced)
            return (
                f"reflect hard-coded new inline numeric literal(s) in strategy logic ({shown}); "
                "add tunables as a class attribute with a param_ranges entry instead of a magic "
                "number — the sandbox owns parameter selection"
            )
    ok, reason = validate_contract(out_code)
    if not ok:
        return f"reflect produced invalid code: {reason}"
    return None


def revise(code: str, current: dict, history: list[dict],
           transport=None, model: str | None = None,
           error: str | None = None,
           workflow_id: str = "BATON",
           agent_role: str = "debugger",
           cycle_number: int = 1,
           spec: dict | None = None,
           trials: list[dict] | None = None) -> dict:
    """
    Propose + apply one revision. Returns {"hypothesis", "code"}; the code is
    contract-validated (raises ValueError if the model's rewrite is unusable).

    Pass ``error`` when the current code failed to backtest -- the prompt then
    asks the model to repair the crash instead of optimizing metrics.
    """
    # Leak guard: the reviser is shown ONLY in-sample + out-of-sample SUMMARY
    # metrics. Holdout (the future/lockbox split) and raw price bars are never
    # exposed to the model, no matter what the caller passes in. The per-asset
    # breakdown is whitelisted too -- it carries only per-symbol OOS return/Sharpe/
    # trade-count (already-exposed OOS summaries), never holdout or price data.
    safe_current: dict = {"is": current.get("is", {}), "oos": current.get("oos", {})}
    per_asset = current.get("per_asset")
    if isinstance(per_asset, list):
        safe_current["per_asset"] = [
            {
                "symbol": str(row.get("symbol") or "?"),
                "return_pct": float(row.get("return_pct") or 0.0),
                "sharpe": float(row.get("sharpe") or 0.0),
                "num_trades": int(row.get("num_trades") or 0),
            }
            for row in per_asset
            if isinstance(row, dict)
        ]
    current = safe_current
    prompt = _build_prompt(
        code,
        current,
        history,
        error=error,
        cycle_number=cycle_number,
        spec=spec,
        trials=trials,
    )
    # One bounded self-correction retry: contract violations (a changed numeric
    # default, a new inline magic number, a bad param_ranges key) are the model's
    # own fault and are almost always fixable when it is told exactly what broke.
    # Retrying inside the call turns a whole wasted builder pass (a burned Gemini
    # request + an "error" trial record) into a runnable candidate, without adding
    # a trial record or touching the 12-iteration contract. The retry costs one
    # extra request on the same key only when the first edit is rejected.
    attempt_prompt = prompt
    reason: str | None = None
    out: dict | None = None
    for _attempt in range(2):
        text = llm.generate(
            attempt_prompt,
            system=REFLECT_SYSTEM,
            model=model,
            transport=transport,
            workflow_id=workflow_id,
            agent_role=agent_role,
            thinking_level="high",
        )
        out = _parse(text, code)
        reason = _check_revision(code, out["code"])
        if reason is None:
            return out
        attempt_prompt = prompt + (
            "\n\nYOUR PREVIOUS EDIT WAS REJECTED and NOT applied. Reason: "
            f"{reason}\nReturn a corrected edit that obeys the numeric-literal rule: "
            "NEVER write, change, or remove an inline number in strategy logic; every "
            "new threshold MUST be a class attribute set to a bare number WITH a matching "
            "`param_ranges` entry, and every `param_ranges` key MUST name such a numeric "
            "class attribute. Change only logic/structure — the sandbox owns parameter values."
        )
    raise ValueError(reason)


def gatekeep(
    code: str,
    current: dict,
    transport=None,
    model: str | None = None,
    workflow_id: str = "BATON",
    agent_role: str = "debugger",
    route_status: str = "ROUTE_TO_TUNER",
    next_builder_label: str = "the next builder",
) -> dict:
    route_status = route_status.upper()
    role_label = {
        "debugger": "Builder 2: Debugger & Gatekeeper",
        "tuner": "Builder 3: Tuner & Gatekeeper",
        "optimizer": "Builder 4: Final Optimizer",
    }.get(agent_role, f"{agent_role.title()} Gatekeeper")
    system = (
        f"You are {role_label} for a sandboxed quantitative strategy pipeline. "
        "Review ONLY the supplied IS/OOS aggregate metrics and latest sandbox "
        "status. Return STRICT JSON only with exactly one of these statuses: "
        f"FINISHED or {route_status}. Use FINISHED when the code is structurally "
        "sound and the risk/performance parameters look sufficiently optimized. "
        f"Use {route_status} when the code runs without errors but {next_builder_label} "
        "should make one more bounded pass on numeric thresholds, windows, exits, "
        "or risk parameters. Do not request holdout data."
    )
    prompt = (
        "Strategy code excerpt:\n```python\n"
        + code[:6000]
        + "\n```\n\n"
        f"In-sample metrics:     {_fmt_metrics(current.get('is', {}))}\n"
        f"Out-of-sample metrics: {_fmt_metrics(current.get('oos', {}))}\n\n"
        "Return JSON exactly like: "
        '{"status": "FINISHED", "reason": "<brief reason>"} '
        f'or {{"status": "{route_status}", "reason": "<brief reason>"}}'
    )
    text = llm.generate(
        prompt,
        system=system,
        model=model,
        transport=transport,
        workflow_id=workflow_id,
        agent_role=agent_role,
        thinking_level="high",
    )
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        raise ValueError("gatekeeper response did not contain JSON")
    obj = json.loads(text[start:end + 1])
    status = str(obj.get("status", "")).upper()
    if status not in {"FINISHED", route_status}:
        raise ValueError(f"gatekeeper returned invalid status: {status!r}")
    return {"status": status, "reason": str(obj.get("reason", "")).strip()}
