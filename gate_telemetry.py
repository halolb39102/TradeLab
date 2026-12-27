"""Gate-funnel telemetry: where strategies die and how close the survivors are.

Pure functions over the ``runs`` table (latest run per strategy+symbol), mirroring
the dashboard selection funnel (``dashboard/lib/db.ts``) on the Python side so the
loop and CLI report the same drop-off. Adds the two views the gate diagnosis
turned on:

* ``nearest_near_miss`` -- the failing run closest to clearing its FIRST unmet
  gate, and by how much, so progress is visible one strategy at a time.
* ``frontier_summary`` -- the trade<->Sharpe frontier (best Sharpe among
  floor-clearing runs, sweet-spot count, and how many are high-Sharpe-but-
  trade-starved), the exact bifurcation Tracks A/B/E target.

The gate thresholds are imported from ``builder_agent`` so this never drifts from
the acceptance filters.
"""
from __future__ import annotations

import sqlite3
from typing import Any, Callable

from builder_agent import MIN_OOS_SHARPE, min_required_trades

GATE_SHARPE = MIN_OOS_SHARPE            # 0.5
TRADE_FLOOR = min_required_trades(None)  # 30 (batch floor)
MAX_DEGRADATION = 0.75
MIN_DRAWDOWN = -25.0


def _f(row: dict[str, Any], key: str, default: float) -> float:
    value = row.get(key)
    try:
        return float(value) if value is not None else default
    except (TypeError, ValueError):
        return default


def _trades(row: dict[str, Any]) -> float:
    """OOS trades the floor judges: the batch TOTAL, not the per-asset average.

    ``runs.oos_trades`` is a batch row's per-asset average; ``oos_total_trades``
    holds the total (older rows fall back to average x batch size).
    """
    total = row.get("oos_total_trades")
    if total is not None:
        return _f(row, "oos_total_trades", 0.0)
    return _f(row, "oos_trades", 0.0) * max(1.0, _f(row, "batch_size", 1.0))


def gate_ladder() -> list[dict[str, Any]]:
    """Ordered, builder-controllable gates a run must clear, with a numeric gap.

    Each gate is ``{name, ok(row)->bool, gap(row)->float}`` where ``gap`` is how
    far the run is from passing (0.0 once passed). Mirrors the dashboard ladder
    order so counts reconcile with the funnel the user sees.
    """
    return [
        {"name": "ran cycles", "ok": lambda r: (r.get("cycle_number") or 0) >= 2,
         "gap": lambda r: 0.0},
        {"name": "positive OOS return", "ok": lambda r: _f(r, "oos_return_pct", 0.0) > 0.0,
         "gap": lambda r: max(0.0, -_f(r, "oos_return_pct", 0.0))},
        {"name": f"OOS Sharpe >= {GATE_SHARPE:.1f}", "ok": lambda r: _f(r, "oos_sharpe", -9.0) >= GATE_SHARPE,
         "gap": lambda r: max(0.0, GATE_SHARPE - _f(r, "oos_sharpe", -9.0))},
        {"name": "drawdown > -25%", "ok": lambda r: _f(r, "oos_max_drawdown_pct", -99.0) > MIN_DRAWDOWN,
         "gap": lambda r: max(0.0, MIN_DRAWDOWN - _f(r, "oos_max_drawdown_pct", -99.0))},
        {"name": f">= {TRADE_FLOOR} OOS trades (batch total)", "ok": lambda r: _trades(r) >= TRADE_FLOOR,
         "gap": lambda r: max(0.0, TRADE_FLOOR - _trades(r))},
        {"name": f"IS->OOS decay < {MAX_DEGRADATION}", "ok": lambda r: _f(r, "degradation", 9.0) < MAX_DEGRADATION,
         "gap": lambda r: max(0.0, _f(r, "degradation", 9.0) - MAX_DEGRADATION)},
        {"name": "positive expectancy", "ok": lambda r: _f(r, "oos_expectancy_pct", -1.0) > 0.0,
         "gap": lambda r: max(0.0, -_f(r, "oos_expectancy_pct", -1.0))},
        {"name": "bull + bear regime coverage",
         "ok": lambda r: _f(r, "oos_bull_trades", 0.0) > 0 and _f(r, "oos_bear_trades", 0.0) > 0,
         "gap": lambda r: float((_f(r, "oos_bull_trades", 0.0) <= 0) + (_f(r, "oos_bear_trades", 0.0) <= 0))},
        {"name": "beats market", "ok": lambda r: int(r.get("beats_market") or 0) == 1,
         "gap": lambda r: 0.0 if r.get("beats_market") else 1.0},
    ]


def funnel_counts(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Cumulative survivor count after each gate (each is a subset of the prior)."""
    survivors = list(rows)
    out: list[dict[str, Any]] = []
    for gate in gate_ladder():
        survivors = [r for r in survivors if gate["ok"](r)]
        out.append({"gate": gate["name"], "passed": len(survivors)})
    return out


def nearest_near_miss(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    """The failing run closest to clearing its FIRST unmet gate.

    Ranked by (-gate index, gap): a run stuck at a LATER gate has cleared more of
    the ladder, so it is nearer the finish than one stuck earlier; within the same
    gate the smaller numeric gap wins. Returns ``None`` when every run clears every
    gate (or there are no runs).
    """
    ladder = gate_ladder()
    best: dict[str, Any] | None = None
    for r in rows:
        for i, gate in enumerate(ladder):
            if not gate["ok"](r):
                gap = float(gate["gap"](r))
                key = (-i, gap)
                if best is None or key < best["_key"]:
                    best = {
                        "_key": key,
                        "strategy_id": r.get("strategy_id"),
                        "symbol": r.get("symbol"),
                        "stuck_gate": gate["name"],
                        "gap": gap,
                        "oos_sharpe": r.get("oos_sharpe"),
                        "oos_trades": _trades(r),
                        "oos_return_pct": r.get("oos_return_pct"),
                    }
                break  # only the first unmet gate defines this run's position
    if best is not None:
        best.pop("_key", None)
    return best


def frontier_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    """Trade<->Sharpe frontier: is anything in the sweet spot, or all bifurcated?"""
    floor_clearing = [r for r in rows if _trades(r) >= TRADE_FLOOR]
    sweet = [r for r in floor_clearing if _f(r, "oos_sharpe", -9.0) >= GATE_SHARPE]
    starved_high_sharpe = [
        r for r in rows
        if _f(r, "oos_sharpe", -9.0) >= GATE_SHARPE and _trades(r) < TRADE_FLOOR
    ]
    best_floor_sharpe = max(
        (_f(r, "oos_sharpe", -9.0) for r in floor_clearing), default=None
    )
    return {
        "total": len(rows),
        "floor_clearing": len(floor_clearing),
        "best_sharpe_among_floor_clearing": best_floor_sharpe,
        "sweet_spot": len(sweet),
        "high_sharpe_but_trade_starved": len(starved_high_sharpe),
    }


def latest_runs(db: str = "results.db") -> list[dict[str, Any]]:
    con = sqlite3.connect(db)
    con.row_factory = sqlite3.Row
    try:
        rows = [
            dict(r)
            for r in con.execute(
                "SELECT * FROM runs WHERE id IN "
                "(SELECT MAX(id) FROM runs GROUP BY strategy_id, symbol)"
            )
        ]
    finally:
        con.close()
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "funnel": funnel_counts(rows),
        "nearest_near_miss": nearest_near_miss(rows),
        "frontier": frontier_summary(rows),
    }


def format_summary(db: str = "results.db") -> str:
    """Human-readable one-screen gate report for `bot.py gates` and log lines."""
    rows = latest_runs(db)
    if not rows:
        return "No runs yet — the funnel is empty."
    data = summarize(rows)
    lines = [f"Gate funnel (latest {len(rows)} strategies, cumulative):"]
    for step in data["funnel"]:
        lines.append(f"  {step['passed']:>4}  {step['gate']}")
    fr = data["frontier"]
    best = fr["best_sharpe_among_floor_clearing"]
    best_str = f"{best:.2f}" if best is not None else "n/a"
    lines.append("")
    lines.append(
        f"Trade<->Sharpe frontier: {fr['floor_clearing']}/{fr['total']} clear the "
        f"{TRADE_FLOOR}-trade floor; best OOS Sharpe among them = {best_str} "
        f"(gate {GATE_SHARPE:.1f}). Sweet spot (floor + Sharpe): {fr['sweet_spot']}; "
        f"high-Sharpe-but-trade-starved: {fr['high_sharpe_but_trade_starved']}."
    )
    nm = data["nearest_near_miss"]
    if nm is not None:
        lines.append("")
        lines.append(
            f"Nearest near-miss: {nm['strategy_id']} ({nm['symbol']}) stuck at "
            f"'{nm['stuck_gate']}', gap {nm['gap']:.2f} "
            f"(OOS Sharpe={nm['oos_sharpe']}, trades={nm['oos_trades']}, "
            f"return={nm['oos_return_pct']})."
        )
    return "\n".join(lines)
