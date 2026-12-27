"""Cross-run lessons digest — a self-improving feedback loop.

Every accepted/discarded run and every convergence failure is already logged to
SQLite. This module reads that accumulating history and distills it into a short,
prompt-injectable digest so the Research Agent stops re-proposing idea shapes
that die locally, and the codegen architect learns the failure modes that keep
recurring. It is recomputed from the live DB (cached briefly by row count) so the
guidance sharpens automatically as more runs land — no manual curation.

The digest is intentionally compact (a few hundred tokens): it competes with the
source article for the model's attention, so it states patterns, not tables.
"""
from __future__ import annotations

import os
import re
import sqlite3
from collections import Counter
from typing import Any

import store

# A digest is only meaningful once a handful of runs exist; below this we stay
# silent rather than over-fit guidance to two or three data points.
_MIN_RUNS = 12
# Recompute at most once per this many new runs. Research happens once per
# 8-strategy batch, far rarer than this, so the digest is effectively always
# fresh while a burst of within-batch calls reuses one scan.
_REFRESH_EVERY = 25

_cache: dict[str, Any] = {"row_count": -1, "text": ""}


def _table_exists(conn: sqlite3.Connection, name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (name,)
    ).fetchone()
    return row is not None


# Infrastructure/transport failures (quota, model outages, no data) are real
# operational events but they teach the *model* nothing about writing a better
# strategy, so they are excluded from the strategy-mechanics digest.
_INFRA_NEEDLES = (
    "modelunavailable", "gemini", "quota", "resource_exhausted", "rate limit",
    "no asset jobs", "call failed after retries", "503", "429",
    "connection", "read timed out while fetching", "provider",
)


def _error_signature(text: str) -> str | None:
    """Collapse a raw error/stop message to a stable, human family label.

    Backtest tracebacks vary by path, symbol, and line number; we want the
    recurring *shape* (e.g. an unknown backtesting.py attribute) so counts mean
    something. Returns None for infrastructure noise (not a strategy lesson) and
    falls back to a trimmed first line when nothing else matches.
    """
    low = text.lower()
    if any(n in low for n in _INFRA_NEEDLES):
        return None
    table = [
        ("too few trades / no signals", ("too few trades", "0 trades", "no trades", "num_trades")),
        ("unknown backtesting.py API/attribute", ("has no attribute", "attributeerror", "object has no")),
        ("indicator/indexing shape mismatch", ("shape", "length mismatch", "index", "reindex")),
        ("NaN / division by zero", ("nan", "divide by zero", "zerodivision", "inf")),
        ("name/import not defined", ("not defined", "nameerror", "importerror", "no module")),
        ("timed out", ("timeout", "timed out", "killed")),
        ("contract: Strategy_impl missing/invalid", ("strategy_impl", "contract", "subclass")),
        ("syntax error in generated code", ("syntaxerror", "invalid syntax", "unexpected indent")),
    ]
    for label, needles in table:
        if any(n in low for n in needles):
            return label
    first = re.split(r"[\n:]", text.strip(), maxsplit=1)[0]
    return (first[:60] or "unclassified failure").strip()


def _compute(conn: sqlite3.Connection) -> str:
    if not _table_exists(conn, "runs"):
        return ""
    total = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
    if total < _MIN_RUNS:
        return ""

    lines: list[str] = []
    lines.append(
        f"LOCAL RESULT HISTORY ({total} strategy runs tested on real data so far). "
        "Learn from what has repeatedly failed the local gates; do not re-propose "
        "the same dead shapes."
    )

    # --- Why strategies die at the Iteration-4 viability gate, by family ------
    # Gate 1's reason reads "in-sample viability failed: ..." (older rows:
    # "Failed baseline ..."), and since cycles became earned a viability stop is
    # also the only way a run ends in Cycle 1. Matching the legacy text alone
    # counted zero and silenced this whole lesson.
    columns = {row[1] for row in conn.execute("PRAGMA table_info(runs)")}
    earned_cycle_stop = "COALESCE(cycle_number, 1) < 2 OR " if "cycle_number" in columns else ""
    rows = conn.execute(
        f"""
        SELECT family,
               COUNT(*) AS n,
               SUM(
                   {earned_cycle_stop}early_stop_reason LIKE 'in-sample viability failed%'
                   OR early_stop_reason LIKE 'Failed baseline%'
               ) AS gate1,
               SUM(is_trades < 10) AS few_trades,
               SUM(is_sharpe < 0) AS neg_is
        FROM runs
        WHERE family IS NOT NULL AND family <> ''
        GROUP BY family
        HAVING n >= 5
        ORDER BY n DESC
        """
    ).fetchall()
    problem_bits = []
    for family, n, gate1, few_trades, neg_is in rows:
        gate1_pct = round(100.0 * (gate1 or 0) / n)
        if gate1_pct < 60:
            continue  # this family is not a systemic problem; skip it
        cause = "traded too rarely (<10 IS trades)" if (few_trades or 0) >= (neg_is or 0) \
            else "was unprofitable in-sample"
        problem_bits.append(f"'{family}' failed {gate1_pct}% of the time (mostly {cause})")
    if problem_bits:
        lines.append(
            "High local failure rates: " + "; ".join(problem_bits[:4])
            + ". Only pursue such ideas when the article gives a genuinely "
            "different, active mechanism; otherwise prefer another idea."
        )

    # --- What has actually shown OOS promise (positive exemplars) ------------
    good = conn.execute(
        """
        SELECT family, COUNT(*) n, ROUND(AVG(oos_sharpe), 2) avg_oos
        FROM runs
        WHERE family IS NOT NULL AND family <> ''
        GROUP BY family
        HAVING n >= 5
        ORDER BY avg_oos DESC
        LIMIT 2
        """
    ).fetchall()
    promising = [f"'{fam}' (avg OOS Sharpe {avg})" for fam, _n, avg in good if avg is not None and avg > -0.5]
    if promising:
        lines.append("Relatively better OOS so far: " + ", ".join(promising) + ".")

    # --- Recurring convergence failures the builders keep hitting ------------
    sigs: Counter[str] = Counter()
    if _table_exists(conn, "strategy_failures"):
        for (err,) in conn.execute(
            "SELECT error FROM strategy_failures WHERE error IS NOT NULL AND error <> '' "
            "ORDER BY id DESC LIMIT 400"
        ):
            sig = _error_signature(str(err))
            if sig:
                sigs[sig] += 1
    # Only surface genuinely recurring code-level failures (>= 3 hits); a
    # one-off traceback is noise that would crowd out the article.
    top = [f"{label} (x{count})" for label, count in sigs.most_common(3) if count >= 3]
    if top:
        lines.append(
            "Most common build/backtest failures recently: " + "; ".join(top)
            + ". Specify mechanics that avoid these: use only real backtesting.py "
            "APIs, ensure the rules actually generate periodic entries and exits, "
            "and guard indicator math against NaN/zero-division."
        )

    # A concrete, always-true nudge distilled from the dominant failure above.
    lines.append(
        "Bias toward mechanisms that trade at least ~1-2 times per month with "
        "explicit, symmetric entry AND exit logic — thin-trading specs die at the "
        "viability gate before any tuning can help them."
    )
    return "\n".join(lines)


def lessons_digest(db: str | None = None, *, force: bool = False) -> str:
    """Return the current cross-run lessons digest (possibly empty).

    Cheap and safe to call on every prompt build: it reuses a cached digest
    until enough new runs accumulate, and never raises — a research prompt must
    render even if the store is missing or mid-migration.

    Set LESSONS_DISABLED=1 to force an empty digest (used by the test suite to
    stay hermetic and off the operator's live results.db).
    """
    if os.environ.get("LESSONS_DISABLED"):
        return ""
    target = db or store.DEFAULT_DB
    try:
        # Read-only: the digest must never trigger a schema migration (store's
        # init would) or lock the DB the loop is writing to. A missing DB raises
        # here and we fall back to the cached text.
        conn = sqlite3.connect(f"file:{target}?mode=ro", uri=True, timeout=5)
    except Exception:  # noqa: BLE001 - guidance is best-effort, never fatal
        return _cache["text"]
    try:
        if not _table_exists(conn, "runs"):
            return ""
        row_count = conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0]
        if (not force
                and _cache["row_count"] >= 0
                and abs(row_count - _cache["row_count"]) < _REFRESH_EVERY):
            return _cache["text"]
        text = _compute(conn)
        _cache["row_count"] = row_count
        _cache["text"] = text
        return text
    except Exception:  # noqa: BLE001
        return _cache["text"]
    finally:
        try:
            conn.close()
        except Exception:  # noqa: BLE001
            pass
