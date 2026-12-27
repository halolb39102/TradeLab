"""Cross-run lessons digest: distilled, self-refreshing, and hermetic."""
import sqlite3

import lessons


def _make_db(path, families):
    """Seed a runs table with (family, n_rows, gate1_fail, few_trades) tuples."""
    conn = sqlite3.connect(path)
    conn.execute(
        """CREATE TABLE runs (
            id INTEGER PRIMARY KEY, family TEXT, is_trades INTEGER,
            is_sharpe REAL, oos_sharpe REAL, early_stop_reason TEXT)"""
    )
    rid = 0
    for family, n, gate1_fail, few_trades in families:
        for i in range(n):
            failed = i < gate1_fail
            thin = i < few_trades
            conn.execute(
                "INSERT INTO runs VALUES (?,?,?,?,?,?)",
                (
                    rid,
                    family,
                    5 if thin else 40,
                    -1.0 if (failed and not thin) else 0.5,
                    -1.2 if failed else 0.8,
                    "Failed baseline viability gates at Iteration 4." if failed else "",
                ),
            )
            rid += 1
    conn.commit()
    conn.close()


def test_digest_is_empty_below_minimum(tmp_path, monkeypatch):
    monkeypatch.delenv("LESSONS_DISABLED", raising=False)
    db = tmp_path / "r.db"
    _make_db(db, [("trend", 5, 5, 0)])  # only 5 runs, below _MIN_RUNS
    assert lessons.lessons_digest(str(db), force=True) == ""


def test_digest_flags_high_failure_family_and_cause(tmp_path, monkeypatch):
    monkeypatch.delenv("LESSONS_DISABLED", raising=False)
    db = tmp_path / "r.db"
    # mean_reversion: 95% fail, unprofitable IS. breakout: 90% fail, thin trades.
    _make_db(db, [("mean_reversion", 20, 19, 0), ("breakout", 20, 18, 18)])
    text = lessons.lessons_digest(str(db), force=True)
    assert "mean_reversion" in text and "unprofitable in-sample" in text
    assert "breakout" in text and "traded too rarely" in text
    # The always-on nudge about active, symmetric mechanics is present.
    assert "entry AND exit" in text.upper() or "entry and exit" in text.lower()


def test_env_flag_forces_empty(tmp_path, monkeypatch):
    db = tmp_path / "r.db"
    _make_db(db, [("trend", 20, 19, 0)])
    monkeypatch.setenv("LESSONS_DISABLED", "1")
    assert lessons.lessons_digest(str(db), force=True) == ""


def test_infra_errors_excluded_from_signatures():
    assert lessons._error_signature("ModelUnavailable: Gemini model x") is None
    assert lessons._error_signature("RuntimeError: no asset jobs could be prepared") is None
    assert lessons._error_signature("AttributeError: 'Strategy' object has no attribute 'foo'") \
        == "unknown backtesting.py API/attribute"


def test_digest_counts_current_viability_failures(tmp_path, monkeypatch):
    # Gate 1 now records "in-sample viability failed: ..." and stops the build
    # in Cycle 1; matching only the legacy "Failed baseline" text counted zero.
    monkeypatch.delenv("LESSONS_DISABLED", raising=False)
    db = tmp_path / "r.db"
    conn = sqlite3.connect(db)
    conn.execute(
        """CREATE TABLE runs (
            id INTEGER PRIMARY KEY, family TEXT, is_trades INTEGER, is_sharpe REAL,
            oos_sharpe REAL, early_stop_reason TEXT, cycle_number INTEGER)"""
    )
    for rid in range(20):
        failed = rid < 18
        conn.execute(
            "INSERT INTO runs VALUES (?,?,?,?,?,?,?)",
            (rid, "trend", 40, -0.5 if failed else 0.6, 0.2,
             "in-sample viability failed: needs IS Sharpe >= 0" if failed else "", 1 if failed else 3),
        )
    conn.commit()
    conn.close()
    text = lessons.lessons_digest(str(db), force=True)
    assert "'trend' failed 90% of the time" in text
