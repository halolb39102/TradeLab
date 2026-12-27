from __future__ import annotations

import sqlite3

from assumptions import (
    SIMILARITY_THRESHOLD,
    assumption_rows,
    assumption_similarity,
    backfill_existing_assumptions,
    inferred_assumptions,
    record_assumptions,
    render_assumption_document,
)
from store_schema import init


def _connection() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    init(conn)
    return conn


def test_relative_commonality_clusters_reworded_assumptions() -> None:
    left = "A longer trend lookback will reduce false entry signals"
    right = "Longer trend lookbacks reduce false signals on entries"
    assert assumption_similarity(left, right) >= SIMILARITY_THRESHOLD

    conn = _connection()
    try:
        record_assumptions(
            conn,
            [left],
            assumption_type="builder_hypothesis",
            strategy_id="one",
        )
        record_assumptions(
            conn,
            [right],
            assumption_type="builder_hypothesis",
            strategy_id="two",
        )
        rows = assumption_rows(conn)
        assert len(rows) == 1
        assert rows[0]["occurrence_count"] == 2
        assert rows[0]["strategy_count"] == 2
    finally:
        conn.close()


def test_unrelated_assumptions_stay_separate_and_retries_are_idempotent() -> None:
    conn = _connection()
    try:
        kwargs = {
            "assumption_type": "research_inference",
            "strategy_id": "one",
            "source_url": "https://example.test/paper",
            "context": {"batch_id": "batch-1"},
        }
        assert record_assumptions(conn, ["Volatility contracts before breakouts"], **kwargs) == 1
        assert record_assumptions(conn, ["Volatility contracts before breakouts"], **kwargs) == 0
        assert record_assumptions(
            conn,
            ["Mean reversion is stronger after overnight gaps"],
            assumption_type="research_inference",
            strategy_id="two",
        ) == 1
        rows = assumption_rows(conn)
        assert len(rows) == 2
        assert sum(row["occurrence_count"] for row in rows) == 2
    finally:
        conn.close()


def test_same_assumption_clusters_across_research_and_builder_roles() -> None:
    conn = _connection()
    try:
        record_assumptions(
            conn,
            ["Volume confirmation filters weak breakouts"],
            assumption_type="research_inference",
            strategy_id="one",
        )
        record_assumptions(
            conn,
            ["Volume confirmation will filter weak breakout signals"],
            assumption_type="builder_hypothesis",
            strategy_id="two",
        )
        rows = assumption_rows(conn)
        assert len(rows) == 1
        assert rows[0]["assumption_type"] == "mixed"
        assert rows[0]["occurrence_count"] == 2
    finally:
        conn.close()


def test_extracts_only_explicit_research_inferences() -> None:
    spec = {
        "builder_brief": [
            "stated: use a 20-day breakout",
            "inferred: exit after volatility expands",
            "Inferred: EXIT after volatility expands",
        ],
        "entry_rules": "inferred: require above-average volume",
        "exit_rules": "stated: close below the channel",
    }
    assert inferred_assumptions(spec) == [
        "exit after volatility expands",
        "require above-average volume",
    ]


def test_document_ranks_and_explains_api_free_storage(tmp_path) -> None:
    conn = _connection()
    try:
        record_assumptions(
            conn,
            ["Transaction costs remain stable"],
            assumption_type="research_inference",
            strategy_id="one",
        )
        out = render_assumption_document(conn, tmp_path / "assumptions.md")
        text = out.read_text(encoding="utf-8")
        assert "no Gemini or other API calls" in text
        assert "Transaction costs remain stable" in text
        assert "Occurrences" in text
    finally:
        conn.close()


def test_historical_backfill_is_idempotent() -> None:
    conn = _connection()
    try:
        conn.execute(
            """
            INSERT INTO builder_iterations (
                ts, strategy_id, iteration, hypothesis, cycle_number, accepted
            ) VALUES ('now', 'old-strategy', 2, 'A tighter stop reduces tail risk', 1, 0)
            """
        )
        assert backfill_existing_assumptions(conn) == 1
        assert backfill_existing_assumptions(conn) == 0
        assert assumption_rows(conn)[0]["occurrence_count"] == 1
    finally:
        conn.close()
