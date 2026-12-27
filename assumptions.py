"""Local Gemini-assumption ledger with deterministic, API-free clustering.

The ledger consumes text already returned by Gemini.  It never calls a model,
embedding service, search endpoint, or any other network API.
"""
from __future__ import annotations

import datetime as dt
import hashlib
import json
import re
import sqlite3
from collections import Counter
from difflib import SequenceMatcher
from pathlib import Path
from typing import Any, Iterable


SIMILARITY_THRESHOLD = 0.72
NEAR_MATCH_THRESHOLD = 0.58
_PREFIX_RE = re.compile(r"^\s*(?:inferred|assumption|hypothesis)\s*:\s*", re.IGNORECASE)
_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a", "an", "and", "are", "as", "at", "be", "because", "by", "for", "from",
    "in", "is", "it", "of", "on", "or", "that", "the", "this", "to", "use",
    "using", "was", "when", "will", "with",
}


def _stem(token: str) -> str:
    """Collapse conservative English plurals without a third-party NLP model."""
    if len(token) > 4 and token.endswith("ies"):
        return token[:-3] + "y"
    if len(token) > 4 and token.endswith("s") and not token.endswith(("ss", "us", "is")):
        return token[:-1]
    return token


def normalize_assumption(text: str) -> str:
    """Normalize wording while retaining numbers that may change an assumption."""
    text = _PREFIX_RE.sub("", str(text or "").strip().lower())
    tokens = [_stem(token) for token in _TOKEN_RE.findall(text) if token not in _STOPWORDS]
    return " ".join(tokens)


def assumption_tokens(text: str) -> set[str]:
    return set(normalize_assumption(text).split())


def assumption_similarity(left: str, right: str) -> float:
    """Return relative semantic overlap using only deterministic local text math.

    Jaccard measures total commonality, containment measures commonality relative
    to the shorter assumption, and sequence similarity catches rewording with
    nearly identical structure.
    """
    left_normalized = normalize_assumption(left)
    right_normalized = normalize_assumption(right)
    if not left_normalized or not right_normalized:
        return 0.0
    if left_normalized == right_normalized:
        return 1.0
    left_tokens = set(left_normalized.split())
    right_tokens = set(right_normalized.split())
    common = len(left_tokens & right_tokens)
    union = len(left_tokens | right_tokens)
    shorter = min(len(left_tokens), len(right_tokens))
    jaccard = common / union if union else 0.0
    containment = common / shorter if shorter else 0.0
    sequence = SequenceMatcher(None, left_normalized, right_normalized).ratio()
    return round((0.45 * jaccard) + (0.35 * containment) + (0.20 * sequence), 6)


def inferred_assumptions(spec: dict[str, Any]) -> list[str]:
    """Extract only explicitly inferred research claims from an existing spec."""
    candidates: list[Any] = list(spec.get("builder_brief") or [])
    candidates.extend([spec.get("entry_rules"), spec.get("exit_rules")])
    found: list[str] = []
    seen: set[str] = set()
    for candidate in candidates:
        raw = str(candidate or "").strip()
        if not raw.lower().startswith("inferred:"):
            continue
        cleaned = _PREFIX_RE.sub("", raw).strip()
        normalized = normalize_assumption(cleaned)
        if cleaned and normalized and normalized not in seen:
            seen.add(normalized)
            found.append(cleaned)
    return found


def _observation_key(
    text: str,
    *,
    assumption_type: str,
    workflow_id: str,
    agent_role: str,
    strategy_id: str,
    source_url: str,
    context: dict[str, Any],
) -> str:
    payload = {
        "text": normalize_assumption(text),
        "type": assumption_type,
        "workflow": workflow_id,
        "role": agent_role,
        "strategy": strategy_id,
        "source": source_url,
        "context": context,
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def record_assumptions(
    conn: sqlite3.Connection,
    texts: Iterable[str],
    *,
    assumption_type: str,
    workflow_id: str = "",
    agent_role: str = "",
    strategy_id: str = "",
    source_url: str = "",
    context: dict[str, Any] | None = None,
) -> int:
    """Cluster and store assumption observations; returns newly inserted count."""
    context = dict(context or {})
    now = dt.datetime.now(dt.timezone.utc).isoformat()
    inserted = 0
    for raw_value in texts:
        raw_text = str(raw_value or "").strip()[:1000]
        normalized = normalize_assumption(raw_text)
        if not normalized:
            continue
        key = _observation_key(
            raw_text,
            assumption_type=assumption_type,
            workflow_id=workflow_id,
            agent_role=agent_role,
            strategy_id=strategy_id,
            source_url=source_url,
            context=context,
        )
        if conn.execute(
            "SELECT 1 FROM gemini_assumption_observations WHERE observation_key=?",
            (key,),
        ).fetchone():
            continue

        best_id: int | None = None
        best_score = 0.0
        rows = conn.execute(
            """
            SELECT id, canonical_text, assumption_type
            FROM gemini_assumption_clusters
            WHERE status!='merged'
            """,
        ).fetchall()
        best_cluster_type = ""
        for cluster_id, canonical_text, cluster_type in rows:
            score = assumption_similarity(raw_text, str(canonical_text))
            if score > best_score:
                best_id, best_score = int(cluster_id), score
                best_cluster_type = str(cluster_type)

        if best_id is None or best_score < SIMILARITY_THRESHOLD:
            cur = conn.execute(
                """
                INSERT INTO gemini_assumption_clusters (
                    canonical_text, normalized_text, tokens_json, assumption_type,
                    status, occurrence_count, first_seen_ts, last_seen_ts
                ) VALUES (?, ?, ?, ?, 'open', 0, ?, ?)
                """,
                (
                    raw_text,
                    normalized,
                    json.dumps(sorted(assumption_tokens(raw_text))),
                    assumption_type,
                    now,
                    now,
                ),
            )
            best_id, best_score = int(cur.lastrowid), 1.0
        elif best_cluster_type not in {assumption_type, "mixed"}:
            conn.execute(
                "UPDATE gemini_assumption_clusters SET assumption_type='mixed' WHERE id=?",
                (best_id,),
            )

        conn.execute(
            """
            INSERT INTO gemini_assumption_observations (
                observation_key, cluster_id, ts, assumption_type, raw_text,
                normalized_text, similarity, workflow_id, agent_role,
                strategy_id, source_url, context_json
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
            """,
            (
                key, best_id, now, assumption_type, raw_text, normalized, best_score,
                workflow_id, agent_role, strategy_id, source_url,
                json.dumps(context, sort_keys=True, default=str),
            ),
        )
        conn.execute(
            """
            UPDATE gemini_assumption_clusters
            SET occurrence_count=occurrence_count+1, last_seen_ts=?
            WHERE id=?
            """,
            (now, best_id),
        )
        inserted += 1
    return inserted


def assumption_rows(conn: sqlite3.Connection) -> list[dict[str, Any]]:
    """Return ranked cluster rows with breadth and commonality statistics."""
    conn.row_factory = sqlite3.Row
    rows = conn.execute(
        """
        SELECT c.id, c.canonical_text, c.assumption_type, c.status,
               c.resolution_notes, c.occurrence_count, c.first_seen_ts,
               c.last_seen_ts,
               COUNT(DISTINCT NULLIF(o.strategy_id, '')) AS strategy_count,
               COUNT(DISTINCT NULLIF(o.source_url, '')) AS source_count,
               COUNT(DISTINCT NULLIF(o.workflow_id, '')) AS workflow_count,
               AVG(o.similarity) AS mean_similarity
        FROM gemini_assumption_clusters c
        LEFT JOIN gemini_assumption_observations o ON o.cluster_id=c.id
        GROUP BY c.id
        ORDER BY
          CASE c.status WHEN 'open' THEN 0 WHEN 'investigating' THEN 1 ELSE 2 END,
          strategy_count DESC, c.occurrence_count DESC, c.last_seen_ts DESC
        """
    ).fetchall()
    return [dict(row) for row in rows]


def backfill_existing_assumptions(conn: sqlite3.Connection) -> int:
    """Import assumptions from stored Gemini output without re-querying Gemini."""
    inserted = 0
    cache_rows = conn.execute(
        """
        SELECT batch_id, position, workflow_id, strategy_id, source_doc_hash,
               source_url, spec_json
        FROM strategy_cache
        """
    ).fetchall()
    for batch_id, position, workflow_id, strategy_id, doc_hash, source_url, spec_json in cache_rows:
        try:
            spec = json.loads(spec_json or "{}")
        except (TypeError, json.JSONDecodeError):
            continue
        inserted += record_assumptions(
            conn,
            inferred_assumptions(spec),
            assumption_type="research_inference",
            workflow_id=str(workflow_id or ""),
            agent_role="research_source_summary",
            strategy_id=str(strategy_id or ""),
            source_url=str(source_url or ""),
            context={
                "batch_id": batch_id,
                "position": position,
                "source_doc_hash": doc_hash,
            },
        )

    iteration_rows = conn.execute(
        """
        SELECT id, strategy_id, source_url, iteration, cycle_number,
               hypothesis, accepted
        FROM builder_iterations
        WHERE TRIM(COALESCE(hypothesis, '')) != ''
        """
    ).fetchall()
    for row_id, strategy_id, source_url, iteration, cycle, hypothesis, accepted in iteration_rows:
        inserted += record_assumptions(
            conn,
            [str(hypothesis)],
            assumption_type="builder_hypothesis",
            agent_role="builder",
            strategy_id=str(strategy_id or ""),
            source_url=str(source_url or ""),
            context={
                "builder_iteration_id": row_id,
                "iteration": iteration,
                "cycle_number": cycle or 1,
                "accepted": bool(accepted),
            },
        )
    return inserted


def render_assumption_document(
    conn: sqlite3.Connection,
    out: str | Path = "GEMINI_ASSUMPTIONS.md",
) -> Path:
    """Render the durable ledger into a human-readable prioritization document."""
    rows = assumption_rows(conn)
    path = Path(out)
    generated = dt.datetime.now(dt.timezone.utc).isoformat()
    lines = [
        "# Gemini Assumption Ledger",
        "",
        f"_Generated locally from existing Gemini output: {generated}_",
        "",
        "This report makes **no Gemini or other API calls**. Similar observations are "
        f"counted as one assumption when deterministic relative commonality reaches "
        f"`{SIMILARITY_THRESHOLD:.0%}`. Counts prioritize assumptions repeated across "
        "different strategies and sources.",
        "",
        "## What to address first",
        "",
    ]
    open_rows = [row for row in rows if row["status"] in {"open", "investigating"}]
    if not open_rows:
        lines.append("No assumptions have been captured yet.")
    else:
        lines.extend([
            "| ID | Assumption | Type | Occurrences | Strategies | Sources | Status |",
            "|---:|---|---|---:|---:|---:|---|",
        ])
        for row in open_rows:
            assumption = str(row["canonical_text"]).replace("|", "\\|").replace("\n", " ")
            lines.append(
                f"| {row['id']} | {assumption} | {row['assumption_type']} | "
                f"{row['occurrence_count']} | {row['strategy_count']} | "
                f"{row['source_count']} | {row['status']} |"
            )
    lines.extend([
        "",
        "## Interpretation",
        "",
        "- `research_inference` means the Research Agent explicitly labeled a rule as inferred.",
        "- `builder_hypothesis` means a builder proposed the claim as the reason for a code change.",
        "- `mixed` means the same clustered assumption appeared in both kinds of Gemini output.",
        "- Occurrences count repeated observations; Strategies and Sources measure breadth.",
        "- Edit `status` and `resolution_notes` in `gemini_assumption_clusters` to track remediation.",
        "- Similarity is local token overlap plus wording similarity; no embeddings are requested.",
        "",
        "## Resolved assumptions",
        "",
    ])
    resolved = [row for row in rows if row["status"] not in {"open", "investigating"}]
    if not resolved:
        lines.append("None yet.")
    else:
        for row in resolved:
            note = f" — {row['resolution_notes']}" if row["resolution_notes"] else ""
            lines.append(f"- #{row['id']} [{row['status']}] {row['canonical_text']}{note}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path
