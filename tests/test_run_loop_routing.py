"""continuous_learn_loop routing: codegen path -> independent lanes vs fallback."""
from __future__ import annotations

import orchestrator
import run_loop


def _patch_loop_prereqs(monkeypatch):
    # Neutralize the DB-touching startup steps so the routing decision is all we test.
    monkeypatch.setattr(run_loop, "clear_termination", lambda _db: None)
    monkeypatch.setattr(run_loop, "clear_skip_wait", lambda _db: None)
    monkeypatch.setattr(run_loop, "recover_orphaned_fill_batches", lambda _db: 0)
    monkeypatch.setattr(run_loop, "reconcile_stale_runtime_processes", lambda _db: 0)
    monkeypatch.setattr(run_loop, "_check_builder", lambda _use_templates: None)
    monkeypatch.setattr(run_loop, "termination_requested", lambda _db: False)


def test_codegen_loop_routes_to_independent_lanes(monkeypatch):
    _patch_loop_prereqs(monkeypatch)
    captured: dict[str, object] = {}

    def fake_lanes(**kwargs):
        captured.update(kwargs)

    monkeypatch.setattr(orchestrator, "run_independent_baton_lanes", fake_lanes)
    # If the old per-cycle path were taken it would call learn_cycle; fail loudly.
    monkeypatch.setattr(run_loop, "learn_cycle", lambda **_k: (_ for _ in ()).throw(
        AssertionError("should not fall back to the per-cycle learn_cycle path")
    ))
    monkeypatch.delenv("INDEPENDENT_LANES", raising=False)

    run_loop.continuous_learn_loop(
        minutes=2.0, cycles=3, db="x.db", export="out.xlsx",
        model="gemini-3.1-flash-lite", use_gemini=True,
        max_docs=4, use_templates=False, max_sources_per_cycle=1,
    )

    # max_docs is translated to max_strategies; cycles -> per-lane max_iterations;
    # minutes -> report interval; loop-only kwargs are stripped.
    assert captured["max_strategies"] == 4
    assert captured["max_iterations"] == 3
    assert captured["report_interval_seconds"] == 120.0
    assert captured["use_gemini"] is True
    assert "use_templates" not in captured
    assert "max_docs" not in captured


def test_independent_lanes_disabled_falls_back_to_per_cycle(monkeypatch):
    _patch_loop_prereqs(monkeypatch)
    monkeypatch.setattr(orchestrator, "run_independent_baton_lanes", lambda **_k: (_ for _ in ()).throw(
        AssertionError("INDEPENDENT_LANES=0 must not use the persistent-lane path")
    ))
    calls: list[int] = []
    monkeypatch.setattr(run_loop, "learn_cycle", lambda **_k: calls.append(1))
    monkeypatch.setattr(run_loop, "_sleep_or_terminate", lambda *_a, **_k: False)
    monkeypatch.setenv("INDEPENDENT_LANES", "0")

    run_loop.continuous_learn_loop(
        minutes=1.0, cycles=2, db="x.db", export="out.xlsx",
        use_templates=False, max_docs=4,
    )
    assert calls == [1, 1]  # two per-cycle iterations, old path
