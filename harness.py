"""
harness.py
==========
Parallel evaluation of ONE strategy spec across a universe of instruments
(ETFs + stocks + crypto + futures).

Each instrument's full IS/OOS/holdout evaluation is CPU-bound and -- for the
codegen builder -- already process-isolated (it shells out to sandbox/runner.py).
So we fan instruments out across a ``multiprocessing.Pool`` (one core left free
for the orchestrator + Gemini) and aggregate the result dicts IN THE PARENT.
Workers share no state and never touch the DB; the parent logs after the pool
joins. Any failure in the parallel layer falls back to identical sequential work
(see parallel.run_parallel_or_sequential).

Process nesting is intentionally only two deep: orchestrator -> pool worker ->
sandbox subprocess. We never add a third layer inside a worker.
"""
from __future__ import annotations

from typing import Any

import parallel

GEMINI_RATE_MARKERS = ("429", "rate", "quota", "resource_exhausted")


def _evaluate_one(job: dict[str, Any]) -> dict[str, Any]:
    """
    Worker: evaluate a single (df, spec) instrument with the selected builder.

    Returns ``{"ok": True, "spec": ..., "result": ...}`` or, so one bad
    instrument never kills the pool, ``{"ok": False, "spec": ..., "error": ...}``.
    NEVER writes the DB -- the parent aggregates and logs.
    """
    spec = job["spec"]
    try:
        if job["use_templates"]:
            from builder_agent import evaluate as eval_fn
        else:
            from codegen_builder import evaluate as eval_fn
        result = eval_fn(job["df"], spec, max_trials=job["max_trials"])
        return {"ok": True, "spec": spec, "result": result}
    except Exception as exc:  # noqa: BLE001 - isolate per-instrument failures
        return {"ok": False, "spec": spec, "error": repr(exc)}


def _gemini_rate_error(outcome: dict[str, Any]) -> bool:
    if outcome.get("ok"):
        return False
    error = str(outcome.get("error", "")).lower()
    return any(marker in error for marker in GEMINI_RATE_MARKERS)


def evaluate_universe(
    jobs: list[dict[str, Any]],
    use_templates: bool,
    max_trials: int,
    pool_size: int | None = None,
) -> list[dict[str, Any]]:
    """
    Evaluate every instrument in `jobs` (each a ``{"df", "spec"}`` mapping).

    Returns one worker-outcome dict per job, in input order. Uses a process pool
    of ``max(1, CPU-1)`` by default, dropping to sequential when parallelism is
    not viable (one core / low memory / pool error).
    """
    work = [
        {
            "df": j["df"],
            "spec": j["spec"],
            "use_templates": use_templates,
            "max_trials": max_trials,
        }
        for j in jobs
    ]
    if pool_size is None:
        pool_size = parallel.backtest_pool_size() if use_templates else parallel.codegen_pool_size()
    outcomes = parallel.run_parallel_or_sequential(_evaluate_one, work, pool_size)
    if not use_templates and pool_size > 1 and any(_gemini_rate_error(o) for o in outcomes):
        print("[parallel] Gemini rate/quota error in codegen pool; retrying failed jobs sequentially")
        for i, outcome in enumerate(list(outcomes)):
            if _gemini_rate_error(outcome):
                outcomes[i] = _evaluate_one(work[i])
    return outcomes
