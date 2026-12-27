"""
codegen_builder.py
==================
The optional codegen builder lets the LLM write a
`Strategy_impl` (backtesting.py) from the research spec, runs it in the SANDBOX
on IS/OOS, reflects on the OOS result, rewrites, and accepts only OOS-robust
improvements -- exactly the brief's research->build->reflect->rewrite loop.

`evaluate()` returns the SAME result dict shape as `builder_agent.evaluate`
(builder_agent.py:231-271) so `store.log_run` and `selection.pick_best` work
unchanged. The audited template builder is the CLI default.

Production codegen requires `SANDBOX_CMD` and the configured baton builder keys.
Tests inject a
`transport=` callable (a fake LLM) to exercise the loop offline; that is
dependency injection, not a production scaffold.
"""
from __future__ import annotations

import ast
import functools
import hashlib
import inspect
import json
import math
import os
import re
import tempfile
import time
from collections import Counter
from copy import deepcopy
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, as_completed, wait
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

import codegen
import llm
import reflect
# Per-asset-class commission lives in codegen.py so the builder prompts can state
# the rate actually charged; re-exported here for the backtest call sites.
from codegen import (
    COMMISSION_CRYPTO,
    COMMISSION_DEFAULT,
    COMMISSION_EQUITY,
    commission_for_asset_class,
)
from builder_agent import (
    MIN_OOS_SHARPE,
    STRATEGY_ARCHIVE,
    _CONFIRM_WARMUP_BARS,
    _passes_filters,
    _warmup_extended_slice,
    accept_candidate,
    beats_benchmark,
    confirmation_pass,
    holding_period_bars,
    min_required_trades,
    split_global_lockbox,
    split_three_way,
    trade_floor_penalty,
    walk_forward_folds,
)
from market_universe import resolve_asset_class
from market_regime import add_market_mood
from financial_metrics import (
    compute_financial_metrics,
    effective_independent_trials,
    estimate_capacity,
)
from robustness import (
    deterministic_seed,
    gate_verdict,
    monte_carlo_analysis,
    parameter_neighborhood,
    probability_backtest_overfitting,
    robustness_mode,
)
from sandbox.runner import RATIO_CAP, run_strategy

OHLCV = ["Open", "High", "Low", "Close", "Volume"]


@dataclass(frozen=True)
class AssetBatchManifest:
    """Immutable identity of the locally selected batch Gemini cannot edit."""

    asset_class: str
    symbols: tuple[str, ...]


def _asset_batch_manifest(items: list[dict[str, Any]]) -> AssetBatchManifest:
    if not items:
        raise ValueError("asset batch cannot be empty")
    symbols = tuple(str(item["spec"]["universe"][0]) for item in items)
    classes = {str(item["spec"].get("asset_class", "unknown")) for item in items}
    if len(set(symbols)) != len(symbols):
        raise ValueError("asset batch contains duplicate symbols")
    if len(classes) != 1:
        raise ValueError(f"asset batch must contain one asset class; got {sorted(classes)}")
    return AssetBatchManifest(next(iter(classes)), symbols)


def _assert_asset_batch(
    items: list[dict[str, Any]],
    expected: AssetBatchManifest,
) -> None:
    actual = _asset_batch_manifest(items)
    if actual != expected:
        raise RuntimeError(
            "immutable asset batch changed during strategy evaluation: "
            f"expected {expected}, got {actual}"
        )


def _semantic_code_key(code: str, optimize: bool) -> tuple[str, bool]:
    """Hash executable structure so comment/format-only rewrites reuse results."""
    try:
        material = ast.dump(ast.parse(code), annotate_fields=True, include_attributes=False)
    except (SyntaxError, TypeError, ValueError):
        material = str(code).strip()
    return hashlib.sha256(material.encode("utf-8")).hexdigest(), bool(optimize)


def _require_production_sandbox(transport) -> None:
    """Tests inject a transport; real model-written code needs OS isolation."""
    if transport is None and not os.environ.get("SANDBOX_CMD", "").strip():
        raise RuntimeError(
            "LLM codegen requires SANDBOX_CMD with network and file-system isolation; "
            "use the audited template builder otherwise."
        )


class WorkflowCircuitBreaker:
    """Per-strategy runtime guard for sandbox churn and non-convergence."""

    def __init__(self, workflow_id: str, max_consecutive: int = 5) -> None:
        self.workflow_id = workflow_id
        self.max_consecutive = max_consecutive
        self.consecutive = 0
        self.sandbox_error_times: list[float] = []

    def success(self) -> None:
        self.consecutive = 0

    def failure(self, reason: str, sandbox_error: bool = False) -> None:
        import time

        self.consecutive += 1
        if sandbox_error:
            now = time.monotonic()
            self.sandbox_error_times = [t for t in self.sandbox_error_times if now - t < 30.0]
            self.sandbox_error_times.append(now)
            if len(self.sandbox_error_times) >= 3:
                sleep_seconds = float(os.environ.get("WORKFLOW_ERROR_SLEEP_SECONDS", "60"))
                print(
                    f"[workflow {self.workflow_id}] 3 sandbox errors in <30s; "
                    f"sleeping {sleep_seconds:.0f}s to reset rolling window"
                )
                time.sleep(max(0.0, sleep_seconds))
                self.sandbox_error_times.clear()
        if self.consecutive >= self.max_consecutive:
            raise RuntimeError(f"Failed to Converge after {self.consecutive} consecutive failures/rejections: {reason}")


def _telemetry_db() -> str:
    return os.environ.get("TELEMETRY_DB", "results.db")


def _progress(workflow_id: str, message: str) -> None:
    print(f"[workflow {workflow_id}] {message}", flush=True)
    try:
        from runtime_status import set_runtime_stage

        lower = message.lower()
        builder_match = re.search(r"builder[_ ]([1-4])", lower)
        builder_number = int(builder_match.group(1)) if builder_match else 0
        if builder_number:
            stage = f"builder_{builder_number}"
        elif "holdout" in lower:
            stage = "holdout"
        elif "test" in lower:
            stage = "backtest"
        else:
            stage = "builder"
        set_runtime_stage(
            stage,
            detail=message,
            workflow_id=workflow_id,
            builder_number=builder_number,
        )
    except Exception:
        pass


_LIVE_METRIC_KEYS = (
    "return_pct", "sharpe", "sortino", "max_drawdown_pct", "win_rate_pct",
    "num_trades", "expectancy_pct", "market_return_pct", "beats_market",
    "bull_trades", "bear_trades", "bull_return_pct", "bear_return_pct",
)


def _live_metric_summary(metrics: dict[str, Any] | None) -> dict[str, Any]:
    """Small finite-safe metric subset suitable for the live dashboard."""
    metrics = metrics or {}
    out: dict[str, Any] = {}
    for key in _LIVE_METRIC_KEYS:
        value = metrics.get(key)
        if key == "beats_market":
            out[key] = bool(value)
        elif key in {"num_trades", "bull_trades", "bear_trades"}:
            out[key] = int(_finite(value, 0.0))
        else:
            out[key] = _finite(value, 0.0)
    return out


def _live_equity_preview(candidate: dict[str, Any] | None) -> dict[str, Any]:
    """Return at most 160 genuine OOS points from the batch's median asset.

    A representative median-return asset avoids implying that unrelated asset
    account balances form one portfolio. Values are normalized to percentage
    gain, so the chart also does not invent or obscure a principal amount.
    """
    candidate = candidate or {}
    per_asset = [
        row for row in (candidate.get("per_asset") or [])
        if isinstance(row, dict) and isinstance(row.get("oos_m"), dict)
    ]
    symbol = ""
    metrics: dict[str, Any]
    if per_asset:
        ordered = sorted(
            per_asset,
            key=lambda row: _finite((row.get("oos_m") or {}).get("return_pct", 0.0)),
        )
        representative = ordered[len(ordered) // 2]
        metrics = representative.get("oos_m") or {}
        spec = representative.get("spec") or {}
        universe = spec.get("universe") or []
        symbol = str(universe[0]) if universe else ""
    else:
        metrics = candidate.get("oos_m") or {}
    raw = metrics.get("equity_points") or []
    points: list[dict[str, Any]] = []
    for index, row in enumerate(raw):
        if not isinstance(row, dict):
            continue
        equity = _finite(row.get("equity"), math.nan)
        if math.isfinite(equity):
            points.append({"ts": str(row.get("ts", index)), "equity": equity})
    if not points:
        return {}
    first = points[0]["equity"]
    if first == 0:
        return {}
    step = max(1, math.ceil(len(points) / 160))
    sampled = points[::step]
    if sampled[-1] is not points[-1]:
        sampled.append(points[-1])
    return {
        "label": "Median-asset OOS cumulative return",
        "symbol": symbol,
        "points": [
            {"ts": row["ts"], "returnPct": (row["equity"] / first - 1.0) * 100.0}
            for row in sampled
        ],
    }


def _live_history(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    keys = (
        "iteration", "cycle_number", "builder_role", "hypothesis", "accepted",
        "test_reused", "is_return_pct", "is_sharpe", "oos_return_pct",
        "oos_sharpe", "oos_max_drawdown_pct", "oos_win_rate_pct", "oos_trades",
        "oos_expectancy_pct", "market_return", "beats_market", "gate_name",
        "termination_reason", "error",
    )
    return [{key: row.get(key) for key in keys} for row in records[-12:]]


def _live_monte_carlo(robustness_result: dict[str, Any] | None) -> dict[str, Any]:
    mc = (robustness_result or {}).get("monte_carlo") or {}
    return {
        "probabilityLoss": mc.get("probability_loss"),
        "probabilityDrawdown25": mc.get("probability_drawdown_25"),
        "probabilityRuin50": mc.get("probability_ruin_50"),
        "returnHistogram": list(mc.get("return_histogram") or [])[:80],
        "drawdownHistogram": list(mc.get("drawdown_histogram") or [])[:80],
    } if mc else {}


def _publish_live_evidence(
    workflow_id: str,
    spec: dict[str, Any],
    code: str,
    candidate: dict[str, Any] | None,
    trial_records: list[dict[str, Any]],
    *,
    stage: str,
    robustness_result: dict[str, Any] | None = None,
    status: str = "running",
) -> None:
    """Publish one overwrite-only snapshot; failures never affect research."""
    if not workflow_id or workflow_id.upper() not in {"A", "B"}:
        return
    process_id = os.environ.get("TRADINGBOT_RUNTIME_ID", "")
    if not process_id:
        # Unit tests and library callers without the monitored runtime should
        # not create a stray results.db merely for optional observability.
        return
    try:
        from store import publish_workflow_snapshot

        latest = trial_records[-1] if trial_records else {}
        candidate = candidate or {}
        expose_code = os.environ.get("DASHBOARD_EXPOSE_GENERATED_CODE", "1") != "0"
        source_code = str(code or "")
        iteration = len(trial_records)
        builder_role = str(latest.get("builder_role") or "")
        builder_number = {
            "architect": 1, "debugger": 2, "tuner": 3, "optimizer": 4,
        }.get(builder_role, ((max(1, iteration) - 1) % 4) + 1 if iteration else 0)
        payload = {
            "workflowId": workflow_id.upper(),
            "strategyId": str(spec.get("id") or ""),
            "strategyName": str(spec.get("name") or "Unnamed strategy"),
            "sourceTitle": str(spec.get("source_title") or ""),
            "sourceUrl": str(spec.get("source_url") or ""),
            "stage": stage,
            "status": status,
            "iteration": iteration,
            "cycleNumber": int(latest.get("cycle_number") or ((max(1, iteration) - 1) // 4 + 1)),
            "builderNumber": builder_number,
            "builderRole": builder_role,
            "hypothesis": str(latest.get("hypothesis") or ""),
            "latestAccepted": latest.get("accepted") if latest else None,
            "latestError": str(latest.get("error") or ""),
            "codeHash": hashlib.sha256(source_code.encode("utf-8")).hexdigest()[:16] if source_code else "",
            "codeChars": len(source_code),
            "latestCode": source_code if expose_code else "",
            "winningCode": "",
            "codeVisible": expose_code,
            "metrics": {
                "is": _live_metric_summary(candidate.get("is_m")),
                "oos": _live_metric_summary(candidate.get("oos_m")),
            },
            "equity": _live_equity_preview(candidate),
            "history": _live_history(trial_records),
            "monteCarlo": _live_monte_carlo(robustness_result),
            "robustness": {
                "analysisStatus": (robustness_result or {}).get("analysis_status", "not_evaluated"),
                "passed": ((robustness_result or {}).get("verdict") or {}).get("passed"),
                "checks": list(((robustness_result or {}).get("verdict") or {}).get("checks") or [])[:30],
                "walkForward": (robustness_result or {}).get("walk_forward") or {},
                "stressTests": (robustness_result or {}).get("stress_tests") or {},
            },
        }
        publish_workflow_snapshot(
            _telemetry_db(),
            workflow_id=workflow_id,
            process_id=process_id,
            snapshot=payload,
        )
    except Exception:
        return


def _log_runtime_stage(stage: str, seconds: float, workflow_id: str = "") -> None:
    try:
        from store import log_runtime_observation

        log_runtime_observation(_telemetry_db(), stage=stage, seconds=seconds, workflow_id=workflow_id)
    except Exception:
        return


def _log_local_sweep_telemetry(
    workflow_id: str,
    role: str,
    duration_ms: float,
    status: str = "ok",
    error: str = "",
) -> None:
    """Surface Builder 3's free deterministic sweep on the per-agent dashboard.

    The tuner's sweep half runs a local in-sample grid with no Gemini call, so
    on its own it would never write a `system_telemetry` row (its Gemini code
    edit logs a normal row through the LLM path). Emit a zero-token row (model
    ``local-sweep``) for the sweep so its activity and last-seen timestamp track
    the other builders on the dashboard's per-agent panel.
    """
    try:
        from store import log_system_telemetry

        log_system_telemetry(
            _telemetry_db(),
            workflow_id=workflow_id,
            agent_role=llm.telemetry_role(role),
            model="local-sweep",
            prompt_tokens=0,
            candidate_tokens=0,
            duration_ms=duration_ms,
            status=status,
            error=error,
        )
    except Exception:
        return


# Wall-clock stage feeding the telemetry "average processing time per strategy"
# metric. ONE count + its elapsed seconds is logged for EVERY strategy the builder
# processes to a result -- from a cycle-1 early-grave (short) through a full
# cycle-3 build (long). Each strategy contributes its OWN total processing time, so
# the telemetry average is total-time / strategies-processed across the whole
# population, not the time to reach any particular gate. Only "Failed to Converge"
# specs are excluded: they raise before returning any result, so they never became
# a strategy with runs. The set logged here therefore matches the runs table, i.e.
# the "Strategies tested" header.
STRATEGY_TOTAL_STAGE = "strategy_total"


def _time_strategy(func):
    """Record each processed strategy's total wall-clock time into runtime_averages.

    The decorated builder (single/batch/baton) returns per-asset results once it
    finishes a strategy -- whether that strategy died at the first gate or ran the
    full pipeline -- or raises on failure to converge. We log STRATEGY_TOTAL_STAGE
    for any non-empty result, so the telemetry average is the mean total processing
    time over every strategy that produced a result. Injected transports are
    test/offline doubles and must not contaminate production timing forecasts.
    """
    sig = inspect.signature(func)

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        try:
            bound = sig.bind(*args, **kwargs)
            bound.apply_defaults()
            workflow_id = str(bound.arguments.get("workflow_id", "") or "")
        except TypeError:
            workflow_id = str(kwargs.get("workflow_id", "") or "")
            production_transport = kwargs.get("transport") is None
        else:
            production_transport = bound.arguments.get("transport") is None
        start = time.monotonic()
        result = func(*args, **kwargs)
        if result and production_transport:
            _log_runtime_stage(STRATEGY_TOTAL_STAGE, time.monotonic() - start, workflow_id=workflow_id)
        return result

    return wrapper


# --------------------------------------------------------------------------- #
# Metric mapping: sandbox (backtesting.py) -> main's compute_metrics schema    #
# --------------------------------------------------------------------------- #
def _finite(value: Any, default: float = 0.0) -> float:
    """Coerce to float, mapping NaN/inf to ``default``.

    A degenerate backtest (e.g. zero trades) yields a NaN Sharpe. SQLite binds a
    NaN as NULL, which violates the NOT NULL metric columns in ``runs`` and aborts
    the whole lane on insert. A worthless strategy must score as 0.0 and be
    discarded by the gate, not crash the run.
    """
    try:
        f = float(value)
    except (TypeError, ValueError):
        return default
    return f if math.isfinite(f) else default


def _beats_market(
    return_pct: float,
    market_return_pct: float,
    sharpe: float,
    market_sharpe: float,
) -> bool:
    """Return-or-Sharpe benchmark beat; shared with the template path."""
    return beats_benchmark(return_pct, market_return_pct, sharpe, market_sharpe)


def _to_main_metrics(sb: dict[str, Any]) -> dict[str, Any]:
    """Rename/fill sandbox metrics to match strategy.compute_metrics keys."""
    return {
        "return_pct": _finite(sb.get("return_pct", 0.0)),
        "cagr_pct": _finite(sb.get("cagr_pct", 0.0)),
        "sharpe": _finite(sb.get("sharpe", 0.0)),
        "sortino": _finite(sb.get("sortino", 0.0)),
        "calmar": _finite(sb.get("calmar", 0.0)),
        "max_drawdown_pct": _finite(sb.get("max_dd_pct", 0.0)),
        "win_rate_pct": _finite(sb.get("win_rate_pct", 0.0)),
        "num_trades": int(_finite(sb.get("num_trades", 0))),
        "profit_factor": _finite(sb.get("profit_factor", 0.0)),
        "avg_win_pct": 0.0,
        "avg_loss_pct": 0.0,
        "expectancy_pct": _finite(sb.get("expectancy_pct", 0.0)),
        "ending_equity": 0.0,
        "exposure_pct": _finite(sb.get("exposure_pct", 0.0)),
        "equity_returns": list(sb.get("equity_returns") or []),
        "equity_points": list(sb.get("equity_points") or []),
        "trades": list(sb.get("trades") or []),
        "bull_trades": int(_finite(sb.get("bull_trades", 0))),
        "bear_trades": int(_finite(sb.get("bear_trades", 0))),
        "unknown_mood_trades": int(_finite(sb.get("unknown_mood_trades", 0))),
        "bull_pnl": _finite(sb.get("bull_pnl", 0.0)),
        "bear_pnl": _finite(sb.get("bear_pnl", 0.0)),
        "bull_return_pct": _finite(sb.get("bull_return_pct", 0.0)),
        "bear_return_pct": _finite(sb.get("bear_return_pct", 0.0)),
        "bull_bear_profitable": bool(sb.get("bull_bear_profitable", False)),
    }


def _write_slice(df: pd.DataFrame, dir_: str, name: str) -> str:
    path = os.path.join(dir_, name)
    try:
        df.to_parquet(path)
    except Exception:  # noqa: BLE001 - no parquet engine -> csv the sandbox also reads
        path = path[:-8] + ".csv"
        df.to_csv(path)
    return path


def _trade_gate_view(oos_m: dict[str, Any]) -> dict[str, Any]:
    """``oos_m`` with ``num_trades`` replaced by the count the trade floor judges."""
    return {**oos_m, "num_trades": _gate_trades(oos_m)}


def _gate_trades(oos_m: dict[str, Any]) -> int:
    """OOS trade count the trade-floor gates judge.

    A batch aggregate reports ``num_trades`` as the per-asset AVERAGE (the
    display basis every other batch metric uses) and carries the batch TOTAL in
    ``total_trades``. The static 30-trade floor is meant for the batch total:
    each asset's lookback is sized so its OOS window holds only ~30 holding
    periods, so demanding 30 trades from EVERY asset was unreachable for nearly
    every daily strategy and froze builder acceptance after the first runnable
    draft. Single-asset metrics have no ``total_trades`` and fall back to their
    own count.
    """
    return int(_finite(oos_m.get("total_trades", oos_m.get("num_trades", 0))))


def _score(is_m: dict, oos_m: dict, trial_count: int) -> float:
    """Same shape as builder_agent._score_candidate, on metric dicts."""
    degradation = float(is_m["sharpe"]) - float(oos_m["sharpe"])
    return (
        float(oos_m["sharpe"])
        + float(oos_m["expectancy_pct"]) * 0.04
        + float(oos_m["return_pct"]) * 0.01
        + (float(oos_m["win_rate_pct"]) - 50.0) * 0.006
        - max(0.0, degradation) * 0.35
        - abs(min(0.0, float(oos_m["max_drawdown_pct"]))) * 0.015
        - max(0, trial_count - 5) * 0.01
        # Trade-floor alignment: push candidates that can't clear the OOS
        # trade-count gate DOWN (unshippable), and only mildly discourage
        # pathological churn far above it. Replaces the old flat ">40 trades"
        # penalty, which double-counted commission (already in returns/Sharpe)
        # and fought the very gate the pipeline must clear.
        - trade_floor_penalty(_gate_trades(oos_m))
    )


def _oos_fitness(cand: dict[str, Any]) -> float:
    """OOS fitness scalar mirroring builder_agent.accept_candidate's ranking.

    Used to pick the stronger of Builder 3's two candidates (the deterministic
    sweep vs. the Gemini code edit) before deciding acceptance against the
    incumbent. Kept in lockstep with accept_candidate.fitness so the head-to-head
    and the incumbent gate agree on what "better" means.
    """
    oos = cand.get("oos_m") or {}
    sharpe = float(cand.get("oos_sharpe", oos.get("sharpe", 0.0)))
    return_pct = float(oos.get("return_pct", 0.0))
    win_rate = float(oos.get("win_rate_pct", 0.0))
    expectancy = float(oos.get("expectancy_pct", 0.0))
    num_trades = float(cand.get("oos_trades", oos.get("num_trades", 0.0)))
    # Deprioritize candidates that cannot clear the OOS trade-count gate so the
    # Builder-3 head-to-head never picks a trade-starved high-Sharpe variant over
    # a floor-clearing one (kept in lockstep with accept_candidate.fitness).
    return (
        sharpe + return_pct * 0.01 + (win_rate - 50.0) * 0.006 + expectancy * 0.04
        - trade_floor_penalty(num_trades)
    )


def _backtest_is_oos(
    code: str,
    is_path: str,
    oos_path: str,
    timeout: int,
    sandbox_id: str = "",
    is_market_return: float = 0.0,
    oos_market_return: float = 0.0,
    is_market_sharpe: float = 0.0,
    oos_market_sharpe: float = 0.0,
    optimize: bool = False,
    commission: float = COMMISSION_DEFAULT,
    oos_eval_start: int = 0,
) -> dict:
    """Run one candidate on IS and OOS. Returns sandbox + main metrics + summary.

    ``oos_eval_start`` is the number of already-seen warmup bars the OOS slice
    prepends (see ``_prepare_assets``); the OOS metrics are scoped to the bars
    after it so indicators start warm instead of NaN for their whole lookback.
    """
    is_sb = run_strategy(
        code,
        is_path,
        timeout=timeout,
        sandbox_id=f"{sandbox_id}_is",
        optimize=optimize,
        commission=commission,
    )
    if "error" in is_sb:
        return {"error": f"IS: {is_sb['error']}"}
    selected_params = is_sb.get("optimized_params") or {}
    oos_sb = run_strategy(
        code,
        oos_path,
        timeout=timeout,
        sandbox_id=f"{sandbox_id}_oos",
        params=selected_params,
        commission=commission,
        eval_start=oos_eval_start,
    )
    if "error" in oos_sb:
        return {"error": f"OOS: {oos_sb['error']}"}
    is_m, oos_m = _to_main_metrics(is_sb), _to_main_metrics(oos_sb)
    is_m["market_return_pct"] = _finite(is_market_return)
    is_m["market_sharpe"] = _finite(is_market_sharpe)
    is_m["beats_market"] = _beats_market(
        is_m["return_pct"], is_m["market_return_pct"], is_m["sharpe"], is_m["market_sharpe"])
    oos_m["market_return_pct"] = _finite(oos_market_return)
    oos_m["market_sharpe"] = _finite(oos_market_sharpe)
    oos_m["beats_market"] = _beats_market(
        oos_m["return_pct"], oos_m["market_return_pct"], oos_m["sharpe"], oos_m["market_sharpe"])
    return {
        "error": None,
        "is": is_sb, "oos": oos_sb,            # sandbox-keyed, for reflect()
        "is_m": is_m, "oos_m": oos_m,          # main-keyed, for the result row
        "is_sharpe": is_m["sharpe"],
        "oos_sharpe": oos_m["sharpe"],
        "oos_trades": oos_m["num_trades"],
        "optimized_params": selected_params,
        "commission": commission,
    }


def _backtest_pool_size(task_count: int) -> int:
    try:
        configured = int(os.environ.get("LOCAL_BACKTEST_POOL_SIZE", "2"))
    except ValueError:
        configured = 2
    return max(1, min(task_count, configured))


def _to_sandbox_metrics(main: dict[str, Any]) -> dict[str, Any]:
    return {
        "return_pct": float(main.get("return_pct", 0.0)),
        "sharpe": float(main.get("sharpe", 0.0)),
        "sortino": float(main.get("sortino", 0.0)),
        "max_dd_pct": float(main.get("max_drawdown_pct", 0.0)),
        "win_rate_pct": float(main.get("win_rate_pct", 0.0)),
        "num_trades": int(main.get("num_trades", 0)),
        "total_trades": _gate_trades(main),
        "expectancy_pct": float(main.get("expectancy_pct", 0.0)),
        "market_return_pct": float(main.get("market_return_pct", 0.0)),
        "market_sharpe": float(main.get("market_sharpe", 0.0)),
        "beats_market": bool(main.get("beats_market", False)),
        "bull_trades": int(main.get("bull_trades", 0)),
        "bear_trades": int(main.get("bear_trades", 0)),
        "bull_pnl": float(main.get("bull_pnl", 0.0)),
        "bear_pnl": float(main.get("bear_pnl", 0.0)),
        "bull_bear_profitable": bool(main.get("bull_bear_profitable", False)),
    }


def _mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else 0.0


def _aggregate_trade_digest(digests: list[dict[str, Any]]) -> dict[str, Any] | None:
    """Merge per-asset sandbox trade digests into one batch digest.

    The sandbox computes a digest (exit-reason histogram, bars held, win/loss
    size, worst trades) per asset. The batch path used to hand builders only the
    aggregate metrics, so ``reflect._fmt_trade_digest`` never fired on the
    production path. Counts are summed, averages trade-weighted, and the worst
    trades are taken across the whole batch.
    """
    rows = [d for d in digests if isinstance(d, dict) and d.get("exit_reasons")]
    if not rows:
        return None
    reasons: Counter = Counter()
    for d in rows:
        for key, count in (d.get("exit_reasons") or {}).items():
            reasons[str(key)] += int(_finite(count))
    trades = [sum(int(_finite(v)) for v in (d.get("exit_reasons") or {}).values()) for d in rows]
    wins = [int(_finite(d.get("win_count", 0))) for d in rows]
    losses = [int(_finite(d.get("loss_count", 0))) for d in rows]

    def weighted(key: str, weights: list[int]) -> float:
        total = sum(weights)
        if total <= 0:
            return 0.0
        return sum(_finite(d.get(key, 0.0)) * w for d, w in zip(rows, weights)) / total

    worst = sorted(
        (trade for d in rows for trade in (d.get("worst_trades") or []) if isinstance(trade, dict)),
        key=lambda trade: _finite(trade.get("return_pct", 0.0)),
    )[:3]
    return {
        "exit_reasons": dict(reasons),
        "avg_bars_held": round(weighted("avg_bars_held", trades), 2),
        "avg_win_pct": round(weighted("avg_win_pct", wins), 4),
        "avg_loss_pct": round(weighted("avg_loss_pct", losses), 4),
        "win_count": sum(wins),
        "loss_count": sum(losses),
        "worst_trades": worst,
    }


def _trade_weighted(rows: list[dict[str, Any]], key: str) -> float:
    total_trades = sum(max(0, int(row.get("num_trades", 0))) for row in rows)
    if total_trades <= 0:
        return _mean([float(row.get(key, 0.0)) for row in rows])
    return (
        sum(float(row.get(key, 0.0)) * max(0, int(row.get("num_trades", 0))) for row in rows)
        / total_trades
    )


def _aggregate_metrics(rows: list[dict[str, Any]]) -> dict[str, Any]:
    if not rows:
        return _to_main_metrics({})
    strategy_return = _mean([_finite(row.get("return_pct", 0.0)) for row in rows])
    market_return = _mean([_finite(row.get("market_return_pct", 0.0)) for row in rows])
    market_sharpe = _mean([_finite(row.get("market_sharpe", 0.0)) for row in rows])
    strategy_sharpe = _mean([_finite(row.get("sharpe", 0.0)) for row in rows])
    total_trades = sum(int(_finite(row.get("num_trades", 0))) for row in rows)
    bull_trades = sum(int(_finite(row.get("bull_trades", 0))) for row in rows)
    bear_trades = sum(int(_finite(row.get("bear_trades", 0))) for row in rows)
    # Mood P&L is averaged per asset so it lands on the SAME per-asset basis as
    # the headline return_pct (a mean) rather than a cross-asset dollar/percent
    # sum. Summing dollars across separate $100k accounts — and summing
    # per-trade return% twice (per-trade, then per-asset) — produced figures
    # that could not be reconciled against the headline on the dashboard card.
    # Raw P&L remains audit evidence; selection uses regime trade coverage and
    # the dashboard presents percentage returns because each asset has its own
    # virtual account principal.
    bull_pnl = _mean([_finite(row.get("bull_pnl", 0.0)) for row in rows])
    bear_pnl = _mean([_finite(row.get("bear_pnl", 0.0)) for row in rows])
    return {
        "return_pct": strategy_return,
        "cagr_pct": _mean([_finite(row.get("cagr_pct", 0.0)) for row in rows]),
        "sharpe": strategy_sharpe,
        "sortino": _mean([_finite(row.get("sortino", 0.0)) for row in rows]),
        "max_drawdown_pct": _mean([_finite(row.get("max_drawdown_pct", 0.0)) for row in rows]),
        "win_rate_pct": _trade_weighted(rows, "win_rate_pct"),
        # The run row represents one asset batch, so every displayed performance
        # field is a batch aggregate. Keep trade count on the same per-asset
        # basis; the total remains available in the result metadata.
        "num_trades": int(round(total_trades / len(rows))),
        "profit_factor": 0.0,
        "avg_win_pct": 0.0,
        "avg_loss_pct": 0.0,
        "expectancy_pct": _trade_weighted(rows, "expectancy_pct"),
        "ending_equity": 0.0,
        "market_return_pct": market_return,
        "spy_return_pct": _mean([_finite(row.get("spy_return_pct", 0.0)) for row in rows]),
        "market_sharpe": market_sharpe,
        "beats_market": _beats_market(strategy_return, market_return, strategy_sharpe, market_sharpe),
        "total_trades": total_trades,
        "worst_drawdown_pct": min(_finite(row.get("max_drawdown_pct", 0.0)) for row in rows),
        "bull_trades": bull_trades, "bear_trades": bear_trades,
        "unknown_mood_trades": sum(int(_finite(row.get("unknown_mood_trades", 0))) for row in rows),
        "bull_pnl": bull_pnl, "bear_pnl": bear_pnl,
        "bull_return_pct": _mean([_finite(row.get("bull_return_pct", 0.0)) for row in rows]),
        "bear_return_pct": _mean([_finite(row.get("bear_return_pct", 0.0)) for row in rows]),
        "bull_bear_profitable": bool(bull_trades > 0 and bear_trades > 0 and bull_pnl > 0 and bear_pnl > 0),
    }


def _summarize_optimized_params(per_asset: list[dict[str, Any]]) -> dict[str, Any]:
    """Majority vote across the batch's per-asset sandbox sweep selections.

    The deterministic sweep picks params per asset, but the trial record — and
    the audit trail later builders read — needs ONE representative set, so each
    key takes its most common selected value across the batch. Empty when no
    sweep ran (optimize=False leaves per-asset selections empty).
    """
    counters: dict[str, Counter] = {}
    for row in per_asset:
        for key, value in (row.get("optimized_params") or {}).items():
            counters.setdefault(key, Counter())[value] += 1
    return {key: counter.most_common(1)[0][0] for key, counter in sorted(counters.items())}


def _backtest_batch(
    code: str,
    assets: list[dict[str, Any]],
    timeout: int,
    sandbox_id: str = "",
    optimize: bool = False,
) -> dict:
    """
    Run ONE candidate strategy code across the whole asset batch locally.

    Gemini is not involved here. Each asset is evaluated in the sandbox child
    process, then the aggregate IS/OOS metrics feed the reflection loop.
    """
    if not assets:
        return {"error": "no assets supplied for local batch testing"}

    def run_one(idx: int, asset: dict[str, Any]) -> tuple[int, dict[str, Any] | None, str | None]:
        symbol = asset["spec"]["universe"][0]
        commission = commission_for_asset_class(asset["spec"].get("asset_class"))
        cand = _backtest_is_oos(
            code,
            asset["is_path"],
            asset["oos_path"],
            timeout,
            sandbox_id=f"{sandbox_id}_{symbol.replace('/', '_')}",
            is_market_return=asset.get("is_market_return_pct", 0.0),
            oos_market_return=asset.get("oos_market_return_pct", 0.0),
            is_market_sharpe=asset.get("is_market_sharpe", 0.0),
            oos_market_sharpe=asset.get("oos_market_sharpe", 0.0),
            optimize=optimize,
            commission=commission,
            oos_eval_start=int(asset.get("oos_eval_start", 0) or 0),
        )
        if cand.get("error"):
            return idx, None, f"{symbol}: {cand['error']}"
        cand["is_m"]["spy_return_pct"] = _finite(asset.get("is_spy_return_pct", 0.0))
        cand["oos_m"]["spy_return_pct"] = _finite(asset.get("oos_spy_return_pct", 0.0))
        return idx, {**cand, "spec": asset["spec"]}, None

    per_asset_slots: list[dict[str, Any] | None] = [None] * len(assets)
    error_slots: list[str | None] = [None] * len(assets)
    pool_size = _backtest_pool_size(len(assets))

    def collect(completed: list[tuple[int, dict[str, Any] | None, str | None]]) -> bool:
        failed = False
        for idx, row, error in completed:
            if error:
                error_slots[idx] = error
                failed = True
            else:
                per_asset_slots[idx] = row
        return failed

    # Keep only one worker-wave in flight. Broken generated code usually fails on
    # every symbol; queuing all 50 assets would waste up to 100 doomed sandbox
    # launches. Successful results are retained, so healthy code is still tested
    # on every asset exactly once without an extra preflight run.
    if pool_size <= 1:
        for idx, asset in enumerate(assets):
            if collect([run_one(idx, asset)]):
                return {"error": next(error for error in error_slots if error)}
    else:
        with ThreadPoolExecutor(max_workers=pool_size) as executor:
            indexed_assets = iter(enumerate(assets))
            pending = {}
            for _ in range(pool_size):
                try:
                    idx, asset = next(indexed_assets)
                except StopIteration:
                    break
                pending[executor.submit(run_one, idx, asset)] = idx
            while pending:
                finished, _ = wait(pending, return_when=FIRST_COMPLETED)
                for future in finished:
                    pending.pop(future, None)
                    if collect([future.result()]):
                        for queued in pending:
                            queued.cancel()
                        errors = [error for error in error_slots if error]
                        return {"error": "; ".join(errors[:6])}
                    try:
                        idx, asset = next(indexed_assets)
                    except StopIteration:
                        continue
                    pending[executor.submit(run_one, idx, asset)] = idx
    per_asset = [row for row in per_asset_slots if row is not None]
    errors = [error for error in error_slots if error]
    if errors:
        return {"error": "; ".join(errors[:6])}
    if not per_asset:
        return {"error": "no successful asset backtests"}
    is_m = _aggregate_metrics([row["is_m"] for row in per_asset])
    oos_m = _aggregate_metrics([row["oos_m"] for row in per_asset])
    oos_view = _to_sandbox_metrics(oos_m)
    digest = _aggregate_trade_digest(
        [(row.get("oos") or {}).get("trade_digest") for row in per_asset]
    )
    if digest is not None:
        oos_view["trade_digest"] = digest
    return {
        "error": None,
        "is": _to_sandbox_metrics(is_m),
        "oos": oos_view,
        "is_m": is_m,
        "oos_m": oos_m,
        "is_sharpe": is_m["sharpe"],
        "oos_sharpe": oos_m["sharpe"],
        # The acceptance gate's trade count is the batch TOTAL (see _gate_trades);
        # oos_m["num_trades"] stays the per-asset average shown everywhere else.
        "oos_trades": _gate_trades(oos_m),
        "optimized_params": _summarize_optimized_params(per_asset),
        "per_asset": per_asset,
    }


def _timed_backtest_batch(
    code: str,
    assets: list[dict[str, Any]],
    timeout: int,
    stage: str,
    workflow_id: str = "",
    optimize: bool = False,
    cycle_number: int = 1,
    batch_manifest: AssetBatchManifest | None = None,
) -> dict:
    if batch_manifest is not None:
        _assert_asset_batch(assets, batch_manifest)
    start = time.monotonic()
    builder_number = int(stage.rsplit("_", 1)[-1]) if stage.rsplit("_", 1)[-1].isdigit() else 0
    location = (
        f"Cycle {cycle_number}/3 · Builder {builder_number}/4 · "
        if builder_number else f"Cycle {cycle_number}/3 · "
    )
    _progress(
        workflow_id or "BATON",
        f"{location}local sandbox test started on {len(assets)} asset(s)",
    )
    try:
        return _backtest_batch(
            code,
            assets,
            timeout,
            sandbox_id=f"{workflow_id}_{stage}",
            optimize=optimize,
        )
    finally:
        elapsed = time.monotonic() - start
        _log_runtime_stage(stage, elapsed, workflow_id=workflow_id)
        _progress(
            workflow_id or "BATON",
            f"{location}local sandbox test finished in {elapsed:.1f}s",
        )


def _holdout_batch(
    code: str,
    assets: list[dict[str, Any]],
    timeout: int,
    sandbox_id: str = "",
    selected_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    start = time.monotonic()
    _progress(sandbox_id.split("_", 1)[0] or "BATON", f"final holdout test started on {len(assets)} asset(s)")

    def run_one(asset: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        symbol = asset["spec"]["universe"][0]
        path = asset.get("holdout_path")
        if not path:
            return symbol, {}
        commission = commission_for_asset_class(asset["spec"].get("asset_class"))
        hold_sb = run_strategy(
            code,
            path,
            timeout=timeout,
            sandbox_id=f"{sandbox_id}_{symbol.replace('/', '_')}_holdout",
            params=(selected_params or {}).get(symbol, {}),
            commission=commission,
            eval_start=int(asset.get("holdout_eval_start", 0) or 0),
        )
        if "error" in hold_sb:
            return symbol, {}
        metrics = _to_main_metrics(hold_sb)
        metrics["market_return_pct"] = _finite(asset.get("holdout_market_return_pct", 0.0))
        metrics["market_sharpe"] = _finite(asset.get("holdout_market_sharpe", 0.0))
        metrics["beats_market"] = _beats_market(
            metrics["return_pct"], metrics["market_return_pct"], metrics["sharpe"], metrics["market_sharpe"])
        metrics["commission"] = commission
        return symbol, metrics

    holdouts: dict[str, dict[str, Any]] = {}
    pool_size = _backtest_pool_size(len(assets))
    if pool_size <= 1:
        for asset in assets:
            symbol, metrics = run_one(asset)
            holdouts[symbol] = metrics
    else:
        with ThreadPoolExecutor(max_workers=pool_size) as executor:
            futures = [executor.submit(run_one, asset) for asset in assets]
            for future in as_completed(futures):
                symbol, metrics = future.result()
                holdouts[symbol] = metrics
    _progress(
        sandbox_id.split("_", 1)[0] or "BATON",
        f"final holdout test finished in {time.monotonic() - start:.1f}s",
    )
    return holdouts


def _global_lockbox_batch(
    code: str,
    assets: list[dict[str, Any]],
    timeout: int,
    sandbox_id: str = "",
    selected_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, dict[str, Any]]:
    """Run the frozen finalist once on data unavailable to every research stage."""
    start = time.monotonic()
    workflow = sandbox_id.split("_", 1)[0] or "BATON"
    _progress(workflow, f"global lockbox test started on {len(assets)} asset(s)")

    def run_one(asset: dict[str, Any]) -> tuple[str, dict[str, Any]]:
        symbol = asset["spec"]["universe"][0]
        path = asset.get("global_lockbox_path")
        if not path:
            return symbol, {}
        commission = commission_for_asset_class(asset["spec"].get("asset_class"))
        result = run_strategy(
            code,
            path,
            timeout=timeout,
            sandbox_id=f"{sandbox_id}_{symbol.replace('/', '_')}_lockbox",
            params=(selected_params or {}).get(symbol, {}),
            commission=commission,
            eval_start=int(asset.get("global_lockbox_eval_start", 0) or 0),
        )
        if "error" in result:
            return symbol, {}
        metrics = _to_main_metrics(result)
        metrics["market_return_pct"] = _finite(asset.get("global_lockbox_market_return_pct", 0.0))
        metrics["market_sharpe"] = _finite(asset.get("global_lockbox_market_sharpe", 0.0))
        metrics["beats_market"] = _beats_market(
            metrics["return_pct"], metrics["market_return_pct"], metrics["sharpe"], metrics["market_sharpe"])
        metrics["commission"] = commission
        return symbol, metrics

    outcomes: dict[str, dict[str, Any]] = {}
    pool_size = _backtest_pool_size(len(assets))
    if pool_size <= 1:
        for asset in assets:
            symbol, metrics = run_one(asset)
            outcomes[symbol] = metrics
    else:
        with ThreadPoolExecutor(max_workers=pool_size) as executor:
            futures = [executor.submit(run_one, asset) for asset in assets]
            for future in as_completed(futures):
                symbol, metrics = future.result()
                outcomes[symbol] = metrics
    _progress(workflow, f"global lockbox test finished in {time.monotonic() - start:.1f}s")
    return outcomes


# Majority of walk-forward test folds must be profitable for the finished strategy
# to be accepted. For the canonical 3 folds this is "at least 2 of 3"; the strict
# ``positive * 2 > total`` form generalizes it to a majority for any fold count and
# makes the degenerate single-fold fallback require that one (OOS-equivalent) fold
# be positive -- which a strategy that already cleared the OOS alpha gate satisfies,
# so short-history strategies behave as before.
def _walk_forward_batch(
    code: str,
    assets: list[dict[str, Any]],
    timeout: int,
    sandbox_id: str = "",
    selected_params: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Replay the finished strategy on each rolling walk-forward test fold.

    Params are FIXED per asset (``selected_params``): no per-fold re-optimization.
    Each fold's batch return is the mean across the assets evaluated on it; a fold
    is "positive" when that mean return exceeds 0. The strategy passes when a strict
    majority of folds are positive. Sandbox runs happen here only -- this is called
    once, at final acceptance, for strategies that already survived Cycles 1-3.
    """
    selected_params = selected_params or {}
    n_folds = max((len(asset.get("fold_test_paths", []) or []) for asset in assets), default=0)
    start = time.monotonic()
    _progress(
        sandbox_id.split("_", 1)[0] or "BATON",
        f"walk-forward test started: {n_folds} fold(s) x {len(assets)} asset(s)",
    )
    per_fold: list[dict[str, Any]] = []
    for fold_idx in range(n_folds):
        returns: list[float] = []
        for asset in assets:
            paths = asset.get("fold_test_paths", []) or []
            if fold_idx >= len(paths) or not paths[fold_idx]:
                continue
            eval_starts = asset.get("fold_eval_starts", []) or []
            symbol = str(asset["spec"]["universe"][0])
            commission = commission_for_asset_class(asset["spec"].get("asset_class"))
            sb = run_strategy(
                code,
                paths[fold_idx],
                timeout=timeout,
                sandbox_id=f"{sandbox_id}_{symbol.replace('/', '_')}_wf{fold_idx}",
                params=(selected_params or {}).get(symbol, {}),
                commission=commission,
                eval_start=int(eval_starts[fold_idx]) if fold_idx < len(eval_starts) else 0,
            )
            if "error" in sb:
                continue
            returns.append(_finite(sb.get("return_pct", 0.0)))
        mean_return = _mean(returns)
        complete = len(returns) == len(assets)
        per_fold.append({
            "fold": fold_idx,
            "mean_return_pct": mean_return,
            "assets_evaluated": len(returns),
            "assets_expected": len(assets),
            "complete": complete,
            "positive": complete and mean_return > 0.0,
        })
    positive_folds = sum(1 for fold in per_fold if fold["positive"])
    total_folds = len(per_fold)
    complete_folds = sum(1 for fold in per_fold if fold["complete"])
    # Missing/failed asset evidence fails closed. Otherwise one healthy symbol
    # could carry a batch through while broken symbols were silently skipped.
    passed = (
        total_folds > 0
        and complete_folds == total_folds
        and positive_folds * 2 > total_folds
    )
    _progress(
        sandbox_id.split("_", 1)[0] or "BATON",
        f"walk-forward test finished in {time.monotonic() - start:.1f}s: "
        f"{positive_folds}/{total_folds} folds positive",
    )
    return {
        "passed": passed,
        "positive_folds": positive_folds,
        "complete_folds": complete_folds,
        "total_folds": total_folds,
        "folds": per_fold,
    }


def _batch_result(
    base_spec: dict[str, Any],
    aggregate: dict[str, Any],
    hold_m: dict[str, Any],
    trial_records: list[dict],
    code_path: str,
    max_trials: int,
    passed_alpha_gate: bool,
    holdouts: dict[str, dict[str, Any]] | None = None,
    global_lockbox_m: dict[str, Any] | None = None,
    global_lockboxes: dict[str, dict[str, Any]] | None = None,
    walk_forward: dict[str, Any] | None = None,
    robustness_result: dict[str, Any] | None = None,
    robustness_gate_mode: str = "shadow",
) -> dict[str, Any]:
    is_m, oos_m = aggregate["is_m"], aggregate["oos_m"]
    degradation = is_m["sharpe"] - oos_m["sharpe"]
    beats_market = bool(oos_m.get("beats_market", False))
    passes = passed_alpha_gate and beats_market and _passes_filters(
        _trade_gate_view(oos_m), degradation
    )
    extremes = _trial_extremes(trial_records)
    completed_iterations = len(trial_records)
    cycle_number = max(1, min(3, (max(1, completed_iterations) - 1) // 4 + 1))
    per_asset = aggregate.get("per_asset", [])
    walk_forward = walk_forward or {}
    robustness_result = robustness_result or {"analysis_status": "not_evaluated"}
    oos_positive_assets, oos_total_assets, oos_positive_fraction = _positive_oos_asset_stats(
        oos_m, per_asset
    )
    asset_batch = [str(row["spec"]["universe"][0]) for row in per_asset]
    asset_classes = {str(row["spec"].get("asset_class", "unknown")) for row in per_asset}
    providers = {str(row["spec"].get("data_provider", "unknown")) for row in per_asset}
    timeframes = {
        str(row["spec"].get("timeframe", base_spec.get("timeframe", "1d")))
        for row in per_asset
    }
    asset_class = next(iter(asset_classes)) if len(asset_classes) == 1 else "mixed"
    data_provider = next(iter(providers)) if len(providers) == 1 else "mixed"
    timeframe = next(iter(timeframes)) if len(timeframes) == 1 else "mixed"
    holdouts = holdouts or {}
    global_lockbox_m = global_lockbox_m or {}
    global_lockboxes = global_lockboxes or {}
    lockbox_symbols = [str(row["spec"]["universe"][0]) for row in per_asset]
    lockbox_attempted = bool(global_lockboxes)
    lockbox_complete = bool(lockbox_symbols) and all(
        bool(global_lockboxes.get(symbol)) for symbol in lockbox_symbols
    )
    # The common overlap is the exact calendar span available to every asset in
    # the immutable batch. It is more honest than displaying the widest union,
    # which could imply that all symbols were tested over another asset's dates.
    backtest_starts = [str(row.get("backtest_start")) for row in per_asset if row.get("backtest_start")]
    backtest_ends = [str(row.get("backtest_end")) for row in per_asset if row.get("backtest_end")]
    backtest_start = max(backtest_starts, default="")
    backtest_end = min(backtest_ends, default="")
    asset_results = []
    for row in per_asset:
        asset_spec = row["spec"]
        symbol = str(asset_spec["universe"][0])
        asset_results.append({
            "symbol": symbol,
            "asset_class": str(asset_spec.get("asset_class", "unknown")),
            "data_provider": str(asset_spec.get("data_provider", "unknown")),
            "is_metrics": row["is_m"],
            "oos_metrics": row["oos_m"],
            "holdout_metrics": holdouts.get(symbol, {}),
            "global_lockbox_metrics": global_lockboxes.get(symbol, {}),
            "purge_bars": int(row.get("purge_bars") or 0),
            "optimized_params": row.get("optimized_params") or {},
            # Auditability: the commission actually charged for this asset's
            # IS/OOS/holdout runs (see commission_for_asset_class). Absent on
            # rows produced by test doubles that stub out the backtest call.
            "commission": row.get(
                "commission", commission_for_asset_class(asset_spec.get("asset_class"))
            ),
        })
    early_stop_reason = next(
        (
            str(row.get("termination_reason"))
            for row in reversed(trial_records)
            if row.get("termination_reason")
        ),
        "",
    )
    asset_batch_hash = hashlib.sha256(
        json.dumps(asset_batch, separators=(",", ":")).encode("utf-8")
    ).hexdigest()[:16]
    return {
        "strategy_id": base_spec.get("id"), "name": base_spec["name"], "family": base_spec["family"],
        "template": "codegen", "symbol": ", ".join(asset_batch),
        "timeframe": timeframe,
        "asset_class": asset_class,
        "asset_batch": asset_batch,
        "batch_size": len(asset_batch),
        "data_provider": data_provider,
        "source_url": base_spec.get("source_url", ""), "source_title": base_spec.get("source_title", ""),
        "source_fidelity": base_spec.get("source_fidelity", "unknown"),
        "source_fidelity_note": base_spec.get("source_fidelity_note", ""),
        "backtest_start": backtest_start, "backtest_end": backtest_end,
        "params": {
            "generator": "llm-codegen-batch",
            "objective": "robust OOS profitability + win rate + reward/risk",
            "target_reward_risk": (base_spec.get("params") or {}).get("reward_risk", 2.0),
            "reward_risk_source": base_spec.get("reward_risk_source", "default"),
            "asset_batch": asset_batch,
            "asset_batch_hash": asset_batch_hash,
            "batch_size": len(asset_batch),
            "asset_class": asset_class,
            "aggregate_method": "mean per asset; win rate and expectancy trade-weighted",
            "batch_oos_sharpe": aggregate["oos_m"]["sharpe"],
            "batch_oos_return_pct": aggregate["oos_m"]["return_pct"],
            "batch_oos_trades": aggregate["oos_m"]["num_trades"],
            "batch_oos_total_trades": aggregate["oos_m"].get("total_trades", 0),
            "batch_oos_worst_drawdown_pct": aggregate["oos_m"].get("worst_drawdown_pct", 0.0),
            # Cross-asset robustness: fraction of the batch's assets that were
            # individually profitable OOS (see MAJORITY_POSITIVE_FRACTION). Surfaced
            # for auditability; the archive gate requires a strict > 60% majority.
            "oos_positive_asset_count": oos_positive_assets,
            "oos_batch_asset_count": oos_total_assets,
            "oos_positive_asset_fraction": oos_positive_fraction,
            # Cross-time robustness: rolling walk-forward test-fold outcomes (run
            # once at final acceptance). Empty for strategies that never reached it.
            "walk_forward": {
                "passed": walk_forward.get("passed"),
                "positive_folds": walk_forward.get("positive_folds", 0),
                "total_folds": walk_forward.get("total_folds", 0),
                "folds": walk_forward.get("folds", []),
            },
            "optimized_params": {
                row["spec"]["universe"][0]: row.get("optimized_params") or {}
                for row in per_asset
            },
            # Auditability: commission actually charged, per asset (see
            # asset_results for the same figures alongside each asset's metrics).
            "commission_by_asset": {
                row["symbol"]: row["commission"] for row in asset_results
            },
            "completed_iterations": completed_iterations,
            "cycle_number": cycle_number,
            "passed_alpha_gate": passed_alpha_gate,
            "early_stop_reason": early_stop_reason,
            **extremes,
        },
        "trials": len(trial_records), "max_trials": max_trials,
        "trial_records": trial_records,
        "asset_results": asset_results,
        "is_metrics": is_m, "oos_metrics": oos_m, "holdout_metrics": hold_m,
        "global_lockbox_metrics": global_lockbox_m,
        "is_sharpe": is_m["sharpe"], "is_return_pct": is_m["return_pct"],
        "is_max_drawdown_pct": is_m["max_drawdown_pct"], "is_trades": is_m["num_trades"],
        "oos_sharpe": oos_m["sharpe"], "oos_return_pct": oos_m["return_pct"],
        "oos_max_drawdown_pct": oos_m["max_drawdown_pct"],
        "oos_win_rate_pct": oos_m["win_rate_pct"], "oos_trades": oos_m["num_trades"],
        "oos_total_trades": _gate_trades(oos_m),
        "oos_expectancy_pct": oos_m["expectancy_pct"],
        "holdout_sharpe": float(hold_m.get("sharpe", 0.0)),
        "holdout_return_pct": float(hold_m.get("return_pct", 0.0)),
        "holdout_max_drawdown_pct": float(hold_m.get("max_drawdown_pct", 0.0)),
        "holdout_win_rate_pct": float(hold_m.get("win_rate_pct", 0.0)),
        "holdout_trades": int(hold_m.get("num_trades", 0)),
        "holdout_expectancy_pct": float(hold_m.get("expectancy_pct", 0.0)),
        "purge_bars": max((int(row.get("purge_bars") or 0) for row in per_asset), default=0),
        "global_lockbox_status": (
            "complete" if lockbox_complete
            else "unavailable" if lockbox_attempted
            else "not_evaluated"
        ),
        "global_lockbox_start": str(per_asset[0].get("global_lockbox_start", "")) if per_asset else "",
        "global_lockbox_end": str(per_asset[0].get("global_lockbox_end", "")) if per_asset else "",
        "global_lockbox_pass": lockbox_complete and confirmation_pass(global_lockbox_m),
        "global_lockbox_sharpe": float(global_lockbox_m.get("sharpe", 0.0)),
        "global_lockbox_return_pct": float(global_lockbox_m.get("return_pct", 0.0)),
        "global_lockbox_max_drawdown_pct": float(global_lockbox_m.get("max_drawdown_pct", 0.0)),
        "global_lockbox_trades": int(global_lockbox_m.get("num_trades", 0)),
        "market_return": float(oos_m.get("market_return_pct", 0.0)),
        "oos_market_sharpe": float(oos_m.get("market_sharpe", 0.0)),
        "beats_market": beats_market,
        "passed_alpha_gate": passed_alpha_gate,
        "completed_iterations": completed_iterations,
        "cycle_number": cycle_number,
        "early_stop_reason": early_stop_reason,
        "degradation": degradation, "score": _score(is_m, oos_m, len(trial_records)),
        "passes_filters": passes, "decision": "keep" if passes else "discard",
        "analysis_status": robustness_result.get("analysis_status", "not_evaluated"),
        "robustness_mode": robustness_gate_mode,
        "robustness_pass": robustness_result.get("verdict", {}).get("passed") if robustness_result.get("analysis_status") == "complete" else None,
        "approval_status": "approved" if passes else "rejected",
        "robustness_rejection_reasons": robustness_result.get("verdict", {}).get("reasons", []),
        "robustness": robustness_result,
        "code_path": code_path,
    }


def _configuration_returns(cand: dict[str, Any]) -> list[float]:
    series = [
        np.asarray((row.get("oos_m") or {}).get("equity_returns") or [], dtype=float)
        for row in cand.get("per_asset", [])
    ]
    series = [row for row in series if len(row)]
    if not series:
        return []
    size = min(len(row) for row in series)
    return np.mean(np.vstack([row[-size:] for row in series]), axis=0).tolist()


def _record(
    spec: dict,
    template: str,
    iteration: int,
    hypothesis: str,
    cand: dict,
    accepted: bool,
    code_path: str = "",
    test_reused: bool = False,
    builder_role: str = "",
) -> dict:
    is_m, oos_m = cand["is_m"], cand["oos_m"]
    return {
        "strategy_id": spec.get("id"), "name": spec["name"], "family": spec["family"],
        "template": template, "iteration": iteration, "hypothesis": hypothesis,
        "builder_role": builder_role,
        "code_path": code_path,
        "params": cand.get("optimized_params") or {},
        "score": _score(is_m, oos_m, iteration + 1),
        "is_return_pct": is_m["return_pct"], "is_sharpe": is_m["sharpe"],
        "is_sortino": is_m["sortino"], "is_max_drawdown_pct": is_m["max_drawdown_pct"],
        "is_win_rate_pct": is_m["win_rate_pct"], "is_trades": is_m["num_trades"],
        "is_expectancy_pct": is_m["expectancy_pct"],
        "oos_return_pct": oos_m["return_pct"], "oos_sharpe": oos_m["sharpe"],
        "oos_sortino": oos_m["sortino"], "oos_max_drawdown_pct": oos_m["max_drawdown_pct"],
        "oos_win_rate_pct": oos_m["win_rate_pct"], "oos_trades": oos_m["num_trades"],
        "oos_expectancy_pct": oos_m["expectancy_pct"],
        "market_return": oos_m.get("market_return_pct", 0.0),
        "beats_market": bool(oos_m.get("beats_market", False)),
        "cycle_number": min(3, iteration // 4 + 1),
        "optimized_params": cand.get("optimized_params") or {},
        "test_reused": bool(test_reused),
        "gate_name": "",
        "termination_reason": "",
        "degradation": is_m["sharpe"] - oos_m["sharpe"], "accepted": accepted, "error": "",
        # Used only in memory for multiple-testing confidence; store.log ignores it.
        "configuration_returns": _configuration_returns(cand),
    }


def _error_record(spec: dict, template: str, iteration: int,
                  hypothesis: str, error: str, code_path: str = "",
                  builder_role: str = "") -> dict:
    return {
        "strategy_id": spec.get("id"), "name": spec["name"], "family": spec["family"],
        "template": template, "iteration": iteration, "hypothesis": hypothesis,
        "builder_role": builder_role,
        "code_path": code_path,
        "params": {}, "score": None,
        "is_return_pct": None, "is_sharpe": None, "is_sortino": None,
        "is_max_drawdown_pct": None, "is_win_rate_pct": None, "is_trades": None,
        "is_expectancy_pct": None,
        "oos_return_pct": None, "oos_sharpe": None, "oos_sortino": None,
        "oos_max_drawdown_pct": None, "oos_win_rate_pct": None, "oos_trades": None,
        "oos_expectancy_pct": None,
        "market_return": None, "beats_market": False,
        "cycle_number": min(3, iteration // 4 + 1),
        "optimized_params": {}, "gate_name": "", "termination_reason": "",
        "degradation": None, "accepted": False, "error": str(error)[-2000:],
    }


def _trial_extremes(trial_records: list[dict]) -> dict[str, Any]:
    """
    Summarize the best and worst tested builder outputs without storing bulky
    duplicate metric blobs in the main run row.
    """
    rows = [
        row for row in trial_records
        if row.get("oos_sharpe") is not None and row.get("oos_return_pct") is not None
    ]
    if not rows:
        return {
            "best_test_iteration": None,
            "best_test_oos_sharpe": None,
            "best_test_oos_return_pct": None,
            "worst_test_iteration": None,
            "worst_test_oos_sharpe": None,
            "worst_test_oos_return_pct": None,
        }
    best = max(rows, key=lambda row: (float(row.get("oos_sharpe") or 0.0), float(row.get("oos_return_pct") or 0.0)))
    worst = min(rows, key=lambda row: (float(row.get("oos_sharpe") or 0.0), float(row.get("oos_return_pct") or 0.0)))
    return {
        "best_test_iteration": int(best.get("iteration") or 0) + 1,
        "best_test_oos_sharpe": best.get("oos_sharpe"),
        "best_test_oos_return_pct": best.get("oos_return_pct"),
        "worst_test_iteration": int(worst.get("iteration") or 0) + 1,
        "worst_test_oos_sharpe": worst.get("oos_sharpe"),
        "worst_test_oos_return_pct": worst.get("oos_return_pct"),
    }


# Majority-of-assets robustness gate. The batch OOS metrics are a MEAN across the
# asset batch (see _aggregate_metrics), so one lucky asset can carry four losers
# through a positive batch average. To reject regime/asset-luck fits we require a
# strict super-majority of the batch's assets to be individually profitable OOS.
# Primary (and only) per-asset criterion is positive OOS RETURN -- the sign that
# directly maps to "this asset made money on unseen data"; OOS Sharpe positivity
# is implied by, and noisier than, the return sign on the same window. The gate is
# strict ``> 0.60`` so exactly 3-of-5 fails while 4-of-5 passes; a single-asset
# batch trivially passes iff its own OOS return is positive (1/1 > 0.60) and fails
# otherwise (0/1). Aggregate-only callers (no per-asset breakdown) fall back to the
# aggregate return sign, i.e. the historical single-series behavior.
MAJORITY_POSITIVE_FRACTION = 0.60

def _positive_oos_asset_stats(
    oos_m: dict[str, Any],
    per_asset: list[dict[str, Any]] | None,
) -> tuple[int, int, float]:
    """Count assets with positive OOS return. Returns (positive, total, fraction)."""
    rows = [row for row in (per_asset or []) if row.get("oos_m")]
    if rows:
        returns = [_finite(row["oos_m"].get("return_pct", 0.0)) for row in rows]
    else:
        # No per-asset breakdown (single-asset evaluate, or an aggregate-only
        # caller): judge on the aggregate's own OOS return sign.
        returns = [_finite((oos_m or {}).get("return_pct", 0.0))]
    positive = sum(1 for value in returns if value > 0.0)
    total = len(returns)
    return positive, total, (positive / total if total else 0.0)


def _majority_of_assets_positive(
    oos_m: dict[str, Any],
    per_asset: list[dict[str, Any]] | None,
) -> bool:
    positive, total, _fraction = _positive_oos_asset_stats(oos_m, per_asset)
    return total > 0 and positive > MAJORITY_POSITIVE_FRACTION * total


def _qualifies_for_archive(
    oos_m: dict[str, Any],
    per_asset: list[dict[str, Any]] | None = None,
) -> bool:
    """Whether a strategy's code is worth persisting to disk.

    We only keep code that earns its place: it clears the OOS **Alpha
    Gate** (positive OOS return, OOS Sharpe >= 0.5, and more than 5 OOS trades per
    asset on average — the same bar the final gate enforces), **beats its
    buy-and-hold benchmark** (``beats_market``: a higher OOS return than holding
    the same assets over the same window, or a higher Sharpe when the benchmark's
    own Sharpe is positive), and — when a per-asset batch breakdown is available
    — is profitable OOS on a strict super-majority (> 60%) of the batch's assets
    rather than riding one lucky asset (see MAJORITY_POSITIVE_FRACTION).
    Everything else still lands in the spreadsheet/DB as a row; we just don't
    store its code.
    """
    passed_alpha_gate = (
        float(oos_m.get("return_pct", 0.0)) > 0.0
        and float(oos_m.get("sharpe", 0.0)) >= 0.5
        and int(oos_m.get("num_trades", 0)) > 5
    )
    beats_market = bool(oos_m.get("beats_market", False))
    majority_positive = _majority_of_assets_positive(oos_m, per_asset)
    return passed_alpha_gate and beats_market and majority_positive


def _viability_failure(best: dict[str, Any] | None) -> tuple[str, str] | None:
    """Gate 1 (viability), judged at the end of Cycle 1; None when it holds."""
    if best is None or best.get("error"):
        return "viability", "no runnable strategy."
    is_m = best["is_m"]
    if (
        float(is_m.get("sharpe", 0.0)) < 0.0
        or abs(min(0.0, float(is_m.get("max_drawdown_pct", 0.0)))) > 50.0
        or int(is_m.get("num_trades", 0)) < 10
    ):
        return "viability", (
            "in-sample viability failed: needs IS Sharpe >= 0, max drawdown no worse "
            "than -50%, and at least 10 IS trades."
        )
    return None


def _alpha_failure(best: dict[str, Any]) -> tuple[str, str] | None:
    """Gate 2 (OOS alpha gate), judged at the end of Cycle 2; None when it holds."""
    if not _qualifies_for_archive(best["oos_m"], best.get("per_asset")):
        return "alpha_gate", (
            "OOS alpha gate failed: needs positive batch-average OOS return, Sharpe "
            ">= 0.5, more than 5 average OOS trades per asset, a beat of the "
            "buy-and-hold benchmark over the same window (higher return, or higher "
            "Sharpe when the benchmark's is positive), and > 60% of assets profitable."
        )
    return None


def _viability_and_alpha_failure(best: dict[str, Any] | None) -> tuple[str, str] | None:
    """Gates 1 and 2 together, re-checked on the Cycle-3 winner at the final gate."""
    return _viability_failure(best) or _alpha_failure(best)


def _risk_filter_failure(best: dict[str, Any]) -> tuple[str, str] | None:
    """The OOS risk filters plus regime coverage; None when they hold.

    These decide ``passes_filters`` (keep/discard) and the shortlist's regime
    rule, so checking them only AFTER the holdout let finalists that could never
    be kept spend the touched-once holdout and lockbox. The final gate now runs
    them first, as the template path and SYSTEM_GUIDE already did.
    """
    oos_m, is_m = best["oos_m"], best["is_m"]
    degradation = float(is_m.get("sharpe", 0.0)) - float(oos_m.get("sharpe", 0.0))
    regimes_covered = (
        int(oos_m.get("bull_trades", 0) or 0) > 0 and int(oos_m.get("bear_trades", 0) or 0) > 0
    )
    if _passes_filters(_trade_gate_view(oos_m), degradation) and regimes_covered:
        return None
    floor = min_required_trades(None)
    missing = []
    if not float(oos_m.get("max_drawdown_pct", 0.0)) > -25.0:
        missing.append("drawdown better than -25%")
    if _gate_trades(oos_m) < floor:
        missing.append(f"at least {floor} OOS trades across the batch (has {_gate_trades(oos_m)})")
    if not degradation < 0.75:
        missing.append("IS->OOS Sharpe decay under 0.75")
    if not float(oos_m.get("expectancy_pct", 0.0)) > 0.0:
        missing.append("positive OOS expectancy")
    if not float(oos_m.get("sharpe", 0.0)) >= MIN_OOS_SHARPE:
        missing.append(f"OOS Sharpe >= {MIN_OOS_SHARPE}")
    if not regimes_covered:
        missing.append("OOS exits in both a Bull and a Bear regime")
    return "risk_filters", "OOS risk filters failed: needs " + "; ".join(missing) + "."


def _archive_code(
    spec: dict,
    code: str,
    oos_m: dict[str, Any],
    per_asset: list[dict[str, Any]] | None = None,
) -> str:
    """Persist the best strategy code, but only when it qualifies.

    Returns the on-disk path when this version is stored, otherwise "" (so the
    run still records its metrics with no code attached). Storage is best-of:
    a qualifying version overwrites the stored one only when it is strictly
    better (higher OOS Sharpe, then OOS return); a non-qualifying or weaker
    version never clobbers an already-stored better version of the same strategy.
    """
    raw_sid = str(spec.get("id") or spec.get("name", "strategy"))
    sid = re.sub(r"[^A-Za-z0-9._-]+", "_", raw_sid).strip(".") or "strategy"
    out = STRATEGY_ARCHIVE / sid
    path = out / "best_strategy.py"
    meta_path = out / "best_strategy.meta.json"
    if not _qualifies_for_archive(oos_m, per_asset):
        return ""
    # Every qualifying run must point to the exact code whose metrics it stores.
    # Keep a content-addressed copy even when an older run remains the all-time
    # best; otherwise the new DB row would point at different Python code.
    version_path = out / "qualified" / f"{hashlib.sha256(code.encode('utf-8')).hexdigest()[:16]}.py"
    version_path.parent.mkdir(parents=True, exist_ok=True)
    if not version_path.exists():
        version_path.write_text(code, encoding="utf-8")
    new_key = (float(oos_m.get("sharpe", 0.0)), float(oos_m.get("return_pct", 0.0)))
    if path.exists() and meta_path.exists():
        try:
            prev = json.loads(meta_path.read_text(encoding="utf-8"))
            prev_key = (
                float(prev.get("oos_sharpe", float("-inf"))),
                float(prev.get("oos_return_pct", float("-inf"))),
            )
            if new_key <= prev_key:
                return str(version_path)  # exact code for this weaker qualifying run
        except (ValueError, OSError):
            pass
    out.mkdir(parents=True, exist_ok=True)
    path.write_text(code, encoding="utf-8")
    meta_path.write_text(
        json.dumps({"oos_sharpe": new_key[0], "oos_return_pct": new_key[1]}, sort_keys=True),
        encoding="utf-8",
    )
    # Run rows must reference immutable source. best_strategy.py is only the
    # mutable convenience pointer to the strongest version seen so far.
    return str(version_path)


def _archive_iteration_code(spec: dict, code: str, iteration: int) -> str:
    """Intentionally a no-op: per-iteration code is no longer stored.

    Only the qualifying best version of a strategy is archived (see
    :func:`_archive_code`); intermediate iterations are kept out of the archive
    so the disk only ever holds Alpha-Gate/market-beating code. Returns "" so
    callers record an empty code_path for these iterations.
    """
    return ""


def _market_return_for_window(benchmark: pd.DataFrame | None, window: pd.DataFrame) -> float:
    """Close-to-close return of ``benchmark`` over one exact split window.

    Called with the asset's own data for the primary buy-and-hold benchmark and
    with the ^GSPC frame for the secondary S&P 500 reference.
    """
    if benchmark is None or benchmark.empty or window.empty or "Close" not in benchmark:
        return 0.0
    market = benchmark.copy()
    market.index = pd.to_datetime(market.index, utc=True).tz_localize(None)
    start = pd.Timestamp(window.index.min()).tz_localize(None) if pd.Timestamp(window.index.min()).tzinfo else pd.Timestamp(window.index.min())
    end = pd.Timestamp(window.index.max()).tz_localize(None) if pd.Timestamp(window.index.max()).tzinfo else pd.Timestamp(window.index.max())
    close = market.loc[(market.index >= start.normalize()) & (market.index <= end.normalize()), "Close"].dropna()
    if len(close) < 2 or float(close.iloc[0]) == 0.0:
        return 0.0
    return (float(close.iloc[-1]) / float(close.iloc[0]) - 1.0) * 100.0


_EMPTY_TRADES = pd.DataFrame(columns=[
    "Size", "EntryBar", "ExitBar", "EntryPrice", "ExitPrice", "SL", "TP", "PnL",
    "ReturnPct", "EntryTime", "ExitTime", "Duration", "Tag", "Commission",
])


def _market_sharpe_for_window(benchmark: pd.DataFrame | None, window: pd.DataFrame) -> float:
    """Buy-and-hold Sharpe of ``benchmark`` over one exact split window.

    Computed with backtesting.py's own ``compute_stats`` -- the same definition
    (geometric annualized return over compounded volatility, 365-day years when
    the data trades on weekends) as the strategy Sharpe it is compared against.
    The previous arithmetic mean/std x sqrt(252) ran about +0.3 to +0.4 above
    backtesting.py's figure on volatile assets, so a strategy matching
    buy-and-hold exactly still "lost" the risk-adjusted comparison.
    """
    if benchmark is None or benchmark.empty or window.empty or "Close" not in benchmark:
        return 0.0
    market = benchmark.copy()
    market.index = pd.to_datetime(market.index, utc=True).tz_localize(None)
    start = pd.Timestamp(window.index.min()).tz_localize(None) if pd.Timestamp(window.index.min()).tzinfo else pd.Timestamp(window.index.min())
    end = pd.Timestamp(window.index.max()).tz_localize(None) if pd.Timestamp(window.index.max()).tzinfo else pd.Timestamp(window.index.max())
    close = pd.to_numeric(
        market.loc[(market.index >= start.normalize()) & (market.index <= end.normalize()), "Close"],
        errors="coerce",
    ).dropna()
    # Too short a window has no meaningful Sharpe; 0.0 disables the Sharpe path
    # of the benchmark comparison rather than handing out a noisy hurdle.
    if len(close) < 21 or float(close.iloc[0]) <= 0.0:
        return 0.0
    from backtesting._stats import compute_stats

    frame = pd.DataFrame(
        {column: close.to_numpy(float) for column in ("Open", "High", "Low", "Close")},
        index=close.index,
    )
    frame["Volume"] = 0.0
    equity = (close / float(close.iloc[0]) * 100_000.0).to_numpy(float)
    try:
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            stats = compute_stats(_EMPTY_TRADES, equity, frame, None, 0.0)
        sharpe = _finite(stats.get("Sharpe Ratio"), 0.0)
    except Exception:  # noqa: BLE001 - a benchmark hiccup must not abort the strategy
        return 0.0
    return max(-RATIO_CAP, min(RATIO_CAP, sharpe))


def _market_equity_curve_for_window(
    benchmark: pd.DataFrame | None,
    window: pd.DataFrame,
) -> list[dict[str, Any]]:
    """Normalized buy-and-hold curve over the exact split, for chart evidence."""
    if benchmark is None or benchmark.empty or window.empty or "Close" not in benchmark:
        return []
    market = benchmark.copy()
    market.index = pd.to_datetime(market.index, utc=True).tz_localize(None)
    start_raw = pd.Timestamp(window.index.min())
    end_raw = pd.Timestamp(window.index.max())
    start = start_raw.tz_localize(None) if start_raw.tzinfo else start_raw
    end = end_raw.tz_localize(None) if end_raw.tzinfo else end_raw
    close = market.loc[
        (market.index >= start.normalize()) & (market.index <= end.normalize()),
        "Close",
    ].dropna()
    if len(close) < 2 or float(close.iloc[0]) == 0.0:
        return []
    normalized = 100_000.0 * close.astype(float) / float(close.iloc[0])
    return [
        {
            "ts": index.isoformat() if hasattr(index, "isoformat") else str(index),
            "equity": float(value),
        }
        for index, value in normalized.items()
    ]


def _read_split_frame(path: str) -> pd.DataFrame | None:
    """Load a split slice we wrote ourselves, preserving its DatetimeIndex."""
    if not path:
        return None
    try:
        frame = pd.read_parquet(path) if path.endswith(".parquet") else pd.read_csv(path, index_col=0, parse_dates=True)
    except (OSError, ValueError, KeyError, ImportError):
        return None
    if not isinstance(frame.index, pd.DatetimeIndex):
        try:
            frame.index = pd.to_datetime(frame.index)
        except (TypeError, ValueError):
            return None
    return frame


def _portfolio_equity_index(
    return_series: list[tuple[dict[str, Any], np.ndarray]],
    assets: list[dict[str, Any]],
    size: int,
) -> pd.Index | None:
    """Real bar timestamps for the blended portfolio equity curve.

    The blend is the mean of each asset's LAST ``size`` per-bar returns, so the
    calendar that describes it is the last ``size`` bars of the asset whose OOS
    slice is shortest. Falls back to any slice long enough, then to whatever
    timestamps the sandbox managed to report, then to ``None`` (a plain
    RangeIndex) so a missing calendar degrades to "no dates" rather than to
    fabricated ones.
    """
    oos_paths = {
        str(asset["spec"]["universe"][0]): asset.get("oos_path", "")
        for asset in assets
        if (asset.get("spec") or {}).get("universe")
    }
    # Shortest series first: that asset's tail is exactly the blended window.
    for row, _values in sorted(return_series, key=lambda item: len(item[1])):
        universe = (row.get("spec") or {}).get("universe") or []
        frame = _read_split_frame(oos_paths.get(str(universe[0]), "")) if universe else None
        if frame is not None and len(frame) >= size:
            return frame.index[-size:]
    for path in oos_paths.values():
        frame = _read_split_frame(path)
        if frame is not None and len(frame) >= size:
            return frame.index[-size:]
    for row, _values in return_series:
        stamps = [str(point.get("ts", "")) for point in ((row.get("oos_m") or {}).get("equity_points") or [])]
        parsed = pd.to_datetime(pd.Series(stamps), errors="coerce", format="mixed")
        if parsed.notna().all() and len(parsed) >= size:
            return pd.DatetimeIndex(parsed.iloc[-size:])
    return None


def _buy_and_hold_curve(
    assets: list[dict[str, Any]],
    index: pd.Index | None,
    initial_cash: float = 100_000.0,
) -> pd.Series | None:
    """Equal-weight buy-and-hold curve for the tested batch over ``index``.

    This is the PRIMARY benchmark -- holding the very instruments the strategy
    traded -- and is what the acceptance gate means by "beats its benchmark".
    SPY is stored separately as broad-market context.
    """
    if index is None or not len(index):
        return None
    curves: list[pd.Series] = []
    for asset in assets:
        frame = _read_split_frame(asset.get("oos_path", ""))
        if frame is None or "Close" not in frame or frame.empty:
            continue
        close = pd.to_numeric(frame["Close"], errors="coerce").dropna()
        if close.empty or float(close.iloc[0]) == 0.0:
            continue
        aligned = close.reindex(close.index.union(index)).ffill().reindex(index).ffill().bfill()
        if aligned.isna().all() or float(aligned.iloc[0]) == 0.0:
            continue
        curves.append(aligned.astype(float) / float(aligned.iloc[0]))
    if not curves:
        return None
    return pd.concat(curves, axis=1).mean(axis=1) * initial_cash


def _align_market_curve(
    curve: list[dict[str, Any]],
    index: pd.Index | None,
    length: int,
) -> tuple[list[float], list[Any]]:
    """Put a stored market curve on the strategy's own bar axis.

    With a real calendar the curve is reindexed BY DATE (the honest alignment:
    SPY has no bars on days a 24/7 crypto instrument trades). Without one, fall
    back to proportional position mapping so legacy-shaped runs still get a
    roughly-right comparison line rather than nothing.
    """
    if not curve:
        return [], []
    values = [float(point.get("equity", 0.0)) for point in curve]
    stamps = [str(point.get("ts", "")) for point in curve]
    if index is not None and len(index) == length:
        parsed = pd.to_datetime(pd.Series(stamps), errors="coerce", format="mixed")
        if parsed.notna().any():
            series = pd.Series(values, index=pd.DatetimeIndex(parsed)).dropna()
            series = series[~series.index.duplicated(keep="last")].sort_index()
            if not series.empty:
                target = pd.DatetimeIndex(index)
                if target.tz is not None and series.index.tz is None:
                    series.index = series.index.tz_localize(target.tz)
                elif target.tz is None and series.index.tz is not None:
                    series.index = series.index.tz_localize(None)
                aligned = series.reindex(series.index.union(target)).ffill().reindex(target).ffill().bfill()
                return [float(v) for v in aligned.to_numpy()], list(stamps)
    mapped = [
        values[round(position / max(1, length - 1) * (len(values) - 1))]
        for position in range(length)
    ]
    mapped_stamps = [
        stamps[round(position / max(1, length - 1) * (len(stamps) - 1))]
        for position in range(length)
    ]
    return mapped, mapped_stamps


def _prepare_assets(jobs: list[dict[str, Any]], root: str) -> list[dict[str, Any]]:
    assets: list[dict[str, Any]] = []
    if not jobs:
        return assets
    configured_start = os.environ.get("GLOBAL_LOCKBOX_START")
    if configured_start:
        common_lockbox_start = pd.Timestamp(configured_start)
    else:
        try:
            months = int(os.environ.get("GLOBAL_LOCKBOX_MONTHS", "6"))
        except ValueError:
            months = 6
        if months <= 0:
            raise ValueError("GLOBAL_LOCKBOX_MONTHS must be positive.")
        latest = max(pd.Timestamp(job["df"].index.max()) for job in jobs)
        common_lockbox_start = latest - pd.DateOffset(months=months)
    for idx, job in enumerate(jobs):
        full_data = add_market_mood(job["df"][OHLCV].dropna().copy())
        data, global_lockbox_df, lockbox_start = split_global_lockbox(
            full_data, start=common_lockbox_start
        )
        if len(data) < 250:
            raise ValueError(
                f"{job['spec']['universe'][0]} needs at least 250 pre-lockbox bars "
                f"to evaluate; got {len(data)}."
            )
        purge_bars = holding_period_bars(
            job["spec"], data.index, job["spec"].get("params") or {}
        )
        # `global_lockbox_raw` keeps the full post-cutoff window; the measured
        # window purges its first `purge_bars`. The sandbox slice prepends warmup
        # from `data` AND uses the raw (pre-purge) window so the purge bars serve
        # as extra warmup rather than a discontinuity -- eval_start then folds the
        # purge back in so metrics are still scoped to the purged measured window.
        global_lockbox_raw = global_lockbox_df
        global_lockbox_df = global_lockbox_raw.iloc[purge_bars:]
        if len(global_lockbox_df) < 2:
            raise ValueError(
                f"{job['spec']['universe'][0]} has insufficient lockbox data "
                f"after its {purge_bars}-bar purge."
            )
        lockbox_slice, lockbox_warmup = _warmup_extended_slice(data, global_lockbox_raw)
        lockbox_eval_start = lockbox_warmup + purge_bars
        is_df, oos_df, holdout_df = split_three_way(data, purge_bars=purge_bars)
        # The OOS window gets the same warmup as the confirmation windows: the
        # bars right before it (the IS tail and the purge gap) prime indicators,
        # and eval_start scopes every OOS metric back to the window. Run cold, a
        # 200-bar trend filter left most of a short OOS window -- often all of it
        # -- unable to trade, which starved the trade-count gates.
        oos_slice, oos_warmup = _warmup_extended_slice(
            data.iloc[: len(is_df) + purge_bars], oos_df
        )
        # Warmup prefix for the holdout is the (already-seen) research bars that
        # immediately precede it, so its indicators are warm at the true start.
        holdout_prior = data.iloc[: max(0, len(data) - len(holdout_df))]
        holdout_slice, holdout_warmup = _warmup_extended_slice(holdout_prior, holdout_df)
        asset_dir = os.path.join(root, f"asset_{idx}")
        is_dir = os.path.join(asset_dir, "is")
        oos_dir = os.path.join(asset_dir, "oos")
        hold_dir = os.path.join(asset_dir, "holdout")
        lockbox_dir = os.path.join(asset_dir, "global_lockbox")
        os.makedirs(is_dir)
        os.makedirs(oos_dir)
        os.makedirs(hold_dir)
        os.makedirs(lockbox_dir)
        # Walk-forward test slices live entirely inside the non-holdout region (see
        # walk_forward_folds); writing them here is a cheap parquet dump. NO sandbox
        # run happens until a strategy survives to final acceptance -- only then are
        # these paths replayed (see _walk_forward_batch), so per-iteration cost is
        # unchanged.
        fold_dir = os.path.join(asset_dir, "folds")
        os.makedirs(fold_dir)
        fold_test_paths: list[str] = []
        fold_eval_starts: list[int] = []
        for fold_idx, (_train_df, test_df) in enumerate(
            walk_forward_folds(data, purge_bars=purge_bars)
        ):
            if len(test_df):
                # Warm each fold from the bars that precede it, like the OOS window.
                fold_start = int(data.index.searchsorted(test_df.index[0]))
                fold_slice, fold_warmup = _warmup_extended_slice(
                    data.iloc[:fold_start], test_df
                )
                fold_test_paths.append(
                    _write_slice(fold_slice, fold_dir, f"fold_{fold_idx}.parquet")
                )
                fold_eval_starts.append(fold_warmup)
            else:
                fold_test_paths.append("")
                fold_eval_starts.append(0)
        benchmark = job.get("benchmark_df")
        # Primary benchmark is the instrument itself held passively. SPY remains
        # a secondary reference supplied by the orchestration layer.
        assets.append({
            "spec": job["spec"],
            "backtest_start": pd.Timestamp(full_data.index.min()).isoformat(),
            "backtest_end": pd.Timestamp(full_data.index.max()).isoformat(),
            "is_path": _write_slice(is_df, is_dir, "is.parquet"),
            "oos_path": _write_slice(oos_slice, oos_dir, "oos.parquet"),
            # Bars of `oos_path` that are warmup only (see oos_slice above).
            "oos_eval_start": oos_warmup,
            "holdout_path": _write_slice(holdout_slice, hold_dir, "holdout.parquet") if len(holdout_df) else "",
            # Bars of `holdout_path` that are warmup only; the sandbox scopes the
            # reported holdout metrics to the bars at/after this index.
            "holdout_eval_start": holdout_warmup if len(holdout_df) else 0,
            # Stored outside the research split directories and never passed to a
            # sandbox until the frozen finalist has passed every earlier gate. The
            # slice prepends warmup bars; `global_lockbox_eval_start` marks where
            # the untouched-once measured window begins inside it.
            "global_lockbox_path": _write_slice(
                lockbox_slice, lockbox_dir, "global_lockbox.parquet"
            ),
            "global_lockbox_eval_start": lockbox_eval_start,
            "fold_test_paths": fold_test_paths,
            "fold_eval_starts": fold_eval_starts,
            "purge_bars": purge_bars,
            "global_lockbox_start": lockbox_start.isoformat(),
            "global_lockbox_end": pd.Timestamp(global_lockbox_df.index.max()).isoformat(),
            "is_market_return_pct": _market_return_for_window(data, is_df),
            "oos_market_return_pct": _market_return_for_window(data, oos_df),
            "holdout_market_return_pct": _market_return_for_window(data, holdout_df),
            "global_lockbox_market_return_pct": _market_return_for_window(
                full_data, global_lockbox_df
            ),
            "is_market_sharpe": _market_sharpe_for_window(data, is_df),
            "oos_market_sharpe": _market_sharpe_for_window(data, oos_df),
            "holdout_market_sharpe": _market_sharpe_for_window(data, holdout_df),
            "global_lockbox_market_sharpe": _market_sharpe_for_window(
                full_data, global_lockbox_df
            ),
            "is_spy_return_pct": _market_return_for_window(benchmark, is_df),
            "oos_spy_return_pct": _market_return_for_window(benchmark, oos_df),
            "oos_spy_equity_curve": _market_equity_curve_for_window(benchmark, oos_df),
            "holdout_spy_return_pct": _market_return_for_window(benchmark, holdout_df),
            "global_lockbox_spy_return_pct": _market_return_for_window(
                benchmark, global_lockbox_df
            ),
        })
    return assets


def _codegen_robustness(
    code: str,
    best: dict[str, Any],
    assets: list[dict[str, Any]],
    selected_params: dict[str, dict[str, Any]],
    trial_records: list[dict[str, Any]],
    walk_forward: dict[str, Any],
    timeout: int,
    workflow_id: str,
) -> dict[str, Any]:
    """Finalist evidence that never feeds the builder/reflection loop."""
    per_asset_rows = list(best.get("per_asset", []))
    return_series: list[tuple[dict[str, Any], np.ndarray]] = []
    for row in per_asset_rows:
        values = np.asarray((row.get("oos_m") or {}).get("equity_returns") or [], dtype=float)
        if len(values):
            return_series.append((row, values))
    if not return_series:
        return {"analysis_status": "unavailable", "verdict": {"status": "unavailable", "passed": False, "checks": [], "reasons": ["missing equity evidence"]}}
    size = min(len(values) for _row, values in return_series)
    portfolio_returns = np.mean(np.vstack([values[-size:] for _row, values in return_series]), axis=0)
    # The sandbox reports per-bar returns as a bare list, and for warmup-prefixed
    # windows it rebuilds stats from a numpy array, so the equity curve's
    # DatetimeIndex is lost by the time it reaches us. Rebuild the calendar here,
    # on the trusted side, from the OOS slices we wrote ourselves -- otherwise
    # every stored chart timestamp is the bar ordinal "0", "1", "2", which the
    # dashboard then renders as a nonsense date.
    equity_index = _portfolio_equity_index(return_series, assets, size)
    equity = pd.Series(
        100_000.0 * np.cumprod(1.0 + np.clip(portfolio_returns, -0.999999, None)),
        index=equity_index,
    )
    trade_rows = []
    for row in best.get("per_asset", []):
        trade_rows.extend((row.get("oos_m") or {}).get("trades") or [])
    trades = pd.DataFrame(trade_rows)
    configs = [
        np.asarray(row.get("configuration_returns") or [], dtype=float)
        for row in trial_records
    ]
    configs = [row for row in configs if len(row)]
    trial_evidence = effective_independent_trials(
        configs, raw_trial_count=max(1, len(trial_records))
    )
    base_metrics = compute_financial_metrics(
        equity, trades, 100_000.0,
        asset_class=str(assets[0]["spec"].get("asset_class", "")) if assets else "",
        trial_count=float(trial_evidence["effective_trial_count"]),
    )
    base_metrics.update(trial_evidence)
    base_metrics["benchmark_return_pct"] = float(best["oos_m"].get("market_return_pct", 0.0))
    base_metrics["spy_return_pct"] = float(best["oos_m"].get("spy_return_pct", 0.0))
    base_metrics["excess_return_pct"] = float(best["oos_m"].get("return_pct", 0.0)) - base_metrics["benchmark_return_pct"]
    # The robustness benchmark check reports the alpha gate's own return-or-Sharpe
    # decision; base_metrics' portfolio Sharpe is a different definition from the
    # batch's buy-and-hold Sharpe, so re-deriving it here would be biased.
    base_metrics["beats_benchmark"] = bool(best["oos_m"].get("beats_market", False))
    capacities = []
    for asset in assets:
        try:
            frame = pd.read_parquet(asset["oos_path"]) if asset["oos_path"].endswith(".parquet") else pd.read_csv(asset["oos_path"])
            # Capacity describes the measured window, not its warmup prefix.
            capacities.append(estimate_capacity(frame.iloc[int(asset.get("oos_eval_start", 0) or 0):]))
        except (OSError, ValueError, KeyError):
            continue
    base_metrics["estimated_capacity"] = float(np.mean(capacities)) if capacities else 0.0

    # Replay frozen nearby numeric params; reward_risk is deliberately excluded.
    neighbor_rows: list[dict[str, Any]] = []
    variants_by_symbol = {
        symbol: parameter_neighborhood(params)
        for symbol, params in selected_params.items()
    }
    max_variants = max((len(rows) for rows in variants_by_symbol.values()), default=0)
    for variant_index in range(max_variants):
        metrics = []
        params_view = {}
        for asset in assets:
            symbol = str(asset["spec"]["universe"][0])
            variants = variants_by_symbol.get(symbol) or [selected_params.get(symbol, {})]
            params = variants[min(variant_index, len(variants) - 1)]
            params_view[symbol] = params
            sb = run_strategy(code, asset["oos_path"], timeout=timeout,
                              sandbox_id=f"{workflow_id}_neighbor_{variant_index}_{symbol.replace('/', '_')}",
                              params=params, commission=commission_for_asset_class(asset["spec"].get("asset_class")),
                              eval_start=int(asset.get("oos_eval_start", 0) or 0))
            if "error" not in sb:
                metrics.append(_to_main_metrics(sb))
        if metrics:
            neighbor_rows.append({"params": params_view, **_aggregate_metrics(metrics)})
    profitable = sum(float(row.get("return_pct", 0.0)) > 0 for row in neighbor_rows)
    stability = {
        "rows": neighbor_rows,
        "profitable_fraction": profitable / len(neighbor_rows) if neighbor_rows else 0.0,
        "median_sharpe": float(np.median([row.get("sharpe", 0.0) for row in neighbor_rows])) if neighbor_rows else 0.0,
        "worst_drawdown_pct": min((float(row.get("max_drawdown_pct", 0.0)) for row in neighbor_rows), default=0.0),
    }
    stability["passed"] = stability["profitable_fraction"] >= 0.70 and stability["median_sharpe"] >= 0.5 and stability["worst_drawdown_pct"] > -25.0

    def stress_run(multiplier: float = 1.0, delay: int = 0, spread_bps: float = 0.0) -> dict[str, Any]:
        rows = []
        for asset in assets:
            symbol = str(asset["spec"]["universe"][0])
            params = dict(selected_params.get(symbol, {}))
            if delay:
                params["__execution_delay_bars"] = delay
            if spread_bps:
                params["__spread_bps"] = spread_bps
            sb = run_strategy(code, asset["oos_path"], timeout=timeout,
                              sandbox_id=f"{workflow_id}_stress_{multiplier}_{delay}_{symbol.replace('/', '_')}",
                              params=params,
                              commission=commission_for_asset_class(asset["spec"].get("asset_class")) * multiplier,
                              eval_start=int(asset.get("oos_eval_start", 0) or 0))
            if "error" not in sb:
                rows.append(_to_main_metrics(sb))
        metrics = _aggregate_metrics(rows) if rows else _to_main_metrics({})
        metrics["passed"] = bool(rows) and metrics["return_pct"] > 0 and metrics["expectancy_pct"] > 0
        return metrics

    asset_class = str(assets[0]["spec"].get("asset_class", "unknown")).lower() if assets else "unknown"
    # Asset classes are singular ("future") everywhere in this system; the old
    # "futures" key never matched, so futures silently got the 10 bps default.
    adverse_bps = {"crypto": 25.0, "future": 5.0, "futures": 5.0, "forex": 5.0}.get(asset_class, 10.0)
    stress = {
        "base": stress_run(), "cost_2x": stress_run(2.0), "cost_3x": stress_run(3.0),
        "delay_1": stress_run(delay=1), "adverse_slippage": stress_run(spread_bps=adverse_bps),
    }
    low, high = 1.0, 32.0
    for _ in range(8):
        middle = (low + high) / 2.0
        if stress_run(middle).get("expectancy_pct", 0.0) > 0:
            low = middle
        else:
            high = middle
    stress["break_even_cost_multiplier"] = low
    stress["gap_through_stop_count"] = sum(bool(row.get("gap_through_stop")) for row in trade_rows)

    mc = monte_carlo_analysis(
        equity, trades, paths=int(os.environ.get("ROBUSTNESS_MC_PATHS", "10000")),
        seed=deterministic_seed(workflow_id, best.get("oos_sharpe", 0.0), size),
    )
    pbo = probability_backtest_overfitting(np.vstack(configs)) if configs and len({len(row) for row in configs}) == 1 else {"status": "unavailable", "pbo": None}
    wf = {
        "passed": walk_forward.get("passed"), "positive_folds": walk_forward.get("positive_folds", 0),
        "total_folds": walk_forward.get("total_folds", 0), "median_return_pct": float(np.median([row.get("mean_return_pct", 0.0) for row in walk_forward.get("folds", [])])) if walk_forward.get("folds") else 0.0,
        "rows": walk_forward.get("folds", []),
    }
    analysis = {
        "analysis_status": "complete", "base_metrics": base_metrics,
        "confidence": {key: base_metrics[key] for key in (
            "psr", "dsr", "minimum_track_record", "sharpe_ci_low", "sharpe_ci_high",
            "raw_trial_count", "valid_return_streams", "measured_correlation_pairs",
            "average_trial_correlation", "effective_trial_count",
        )},
        "pbo": pbo, "walk_forward": wf, "parameter_stability": stability,
        "stress_tests": stress, "monte_carlo": mc,
        "equity_points": [],
        "trades": trade_rows,
    }
    peak = equity.cummax().replace(0.0, np.nan)
    drawdown = (equity / peak - 1.0).fillna(0.0) * 100.0
    step = max(1, len(equity) // 1500)
    positions = list(range(0, len(equity), step))
    if positions and positions[-1] != len(equity) - 1:
        positions.append(len(equity) - 1)
    # Both comparison curves are stored so the chart can show what the strategy
    # was actually measured against: the batch it traded (the acceptance gate's
    # benchmark) and SPY (broad-market context).
    spy_values, spy_stamps = _align_market_curve(
        list(assets[0].get("oos_spy_equity_curve") or []) if assets else [],
        equity_index,
        len(equity),
    )
    hold_curve = _buy_and_hold_curve(assets, equity_index)
    dated = isinstance(equity.index, pd.DatetimeIndex)
    for position in positions:
        label = equity.index[position]
        if dated:
            timestamp = label.isoformat()
        elif spy_stamps and equity_index is None:
            # No calendar of our own, but the SPY curve carries real dates for
            # the same window; borrowing them beats emitting a bar ordinal.
            timestamp = str(spy_stamps[min(position, len(spy_stamps) - 1)])
        else:
            timestamp = ""
        item = {
            "ts": timestamp,
            "equity": float(equity.iloc[position]),
            "drawdown_pct": float(drawdown.iloc[position]),
        }
        if spy_values:
            item["spy"] = float(spy_values[position])
        if hold_curve is not None and position < len(hold_curve):
            item["benchmark"] = float(hold_curve.iloc[position])
        analysis["equity_points"].append(item)
    analysis["verdict"] = gate_verdict(analysis)
    return analysis


def _finalize_batch_results(
    spec: dict,
    best: dict,
    best_code: str,
    assets: list[dict[str, Any]],
    trial_records: list[dict],
    max_trials: int,
    timeout: int,
    workflow_id: str = "",
    early_gate_failure: tuple[str, str] | None = None,
) -> list[dict[str, Any]]:
    """Record a build's outcome; after Iteration 12 this is the final gate.

    ``early_gate_failure`` is set when the build stopped early: Gate 1
    (viability) failed after Cycle 1, or Gate 2 (alpha) after Cycle 2. The
    strategy is rejected as-is and nothing below runs.

    Otherwise, in order, cheapest first, and each later check runs only if the
    earlier ones held: IS viability -> OOS alpha gate -> OOS risk filters and
    regime coverage -> walk-forward -> robustness -> ordinary holdout -> global
    lockbox. The first failure names the gate on the last trial record; the
    holdout and lockbox are only touched by a strategy that cleared everything
    before them.
    """
    asset_metadata = {
        str(asset["spec"]["universe"][0]): asset for asset in assets
    }
    for row in best.get("per_asset", []):
        symbol = str(row["spec"]["universe"][0])
        metadata = asset_metadata.get(symbol, {})
        for key in (
            "purge_bars", "global_lockbox_start", "global_lockbox_end",
            "backtest_start", "backtest_end",
        ):
            row[key] = metadata.get(key, row.get(key))
    if early_gate_failure is not None:
        gate_failure = early_gate_failure
    elif len(trial_records) != 12:
        gate_failure = (
            "incomplete", f"only {len(trial_records)}/12 builder iterations completed"
        )
    else:
        gate_failure = _viability_and_alpha_failure(best) or _risk_filter_failure(best)
    passed_alpha_gate = gate_failure is None
    if gate_failure is not None:
        gate_name, reason = gate_failure
        if trial_records:
            trial_records[-1]["gate_name"] = gate_name
            trial_records[-1]["termination_reason"] = reason
        if early_gate_failure is None:
            _progress(workflow_id, f"Final Gate · {gate_name}: {reason}")
    finalist = passed_alpha_gate
    mode = robustness_mode()
    selected_params = {
        row["spec"]["universe"][0]: row.get("optimized_params") or {}
        for row in best.get("per_asset", [])
    }
    # Walk-Forward: a FINAL-acceptance check run once (never per
    # iteration), before the holdout. Replaying the finished strategy on rolling
    # non-holdout test folds catches strategies whose single OOS window was a lucky
    # regime. A failing strategy is discarded here -- so the holdout is not even
    # touched -- keeping "holdout touched once" strictly true.
    walk_forward: dict[str, Any] = {}
    if passed_alpha_gate and len(trial_records) == 12:
        walk_forward = _walk_forward_batch(
            best_code,
            assets,
            timeout,
            sandbox_id=f"{workflow_id}_wf",
            selected_params=selected_params,
        )
        if walk_forward.get("total_folds", 0) > 0 and not walk_forward.get("passed", False):
            passed_alpha_gate = False
            reason = (
                "Failed walk-forward gate at final acceptance: only "
                f"{walk_forward['positive_folds']}/{walk_forward['total_folds']} "
                "rolling test folds had positive return (needs a majority)."
            )
            if trial_records:
                trial_records[-1]["gate_name"] = "walk_forward"
                trial_records[-1]["termination_reason"] = reason
            _progress(workflow_id, f"Final Gate · walk_forward: {reason}")

    robustness_result: dict[str, Any] = {
        "analysis_status": "not_evaluated" if not finalist else "off",
        "verdict": {"status": "unavailable", "passed": False, "checks": [], "reasons": []},
    }
    if finalist and mode != "off":
        robustness_result = _codegen_robustness(
            best_code, best, assets, selected_params, trial_records,
            walk_forward, timeout, workflow_id,
        )
        if mode == "enforce" and not robustness_result.get("verdict", {}).get("passed", False):
            passed_alpha_gate = False

    hold_m: dict[str, Any] = {}
    holdouts: dict[str, dict[str, Any]] = {}
    # Holdout is confirmation, not a rescue pass. Touch it only after all 12
    # builder iterations completed and every earlier check at this gate held.
    if passed_alpha_gate and len(trial_records) == 12:
        holdouts = _holdout_batch(
            best_code,
            assets,
            timeout,
            sandbox_id=f"{workflow_id}_final",
            selected_params=selected_params,
        )
        hold_rows = [metrics for metrics in holdouts.values() if metrics]
        if hold_rows:
            hold_m = _aggregate_metrics(hold_rows)
        if robustness_result.get("analysis_status") == "complete":
            robustness_result["verdict"] = gate_verdict(robustness_result, hold_m)
            if mode == "enforce" and not robustness_result["verdict"].get("passed", False):
                passed_alpha_gate = False
        # The ordinary holdout is itself a mandatory confirmation. A failed or
        # unavailable holdout can never unlock the global lockbox.
        holdout_complete = len(holdouts) == len(assets) and all(
            bool(holdouts.get(str(asset["spec"]["universe"][0]))) for asset in assets
        )
        if not holdout_complete or not confirmation_pass(hold_m):
            passed_alpha_gate = False
            if trial_records:
                trial_records[-1]["gate_name"] = "holdout"
                trial_records[-1]["termination_reason"] = (
                    "Final holdout failed: requires at least one trade, positive "
                    "return, and drawdown better than -25%."
                )

    global_lockbox_m: dict[str, Any] = {}
    global_lockboxes: dict[str, dict[str, Any]] = {}
    # This is deliberately the final market-data access. The code and parameters
    # are frozen, and no result from this stage is returned to Gemini or tuning.
    if passed_alpha_gate and len(trial_records) == 12:
        global_lockboxes = _global_lockbox_batch(
            best_code,
            assets,
            timeout,
            sandbox_id=f"{workflow_id}_global",
            selected_params=selected_params,
        )
        lockbox_rows = [metrics for metrics in global_lockboxes.values() if metrics]
        if lockbox_rows:
            global_lockbox_m = _aggregate_metrics(lockbox_rows)
        lockbox_complete = len(global_lockboxes) == len(assets) and all(
            bool(global_lockboxes.get(str(asset["spec"]["universe"][0]))) for asset in assets
        )
        if not lockbox_complete or not confirmation_pass(global_lockbox_m):
            passed_alpha_gate = False
            if trial_records:
                trial_records[-1]["gate_name"] = "global_lockbox"
                trial_records[-1]["termination_reason"] = (
                    "Global lockbox failed: requires at least one trade, positive "
                    "return, and drawdown better than -25%."
                )
        if robustness_result.get("analysis_status") == "complete":
            robustness_result["verdict"] = gate_verdict(
                robustness_result, hold_m, global_lockbox_m
            )
    code_path = (
        _archive_code(spec, best_code, best["oos_m"], best.get("per_asset"))
        if passed_alpha_gate else ""
    )
    return [_batch_result(
        spec,
        best,
        hold_m,
        trial_records,
        code_path,
        max_trials,
        passed_alpha_gate,
        holdouts,
        global_lockbox_m,
        global_lockboxes,
        walk_forward,
        robustness_result,
        mode,
    )]


def _builder_stage(role: str) -> str:
    return {
        "architect": "builder_1",
        "debugger": "builder_2",
        "tuner": "builder_3",
        "optimizer": "builder_4",
    }.get(role, role)


def _metrics_for_reflect(best: dict[str, Any] | None) -> dict[str, Any]:
    if not (best and not best.get("error")):
        return {}
    out: dict[str, Any] = {"is": best.get("is", {}), "oos": best.get("oos", {})}
    # Per-asset OOS breakdown so the builder can see WHICH symbols in the batch
    # are dragging (the >60%-of-assets-profitable gate is otherwise invisible in
    # the aggregate). Derived from metrics already computed this pass -- no extra
    # backtest, so per-iteration CPU is unchanged. Only meaningful for a real
    # multi-asset batch; a single-asset run adds nothing over the aggregate.
    rows: list[dict[str, Any]] = []
    for row in best.get("per_asset") or []:
        if not isinstance(row, dict):
            continue
        oos_m = row.get("oos_m") or {}
        universe = (row.get("spec") or {}).get("universe") or []
        rows.append({
            "symbol": str(universe[0]) if universe else "?",
            "return_pct": _finite(oos_m.get("return_pct", 0.0)),
            "sharpe": _finite(oos_m.get("sharpe", 0.0)),
            "num_trades": int(oos_m.get("num_trades", 0) or 0),
        })
    if len(rows) > 1:
        out["per_asset"] = rows
    return out


def _single_builder_pass(
    *,
    spec: dict[str, Any],
    role: str,
    label: str,
    best: dict[str, Any] | None,
    best_code: str,
    active_code: str,
    active_error: str | None,
    assets: list[dict[str, Any]],
    trial_records: list[dict],
    history: list[dict],
    timeout: int,
    guard: WorkflowCircuitBreaker,
    transport,
    workflow_id: str,
    cycle_number: int = 1,
    optimize: bool = False,
    local_sweep: bool = False,
    batch_manifest: AssetBatchManifest | None = None,
    evaluation_cache: dict[tuple[str, bool], dict[str, Any]] | None = None,
) -> tuple[dict[str, Any] | None, str, str, str | None, list[dict]]:
    """
    Run exactly one builder pass, then test the resulting code locally.

    Normally this is one Builder 1/2/4 Gemini call. When ``local_sweep`` is set
    (Builder 3, the tuner) and a runnable incumbent exists, the pass does BOTH a
    FREE deterministic in-sample parameter sweep of the incumbent code AND an
    LLM-guided bounded code edit, then keeps whichever candidate is stronger on
    OOS fitness. Only ONE trial record is appended either way, so the
    12-iteration contract is preserved. Without a runnable incumbent to sweep,
    the tuner falls back to the plain Gemini code-edit path below.

    A passing candidate replaces the incumbent only through the OOS acceptance
    gate. If all working candidates fail, the latest broken code/error is kept
    so the next builder can repair it without another call to the same key.
    """
    iteration = len(trial_records)

    if local_sweep and best is not None and not best.get("error"):
        # Builder 3 (tuner) does BOTH on every pass against a runnable incumbent:
        #   (1) a FREE deterministic in-sample parameter sweep of the incumbent
        #       code (optimize=True, no Gemini call), and
        #   (2) an LLM-guided bounded code edit (a real Gemini call on the tuner
        #       key3 slot).
        # Whichever candidate is stronger on OOS fitness is the one offered to the
        # incumbent's acceptance gate. Exactly ONE trial record is appended, so the
        # 12-iteration trial contract is preserved.
        _progress(workflow_id, f"{label}: deterministic parameter sweep + Gemini code edit")

        # (1) Free deterministic sweep on the incumbent code.
        sweep_hypothesis = "local parameter sweep (deterministic IS grid)"
        sweep_started = time.monotonic()
        sweep_cand: dict[str, Any] = {"error": "sweep not run"}
        try:
            if batch_manifest is not None:
                _assert_asset_batch(assets, batch_manifest)
            sweep_cand = _timed_backtest_batch(
                best_code,
                assets,
                timeout,
                stage=f"testing_after_{_builder_stage(role)}",
                workflow_id=workflow_id,
                optimize=True,
                cycle_number=cycle_number,
                batch_manifest=batch_manifest,
            )
        except Exception as exc:  # noqa: BLE001 - a local grid hiccup is not a convergence failure
            sweep_cand = {"error": str(exc)}
        _log_local_sweep_telemetry(
            workflow_id, role, (time.monotonic() - sweep_started) * 1000.0,
            status="error" if sweep_cand.get("error") else "ok",
            error=str(sweep_cand.get("error") or ""),
        )

        # (2) LLM-guided bounded code edit -- a real Gemini call on the tuner key.
        llm_cand: dict[str, Any] = {"error": "revise not run"}
        llm_code: str | None = None
        llm_hypothesis = label
        llm_code_path = ""
        llm_reused = False
        try:
            _progress(workflow_id, f"{label}: requesting bounded code edit")
            proposal = reflect.revise(
                active_code,
                _metrics_for_reflect(best),
                history,
                transport=transport,
                error=active_error,
                workflow_id=workflow_id,
                agent_role=role,
                cycle_number=cycle_number,
                spec=spec,
                trials=trial_records,
            )
            llm_code = proposal["code"]
            llm_hypothesis = proposal.get("hypothesis", label)
            llm_code_path = _archive_iteration_code(spec, llm_code, iteration)
            if batch_manifest is not None:
                _assert_asset_batch(assets, batch_manifest)
            cache_key = _semantic_code_key(llm_code, optimize)
            cached = (evaluation_cache or {}).get(cache_key)
            llm_reused = cached is not None
            if llm_reused:
                _progress(
                    workflow_id,
                    f"{label}: executable code is unchanged; reusing its local full-batch result",
                )
                llm_cand = deepcopy(cached)
            else:
                llm_cand = _timed_backtest_batch(
                    llm_code,
                    assets,
                    timeout,
                    stage=f"testing_after_{_builder_stage(role)}",
                    workflow_id=workflow_id,
                    optimize=optimize,
                    cycle_number=cycle_number,
                    batch_manifest=batch_manifest,
                )
                if not llm_cand.get("error") and evaluation_cache is not None:
                    evaluation_cache[cache_key] = deepcopy(llm_cand)
        except Exception as exc:  # noqa: BLE001 - a broken edit leaves the sweep + incumbent intact
            llm_cand = {"error": str(exc)}
            llm_code = None

        # (3) Offer the stronger runnable candidate to the acceptance gate.
        options: list[tuple[str, dict[str, Any]]] = []
        if not sweep_cand.get("error"):
            options.append(("sweep", sweep_cand))
        if not llm_cand.get("error"):
            options.append(("llm", llm_cand))

        if not options:
            # Both approaches failed this pass. The incumbent is runnable (branch
            # guard), so preserve it and reset the code text for the next builder.
            err = str(
                llm_cand.get("error")
                or sweep_cand.get("error")
                or "tuner produced no runnable candidate"
            )
            trial_records.append(
                _error_record(spec, "codegen", iteration, "tuner sweep + Gemini edit failed", err, builder_role=role)
            )
            history = [{"error": err, "accepted": False, "hypothesis": "tuner sweep + Gemini edit"}]
            return best, best_code, best_code, None, history

        source, cand = max(options, key=lambda item: _oos_fitness(item[1]))
        # Batch/loop path: cand["oos_trades"] is the batch TOTAL (_backtest_batch),
        # so the static-30 floor applies across the whole asset batch (CLAUDE.md:
        # "oos_trades >= 30"). Passing no oos_bars keeps that floor on purpose --
        # do NOT add oos_bars here (only the single-asset evaluate() path is
        # window-scaled).
        accepted = accept_candidate(cand, best)
        if source == "llm":
            hypothesis, code_path, reused, winning_code = (
                llm_hypothesis, llm_code_path, llm_reused, llm_code,
            )
        else:
            # The swept params ride inside cand; the incumbent code text is unchanged.
            hypothesis, code_path, reused, winning_code = sweep_hypothesis, "", False, best_code
        trial_records.append(
            _record(spec, "codegen", iteration, hypothesis, cand, accepted, code_path,
                    test_reused=reused, builder_role=role)
        )
        history = [{"is": cand["is"], "oos": cand["oos"], "accepted": accepted, "hypothesis": hypothesis}]
        guard.success()
        if accepted:
            return cand, winning_code, winning_code, None, history
        return best, best_code, best_code, None, history

    try:
        _progress(workflow_id, f"{label}: requesting bounded code edit")
        proposal = reflect.revise(
            active_code,
            _metrics_for_reflect(best),
            history,
            transport=transport,
            error=active_error,
            workflow_id=workflow_id,
            agent_role=role,
            cycle_number=cycle_number,
            spec=spec,
            trials=trial_records,
        )
        proposal_code_path = _archive_iteration_code(spec, proposal["code"], iteration)
        if batch_manifest is not None:
            _assert_asset_batch(assets, batch_manifest)
        cache_key = _semantic_code_key(proposal["code"], optimize)
        cached = (evaluation_cache or {}).get(cache_key)
        reused_test_result = cached is not None
        if reused_test_result:
            _progress(
                workflow_id,
                f"{label}: executable code is unchanged; reusing its local full-batch result",
            )
            cand = deepcopy(cached)
        else:
            cand = _timed_backtest_batch(
                proposal["code"],
                assets,
                timeout,
                stage=f"testing_after_{_builder_stage(role)}",
                workflow_id=workflow_id,
                optimize=optimize,
                cycle_number=cycle_number,
                batch_manifest=batch_manifest,
            )
            if not cand.get("error") and evaluation_cache is not None:
                evaluation_cache[cache_key] = deepcopy(cand)
    except Exception as exc:  # noqa: BLE001
        err = str(exc)
        trial_records.append(_error_record(spec, "codegen", iteration, f"{label} failed", err, builder_role=role))
        history = [{"error": err, "accepted": False, "hypothesis": ""}]
        if best and not best.get("error"):
            # A broken proposal does not invalidate a runnable incumbent and
            # must not prevent that strategy from receiving its remaining builders.
            return best, best_code, best_code, None, history
        guard.failure(err)
        return best, best_code, active_code, err, history

    hypothesis = proposal.get("hypothesis", label)
    if cand.get("error"):
        err = str(cand["error"])
        trial_records.append(_error_record(spec, "codegen", iteration, hypothesis, err, proposal_code_path, builder_role=role))
        history = [{"error": err, "accepted": False, "hypothesis": hypothesis}]
        if best and not best.get("error"):
            return best, best_code, best_code, None, history
        guard.failure(err, sandbox_error=True)
        return best, best_code, proposal["code"], err, history

    # Batch/loop path: the static-30 floor applies to the batch TOTAL, which is
    # what cand["oos_trades"] holds (see _backtest_batch). Only the single-asset
    # evaluate() path passes oos_bars to scale the floor down.
    accepted = best is None or best.get("error") or accept_candidate(cand, best)
    trial_records.append(_record(
        spec,
        "codegen",
        iteration,
        hypothesis,
        cand,
        accepted,
        proposal_code_path,
        test_reused=reused_test_result,
        builder_role=role,
    ))
    history = [{"is": cand["is"], "oos": cand["oos"], "accepted": accepted, "hypothesis": hypothesis}]
    guard.success()
    if accepted:
        return cand, proposal["code"], proposal["code"], None, history
    # Rejection is a successful OOS-gate decision, not a convergence failure.
    # Counting normal rejections in the circuit breaker was the root cause of
    # healthy strategies disappearing around iterations 6-8.
    return best, best_code, best_code, None, history


@_time_strategy
def evaluate_baton(
    jobs: list[dict[str, Any]],
    spec: dict,
    max_trials: int = 4,
    transport=None,
    timeout: int = 60,
    workflow_id: str = "BATON",
    on_architect_start=None,
    on_architect_complete=None,
) -> list[dict[str, Any]]:
    """Run up to three Builder 1→4 cycles (12 iterations), gated between cycles.

    Gate 1 (IS viability) after Cycle 1 and Gate 2 (OOS alpha gate) after
    Cycle 2 decide whether the next cycle runs; a failure ends the build there.
    A strategy that reaches the end of Cycle 3 goes through the final gate
    (walk-forward -> robustness -> holdout -> global lockbox)."""
    if transport is None:
        for role in ("architect", "debugger", "tuner", "optimizer"):
            if not llm.available(workflow_id=workflow_id, agent_role=role):
                raise RuntimeError(
                    f"workflow {workflow_id} baton builder needs "
                    "GEMINI_BUILDER_AGENT_API_KEY1/2/3/4 for its lane; "
                    "pass --use-templates for offline mode."
                )
    _require_production_sandbox(transport)
    if not jobs:
        return []
    batch_manifest = _asset_batch_manifest(jobs)
    if spec.get("asset_class"):
        intended_class = resolve_asset_class(spec.get("asset_class"))
        if intended_class != batch_manifest.asset_class:
            raise ValueError(
                f"strategy asset_class {intended_class!r} does not match local "
                f"batch class {batch_manifest.asset_class!r}"
            )

    # New strategy: clear any sticky primary->fallback model switch so this
    # strategy attempts the primary model (GEMINI_MODEL) again. If it is still
    # unavailable mid-strategy, llm.generate re-engages GEMINI_FALLBACK_MODEL for
    # the remainder of this strategy.
    if transport is None:
        llm.reset_model_fallback(workflow_id)

    with tempfile.TemporaryDirectory() as d:
        assets = _prepare_assets(jobs, d)
        _assert_asset_batch(assets, batch_manifest)
        guard = WorkflowCircuitBreaker(workflow_id)
        history: list[dict] = []
        trial_records: list[dict] = []
        evaluation_cache: dict[tuple[str, bool], dict[str, Any]] = {}

        _publish_live_evidence(
            workflow_id, spec, "", None, trial_records, stage="architect_draft",
        )
        _progress(workflow_id, "Cycle 1/3 · Builder 1/4 · Architect: requesting foundational layered strategy code (signal + confirmation + regime filter + volatility risk)")
        if on_architect_start is not None:
            on_architect_start()
        code, contract_error = codegen.draft(
            spec,
            transport=transport,
            workflow_id=workflow_id,
            agent_role="architect",
        )
        if on_architect_complete is not None:
            on_architect_complete()
        code_path = _archive_iteration_code(spec, code, 0)
        best: dict[str, Any] | None = None
        best_code = ""
        active_code = code
        active_error: str | None = contract_error
        if contract_error:
            trial_records.append(_error_record(
                spec,
                "codegen",
                0,
                "architect draft failed contract",
                contract_error,
                code_path,
                builder_role="architect",
            ))
            history = [{"error": contract_error, "accepted": False, "hypothesis": "architect draft"}]
            guard.failure(contract_error)
        else:
            # Baseline return/strategy sandbox simulation is DEFERRED to Builder 2
            # (debugger). The architect's raw draft is only contract-checked here,
            # never backtested: architect output is routinely rough, so testing it
            # produced a noisy incumbent that later builders had to beat. The
            # debugger's post-fix output is now the FIRST sandbox sim and becomes
            # the baseline (accept_candidate auto-accepts against best=None). One
            # trial record is still appended, so the 12-iteration contract holds.
            best, best_code, active_code, active_error = None, "", code, None
            trial_records.append(_error_record(
                spec,
                "codegen",
                0,
                "architect draft (baseline sandbox sim deferred to Builder 2)",
                "",
                code_path,
                builder_role="architect",
            ))
            history = [{"accepted": False, "hypothesis": "architect draft (test deferred to debugger)"}]
            guard.success()

        _publish_live_evidence(
            workflow_id, spec, best_code or active_code, best, trial_records,
            stage="builder_complete",
        )

        for role, label in (
            ("debugger", "Builder 2 · Debugger"),
            ("tuner", "Builder 3 · Tuner"),
            ("optimizer", "Builder 4 · Optimizer"),
        ):
            best, best_code, active_code, active_error, history = _single_builder_pass(
                spec=spec,
                role=role,
                label=label,
                best=best,
                best_code=best_code,
                active_code=active_code,
                active_error=active_error,
                assets=assets,
                trial_records=trial_records,
                history=history,
                timeout=timeout,
                guard=guard,
                transport=transport,
                workflow_id=workflow_id,
                cycle_number=1,
                # Every runnable revision must receive the same bounded IS-only
                # parameter selection before it is scored on OOS.  In particular,
                # Builder 3's winning parameters live in the evaluation result,
                # not in ``best_code``; evaluating the next builder at class
                # defaults compared a default-parameter challenger with an
                # optimized incumbent and systematically marked Builders 2/4 as
                # below incumbent.
                optimize=True,
                # Builder 3 runs BOTH a deterministic sandbox sweep and a Gemini
                # code edit, keeping whichever candidate is stronger.
                local_sweep=role == "tuner",
                batch_manifest=batch_manifest,
                evaluation_cache=evaluation_cache,
            )
            _publish_live_evidence(
                workflow_id, spec, best_code or active_code, best, trial_records,
                stage="builder_complete",
            )

        # A strategy earns each further cycle: Gate 1 (IS viability) at the end
        # of Cycle 1 decides Cycle 2, Gate 2 (OOS alpha gate) at the end of
        # Cycle 2 decides Cycle 3. A failure ends the build on the spot.
        early_gate_failure = _viability_failure(best)
        if early_gate_failure is not None:
            _progress(
                workflow_id,
                f"Gate 1 · viability failed after Cycle 1: {early_gate_failure[1]}",
            )
        for cycle_number in (2, 3):
            if early_gate_failure is not None:
                break
            _progress(
                workflow_id,
                f"Cycle {cycle_number}/3 started: "
                + (
                    "strategic metrics — raise OOS Sharpe, cut IS->OOS decay, beat the benchmark"
                    if cycle_number == 2
                    else "fine-tuning toward the final gate — drawdown, expectancy, regime coverage, robustness"
                ),
            )
            for role, label in (
                ("architect", "Builder 1 · Architect"),
                ("debugger", "Builder 2 · Debugger"),
                ("tuner", "Builder 3 · Tuner"),
                ("optimizer", "Builder 4 · Optimizer"),
            ):
                best, best_code, active_code, active_error, history = _single_builder_pass(
                    spec=spec,
                    role=role,
                    label=f"Cycle {cycle_number}/3 · {label}",
                    best=best,
                    best_code=best_code,
                    active_code=active_code,
                    active_error=active_error,
                    assets=assets,
                    trial_records=trial_records,
                    history=history,
                    timeout=timeout,
                    guard=guard,
                    transport=transport,
                    workflow_id=workflow_id,
                    cycle_number=cycle_number,
                    # Apply the same bounded IS-only parameter selection to
                    # every revision. OOS remains scoring-only and holdout is
                    # still untouched, so this removes comparison bias without
                    # weakening the anti-overfit split.
                    optimize=True,
                    # Builder 3 does both a local sandbox sweep and a Gemini
                    # code edit every cycle, keeping the stronger candidate.
                    local_sweep=role == "tuner",
                    batch_manifest=batch_manifest,
                    evaluation_cache=evaluation_cache,
                )
                _publish_live_evidence(
                    workflow_id, spec, best_code or active_code, best, trial_records,
                    stage="builder_complete",
                )
            if cycle_number == 2:
                early_gate_failure = _alpha_failure(best)
                if early_gate_failure is not None:
                    _progress(
                        workflow_id,
                        f"Gate 2 · alpha gate failed after Cycle 2: {early_gate_failure[1]}",
                    )

        if best is None or best.get("error"):
            raise RuntimeError(
                "Failed to Converge: Builder 1-4 workflow finished Cycle 1 without a "
                f"runnable strategy. Last error: {active_error or 'unknown'}"
            )
        expected_iterations = 12 if early_gate_failure is None else 4 * (
            1 if early_gate_failure[0] == "viability" else 2
        )
        if len(trial_records) != expected_iterations:
            raise RuntimeError(
                f"workflow invariant violated: expected {expected_iterations} builder "
                f"iterations but {len(trial_records)} completed"
            )

        _assert_asset_batch(assets, batch_manifest)
        results = _finalize_batch_results(
            spec,
            best,
            best_code,
            assets,
            trial_records,
            12,
            timeout,
            workflow_id=workflow_id,
            early_gate_failure=early_gate_failure,
        )
        final_result = results[0] if results else {}
        _publish_live_evidence(
            workflow_id,
            spec,
            best_code,
            best,
            trial_records,
            stage="complete" if final_result.get("decision") == "keep" else "rejected",
            robustness_result=final_result.get("robustness") or {},
            status="completed",
        )
        for result in results:
            if tuple(result.get("asset_batch", [])) != batch_manifest.symbols:
                raise RuntimeError(
                    "local result asset batch does not match immutable runtime manifest"
                )
        return results


@_time_strategy
def evaluate(df: pd.DataFrame, spec: dict, max_trials: int = 4,
             cfg=None, transport=None, timeout: int = 60,
             workflow_id: str = "A") -> dict:
    """LLM-codegen build. Mirrors builder_agent.evaluate's result contract."""
    if transport is None and not llm.available(agent_role="architect"):
        raise RuntimeError(
            "codegen builder needs GEMINI_BUILDER_AGENT_API_KEY1A/B for Builder 1; "
            "pass --use-templates for the offline template search instead.")
    _require_production_sandbox(transport)

    full_data = add_market_mood(df[OHLCV].dropna().copy())
    data, global_lockbox_df, global_lockbox_start = split_global_lockbox(full_data)
    if len(data) < 250:
        raise ValueError(f"Need at least 250 pre-lockbox bars to evaluate; got {len(data)}.")
    purge_bars = holding_period_bars(spec, data.index, spec.get("params") or {})
    global_lockbox_df = global_lockbox_df.iloc[purge_bars:]
    if len(global_lockbox_df) < 2:
        raise ValueError(
            f"Purge gap of {purge_bars} bars leaves insufficient global lockbox data."
        )
    is_df, oos_df, holdout_df = split_three_way(data, purge_bars=purge_bars)

    with tempfile.TemporaryDirectory() as d:
        # Each split lives in its OWN directory (random temp path), so a sandbox
        # run for one slice has NO sibling slice on a discoverable path. The
        # holdout is not written to disk until the single confirmation run below
        # -- it cannot leak into the IS/OOS rewrite loop ("touched once").
        is_dir = os.path.join(d, "is")
        oos_dir = os.path.join(d, "oos")
        os.makedirs(is_dir)
        os.makedirs(oos_dir)
        is_path = _write_slice(is_df, is_dir, "is.parquet")
        # Warm OOS indicators from the preceding bars; metrics stay window-scoped.
        oos_slice, oos_eval_start = _warmup_extended_slice(
            data.iloc[: len(is_df) + purge_bars], oos_df
        )
        oos_path = _write_slice(oos_slice, oos_dir, "oos.parquet")
        # Same asset for the whole evaluation (initial build, every reflect
        # cycle, and the final holdout), so it must get the same commission
        # throughout -- otherwise IS/OOS/holdout scores stop being comparable.
        commission = commission_for_asset_class(spec.get("asset_class"))

        guard = WorkflowCircuitBreaker(workflow_id)
        code = codegen.write(spec, transport=transport, workflow_id=workflow_id)
        code_path = _archive_iteration_code(spec, code, 0)
        best = _backtest_is_oos(code, is_path, oos_path, timeout, commission=commission,
                                oos_eval_start=oos_eval_start)
        best_code = code

        trial_records: list[dict] = []

        # Repair a broken INITIAL generation instead of discarding the whole
        # strategy: feed the backtest error back through reflect (the
        # build->reflect->rewrite loop) until it produces a runnable candidate
        # or we exhaust the trial budget. Only raise if nothing ever runs.
        history: list[dict] = []
        repairs = 0
        if best.get("error"):
            trial_records.append(_error_record(spec, "codegen", 0, "initial codegen", best["error"], code_path, builder_role="architect"))
        while best.get("error") and repairs < max_trials:
            repairs += 1
            iteration = len(trial_records)
            try:
                proposal = reflect.revise(best_code, {}, history,
                                          transport=transport, error=best["error"],
                                          workflow_id=workflow_id, spec=spec,
                                          trials=trial_records)
                proposal_code_path = _archive_iteration_code(spec, proposal["code"], iteration)
                cand = _backtest_is_oos(proposal["code"], is_path, oos_path, timeout,
                                       commission=commission,
                                       oos_eval_start=oos_eval_start)
            except Exception as exc:  # noqa: BLE001 - a bad repair shouldn't end the loop
                trial_records.append(_error_record(spec, "codegen", iteration,
                                                   "initial repair failed", str(exc),
                                                   builder_role="debugger"))
                history.append({"error": str(exc), "accepted": False, "hypothesis": ""})
                guard.failure(str(exc))
                continue
            history.append({"error": cand.get("error"), "accepted": not cand.get("error"),
                            "hypothesis": proposal.get("hypothesis", "")})
            if not cand.get("error"):
                best, best_code = cand, proposal["code"]
                trial_records.append(_record(spec, "codegen", iteration,
                                             proposal.get("hypothesis", "initial repair"),
                                             cand, True, proposal_code_path,
                                             builder_role="debugger"))
            else:
                trial_records.append(_error_record(spec, "codegen", iteration,
                                                   proposal.get("hypothesis", "initial repair"),
                                                   cand["error"], proposal_code_path,
                                                   builder_role="debugger"))
                guard.failure(cand["error"], sandbox_error=True)
        if best.get("error"):
            raise RuntimeError(
                f"initial codegen failed backtest after {repairs} repair "
                f"attempt(s): {best['error']}")

        if not trial_records:
            trial_records.append(_record(spec, "codegen", 0, "initial codegen", best, True, code_path, builder_role="architect"))
        history.append({"is": best["is"], "oos": best["oos"],
                        "accepted": True, "hypothesis": "initial codegen"})

        try:
            patience = max(1, int(os.environ.get("CODEGEN_PATIENCE", "5")))
        except ValueError:
            patience = 5
        no_accept_streak = 0
        for _ in range(1, max_trials + 1):
            iteration = len(trial_records)
            try:
                proposal = reflect.revise(
                    best_code, {"is": best["is"], "oos": best["oos"]},
                    history, transport=transport, workflow_id=workflow_id,
                    spec=spec, trials=trial_records)
                proposal_code_path = _archive_iteration_code(spec, proposal["code"], iteration)
                cand = _backtest_is_oos(proposal["code"], is_path, oos_path, timeout,
                                       commission=commission,
                                       oos_eval_start=oos_eval_start)
            except Exception as exc:  # noqa: BLE001 - a bad rewrite shouldn't end the loop
                trial_records.append(_error_record(spec, "codegen", iteration,
                                                   "rewrite failed", str(exc),
                                                   builder_role="debugger"))
                history.append({"error": str(exc), "accepted": False, "hypothesis": ""})
                no_accept_streak += 1
                guard.failure(str(exc))
                if no_accept_streak >= patience:
                    break
                continue
            if cand.get("error"):
                trial_records.append(_error_record(spec, "codegen", iteration,
                                                   proposal.get("hypothesis", ""),
                                                   cand["error"], proposal_code_path,
                                                   builder_role="debugger"))
                history.append({"error": cand["error"], "accepted": False,
                                "hypothesis": proposal.get("hypothesis", "")})
                no_accept_streak += 1
                guard.failure(cand["error"], sandbox_error=True)
                if no_accept_streak >= patience:
                    break
                continue
            # Single-asset path: size the OOS trade-count floor to THIS window
            # (min_required_trades scales 30 -> 15 as bars shrink). Without
            # oos_bars the static 30 rejects genuinely-improving but selective
            # candidates on short OOS windows (e.g. an OOS Sharpe jump with ~17
            # trades in a ~476-bar window). The batch paths deliberately keep the
            # static-30 AGGREGATE floor (see their call sites).
            accepted = accept_candidate(cand, best, oos_bars=len(oos_df))
            trial_records.append(_record(spec, "codegen", iteration,
                                         proposal.get("hypothesis", ""), cand, accepted, proposal_code_path,
                                         builder_role="debugger"))
            if accepted:
                best, best_code = cand, proposal["code"]
                no_accept_streak = 0
                guard.success()
            else:
                no_accept_streak += 1
                guard.failure("candidate rejected by OOS gates")
            history.append({"is": cand["is"], "oos": cand["oos"],
                            "accepted": accepted, "hypothesis": proposal.get("hypothesis", "")})
            if no_accept_streak >= patience:
                break

        is_m, oos_m = best["is_m"], best["oos_m"]
        degradation = is_m["sharpe"] - oos_m["sharpe"]
        pre_confirmation_pass = _passes_filters(oos_m, degradation)

        # Holdout: confirm the accepted best ONCE, only after the OOS gate.
        hold_m: dict[str, Any] = {}
        if len(holdout_df) and pre_confirmation_pass:
            hold_dir = os.path.join(d, "holdout")
            os.makedirs(hold_dir)
            hold_path = _write_slice(holdout_df, hold_dir, "holdout.parquet")
            hold_sb = run_strategy(
                best_code,
                hold_path,
                timeout=timeout,
                params=best.get("optimized_params") or {},
                commission=commission,
            )
            if "error" not in hold_sb:
                hold_m = _to_main_metrics(hold_sb)

        global_lockbox_m: dict[str, Any] = {}
        global_lockbox_status = "not_evaluated"
        if pre_confirmation_pass and confirmation_pass(hold_m):
            global_lockbox_status = "unavailable"
            lockbox_dir = os.path.join(d, "global_lockbox")
            os.makedirs(lockbox_dir)
            lockbox_path = _write_slice(
                global_lockbox_df, lockbox_dir, "global_lockbox.parquet"
            )
            lockbox_sb = run_strategy(
                best_code,
                lockbox_path,
                timeout=timeout,
                params=best.get("optimized_params") or {},
                commission=commission,
            )
            if "error" not in lockbox_sb:
                global_lockbox_m = _to_main_metrics(lockbox_sb)
                benchmark_return = _market_return_for_window(
                    full_data, global_lockbox_df
                )
                global_lockbox_m["market_return_pct"] = benchmark_return
                global_lockbox_m["beats_market"] = (
                    global_lockbox_m["return_pct"] > benchmark_return
                )
                global_lockbox_status = "complete"

    passes = bool(
        pre_confirmation_pass
        and confirmation_pass(hold_m)
        and confirmation_pass(global_lockbox_m)
    )
    result = {
        "strategy_id": spec.get("id"), "name": spec["name"], "family": spec["family"],
        "template": "codegen", "symbol": spec["universe"][0],
        "timeframe": spec.get("timeframe", "1d"),
        "asset_class": spec.get("asset_class", "unknown"),
        "data_provider": spec.get("data_provider", "unknown"),
        "source_url": spec.get("source_url", ""), "source_title": spec.get("source_title", ""),
        "source_fidelity": spec.get("source_fidelity", "unknown"),
        "source_fidelity_note": spec.get("source_fidelity_note", ""),
        "backtest_start": pd.Timestamp(full_data.index.min()).isoformat(),
        "backtest_end": pd.Timestamp(full_data.index.max()).isoformat(),
        "params": {
            "generator": "llm-codegen", "commission": commission,
            "purge_bars": purge_bars,
            "global_lockbox_start": global_lockbox_start.isoformat(),
        },
        "trials": len(trial_records),
        "max_trials": max_trials, "trial_records": trial_records,
        "is_metrics": is_m, "oos_metrics": oos_m, "holdout_metrics": hold_m,
        "global_lockbox_metrics": global_lockbox_m,
        "is_sharpe": is_m["sharpe"], "is_return_pct": is_m["return_pct"],
        "is_max_drawdown_pct": is_m["max_drawdown_pct"], "is_trades": is_m["num_trades"],
        "oos_sharpe": oos_m["sharpe"], "oos_return_pct": oos_m["return_pct"],
        "oos_max_drawdown_pct": oos_m["max_drawdown_pct"],
        "oos_win_rate_pct": oos_m["win_rate_pct"], "oos_trades": oos_m["num_trades"],
        "oos_expectancy_pct": oos_m["expectancy_pct"],
        "holdout_sharpe": float(hold_m.get("sharpe", 0.0)),
        "holdout_return_pct": float(hold_m.get("return_pct", 0.0)),
        "holdout_max_drawdown_pct": float(hold_m.get("max_drawdown_pct", 0.0)),
        "holdout_win_rate_pct": float(hold_m.get("win_rate_pct", 0.0)),
        "holdout_trades": int(hold_m.get("num_trades", 0)),
        "holdout_expectancy_pct": float(hold_m.get("expectancy_pct", 0.0)),
        "purge_bars": purge_bars,
        "global_lockbox_status": global_lockbox_status,
        "global_lockbox_start": global_lockbox_start.isoformat(),
        "global_lockbox_end": pd.Timestamp(global_lockbox_df.index.max()).isoformat(),
        "global_lockbox_pass": confirmation_pass(global_lockbox_m),
        "global_lockbox_sharpe": float(global_lockbox_m.get("sharpe", 0.0)),
        "global_lockbox_return_pct": float(global_lockbox_m.get("return_pct", 0.0)),
        "global_lockbox_max_drawdown_pct": float(global_lockbox_m.get("max_drawdown_pct", 0.0)),
        "global_lockbox_trades": int(global_lockbox_m.get("num_trades", 0)),
        "degradation": degradation, "score": _score(is_m, oos_m, len(trial_records)),
        "passes_filters": passes, "decision": "keep" if passes else "discard",
        "early_stop_reason": "" if passes else (
            "Global lockbox failed or was unavailable."
            if pre_confirmation_pass and confirmation_pass(hold_m)
            else "Final holdout or pre-holdout OOS gates failed."
        ),
    }
    result["code_path"] = _archive_code(spec, best_code, oos_m) if passes else ""
    return result
