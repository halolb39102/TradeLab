"""Deterministic finalist-only robustness and statistical confidence checks."""
from __future__ import annotations

import hashlib
import itertools
import math
import os
from dataclasses import replace
from typing import Any, Callable

import numpy as np
import pandas as pd

from financial_metrics import compute_financial_metrics, effective_independent_trials


def robustness_mode(value: str | None = None) -> str:
    mode = str(value or os.environ.get("ROBUSTNESS_GATE_MODE", "shadow")).strip().lower()
    return mode if mode in {"off", "shadow", "enforce"} else "shadow"


def deterministic_seed(*parts: object) -> int:
    raw = "|".join(str(p) for p in parts).encode("utf-8")
    return int.from_bytes(hashlib.sha256(raw).digest()[:8], "big", signed=False)


def _path_stats(returns: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    wealth = np.cumprod(1.0 + np.clip(returns, -0.999999, None), axis=1)
    peaks = np.maximum.accumulate(wealth, axis=1)
    drawdowns = wealth / np.maximum(peaks, 1e-12) - 1.0
    return (wealth[:, -1] - 1.0) * 100.0, drawdowns.min(axis=1) * 100.0


def _histogram(values: np.ndarray, bins: int = 30) -> list[dict[str, float | int]]:
    if values.size == 0:
        return []
    counts, edges = np.histogram(values[np.isfinite(values)], bins=bins)
    return [
        {"left": float(edges[i]), "right": float(edges[i + 1]), "count": int(counts[i])}
        for i in range(len(counts))
    ]


def _longest_loss_streak(path: np.ndarray) -> int:
    best = current = 0
    for value in path:
        current = current + 1 if value <= 0 else 0
        best = max(best, current)
    return best


def monte_carlo_analysis(
    equity: pd.Series,
    trades: pd.DataFrame,
    *,
    paths: int = 10_000,
    seed: int = 0,
) -> dict[str, Any]:
    daily = equity.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna().to_numpy(float)
    trade_col = "return_pct" if "return_pct" in trades else "ReturnPct" if "ReturnPct" in trades else ""
    trade_returns = pd.to_numeric(trades[trade_col], errors="coerce").dropna().to_numpy(float) / (1.0 if trade_col == "ReturnPct" else 100.0) if trade_col else np.array([])
    if len(daily) < 2 or paths <= 0:
        return {"status": "unavailable", "reason": "insufficient daily returns", "paths": 0}
    rng = np.random.default_rng(seed)
    block = max(5, int(round(math.sqrt(len(daily)))))
    terminal_chunks: list[np.ndarray] = []
    drawdown_chunks: list[np.ndarray] = []
    chunk_size = 250
    for start in range(0, paths, chunk_size):
        count = min(chunk_size, paths - start)
        starts = rng.integers(0, len(daily), size=(count, math.ceil(len(daily) / block)))
        offsets = np.arange(block)
        indices = (starts[:, :, None] + offsets[None, None, :]) % len(daily)
        sampled = daily[indices.reshape(count, -1)[:, :len(daily)]]
        terminal, drawdown = _path_stats(sampled)
        terminal_chunks.append(terminal)
        drawdown_chunks.append(drawdown)
    terminal = np.concatenate(terminal_chunks)
    drawdown = np.concatenate(drawdown_chunks)
    if len(trade_returns):
        sample_n = min(paths, 2_000)
        sampled_trades = trade_returns[rng.integers(0, len(trade_returns), size=(sample_n, len(trade_returns)))]
        losing_streak = float(np.mean([_longest_loss_streak(row) for row in sampled_trades]))
    else:
        losing_streak = 0.0
    q = lambda a, p: float(np.percentile(a, p))  # noqa: E731
    safe_risk = max(0.0, min(1.0, 0.01 * 25.0 / max(abs(q(drawdown, 5)), 1e-9)))
    return {
        "status": "complete", "paths": int(paths), "seed": int(seed), "block_length": block,
        "median_return_pct": q(terminal, 50), "return_p05_pct": q(terminal, 5),
        "return_p95_pct": q(terminal, 95), "median_max_drawdown_pct": q(drawdown, 50),
        "drawdown_p05_pct": q(drawdown, 5), "probability_loss": float(np.mean(terminal < 0)),
        "probability_drawdown_25": float(np.mean(drawdown < -25.0)),
        "probability_ruin_50": float(np.mean(drawdown < -50.0)),
        "expected_longest_losing_streak": losing_streak,
        "safe_risk_per_trade": safe_risk,
        "return_histogram": _histogram(terminal), "drawdown_histogram": _histogram(drawdown),
    }


def probability_backtest_overfitting(return_matrix: np.ndarray, segments: int = 8) -> dict[str, Any]:
    """CSCV PBO estimate for rows=configurations and columns=chronological returns."""
    matrix = np.asarray(return_matrix, dtype=float)
    if matrix.ndim != 2 or matrix.shape[0] < 2 or matrix.shape[1] < segments * 3:
        return {"status": "unavailable", "pbo": None, "reason": "insufficient configurations or observations"}
    segments = min(segments, matrix.shape[1] // 3)
    segments -= segments % 2
    if segments < 4:
        return {"status": "unavailable", "pbo": None, "reason": "insufficient CSCV segments"}
    blocks = np.array_split(np.arange(matrix.shape[1]), segments)
    logits: list[float] = []
    half = segments // 2
    # Symmetric complements are duplicates, so anchor segment zero in IS.
    for combo in itertools.combinations(range(1, segments), half - 1):
        train_blocks = (0, *combo)
        test_blocks = tuple(i for i in range(segments) if i not in train_blocks)
        train = matrix[:, np.concatenate([blocks[i] for i in train_blocks])]
        test = matrix[:, np.concatenate([blocks[i] for i in test_blocks])]
        train_std = np.std(train, axis=1, ddof=1)
        train_score = np.divide(np.mean(train, axis=1), train_std, out=np.full(matrix.shape[0], -np.inf), where=train_std > 0)
        winner = int(np.argmax(train_score))
        test_std = np.std(test, axis=1, ddof=1)
        test_score = np.divide(np.mean(test, axis=1), test_std, out=np.full(matrix.shape[0], -np.inf), where=test_std > 0)
        rank = float((np.sum(test_score <= test_score[winner]) - 0.5) / matrix.shape[0])
        rank = min(max(rank, 1e-6), 1 - 1e-6)
        logits.append(math.log(rank / (1.0 - rank)))
    return {"status": "complete", "pbo": float(np.mean(np.asarray(logits) < 0)), "combinations": len(logits)}


def parameter_neighborhood(params: dict[str, Any], *, cap: int = 25) -> list[dict[str, Any]]:
    keys = [k for k, v in params.items() if k != "reward_risk" and isinstance(v, (int, float)) and not isinstance(v, bool)]
    if not keys:
        return [dict(params)]
    variants: list[dict[str, Any]] = [dict(params)]
    for key in keys:
        value = params[key]
        for factor in (0.8, 0.9, 1.1, 1.2):
            candidate = dict(params)
            changed = value * factor
            candidate[key] = max(1, int(round(changed))) if isinstance(value, int) else max(1e-9, float(changed))
            if candidate not in variants:
                variants.append(candidate)
            if len(variants) >= cap:
                return variants
    # Add pairwise +/-10% points when room remains.
    for first, second in itertools.combinations(keys, 2):
        for factor in (0.9, 1.1):
            candidate = dict(params)
            for key in (first, second):
                raw = params[key] * factor
                candidate[key] = max(1, int(round(raw))) if isinstance(params[key], int) else max(1e-9, float(raw))
            if candidate not in variants:
                variants.append(candidate)
            if len(variants) >= cap:
                return variants
    return variants


def downsample_equity(equity: pd.Series, benchmark: pd.Series | None = None,
                      limit: int = 1500) -> list[dict[str, Any]]:
    if equity.empty:
        return []
    frame = pd.DataFrame({"equity": equity.astype(float)})
    if benchmark is not None and len(benchmark):
        frame["benchmark"] = benchmark.reindex(frame.index).ffill().bfill()
    peak = frame.equity.cummax().replace(0.0, np.nan)
    frame["drawdown_pct"] = (frame.equity / peak - 1.0).fillna(0.0) * 100.0
    if len(frame) > limit:
        # Preserve bucket extrema as well as endpoints; deterministic and drawdown-safe.
        buckets = np.array_split(np.arange(len(frame)), max(1, limit // 2))
        keep = {0, len(frame) - 1}
        for bucket in buckets:
            if len(bucket):
                keep.add(int(bucket[np.argmin(frame.drawdown_pct.iloc[bucket].to_numpy())]))
                keep.add(int(bucket[len(bucket) // 2]))
        frame = frame.iloc[sorted(keep)[:limit]]
    rows = []
    for index, row in frame.iterrows():
        item = {"ts": index.isoformat() if hasattr(index, "isoformat") else str(index),
                "equity": float(row.equity), "drawdown_pct": float(row.drawdown_pct)}
        if "benchmark" in row and pd.notna(row.benchmark):
            item["benchmark"] = float(row.benchmark)
        rows.append(item)
    return rows


def _trade_value(row: pd.Series, *names: str, default: Any = None) -> Any:
    for name in names:
        if name in row and pd.notna(row[name]):
            return row[name]
    return default


def normalized_trades(trades: pd.DataFrame) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for number, (_, row) in enumerate(trades.iterrows(), 1):
        entry = _trade_value(row, "entry_date", "EntryTime")
        exit_ = _trade_value(row, "exit_date", "ExitTime")
        ret = (
            float(_trade_value(row, "return_pct", default=0.0))
            if "return_pct" in row
            else float(_trade_value(row, "ReturnPct", default=0.0)) * 100.0
        )
        rows.append({
            "trade_number": number,
            "entry_ts": entry.isoformat() if hasattr(entry, "isoformat") else str(entry or ""),
            "exit_ts": exit_.isoformat() if hasattr(exit_, "isoformat") else str(exit_ or ""),
            "return_pct": ret, "pnl": float(_trade_value(row, "pnl", "PnL", default=0.0)),
            "bars_held": int(_trade_value(row, "bars_held", "Duration", default=0) or 0),
            "reason": str(_trade_value(row, "reason", default="signal")),
            "market_mood": str(_trade_value(row, "market_mood", "MarketMood", default="Unknown")),
        })
    return rows


def _beats_primary_benchmark(base: dict[str, Any]) -> bool:
    """The benchmark decision the alpha gate itself made.

    The gate passes a strategy that beats buy-and-hold on return OR on Sharpe
    (``builder_agent.beats_benchmark``); each engine records that decision as
    ``base_metrics["beats_benchmark"]`` so this check can never contradict it.
    Analyses stored before the flag existed fall back to the return-only test
    they were originally scored with.
    """
    if "beats_benchmark" in base:
        return bool(base["beats_benchmark"])
    return float(base.get("excess_return_pct", 0.0) or 0.0) > 0


def gate_verdict(
    analysis: dict[str, Any],
    holdout: dict[str, Any] | None = None,
    global_lockbox: dict[str, Any] | None = None,
) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []
    def add(name: str, ok: bool | None, detail: str = "") -> None:
        checks.append({"name": name, "passed": ok, "detail": detail})
    wf = analysis.get("walk_forward", {})
    add("walk_forward", wf.get("passed"), f"{wf.get('positive_folds', 0)}/{wf.get('total_folds', 0)} positive")
    ps = analysis.get("parameter_stability", {})
    add("parameter_stability", ps.get("passed"), f"{ps.get('profitable_fraction', 0):.0%} profitable")
    stress = analysis.get("stress_tests", {})
    add("cost_2x", stress.get("cost_2x", {}).get("passed"))
    add("execution_delay", stress.get("delay_1", {}).get("passed"))
    mc = analysis.get("monte_carlo", {})
    add("monte_carlo_loss", mc.get("probability_loss", 1.0) <= 0.30 if mc.get("status") == "complete" else None)
    add("monte_carlo_drawdown", mc.get("probability_drawdown_25", 1.0) <= 0.05 if mc.get("status") == "complete" else None)
    add("monte_carlo_ruin", mc.get("probability_ruin_50", 1.0) <= 0.01 if mc.get("status") == "complete" else None)
    confidence = analysis.get("confidence", {})
    add("psr", confidence.get("psr", 0.0) >= 0.95 if confidence else None)
    add("dsr", confidence.get("dsr", 0.0) >= 0.95 if confidence else None)
    pbo = analysis.get("pbo", {})
    add("pbo", pbo.get("pbo") <= 0.20 if pbo.get("status") == "complete" else None)
    base = analysis.get("base_metrics", {})
    add(
        "primary_benchmark",
        _beats_primary_benchmark(base) if base else None,
        f"return {float(base.get('excess_return_pct', 0.0) or 0.0):+.2f} pts vs buy-and-hold" if base else "",
    )
    # Regime COVERAGE, not both-regime profitability: a market-beater that loses
    # in one regime is no longer disqualified (matches selection.pick_best). We
    # only require the OOS window to have exercised the strategy in both a bull
    # and a bear regime; the per-regime P&L stays in the detail for operators.
    add(
        "bull_and_bear_covered",
        (int(base.get("bull_trades", 0)) > 0 and int(base.get("bear_trades", 0)) > 0)
        if base else None,
        f"Bull {base.get('bull_trades', 0)} trades / {base.get('bull_pnl', 0.0):.2f} P&L; "
        f"Bear {base.get('bear_trades', 0)} trades / {base.get('bear_pnl', 0.0):.2f} P&L" if base else "",
    )
    if holdout is not None:
        add(
            "holdout",
            int(holdout.get("num_trades", 0) or 0) > 0
            and float(holdout.get("return_pct", 0.0)) > 0
            and float(holdout.get("max_drawdown_pct", -100.0)) > -25.0,
        )
    if global_lockbox is not None:
        add(
            "global_lockbox",
            int(global_lockbox.get("num_trades", 0) or 0) > 0
            and float(global_lockbox.get("return_pct", 0.0)) > 0
            and float(global_lockbox.get("max_drawdown_pct", -100.0)) > -25.0,
        )
    complete = bool(checks) and all(row["passed"] is not None for row in checks)
    passed = complete and all(bool(row["passed"]) for row in checks)
    return {"status": "complete" if complete else "unavailable", "passed": passed,
            "checks": checks, "reasons": [row["name"] for row in checks if row["passed"] is not True]}


def analyze_template_finalist(
    *, data: pd.DataFrame, oos_data: pd.DataFrame, template: str,
    params: dict[str, Any], base_result: Any, cfg: Any,
    folds: list[tuple[pd.DataFrame, pd.DataFrame]], trial_returns: list[np.ndarray],
    strategy_id: str, asset_class: str, mc_paths: int,
    run_backtest: Callable[..., Any],
    raw_trial_count: int | None = None,
    oos_window: tuple[pd.DataFrame, int] | None = None,
    fold_windows: list[tuple[pd.DataFrame, int]] | None = None,
    beats_benchmark: bool | None = None,
) -> dict[str, Any]:
    """``oos_window``/``fold_windows`` are ``(slice, eval_start)`` pairs whose
    slices prepend warmup bars; replays are scoped to the bars after
    ``eval_start`` so they score the same warm windows the base result did.
    Without them the bare ``oos_data``/fold test frames are replayed cold.
    ``beats_benchmark`` is the alpha gate's own buy-and-hold decision, which the
    ``primary_benchmark`` check reports instead of re-deriving it."""
    oos_slice, oos_eval_start = oos_window if oos_window is not None else (oos_data, 0)
    if fold_windows is None:
        fold_windows = [(test, 0) for _train, test in folds]
    benchmark = oos_data.Close / float(oos_data.Close.iloc[0]) * float(cfg.initial_cash)
    aligned = [np.asarray(row, float) for row in trial_returns if len(row)]
    trial_evidence = effective_independent_trials(
        aligned,
        raw_trial_count=max(1, int(raw_trial_count or len(trial_returns))),
    )
    base_metrics = compute_financial_metrics(
        base_result.equity_curve, base_result.trades, cfg.initial_cash,
        benchmark_equity=benchmark, asset_class=asset_class,
        trial_count=float(trial_evidence["effective_trial_count"]),
        market_data=oos_data,
    )
    if beats_benchmark is not None:
        base_metrics["beats_benchmark"] = bool(beats_benchmark)
    base_metrics.update(trial_evidence)
    walk_rows = []
    for index, (window, eval_start) in enumerate(fold_windows):
        result = run_backtest(window, template, params, cfg=cfg, eval_start=eval_start)
        row = {"fold": index + 1, **result.metrics}
        walk_rows.append(row)
    positive = sum(float(row.get("return_pct", 0)) > 0 for row in walk_rows)
    wf = {"rows": walk_rows, "positive_folds": positive, "total_folds": len(walk_rows),
          "median_return_pct": float(np.median([r.get("return_pct", 0) for r in walk_rows])) if walk_rows else 0.0}
    wf["passed"] = bool(walk_rows) and positive > len(walk_rows) / 2 and wf["median_return_pct"] > 0

    neighbors = []
    for candidate in parameter_neighborhood(params):
        try:
            result = run_backtest(oos_slice, template, candidate, cfg=cfg, eval_start=oos_eval_start)
            neighbors.append({"params": candidate, **result.metrics})
        except (ValueError, KeyError, TypeError):
            continue
    profitable = sum(float(row.get("return_pct", 0)) > 0 for row in neighbors)
    stable = {
        "rows": neighbors, "profitable_fraction": profitable / len(neighbors) if neighbors else 0.0,
        "median_sharpe": float(np.median([r.get("sharpe", 0) for r in neighbors])) if neighbors else 0.0,
        "worst_drawdown_pct": min((float(r.get("max_drawdown_pct", 0)) for r in neighbors), default=0.0),
    }
    stable["passed"] = stable["profitable_fraction"] >= 0.70 and stable["median_sharpe"] >= 0.5 and stable["worst_drawdown_pct"] > -25.0

    stress: dict[str, Any] = {}
    scenarios = {
        "base": cfg,
        "cost_2x": replace(cfg, commission=cfg.commission * 2, slippage_bps=cfg.slippage_bps * 2),
        "cost_3x": replace(cfg, commission=cfg.commission * 3, slippage_bps=cfg.slippage_bps * 3),
        "delay_1": replace(cfg, execution_delay_bars=cfg.execution_delay_bars + 1),
        # "future" is the asset-class label this system uses; "futures" is kept
        # for older callers. The singular key was missing, so futures fell to 10.
        "adverse_slippage": replace(cfg, slippage_bps=max(cfg.slippage_bps, {"crypto": 25, "future": 5, "futures": 5, "forex": 5}.get(asset_class, 10))),
    }
    for name, scenario_cfg in scenarios.items():
        result = run_backtest(oos_slice, template, params, cfg=scenario_cfg, eval_start=oos_eval_start)
        stress[name] = {**result.metrics, "passed": result.metrics["return_pct"] > 0 and result.metrics["expectancy_pct"] > 0}
    low, high = 1.0, 32.0
    for _ in range(10):
        middle = (low + high) / 2
        result = run_backtest(oos_slice, template, params, cfg=replace(cfg, commission=cfg.commission * middle, slippage_bps=cfg.slippage_bps * middle), eval_start=oos_eval_start)
        if result.metrics["expectancy_pct"] > 0:
            low = middle
        else:
            high = middle
    stress["break_even_cost_multiplier"] = low
    stress["gap_through_stop_count"] = int(
        pd.to_numeric(base_result.trades.get("gap_through_stop", pd.Series(dtype=float)), errors="coerce").fillna(0).astype(bool).sum()
    )

    mc = monte_carlo_analysis(base_result.equity_curve, base_result.trades, paths=mc_paths,
                              seed=deterministic_seed(strategy_id, "template", len(oos_data)))
    pbo = probability_backtest_overfitting(np.vstack(aligned)) if aligned and len({len(x) for x in aligned}) == 1 else {"status": "unavailable", "pbo": None}
    analysis = {
        "analysis_status": "complete", "base_metrics": base_metrics,
        "confidence": {k: base_metrics[k] for k in (
            "psr", "dsr", "minimum_track_record", "sharpe_ci_low", "sharpe_ci_high",
            "raw_trial_count", "valid_return_streams", "measured_correlation_pairs",
            "average_trial_correlation", "effective_trial_count",
        )},
        "pbo": pbo, "walk_forward": wf, "parameter_stability": stable,
        "stress_tests": stress, "monte_carlo": mc,
        "equity_points": downsample_equity(base_result.equity_curve, benchmark),
        "trades": normalized_trades(base_result.trades),
    }
    analysis["verdict"] = gate_verdict(analysis)
    return analysis
