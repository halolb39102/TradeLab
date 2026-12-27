"""Free local proxy-backtest triage for strategy specs.

Roughly 94% of codegen strategies die at the Iteration-4 viability gate (IS
Sharpe < 0, or fewer than 10 IS trades), and each one first burns ~4 Gemini
builder calls plus their mandatory 60s cooldowns — the single biggest quota
sink in the loop. Most of those deaths are predictable for free: the research
spec already names a bounded template and params, so we can backtest that
template on the same in-sample slice with zero LLM calls and detect the specs
that cannot even trade before committing the builder pipeline to them.

The triage is deliberately ONE-SIDED and conservative. The template is only a
rough proxy for what the codegen architect will eventually write, so we reject a
spec only when the proxy is *unambiguously dead* — it generates essentially no
trades on ANY probe asset, across a small param sweep. A thin-but-nonzero or
merely-unprofitable proxy is allowed through, because a from-scratch codegen
implementation of the same idea can legitimately trade and profit where the
literal template does not. False negatives (letting a doomed spec through) just
cost what the loop already spends today; a false positive (killing a good idea
for free) is the expensive mistake, so we bias hard against it.
"""
from __future__ import annotations

import os
from typing import Any

import pandas as pd

from builder_agent import split_three_way
from strategy import BacktestConfig, run_backtest
from strategy_templates import TEMPLATES, default_grid, merge_params

# Minimum closed trades, on the IS slice, for a proxy to count as "it trades".
# Set below the viability gate's 10: the proxy uses default-ish params and the
# codegen version can trade more, so we only demand a faint pulse here.
_MIN_PROXY_TRADES = 3
# Cap the free sweep so triage stays much cheaper than one LLM call.
_MAX_PROXY_TRIALS = 6


def _proxy_param_sets(template: str, spec: dict[str, Any]) -> list[dict[str, Any]]:
    """A tiny param sweep: spec params, defaults, and a few grid corners.

    More entries mean a fairer "can this ever trade?" test, but we keep it small
    — the whole point is that triage costs a fraction of a builder call.
    """
    sets: list[dict[str, Any]] = [merge_params(template, spec.get("params"))]
    sets.append(merge_params(template, None))
    grid = spec.get("param_grid") or default_grid(template)
    for key, values in grid.items():
        if not isinstance(values, (list, tuple)) or not values:
            continue
        sets.extend(
            merge_params(template, {**(spec.get("params") or {}), key: value})
            for value in (values[0], values[-1])
        )
    # De-dupe while preserving order, then bound the count.
    seen: set[str] = set()
    unique: list[dict[str, Any]] = []
    for params in sets:
        key = repr(sorted(params.items()))
        if key not in seen:
            seen.add(key)
            unique.append(params)
    return unique[:_MAX_PROXY_TRIALS]


def _is_slice(df: pd.DataFrame) -> pd.DataFrame:
    try:
        is_df, _oos, _hold = split_three_way(df)
        return is_df
    except Exception:  # noqa: BLE001 - too little data to split: use what we have
        return df


def proxy_is_tradeable(spec: dict[str, Any], jobs: list[dict[str, Any]]) -> dict[str, Any]:
    """Backtest the spec's template on the IS slice of each probe asset.

    Returns a verdict dict: ``{"tradeable": bool, "max_trades": int,
    "assets": int, "reason": str}``. ``tradeable`` is True (fail open) whenever
    the spec has no usable template, the data is missing, or anything raises —
    triage must never be the reason a viable idea is dropped.
    """
    template = spec.get("template")
    if template not in TEMPLATES or not jobs:
        return {"tradeable": True, "max_trades": 0, "assets": 0,
                "reason": "no template proxy available; not triaged"}

    cfg = BacktestConfig()
    param_sets = _proxy_param_sets(template, spec)
    max_trades = 0
    probed = 0
    for job in jobs:
        df = job.get("df")
        if df is None or len(df) < 60:
            continue
        is_df = _is_slice(df)
        probed += 1
        for params in param_sets:
            try:
                result = run_backtest(is_df, template, params, cfg=cfg)
            except Exception:  # noqa: BLE001 - a template that can't run is not evidence of doom
                continue
            trades = int(result.metrics.get("num_trades", 0))
            if trades > max_trades:
                max_trades = trades
            if max_trades >= _MIN_PROXY_TRADES:
                return {"tradeable": True, "max_trades": max_trades,
                        "assets": probed, "reason": "template proxy trades on IS"}
    if probed == 0:
        return {"tradeable": True, "max_trades": 0, "assets": 0,
                "reason": "no probe data; not triaged"}
    return {
        "tradeable": False,
        "max_trades": max_trades,
        "assets": probed,
        "reason": (
            f"template '{template}' generated at most {max_trades} IS trades across "
            f"{probed} probe asset(s) and {len(param_sets)} param set(s); "
            "the idea cannot trade as specified"
        ),
    }


def triage_enabled() -> bool:
    """Triage is on by default; set PROXY_TRIAGE=0 to disable it."""
    return os.environ.get("PROXY_TRIAGE", "1").strip().lower() not in {"0", "false", "no", "off"}
