"""Shared, finite-safe financial metrics for every backtest engine."""
from __future__ import annotations

import math
import os
from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import norm

from market_regime import mood_performance


def periods_per_year(index: pd.Index, asset_class: str = "") -> float:
    if not isinstance(index, pd.DatetimeIndex) or len(index) < 3:
        return 252.0
    seconds = float(pd.Series(index).diff().dropna().median().total_seconds())
    if not math.isfinite(seconds) or seconds <= 0:
        return 252.0
    continuous = str(asset_class).lower() in {"crypto", "cryptocurrency"}
    if seconds >= 6 * 86400:
        return 52.0
    if seconds >= 23 * 3600:
        return 365.0 if continuous else 252.0
    return (365.0 * 86400.0 if continuous else 252.0 * 6.5 * 3600.0) / seconds


def _finite(value: Any, default: float = 0.0) -> float:
    try:
        value = float(value)
    except (TypeError, ValueError):
        return default
    return value if math.isfinite(value) else default


def _drawdown_durations(drawdown: pd.Series) -> tuple[int, float]:
    durations: list[int] = []
    current = 0
    for value in drawdown.fillna(0.0).to_numpy(float):
        if value < 0:
            current += 1
        elif current:
            durations.append(current)
            current = 0
    if current:
        durations.append(current)
    return (max(durations, default=0), float(np.mean(durations)) if durations else 0.0)


def _longest_streak(values: np.ndarray, positive: bool) -> int:
    best = current = 0
    for value in values:
        matched = value > 0 if positive else value <= 0
        current = current + 1 if matched else 0
        best = max(best, current)
    return best


def probabilistic_sharpe_ratio(
    sharpe: float, observations: int, skew: float, excess_kurtosis: float,
    benchmark_sharpe: float = 0.0,
) -> float:
    """Bailey & López de Prado PSR.

    ``sharpe`` and ``benchmark_sharpe`` are PER-PERIOD (not annualized) Sharpe
    ratios over ``observations`` return periods. Passing an annualized Sharpe
    inflates the z-score by sqrt(periods per year) and drives PSR to ~1.0.
    """
    if observations < 3:
        return 0.0
    denominator = 1.0 - skew * sharpe + ((excess_kurtosis + 2.0) / 4.0) * sharpe * sharpe
    if denominator <= 0:
        return 0.0
    z = (sharpe - benchmark_sharpe) * math.sqrt(observations - 1.0) / math.sqrt(denominator)
    return _finite(norm.cdf(z))


def deflated_sharpe_ratio(
    sharpe: float, observations: int, skew: float, excess_kurtosis: float,
    trials: float,
) -> float:
    """PSR against the Sharpe the best of ``trials`` zero-skill variants would show.

    ``sharpe`` is PER-PERIOD. The hurdle is the expected maximum of ``trials``
    standard normals scaled by the Sharpe estimator's standard error under the
    null (sqrt(1 / (observations - 1))), so it is in the same per-period units
    as ``sharpe``. Using the raw expected maximum (a z-score) as the hurdle mixed
    units and made the deflation meaningless.
    """
    trials = max(1.0, _finite(trials, 1.0))
    if trials <= 1 or observations < 3:
        expected_max = 0.0
    else:
        euler_gamma = 0.5772156649015329
        z1 = norm.ppf(1.0 - 1.0 / trials)
        z2 = norm.ppf(1.0 - 1.0 / (trials * math.e))
        # Fractional effective counts close to one can make the asymptotic
        # extreme-value approximation slightly negative. Multiple-testing
        # adjustment may remove a penalty, never create a Sharpe bonus.
        expected_max = max(
            0.0, _finite((1.0 - euler_gamma) * z1 + euler_gamma * z2)
        ) * math.sqrt(1.0 / (observations - 1.0))
    return probabilistic_sharpe_ratio(
        sharpe, observations, skew, excess_kurtosis, expected_max
    )


def effective_independent_trials(
    return_streams: Any,
    raw_trial_count: int | None = None,
) -> dict[str, float | int]:
    """Estimate independent trials from average pairwise return correlation.

    ``N_eff = 1 + (N - 1) * (1 - rho)`` where ``rho`` is the mean
    off-diagonal correlation. Missing, too-short, or constant streams contribute
    zero correlation, so unavailable evidence can never make the DSR penalty
    more lenient. Negative average correlation is floored at zero and the result
    is always bounded to ``[1, N]``.
    """
    streams: list[np.ndarray] = []
    try:
        candidates = [] if return_streams is None else list(return_streams)
    except (TypeError, ValueError):
        candidates = []
    for candidate in candidates:
        try:
            values = np.asarray(candidate, dtype=float).reshape(-1)
        except (TypeError, ValueError):
            continue
        if len(values) >= 3:
            streams.append(values)

    try:
        requested = int(raw_trial_count) if raw_trial_count is not None else len(streams)
    except (TypeError, ValueError, OverflowError):
        requested = len(streams)
    raw = max(1, requested, len(streams))
    possible_pairs = raw * (raw - 1) // 2
    correlation_sum = 0.0
    measured_pairs = 0
    for first in range(len(streams)):
        for second in range(first + 1, len(streams)):
            size = min(len(streams[first]), len(streams[second]))
            left = streams[first][-size:]
            right = streams[second][-size:]
            finite = np.isfinite(left) & np.isfinite(right)
            if int(finite.sum()) < 3:
                continue
            left = left[finite]
            right = right[finite]
            if float(np.std(left)) <= 0.0 or float(np.std(right)) <= 0.0:
                continue
            correlation = float(np.corrcoef(left, right)[0, 1])
            if math.isfinite(correlation):
                correlation_sum += float(np.clip(correlation, -1.0, 1.0))
                measured_pairs += 1
    average = (
        float(np.clip(correlation_sum / possible_pairs, 0.0, 1.0))
        if possible_pairs else 1.0
    )
    effective = float(np.clip(1.0 + (raw - 1.0) * (1.0 - average), 1.0, raw))
    return {
        "raw_trial_count": raw,
        "valid_return_streams": len(streams),
        "measured_correlation_pairs": measured_pairs,
        "average_trial_correlation": average,
        "effective_trial_count": effective,
    }


def minimum_track_record_length(sharpe: float, target_sharpe: float = 0.0,
                                confidence: float = 0.95, skew: float = 0.0,
                                excess_kurtosis: float = 0.0) -> float:
    """Return periods needed for ``sharpe`` to beat ``target_sharpe`` at ``confidence``.

    Both Sharpe ratios are PER-PERIOD; the answer is a count of return periods
    (bars). Given an annualized Sharpe the old formula answered in "periods" that
    were off by a factor of periods-per-year (a 1.0 annual Sharpe "needed" ~4 days).
    """
    sharpe = _finite(sharpe)
    gap = sharpe - _finite(target_sharpe)
    if gap <= 0:
        return 0.0
    moments = 1.0 - skew * sharpe + ((excess_kurtosis + 2.0) / 4.0) * sharpe * sharpe
    return float(1.0 + max(moments, 0.0) * (norm.ppf(confidence) / gap) ** 2)


def estimate_capacity(market_data: pd.DataFrame | None, participation: float = 0.01) -> float:
    """Conservative one-order capacity at a fraction of 20th-percentile dollar volume."""
    if market_data is None or not {"Close", "Volume"}.issubset(market_data.columns):
        return 0.0
    dollar_volume = (
        pd.to_numeric(market_data["Close"], errors="coerce").abs()
        * pd.to_numeric(market_data["Volume"], errors="coerce").clip(lower=0)
    ).replace([np.inf, -np.inf], np.nan).dropna()
    return _finite(dollar_volume.quantile(0.20) * max(0.0, participation)) if len(dollar_volume) else 0.0


def compute_financial_metrics(
    equity: pd.Series,
    trades: pd.DataFrame | None,
    initial_cash: float,
    *,
    benchmark_equity: pd.Series | None = None,
    asset_class: str = "",
    trial_count: float = 1.0,
    market_data: pd.DataFrame | None = None,
) -> dict[str, float | int]:
    """Return one canonical metric mapping; every numeric result is finite."""
    equity = pd.to_numeric(equity, errors="coerce").replace([np.inf, -np.inf], np.nan).ffill().dropna()
    trades = trades if isinstance(trades, pd.DataFrame) else pd.DataFrame()
    if equity.empty or initial_cash <= 0:
        equity = pd.Series([float(max(initial_cash, 0.0))])
    ending = _finite(equity.iloc[-1], initial_cash)
    total_return = ending / initial_cash - 1.0 if initial_cash else 0.0
    returns = equity.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).dropna()
    ppy = periods_per_year(equity.index, asset_class)
    risk_free = _finite(os.environ.get("RISK_FREE_RATE", "0"))
    periodic_rf = risk_free / ppy
    excess = returns - periodic_rf
    std = _finite(returns.std(ddof=1))
    downside = returns[returns < periodic_rf] - periodic_rf
    downside_std = _finite(downside.std(ddof=1))
    # Per-period Sharpe feeds the statistical-confidence formulas (PSR, DSR,
    # MinTRL, standard error); only the reported Sharpe is annualized.
    period_sharpe = _finite(excess.mean() / std) if std > 0 else 0.0
    sharpe = _finite(period_sharpe * math.sqrt(ppy))
    sortino = _finite(excess.mean() / downside_std * math.sqrt(ppy)) if downside_std > 0 else 0.0
    sharpe = float(np.clip(sharpe, -10.0, 10.0))
    sortino = float(np.clip(sortino, -10.0, 10.0))

    if isinstance(equity.index, pd.DatetimeIndex) and len(equity) > 1:
        years = max((equity.index[-1] - equity.index[0]).total_seconds() / (365.25 * 86400), 1 / ppy)
    else:
        years = max(len(equity) / ppy, 1 / ppy)
    cagr = (ending / initial_cash) ** (1.0 / years) - 1.0 if ending > 0 and initial_cash > 0 else -1.0
    running_max = equity.cummax().replace(0.0, np.nan)
    drawdown = (equity / running_max - 1.0).fillna(0.0)
    max_dd = _finite(drawdown.min() * 100.0)
    ulcer = _finite(math.sqrt(float(np.mean(np.square(drawdown.to_numpy(float))))) * 100.0)
    max_dd_duration, avg_dd_duration = _drawdown_durations(drawdown)
    calmar = _finite(cagr / abs(max_dd / 100.0)) if max_dd < 0 else 0.0
    recovery = _finite(total_return / abs(max_dd / 100.0)) if max_dd < 0 else 0.0

    trade_returns = pd.Series(dtype=float)
    pnl = pd.Series(dtype=float)
    if not trades.empty:
        if "return_pct" in trades:
            trade_returns = pd.to_numeric(trades["return_pct"], errors="coerce").dropna()
        elif "ReturnPct" in trades:
            trade_returns = pd.to_numeric(trades["ReturnPct"], errors="coerce").dropna() * 100.0
        if "pnl" in trades:
            pnl = pd.to_numeric(trades["pnl"], errors="coerce").dropna()
        elif "PnL" in trades:
            pnl = pd.to_numeric(trades["PnL"], errors="coerce").dropna()
    wins = trade_returns[trade_returns > 0]
    losses = trade_returns[trade_returns <= 0]
    count = int(len(trade_returns))
    if count == 0:
        sharpe = sortino = period_sharpe = 0.0
    win_rate = len(wins) / count if count else 0.0
    avg_win = _finite(wins.mean()) if len(wins) else 0.0
    avg_loss = _finite(losses.mean()) if len(losses) else 0.0
    expectancy = win_rate * avg_win + (1.0 - win_rate) * avg_loss
    gross_win = _finite(pnl[pnl > 0].sum()) if len(pnl) else _finite(wins.sum())
    gross_loss = abs(_finite(pnl[pnl <= 0].sum())) if len(pnl) else abs(_finite(losses.sum()))
    profit_factor = gross_win / gross_loss if gross_loss > 0 else (10.0 if gross_win > 0 else 0.0)
    payoff = avg_win / abs(avg_loss) if avg_loss < 0 else (10.0 if avg_win > 0 else 0.0)
    bars_col = next((c for c in ("bars_held", "Duration", "duration") if c in trades), None)
    avg_trade_duration = _finite(pd.to_numeric(trades[bars_col], errors="coerce").mean()) if bars_col else 0.0
    arr = trade_returns.to_numpy(float)

    q05 = _finite(returns.quantile(0.05)) if len(returns) else 0.0
    cvar = _finite(returns[returns <= q05].mean()) if len(returns) else 0.0
    skew = _finite(returns.skew()) if len(returns) >= 3 else 0.0
    kurt = _finite(returns.kurt()) if len(returns) >= 4 else 0.0
    volatility = std * math.sqrt(ppy) if std > 0 else 0.0
    downside_deviation = downside_std * math.sqrt(ppy) if downside_std > 0 else 0.0

    exposure = 0.0
    turnover = 0.0
    capacity = estimate_capacity(market_data)
    if not trades.empty and len(equity):
        if bars_col:
            exposure = min(1.0, _finite(pd.to_numeric(trades[bars_col], errors="coerce").sum()) / len(equity))
        size_col = next((c for c in ("qty", "Size") if c in trades), None)
        price_col = next((c for c in ("entry_price", "EntryPrice") if c in trades), None)
        if size_col and price_col:
            notionals = pd.to_numeric(trades[size_col], errors="coerce").abs() * pd.to_numeric(trades[price_col], errors="coerce").abs()
            turnover = _finite(notionals.sum() / max(initial_cash, 1.0))
    return_on_exposure = _finite(total_return / exposure) if exposure > 0 else 0.0

    alpha = beta = correlation = tracking_error = information_ratio = benchmark_return = 0.0
    if benchmark_equity is not None and len(benchmark_equity) > 1:
        benchmark = pd.to_numeric(benchmark_equity, errors="coerce").dropna()
        benchmark_return = _finite((benchmark.iloc[-1] / benchmark.iloc[0] - 1.0) * 100.0) if benchmark.iloc[0] else 0.0
        br = benchmark.pct_change(fill_method=None).dropna()
        paired = pd.concat([returns.rename("s"), br.rename("b")], axis=1, join="inner").dropna()
        if len(paired) >= 3:
            variance = _finite(paired.b.var(ddof=1))
            covariance = _finite(paired.s.cov(paired.b))
            beta = covariance / variance if variance > 0 else 0.0
            alpha = _finite((paired.s.mean() - periodic_rf - beta * (paired.b.mean() - periodic_rf)) * ppy * 100.0)
            correlation = _finite(paired.s.corr(paired.b))
            active = paired.s - paired.b
            tracking_error = _finite(active.std(ddof=1) * math.sqrt(ppy) * 100.0)
            information_ratio = _finite(active.mean() / active.std(ddof=1) * math.sqrt(ppy)) if active.std(ddof=1) > 0 else 0.0

    psr = probabilistic_sharpe_ratio(period_sharpe, len(returns), skew, kurt)
    dsr = deflated_sharpe_ratio(period_sharpe, len(returns), skew, kurt, trial_count)
    # Standard error of the per-period Sharpe, annualized to match `sharpe`.
    sharpe_se = math.sqrt(
        max(0.0, 1.0 - skew * period_sharpe + ((kurt + 2.0) / 4.0) * period_sharpe ** 2)
        / max(len(returns) - 1, 1)
    ) * math.sqrt(ppy)
    return {
        "return_pct": _finite(total_return * 100.0), "cagr_pct": _finite(cagr * 100.0),
        "sharpe": sharpe, "sortino": sortino, "calmar": calmar,
        "max_drawdown_pct": max_dd, "ulcer_index": ulcer,
        "max_drawdown_duration": max_dd_duration, "avg_drawdown_duration": avg_dd_duration,
        "recovery_factor": recovery, "win_rate_pct": _finite(win_rate * 100.0),
        "num_trades": count, "profit_factor": _finite(min(profit_factor, 10.0)),
        "payoff_ratio": _finite(min(payoff, 10.0)), "avg_win_pct": avg_win,
        "avg_loss_pct": avg_loss, "expectancy_pct": _finite(expectancy),
        "avg_trade_duration": avg_trade_duration,
        "longest_win_streak": _longest_streak(arr, True),
        "longest_loss_streak": _longest_streak(arr, False),
        "var_95_pct": q05 * 100.0, "cvar_95_pct": cvar * 100.0,
        "downside_deviation_pct": downside_deviation * 100.0,
        "skew": skew, "excess_kurtosis": kurt, "volatility_pct": volatility * 100.0,
        "exposure_pct": exposure * 100.0, "turnover": turnover,
        "return_on_exposure_pct": return_on_exposure * 100.0, "estimated_capacity": capacity,
        "alpha_pct": alpha, "beta": beta, "correlation": correlation,
        "tracking_error_pct": tracking_error, "information_ratio": information_ratio,
        "benchmark_return_pct": benchmark_return,
        "excess_return_pct": _finite(total_return * 100.0 - benchmark_return),
        "psr": psr, "dsr": dsr,
        "dsr_trial_count": max(1.0, _finite(trial_count, 1.0)),
        "minimum_track_record": minimum_track_record_length(
            period_sharpe, skew=skew, excess_kurtosis=kurt
        ),
        "sharpe_ci_low": _finite(sharpe - 1.96 * sharpe_se),
        "sharpe_ci_high": _finite(sharpe + 1.96 * sharpe_se),
        "ending_equity": ending,
        **mood_performance(trades),
    }
