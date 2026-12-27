"""
Market data loading with local caching.

The research loop should not hit remote APIs inside every parameter trial. This
module downloads once, stores CSV cache files, and reuses them on later runs. If
network access is unavailable and there is no cache, it returns a deterministic
synthetic OHLCV series so the rest of the system can still be tested.
"""
from __future__ import annotations

import math
import os
import re
import time
import hashlib
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from market_universe import MarketSymbol, classify_symbol

CACHE_DIR = Path(".data_cache")
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]
# Upper bound on ccxt pagination requests for one symbol (see _fetch_ohlcv_paged).
_CCXT_MAX_PAGES = 40
# Kraken's OHLC endpoint serves only its most recent ~720 candles and IGNORES
# `since`, so no amount of paging reaches deeper history there -- at 1h that is
# 30 days, entirely inside the 6-month global lockbox. These venues do honour
# `since` and page backwards properly (verified live), and quote USDT natively so
# the research baskets' symbols resolve unchanged.
_CCXT_FALLBACK_EXCHANGES = ("kucoin", "okx")
# Accept a venue once it covers this much of the request; below it, try the next.
_CCXT_COVERAGE_TARGET = 0.9
# Bar-count bounds for a crypto request. The ceiling bounds pagination cost: at
# 1h it is still ~1.7 years, far past the lockbox.
_CCXT_MIN_BARS = 400
_CCXT_MAX_BARS = 15_000
_DAYS_PER_PERIOD_UNIT = {"d": 1, "m": 30, "y": 365}
_PERIOD_DAYS_RE = re.compile(r"(\d+)\s*([dmy])")


def _tag_source(df: pd.DataFrame, provider: str) -> pd.DataFrame:
    df.attrs["data_provider"] = provider
    return df


def _slug(text: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", str(text)).strip("_")


def _cache_path(prefix: str, *parts: object) -> Path:
    CACHE_DIR.mkdir(exist_ok=True)
    name = "_".join(_slug(str(p)) for p in parts if p is not None)
    return CACHE_DIR / f"{prefix}_{name}.csv"


def _atomic_to_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    try:
        df.to_csv(tmp)
        os.replace(tmp, path)
    finally:
        try:
            if tmp.exists():
                tmp.unlink()
        except OSError:
            pass


# yfinance caps how far back intraday history can be fetched (per interval).
# The limits are exclusive and measured from the live clock, so we keep a small
# buffer under the documented ceilings (7d / 60d / 730d) to avoid edge rejects.
_INTRADAY_MAX_DAYS = {
    "1m": 6,
    "2m": 58,
    "5m": 58,
    "15m": 58,
    "30m": 58,
    "60m": 720,
    "1h": 720,
    "90m": 58,
}


def _period_start(period: str, end: pd.Timestamp) -> pd.Timestamp:
    match = re.fullmatch(r"(\d+)([dmy])", period.lower().strip())
    if not match:
        return end - pd.DateOffset(years=7)
    n = int(match.group(1))
    unit = match.group(2)
    if unit == "d":
        return end - pd.DateOffset(days=n)
    if unit == "m":
        return end - pd.DateOffset(months=n)
    return end - pd.DateOffset(years=n)


def _clean_ohlcv(raw: pd.DataFrame) -> pd.DataFrame:
    if raw is None or raw.empty:
        return pd.DataFrame(columns=COLUMNS)

    df = raw.copy()
    if isinstance(df.columns, pd.MultiIndex):
        # yfinance may return (field, ticker) columns for single-symbol calls.
        if set(COLUMNS).issubset(set(df.columns.get_level_values(0))):
            df.columns = df.columns.get_level_values(0)
        else:
            df.columns = df.columns.get_level_values(-1)

    rename = {c: c.title() for c in df.columns}
    df = df.rename(columns=rename)
    missing = [c for c in COLUMNS if c not in df.columns]
    if missing:
        raise ValueError(f"Data is missing required OHLCV columns: {missing}")

    df = df[COLUMNS].copy()
    # Intraday yfinance data is timezone-aware; normalize to tz-naive so daily
    # and intraday frames (and their CSV round-trips) behave identically.
    df.index = pd.to_datetime(df.index, utc=True).tz_localize(None)
    df = df.sort_index()
    df = df[~df.index.duplicated(keep="last")]
    df = df.replace([np.inf, -np.inf], np.nan).dropna(subset=["Open", "High", "Low", "Close"])
    df["Volume"] = df["Volume"].fillna(0.0)
    return df.astype(float)


def _synthetic_ohlcv(
    symbol: str,
    start: str | pd.Timestamp,
    end: str | pd.Timestamp,
    interval: str = "1d",
    seed: int = 42,
) -> pd.DataFrame:
    start_ts = pd.Timestamp(start).normalize()
    end_ts = pd.Timestamp(end).normalize()
    if interval.endswith("h"):
        freq = f"{max(1, int(interval[:-1] or 1))}h"
        idx = pd.date_range(start_ts, end_ts, freq=freq)
    else:
        idx = pd.bdate_range(start_ts, end_ts)
    if len(idx) < 60:
        idx = pd.bdate_range(end=end_ts, periods=252)

    symbol_seed = int.from_bytes(hashlib.sha256(symbol.encode("utf-8")).digest()[:4], "big") % 10_000
    rng = np.random.default_rng(seed + symbol_seed)
    n = len(idx)

    regime_len = max(40, n // 12)
    drifts = np.array([0.00045, -0.00025, 0.00005, 0.00065])
    vols = np.array([0.010, 0.020, 0.013, 0.016])
    regimes = (np.arange(n) // regime_len) % len(drifts)
    returns = rng.normal(drifts[regimes], vols[regimes])

    close = 100.0 * np.exp(np.cumsum(returns))
    open_ = np.empty(n)
    open_[0] = close[0] * (1.0 + rng.normal(0.0, 0.001))
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.0025, n - 1))
    spread = np.abs(rng.normal(0.0, vols[regimes], n)) * close
    high = np.maximum(open_, close) + spread
    low = np.maximum(0.01, np.minimum(open_, close) - spread)
    volume = rng.integers(4_000_000, 60_000_000, n).astype(float)

    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )
    df.index.name = "Date"
    return df


def get_ohlcv(
    symbol: str = "SPY",
    period: str = "7y",
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    use_cache: bool = True,
    offline: bool = False,
) -> pd.DataFrame:
    """
    Load stock/ETF OHLCV data.

    Set ``offline=True`` to skip remote downloads and use cache/synthetic data
    only. The CSV cache keeps the system repeatable between runs.
    """
    end_ts = pd.Timestamp(end or pd.Timestamp.today()).normalize()
    start_ts = pd.Timestamp(start).normalize() if start else _period_start(period, end_ts)
    # Intraday history is capped by yfinance; clamp the lookback and force an
    # explicit start/end fetch (the `period=` string form rejects arbitrary
    # day counts, and intraday `period` values are limited anyway).
    intraday_cap = _INTRADAY_MAX_DAYS.get(interval.lower().strip())
    if intraday_cap is not None:
        earliest = end_ts - pd.DateOffset(days=intraday_cap)
        if start_ts < earliest:
            start_ts = earliest
            start = str(start_ts.date())
    market_cache = _cache_path("ohlcv_yf", symbol, interval, start_ts.date(), end_ts.date())
    synthetic_cache = _cache_path("ohlcv_synth", symbol, interval, start_ts.date(), end_ts.date())

    if use_cache and market_cache.exists():
        return _tag_source(
            _clean_ohlcv(pd.read_csv(market_cache, index_col=0, parse_dates=True)),
            "yfinance",
        )
    if offline and use_cache and synthetic_cache.exists():
        return _tag_source(
            _clean_ohlcv(pd.read_csv(synthetic_cache, index_col=0, parse_dates=True)),
            "synthetic",
        )

    df = pd.DataFrame(columns=COLUMNS)
    if not offline:
        try:
            import yfinance as yf

            kwargs: dict[str, object] = {
                "tickers": symbol,
                "interval": interval,
                "auto_adjust": True,
                "progress": False,
            }
            if start:
                kwargs.update({"start": str(start_ts.date()), "end": str(end_ts.date())})
            else:
                kwargs["period"] = period
            raw = yf.download(**kwargs)
            df = _clean_ohlcv(raw)
        except Exception as exc:  # noqa: BLE001 - remote data failures fall back.
            print(f"[data] yfinance failed for {symbol}: {exc!r}")

    if df.empty:
        if not offline:
            raise RuntimeError(
                f"No real yfinance data available for {symbol}; refusing to backtest synthetic data "
                "unless --offline is set."
            )
        if use_cache and synthetic_cache.exists():
            return _tag_source(
                _clean_ohlcv(pd.read_csv(synthetic_cache, index_col=0, parse_dates=True)),
                "synthetic",
            )
        print(f"[data] Using synthetic OHLCV for {symbol}.")
        df = _synthetic_ohlcv(symbol, start_ts, end_ts, interval=interval)
        if use_cache:
            _atomic_to_csv(df, synthetic_cache)
        return _tag_source(df, "synthetic")

    if use_cache:
        _atomic_to_csv(df, market_cache)
    return _tag_source(df, "yfinance")


_CCXT_TIMEFRAME_SECONDS = {
    "1m": 60, "3m": 180, "5m": 300, "15m": 900, "30m": 1800,
    "1h": 3600, "2h": 7200, "4h": 14400, "6h": 21600, "12h": 43200,
    "1d": 86400, "3d": 259200, "1w": 604800,
}


def _timeframe_seconds(ex, timeframe: str) -> int:
    """Bar duration in seconds, preferring ccxt's own parser."""
    try:
        return int(ex.parse_timeframe(timeframe))
    except Exception:  # noqa: BLE001 - fall back to the static table
        return _CCXT_TIMEFRAME_SECONDS.get(str(timeframe).lower(), 86400)


def _fetch_ohlcv_paged(ex, symbol: str, timeframe: str, limit: int) -> list[list]:
    """Fetch up to ``limit`` candles, paging backwards from a computed ``since``.

    Exchanges cap one ``fetch_ohlcv`` call well below ``limit`` (Kraken returns
    720), and a call with no ``since`` returns only the MOST RECENT page. Asking
    for 2500 hourly bars therefore yielded 721 -- just 30 days, which sits
    entirely inside the 6-month global lockbox, so every intraday crypto
    strategy failed evaluation with "0 pre-lockbox bars". Paging from an
    explicit ``since`` is what actually reaches back the requested window.
    """
    duration_ms = _timeframe_seconds(ex, timeframe) * 1000
    now_ms = int(pd.Timestamp.utcnow().timestamp() * 1000)
    cursor = now_ms - limit * duration_ms
    rows: list[list] = []
    # Bounded so a stalled/looping exchange can never spin forever; one page is
    # worth at least a few hundred candles on every venue we use.
    for _ in range(_CCXT_MAX_PAGES):
        if len(rows) >= limit or cursor >= now_ms:
            break
        batch = ex.fetch_ohlcv(symbol, timeframe=timeframe, since=int(cursor), limit=limit - len(rows))
        if not batch:
            break
        if rows:
            last_ts = rows[-1][0]
            batch = [row for row in batch if row[0] > last_ts]
            if not batch:
                break
        rows.extend(batch)
        next_cursor = rows[-1][0] + duration_ms
        if next_cursor <= cursor:  # no forward progress; stop rather than loop
            break
        cursor = next_cursor
        time.sleep(max(0.0, float(getattr(ex, "rateLimit", 200)) / 1000.0))
    return rows[:limit]


def _requested_window_days(period: str | None, start: str | None, end: str | None) -> int:
    """Calendar days of history the caller asked for, however they expressed it."""
    if start:
        try:
            end_ts = pd.Timestamp(end) if end else pd.Timestamp.today()
            return max(1, int((end_ts - pd.Timestamp(start)).days))
        except (TypeError, ValueError):
            pass
    match = _PERIOD_DAYS_RE.fullmatch(str(period or "").lower().strip())
    if match:
        return int(match.group(1)) * _DAYS_PER_PERIOD_UNIT[match.group(2)]
    return 365 * 7


def crypto_bar_limit(
    period: str | None = None,
    start: str | None = None,
    end: str | None = None,
    timeframe: str = "1d",
) -> int:
    """Candles needed to cover the requested window at this bar size.

    A flat bar count is wrong for crypto because the same number spans wildly
    different windows per timeframe: the previous flat 2500 was ~7 years of daily
    bars but only 104 days of hourly ones -- shorter than the 6-month lockbox, so
    every intraday crypto strategy evaluated to zero pre-lockbox bars.
    """
    seconds = _CCXT_TIMEFRAME_SECONDS.get(str(timeframe).lower(), 86400)
    bars_per_day = 86400 / seconds  # crypto trades every calendar day
    wanted = math.ceil(_requested_window_days(period, start, end) * bars_per_day)
    return int(max(_CCXT_MIN_BARS, min(wanted, _CCXT_MAX_BARS)))


def _pre_lockbox_shortfall(bars: int, timeframe: str) -> int:
    """Bars still missing before evaluation's pre-lockbox minimum can be met.

    Zero when the history is long enough. Warning on coverage alone was noisy --
    a venue can fall short of the request and still leave plenty of usable
    pre-lockbox history -- so this reports the condition that actually rejects an
    asset. Imported lazily to keep ``data`` free of research-layer imports.
    """
    if bars <= 0:
        return 0
    try:
        from builder_agent import MIN_PRE_LOCKBOX_BARS, global_lockbox_days
    except Exception:  # noqa: BLE001 - never let a warning break data loading
        return 0
    seconds = _CCXT_TIMEFRAME_SECONDS.get(str(timeframe).lower(), 86400)
    lockbox_bars = global_lockbox_days() * (86400 / seconds)
    return max(0, int(math.ceil(lockbox_bars + MIN_PRE_LOCKBOX_BARS - bars)))


def get_crypto_ohlcv(
    symbol: str = "BTC/USDT",
    # Kraken, not Binance: Binance geo-blocks many locations with HTTP 451
    # ("restricted location"), which failed every crypto asset every cycle.
    exchange: str = "kraken",
    timeframe: str = "1d",
    limit: int = 1000,
    use_cache: bool = True,
    offline: bool = False,
) -> pd.DataFrame:
    """Load public crypto OHLCV data through ccxt, with the same cache behavior."""
    market_cache = _cache_path("crypto_ccxt", exchange, symbol, timeframe, limit)
    synthetic_cache = _cache_path("crypto_synth", exchange, symbol, timeframe, limit)
    if use_cache and market_cache.exists():
        return _tag_source(
            _clean_ohlcv(pd.read_csv(market_cache, index_col=0, parse_dates=True)),
            "ccxt",
        )
    if offline and use_cache and synthetic_cache.exists():
        return _tag_source(
            _clean_ohlcv(pd.read_csv(synthetic_cache, index_col=0, parse_dates=True)),
            "synthetic",
        )

    df = pd.DataFrame(columns=COLUMNS)
    if not offline:
        try:
            import ccxt
        except Exception as exc:  # noqa: BLE001
            print(f"[data] ccxt unavailable for {symbol}: {exc!r}")
        else:
            # Try venues until one covers the request. Kraken (the default) is
            # kept first because it is reliably reachable, but it caps at ~720
            # candles and ignores `since`, so a deep request has to move on.
            candidates = [exchange] + [e for e in _CCXT_FALLBACK_EXCHANGES if e != exchange]
            best = pd.DataFrame(columns=COLUMNS)
            for venue in candidates:
                try:
                    ex = getattr(ccxt, venue)()
                    rows = _fetch_ohlcv_paged(ex, symbol, timeframe, limit)
                except Exception as exc:  # noqa: BLE001 - try the next venue
                    print(f"[data] ccxt {venue} failed for {symbol}: {exc!r}")
                    continue
                if not rows:
                    continue
                frame = pd.DataFrame(rows, columns=["Date", "Open", "High", "Low", "Close", "Volume"])
                frame["Date"] = pd.to_datetime(frame["Date"], unit="ms")
                frame = _clean_ohlcv(frame.set_index("Date"))
                if len(frame) > len(best):
                    best = frame
                if len(best) >= limit * _CCXT_COVERAGE_TARGET:
                    break
            df = best
            shortfall = _pre_lockbox_shortfall(len(df), timeframe)
            if shortfall:
                print(
                    f"[data] {symbol} {timeframe}: only {len(df)} bars available from any "
                    f"venue; {shortfall} short of the pre-lockbox minimum, so evaluation "
                    "will reject this asset"
                )

    if df.empty:
        if not offline:
            raise RuntimeError(
                f"No real ccxt data available for {symbol}; refusing to backtest synthetic data "
                "unless --offline is set."
            )
        if use_cache and synthetic_cache.exists():
            return _tag_source(
                _clean_ohlcv(pd.read_csv(synthetic_cache, index_col=0, parse_dates=True)),
                "synthetic",
            )
        end_ts = pd.Timestamp.today().normalize()
        start_ts = end_ts - pd.DateOffset(days=max(limit, 252))
        print(f"[data] Using synthetic OHLCV for {symbol}.")
        df = _synthetic_ohlcv(symbol, start_ts, end_ts, interval=timeframe)
        if use_cache:
            _atomic_to_csv(df, synthetic_cache)
        return _tag_source(df, "synthetic")

    if use_cache:
        _atomic_to_csv(df, market_cache)
    return _tag_source(df, "ccxt")


def get_market_data(
    symbol: str,
    period: str = "7y",
    interval: str = "1d",
    start: str | None = None,
    end: str | None = None,
    offline: bool = False,
) -> tuple[pd.DataFrame, MarketSymbol]:
    """Load OHLCV for stocks, ETFs, futures, forex, or crypto and return routing metadata."""
    market = classify_symbol(symbol)
    if market.data_provider == "ccxt":
        # ccxt uses timeframe/limit rather than yfinance's period/date API, so
        # translate the caller's window into a bar count at this timeframe
        # instead of dropping it (a flat count silently ignored `period`).
        limit = crypto_bar_limit(period=period, start=start, end=end, timeframe=interval)
        df = get_crypto_ohlcv(
            market.symbol,
            exchange=market.exchange or "kraken",
            timeframe=interval,
            limit=limit,
            offline=offline,
        )
        return df, replace(market, data_provider=str(df.attrs.get("data_provider", market.data_provider)))

    df = get_ohlcv(
        market.symbol,
        period=period,
        interval=interval,
        start=start,
        end=end,
        offline=offline,
    )
    return df, replace(market, data_provider=str(df.attrs.get("data_provider", market.data_provider)))


def get_sp500_benchmark(
    index: pd.Index,
    *,
    offline: bool = False,
) -> pd.DataFrame:
    """Load ``^GSPC`` across the exact calendar span of a strategy dataset.

    yfinance treats ``end`` as exclusive, so one day is added to include the
    strategy's final session. Callers still slice this frame to each IS/OOS/
    holdout window before calculating the baseline return.
    """
    dates = pd.DatetimeIndex(pd.to_datetime(index)).dropna()
    if dates.empty:
        raise ValueError("Cannot load an S&P 500 benchmark for an empty index")
    start_ts = dates.min().tz_localize(None) if dates.min().tzinfo else dates.min()
    end_ts = dates.max().tz_localize(None) if dates.max().tzinfo else dates.max()
    benchmark = get_ohlcv(
        "^GSPC",
        interval="1d",
        start=str(start_ts.normalize().date()),
        end=str((end_ts.normalize() + pd.Timedelta(1, unit="D")).date()),
        offline=offline,
    )
    if benchmark.empty or len(benchmark) < 2:
        raise RuntimeError("S&P 500 benchmark returned fewer than two observations")
    return benchmark
