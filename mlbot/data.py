"""
data/loader.py
==============
Cached OHLCV loading + the trading universe definition.

Two public loading APIs live here:

  * load_ohlcv(symbol, start, end, ...)        -- used by the original ML bot
    (bot.py / benchmark.py / universe.py). CSV cache under .data_cache/.
  * get_ohlcv(symbol, period, interval)        -- the brief's research-system
    API. Parquet cache under data/cache/.
    get_crypto(symbol, ...)                       Crypto via ccxt, same cache.

Both share one network/offline policy: try yfinance/ccxt, fall back to a cached
file, and -- if neither is available -- a reproducible synthetic regime series
so the pipeline, sandbox, and tests always run with no network.

This module is also the *code* source of truth for the trading universe and the
futures contract economics (mirrors config.yaml; see UNIVERSE / CONTRACT_SPECS).
"""
from __future__ import annotations

import os
import hashlib
import re

import numpy as np
import pandas as pd

_PKG_DIR = os.path.dirname(os.path.abspath(__file__))    # mlbot/
_ROOT = os.path.dirname(_PKG_DIR)
CACHE_DIR = os.path.join(_ROOT, ".data_cache")           # legacy CSV cache (shared)
PARQUET_CACHE = os.path.join(_PKG_DIR, "cache")          # mlbot/cache/
CONFIG_PATH = os.path.join(_PKG_DIR, "config.yaml")      # mlbot/config.yaml
COLUMNS = ["Open", "High", "Low", "Close", "Volume"]


# --------------------------------------------------------------------------- #
# Trading universe (mirror of config.yaml `universe`)                          #
# --------------------------------------------------------------------------- #
_ETFS = ["SPY", "QQQ", "IWM", "TLT", "AGG", "GLD", "USO", "EEM",
         "XLF", "XLK", "XLE", "XLV"]

# 50 fixed, pre-run liquid large-caps, 5 per GICS sector.
_STOCKS_BY_SECTOR = {
    "information_technology": ["AAPL", "MSFT", "NVDA", "AVGO", "ORCL"],
    "health_care":            ["UNH", "JNJ", "LLY", "ABBV", "MRK"],
    "financials":             ["JPM", "BAC", "WFC", "GS", "MS"],
    "consumer_discretionary": ["AMZN", "TSLA", "HD", "MCD", "NKE"],
    "communication_services": ["GOOGL", "META", "NFLX", "DIS", "TMUS"],
    "consumer_staples":       ["PG", "KO", "PEP", "COST", "WMT"],
    "energy":                 ["XOM", "CVX", "COP", "SLB", "EOG"],
    "industrials":            ["CAT", "HON", "UNP", "BA", "GE"],
    "utilities":              ["NEE", "DUK", "SO", "D", "AEP"],
    "materials":              ["LIN", "SHW", "FCX", "NEM", "APD"],
}
_STOCKS = [s for syms in _STOCKS_BY_SECTOR.values() for s in syms]

# yfinance `-USD` symbols (3+ yr history); ccxt is the intended live source.
_CRYPTO = ["BTC-USD", "ETH-USD", "SOL-USD", "XRP-USD",
           "ADA-USD", "DOGE-USD", "LTC-USD", "BCH-USD"]

# yfinance continuous-contract futures symbols.
_FUTURES = ["ES=F", "NQ=F", "GC=F", "CL=F", "NG=F",
            "ZN=F", "ZB=F", "6E=F", "ZC=F", "SI=F"]

UNIVERSE: dict[str, list[str]] = {
    "etfs": _ETFS,
    "stocks": _STOCKS,
    "crypto": _CRYPTO,
    "futures": _FUTURES,
}

# --------------------------------------------------------------------------- #
# Futures contract economics (mirror of config.yaml `contract_specs`)          #
# --------------------------------------------------------------------------- #
CONTRACT_SPECS: dict[str, dict[str, float]] = {
    "ES=F": {"point_value": 50,     "tick_size": 0.25,     "margin": 13200},
    "NQ=F": {"point_value": 20,     "tick_size": 0.25,     "margin": 17600},
    "GC=F": {"point_value": 100,    "tick_size": 0.10,     "margin": 11000},
    "CL=F": {"point_value": 1000,   "tick_size": 0.01,     "margin": 6000},
    "NG=F": {"point_value": 10000,  "tick_size": 0.001,    "margin": 3500},
    "ZN=F": {"point_value": 1000,   "tick_size": 0.015625, "margin": 2000},
    "ZB=F": {"point_value": 1000,   "tick_size": 0.03125,  "margin": 4500},
    "6E=F": {"point_value": 125000, "tick_size": 0.00005,  "margin": 2700},
    "ZC=F": {"point_value": 50,     "tick_size": 0.25,     "margin": 2200},
    "SI=F": {"point_value": 5000,   "tick_size": 0.005,    "margin": 11000},
}


# --------------------------------------------------------------------------- #
# Optional config.yaml override                                               #
# --------------------------------------------------------------------------- #
def load_config() -> dict:
    """
    Return the parsed config.yaml (universe/contract_specs/sources/...).

    Prefers config.yaml when PyYAML is installed and the file parses; otherwise
    falls back to the module constants so the pipeline runs with no extra dep.
    Always guarantees `universe` and `contract_specs` keys are present.
    """
    fallback = {"universe": UNIVERSE, "contract_specs": CONTRACT_SPECS}
    try:
        import yaml  # PyYAML, optional
    except ImportError:
        return fallback
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as fh:
            cfg = yaml.safe_load(fh) or {}
    except (OSError, yaml.YAMLError) as exc:  # noqa: BLE001
        print(f"[data] config.yaml not used ({exc!r}); using built-in universe.")
        return fallback

    uni = cfg.get("universe", {})
    stocks = uni.get("stocks", _STOCKS)
    if isinstance(stocks, dict):  # grouped by sector in the YAML -> flatten
        stocks = [s for syms in stocks.values() for s in syms]
    cfg["universe"] = {
        "etfs": uni.get("etfs", _ETFS),
        "stocks": stocks,
        "crypto": uni.get("crypto", _CRYPTO),
        "futures": uni.get("futures", _FUTURES),
    }
    cfg.setdefault("contract_specs", CONTRACT_SPECS)
    return cfg


# --------------------------------------------------------------------------- #
# Universe / asset-class helpers                                              #
# --------------------------------------------------------------------------- #
def is_futures(symbol: str) -> bool:
    """yfinance continuous futures are suffixed with '=F'."""
    return symbol.upper().endswith("=F")


def is_crypto(symbol: str) -> bool:
    return symbol.upper().endswith("-USD") or "/" in symbol


def asset_class(symbol: str) -> str:
    """One of: 'futures', 'crypto', 'etf', 'stock'."""
    if is_futures(symbol):
        return "futures"
    if is_crypto(symbol):
        return "crypto"
    if symbol.upper() in {s.upper() for s in _ETFS}:
        return "etf"
    return "stock"


def get_contract_spec(symbol: str) -> dict[str, float] | None:
    """Futures contract economics for `symbol`, or None if not a known future."""
    return CONTRACT_SPECS.get(symbol.upper())


def stock_symbols() -> list[str]:
    return list(_STOCKS)


def all_symbols() -> list[str]:
    """Flat list across every asset class."""
    return _ETFS + _STOCKS + _CRYPTO + _FUTURES


# --------------------------------------------------------------------------- #
# Cache + synthetic fallback (shared by both loaders)                          #
# --------------------------------------------------------------------------- #
def _slug(text: str) -> str:
    """Make a string safe for a filename on every OS (Windows forbids \\ / : * ? \" < > |)."""
    return re.sub(r"[^A-Za-z0-9._-]", "_", text)


def _cache_path(symbol: str, key: str) -> str:
    os.makedirs(CACHE_DIR, exist_ok=True)
    return os.path.join(CACHE_DIR, f"{_slug(symbol)}_{_slug(key)}.csv")


def _parquet_path(symbol: str, key: str) -> str:
    os.makedirs(PARQUET_CACHE, exist_ok=True)
    return os.path.join(PARQUET_CACHE, f"{_slug(symbol)}_{_slug(key)}.parquet")


def _read_cache(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        if path.endswith(".parquet"):
            df = pd.read_parquet(path)
        else:
            df = pd.read_csv(path, index_col=0, parse_dates=True)
        return df[COLUMNS]
    except Exception:  # noqa: BLE001 - corrupt/unreadable cache -> refetch
        return None


def _write_cache(df: pd.DataFrame, path: str) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        if path.endswith(".parquet"):
            df.to_parquet(tmp)             # needs pyarrow/fastparquet
        else:
            df.to_csv(tmp)
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 - missing parquet engine -> CSV sidecar
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except OSError:
            pass
        if path.endswith(".parquet"):
            csv_path = path[:-8] + ".csv"
            csv_tmp = f"{csv_path}.{os.getpid()}.tmp"
            try:
                df.to_csv(csv_tmp)
                os.replace(csv_tmp, csv_path)
            finally:
                try:
                    if os.path.exists(csv_tmp):
                        os.remove(csv_tmp)
                except OSError:
                    pass
        else:
            print(f"[data] cache write skipped ({exc!r})")


def _synthetic(symbol: str, n: int = 2520, seed: int | None = None,
               start: str | None = None, end: str | None = None) -> pd.DataFrame:
    """Reproducible regime-switching geometric Brownian motion with OHLCV."""
    if seed is None:
        seed = int.from_bytes(hashlib.sha256(symbol.encode("utf-8")).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    if start and end:
        idx = pd.bdate_range(start=start, end=end)
    else:
        idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    n = len(idx)
    mu = np.empty(n)
    sig = np.empty(n)
    regime_len = 120
    drifts = [0.0006, -0.0004, 0.0001]
    vols = [0.009, 0.018, 0.012]
    for i in range(n):
        r = (i // regime_len) % 3
        mu[i], sig[i] = drifts[r], vols[r]
    rets = rng.normal(mu, sig)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n)
    open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.002, n - 1))
    intrabar = np.abs(rng.normal(0.0, sig, n)) * close
    high = np.maximum(open_, close) + intrabar
    low = np.minimum(open_, close) - intrabar
    volume = rng.integers(5_000_000, 50_000_000, n).astype(float)
    df = pd.DataFrame(
        {"Open": open_, "High": high, "Low": low, "Close": close, "Volume": volume},
        index=idx,
    )
    df.index.name = "Date"
    return df


# --------------------------------------------------------------------------- #
# Legacy CSV API (used by the original ML bot)                                 #
# --------------------------------------------------------------------------- #
def load_ohlcv(symbol: str = "SPY", start: str = "2015-01-01",
               end: str = "2026-06-01", use_cache: bool = True,
               period: str | None = None, interval: str = "1d") -> pd.DataFrame:
    """
    Load daily OHLCV for any yfinance symbol -- equities, ETFs, crypto (`-USD`)
    or futures (`=F`). CSV cache under .data_cache/. Futures default to a rolling
    `period="10y"` fetch; pass `period` to override for any symbol.
    """
    if period is None and is_futures(symbol):
        period = "10y"

    key = f"period-{period}" if period else f"{start}_{end}"
    path = _cache_path(symbol, key)
    if use_cache:
        cached = _read_cache(path)
        if cached is not None:
            return cached

    df = _download_yf(symbol, start=start, end=end, period=period, interval=interval)
    if df is None or len(df) == 0:
        print(f"[data] No live/cached data for {symbol} -> synthetic regime series.")
        df = _synthetic(symbol, n=2520, start=None if period else start,
                        end=None if period else end)
    if use_cache:
        _write_cache(df, path)
    return df


def _download_yf(symbol: str, start=None, end=None,
                 period=None, interval="1d") -> pd.DataFrame | None:
    try:
        import yfinance as yf
        if period:
            raw = yf.download(symbol, period=period, interval=interval,
                              progress=False, auto_adjust=True)
        else:
            raw = yf.download(symbol, start=start, end=end, interval=interval,
                              progress=False, auto_adjust=True)
        if raw is not None and len(raw) > 0:
            if isinstance(raw.columns, pd.MultiIndex):
                raw.columns = raw.columns.droplevel(1)
            return raw[COLUMNS].dropna()
    except Exception as exc:  # noqa: BLE001
        print(f"[data] yfinance download failed for {symbol} ({exc!r}); using fallback.")
    return None


# --------------------------------------------------------------------------- #
# Brief's research-system API (parquet cache)                                  #
# --------------------------------------------------------------------------- #
def get_ohlcv(symbol: str, period: str = "10y", interval: str = "1d",
              use_cache: bool = True) -> pd.DataFrame:
    """
    Cached OHLCV (yfinance) -> clean DataFrame indexed by date with columns
    Open/High/Low/Close/Volume. Parquet cache under data/cache/. Offline-safe
    via a synthetic fallback so the sandbox/backtester never hit the network
    inside a loop.
    """
    key = f"{period}_{interval}"
    path = _parquet_path(symbol, key)
    if use_cache:
        cached = _read_cache(path)
        if cached is not None:
            return cached

    df = _download_yf(symbol, period=period, interval=interval)
    if df is None or len(df) == 0:
        print(f"[data] get_ohlcv: synthetic fallback for {symbol}.")
        df = _synthetic(symbol)
    df = df[COLUMNS].dropna()
    if use_cache:
        _write_cache(df, path)
    return df


def get_crypto(symbol: str = "BTC/USDT", timeframe: str = "1d",
               limit: int = 1500, exchange: str = "binance",
               use_cache: bool = True) -> pd.DataFrame:
    """
    Free crypto OHLCV via ccxt -> clean DataFrame (Open/High/Low/Close/Volume),
    parquet cached. Falls back to the synthetic series offline / when ccxt is
    unavailable, so it is safe to call anywhere.
    """
    key = f"ccxt-{exchange}-{timeframe}-{limit}"
    path = _parquet_path(symbol, key)
    if use_cache:
        cached = _read_cache(path)
        if cached is not None:
            return cached

    df = None
    try:
        import ccxt
        ex = getattr(ccxt, exchange)()
        raw = ex.fetch_ohlcv(symbol, timeframe=timeframe, limit=limit)
        if raw:
            df = pd.DataFrame(raw, columns=["ts", "Open", "High", "Low", "Close", "Volume"])
            df["Date"] = pd.to_datetime(df["ts"], unit="ms")
            df = df.set_index("Date")[COLUMNS]
    except Exception as exc:  # noqa: BLE001
        print(f"[data] ccxt fetch failed for {symbol} ({exc!r}); synthetic fallback.")

    if df is None or len(df) == 0:
        df = _synthetic(symbol, n=limit)
    if use_cache:
        _write_cache(df, path)
    return df
