"""Regression tests for the two data-window defects that killed cached strategies
before a single builder call was spent:

1. The lookback was sized only for the OOS trade-count gate, ignoring the global
   lockbox that evaluation carves off first -- a 3-day-hold spec requested 300
   calendar days and died on "AAPL needs at least 250 pre-lockbox bars; got 81".
2. ``get_crypto_ohlcv`` never paged, so it returned only the exchange's most
   recent page (721 candles). At 1h that is 30 days, entirely inside the 6-month
   lockbox -- "BTC/USDT needs at least 250 pre-lockbox bars; got 0".
"""
from __future__ import annotations

import pandas as pd
import pytest

import builder_agent
import data
from builder_agent import (
    MIN_PRE_LOCKBOX_BARS,
    global_lockbox_days,
    lookback_days_for_holding,
    min_history_days,
    split_global_lockbox,
)

# Trading bars per calendar day, used to turn a requested calendar window into the
# bar count evaluation will actually see.
_BARS_PER_CALENDAR_DAY = 252 / 365


@pytest.mark.parametrize("holding_days", [0.5, 1.0, 3.0, 5.0, 10.0, 30.0])
def test_lookback_leaves_enough_pre_lockbox_bars(holding_days, monkeypatch):
    """Every holding period must survive the lockbox split with >= 250 bars left.

    3.0 is the exact case that failed in production (300d -> 81 bars).
    """
    monkeypatch.delenv("GLOBAL_LOCKBOX_START", raising=False)
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "6")
    days = lookback_days_for_holding(holding_days)
    total_bars = days * _BARS_PER_CALENDAR_DAY
    lockbox_bars = global_lockbox_days() * _BARS_PER_CALENDAR_DAY
    assert total_bars - lockbox_bars >= MIN_PRE_LOCKBOX_BARS


def test_lookback_adds_lockbox_on_top_of_trade_target(monkeypatch):
    """A long holding period is sized by its trade target PLUS the lockbox, so the
    lockbox is never spent out of the window the OOS split needs."""
    monkeypatch.delenv("GLOBAL_LOCKBOX_START", raising=False)
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "6")
    holding = 30.0
    trade_target = holding * builder_agent.MIN_TRADES_TARGET / builder_agent.OOS_FRAC
    assert lookback_days_for_holding(holding) >= trade_target + global_lockbox_days()


def test_lookback_floor_tracks_a_larger_configured_lockbox(monkeypatch):
    """Widening GLOBAL_LOCKBOX_MONTHS must widen the requested history too."""
    monkeypatch.delenv("GLOBAL_LOCKBOX_START", raising=False)
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "6")
    six = min_history_days()
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "12")
    assert min_history_days() > six


def test_split_global_lockbox_on_a_real_sized_window(monkeypatch):
    """End to end: the window the sizer asks for really does clear the split."""
    monkeypatch.delenv("GLOBAL_LOCKBOX_START", raising=False)
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "6")
    days = lookback_days_for_holding(3.0)
    end = pd.Timestamp("2026-07-25")
    index = pd.bdate_range(end=end, start=end - pd.Timedelta(int(days), unit="D"))
    frame = pd.DataFrame(
        {"Open": 1.0, "High": 1.0, "Low": 1.0, "Close": 1.0, "Volume": 1.0},
        index=index,
    )
    research, lockbox, _ = split_global_lockbox(frame)
    assert len(research) >= MIN_PRE_LOCKBOX_BARS
    assert len(lockbox) >= 2


class _PagingExchange:
    """ccxt stub that caps each call at `page` candles and honours `since`."""

    rateLimit = 0

    def __init__(self, page: int = 720, available: int = 5000, step_ms: int = 3_600_000):
        self.page = page
        self.step_ms = step_ms
        now = int(pd.Timestamp.utcnow().timestamp() * 1000)
        self.candles = [
            [now - (available - i) * step_ms, 1.0, 2.0, 0.5, 1.5, 10.0]
            for i in range(available)
        ]
        self.calls = 0

    def parse_timeframe(self, timeframe: str) -> int:
        return self.step_ms // 1000

    def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None):
        self.calls += 1
        rows = self.candles if since is None else [c for c in self.candles if c[0] >= since]
        return rows[: min(self.page, limit or self.page)]


def test_paged_fetch_exceeds_one_exchange_page():
    """The production symptom: one page of 1h candles is 30 days, far too few."""
    ex = _PagingExchange()
    rows = data._fetch_ohlcv_paged(ex, "BTC/USDT", "1h", 2500)
    # Within one bar of the request (the `since` boundary can land mid-bar); the
    # point is that it is many pages deep, not exactly `limit`.
    assert len(rows) >= 2499
    assert len(rows) > ex.page
    assert ex.calls > 1
    timestamps = [row[0] for row in rows]
    assert timestamps == sorted(timestamps)
    assert len(set(timestamps)) == len(timestamps)  # no duplicate bars across pages
    span_days = (rows[-1][0] - rows[0][0]) / 86_400_000
    assert span_days > 100  # many pages deep, not one 30-day page


def test_crypto_bar_limit_scales_with_timeframe():
    """A flat bar count was the second half of the crypto bug: 2500 bars is ~7
    years daily but only 104 days hourly -- shorter than the 6-month lockbox."""
    daily = data.crypto_bar_limit(period="2y", timeframe="1d")
    hourly = data.crypto_bar_limit(period="2y", timeframe="1h")
    assert hourly > daily * 20
    # An hourly request must reach well past the lockbox plus the bar minimum.
    lockbox_bars = global_lockbox_days() * 24
    assert hourly >= lockbox_bars + MIN_PRE_LOCKBOX_BARS


def test_crypto_bar_limit_is_bounded():
    """Pagination cost stays bounded even for an absurd window."""
    assert data.crypto_bar_limit(period="20y", timeframe="1m") == data._CCXT_MAX_BARS
    assert data.crypto_bar_limit(period="1d", timeframe="1d") == data._CCXT_MIN_BARS


def test_crypto_bar_limit_honours_an_explicit_start():
    """`start=` is what the orchestrator actually passes once a spec is sized."""
    wide = data.crypto_bar_limit(start="2024-01-01", end="2026-01-01", timeframe="1d")
    narrow = data.crypto_bar_limit(start="2025-06-01", end="2026-01-01", timeframe="1d")
    assert wide > narrow


def test_paged_fetch_stops_when_the_exchange_runs_out():
    """A short-listed symbol returns what exists instead of spinning."""
    ex = _PagingExchange(available=900)
    rows = data._fetch_ohlcv_paged(ex, "NEW/USDT", "1h", 2500)
    assert 0 < len(rows) <= 900
    assert ex.calls <= data._CCXT_MAX_PAGES


def test_paged_fetch_is_bounded_when_the_exchange_never_advances():
    """A venue that keeps replaying the same page must not loop forever."""

    class _Stuck(_PagingExchange):
        def fetch_ohlcv(self, symbol, timeframe="1h", since=None, limit=None):
            self.calls += 1
            return self.candles[:10]

    ex = _Stuck()
    rows = data._fetch_ohlcv_paged(ex, "BTC/USDT", "1h", 2500)
    assert ex.calls <= data._CCXT_MAX_PAGES
    assert len(rows) == 10


def test_shortfall_warning_only_fires_when_evaluation_would_reject(monkeypatch):
    """Coverage alone was too noisy: a venue can fall short of the request and
    still leave ample pre-lockbox history."""
    monkeypatch.delenv("GLOBAL_LOCKBOX_START", raising=False)
    monkeypatch.setenv("GLOBAL_LOCKBOX_MONTHS", "6")
    lockbox_hours = global_lockbox_days() * 24
    # Plenty of usable history despite being under the requested count.
    assert data._pre_lockbox_shortfall(lockbox_hours + 5000, "1h") == 0
    # Genuinely too short -- this is the production BTC/USDT 1h case (721 bars).
    assert data._pre_lockbox_shortfall(721, "1h") > 0
    # A daily history of the same length is fine.
    assert data._pre_lockbox_shortfall(721, "1d") == 0
