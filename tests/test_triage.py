"""Proxy triage: reject only unambiguously untradeable specs, fail open otherwise."""
import pandas as pd

import triage
from tests._strategies import synthetic_ohlcv


def _job(n=1500, seed=0):
    return {"df": synthetic_ohlcv(n=n)}


def test_active_template_passes_triage():
    # A crossover on real-ish price action generates plenty of IS trades.
    spec = {"name": "MA", "template": "ma_crossover", "params": {}}
    verdict = triage.proxy_is_tradeable(spec, [_job()])
    assert verdict["tradeable"] is True
    assert verdict["max_trades"] >= triage._MIN_PROXY_TRADES


def test_spec_without_known_template_fails_open():
    # Codegen-only ideas whose template isn't one of the five must never be
    # dropped by triage.
    spec = {"name": "freeform", "template": "some_novel_idea"}
    verdict = triage.proxy_is_tradeable(spec, [_job()])
    assert verdict["tradeable"] is True
    assert "no template proxy" in verdict["reason"]


def test_no_probe_data_fails_open():
    spec = {"name": "MA", "template": "ma_crossover"}
    verdict = triage.proxy_is_tradeable(spec, [{"df": None}])
    assert verdict["tradeable"] is True


def test_flat_series_is_rejected():
    # A perfectly flat price series can never cross a moving average, so the
    # template proxy produces zero trades on every param set -> rejected.
    flat = pd.DataFrame(
        {
            "Open": 100.0, "High": 100.0, "Low": 100.0,
            "Close": 100.0, "Volume": 1000.0,
        },
        index=pd.date_range("2015-01-01", periods=800, freq="B"),
    )
    spec = {"name": "MA", "template": "ma_crossover", "params": {}}
    verdict = triage.proxy_is_tradeable(spec, [{"df": flat}])
    assert verdict["tradeable"] is False
    assert verdict["max_trades"] == 0
    assert "cannot trade" in verdict["reason"]


def test_triage_toggle(monkeypatch):
    monkeypatch.setenv("PROXY_TRIAGE", "0")
    assert triage.triage_enabled() is False
    monkeypatch.setenv("PROXY_TRIAGE", "1")
    assert triage.triage_enabled() is True
    monkeypatch.delenv("PROXY_TRIAGE", raising=False)
    assert triage.triage_enabled() is True  # on by default
