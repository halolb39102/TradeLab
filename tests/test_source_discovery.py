"""Online source discovery: model proposes, safety + live-probe gate, persist."""
from __future__ import annotations

import json

import source_discovery
import source_scanner


def _redirect_pool(monkeypatch, tmp_path):
    """Point the durable discovered-source pool at a temp file and reset blocks.

    ``save_discovered_sources``/``load_discovered_sources`` bind the on-disk path
    as a default argument, so redirecting the module constant alone would not move
    the real write. Patch the functions to a temp file instead; ``all_sources``
    looks the names up at call time, so it transparently sees the temp pool.
    """
    path = tmp_path / "discovered_sources.json"
    real_save = source_scanner.save_discovered_sources
    real_load = source_scanner.load_discovered_sources
    monkeypatch.setattr(
        source_scanner, "save_discovered_sources", lambda urls: real_save(urls, path)
    )
    monkeypatch.setattr(
        source_scanner, "load_discovered_sources", lambda *a, **k: real_load(path)
    )
    monkeypatch.setattr(source_scanner, "_BLOCKED_URLS", set())
    monkeypatch.setattr(source_scanner, "load_blocklist", lambda *a, **k: set())
    return path


def test_discover_keeps_safe_live_sources_and_persists(monkeypatch, tmp_path):
    path = _redirect_pool(monkeypatch, tmp_path)
    response = json.dumps([
        {"url": "https://newquant.example.com/blog", "why": "quant blog"},
        {"url": "https://another.example.com/research", "why": "research"},
    ])

    monkeypatch.setattr(source_scanner, "is_safe_source_url", lambda _url: True)
    monkeypatch.setattr(
        source_discovery,
        "_is_live_source",
        lambda url, fetch: True,
    )

    added = source_discovery.discover_sources(transport=lambda *_a, **_k: response)

    assert added == [
        "https://newquant.example.com/blog",
        "https://another.example.com/research",
    ]
    assert json.loads(path.read_text()) == added
    # The newly discovered sources now show up in the live scan pool.
    assert "https://newquant.example.com/blog" in source_scanner.all_sources()


def test_discover_rejects_unsafe_and_dead_candidates(monkeypatch, tmp_path):
    _redirect_pool(monkeypatch, tmp_path)
    response = json.dumps([
        "http://127.0.0.1/blog",            # unsafe (SSRF)
        "https://empty.example.com/blog",   # safe but dead/empty
        "https://good.example.com/blog",    # safe and live
    ])

    monkeypatch.setattr(
        source_scanner,
        "is_safe_source_url",
        lambda url: "127.0.0.1" not in url,
    )
    monkeypatch.setattr(
        source_discovery,
        "_is_live_source",
        lambda url, fetch: "good." in url,
    )

    added = source_discovery.discover_sources(transport=lambda *_a, **_k: response)

    assert added == ["https://good.example.com/blog"]


def test_discover_skips_already_known_sources(monkeypatch, tmp_path):
    _redirect_pool(monkeypatch, tmp_path)
    known = source_scanner.DEFAULT_SOURCES[0]
    response = json.dumps([known, "https://brandnew.example.com/blog"])

    monkeypatch.setattr(source_scanner, "is_safe_source_url", lambda _url: True)
    monkeypatch.setattr(source_discovery, "_is_live_source", lambda url, fetch: True)

    added = source_discovery.discover_sources(transport=lambda *_a, **_k: response)

    assert added == ["https://brandnew.example.com/blog"]


def test_discover_returns_empty_on_model_failure(monkeypatch, tmp_path):
    _redirect_pool(monkeypatch, tmp_path)

    def boom(*_a, **_k):
        raise RuntimeError("daily request budget exhausted")

    added = source_discovery.discover_sources(transport=boom)
    assert added == []


def test_top_up_discovers_when_pool_below_target(monkeypatch, tmp_path):
    path = _redirect_pool(monkeypatch, tmp_path)
    response = json.dumps([
        {"url": "https://fresh1.example.com/blog"},
        {"url": "https://fresh2.example.com/research"},
    ])
    monkeypatch.setattr(source_scanner, "is_safe_source_url", lambda _url: True)
    monkeypatch.setattr(source_discovery, "_is_live_source", lambda url, fetch: True)

    added = source_discovery.top_up_discovered_sources(
        target=10, transport=lambda *_a, **_k: response,
    )

    assert added == ["https://fresh1.example.com/blog", "https://fresh2.example.com/research"]
    assert json.loads(path.read_text()) == added


def test_top_up_is_noop_when_pool_at_or_above_floor(monkeypatch, tmp_path):
    _redirect_pool(monkeypatch, tmp_path)
    source_scanner.save_discovered_sources(
        [f"https://known{n}.example.com/blog" for n in range(5)]
    )
    called = {"transport": False}

    def _transport(*_a, **_k):
        called["transport"] = True
        return "[]"

    # Pool (5) is at/above the refill floor (5): discovery must not run, so the
    # workflow's research quota stays available for proposing strategies.
    added = source_discovery.top_up_discovered_sources(
        floor=5, target=10, transport=_transport,
    )

    assert added == []
    assert called["transport"] is False  # never queried the model


def test_live_probe_requires_nontrivial_html():
    assert source_discovery._is_live_source(
        "https://x.example.com", lambda url: (url, "<html>" + "a" * 2000 + "</html>")
    )
    assert not source_discovery._is_live_source(
        "https://x.example.com", lambda url: (url, "<html></html>")
    )
    assert not source_discovery._is_live_source(
        "https://x.example.com", lambda url: (url, None)
    )
