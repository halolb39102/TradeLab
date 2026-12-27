"""Tavily as the only active web search method (``TAVILY_ONLY``).

Network-free: every session is injected and the key is a dummy, so no test can
spend a billed credit.
"""
from __future__ import annotations

import pytest

import article_search
import orchestrator
import run_loop
import store
import web_discovery
import web_search


@pytest.fixture(autouse=True)
def _tavily_env(monkeypatch, tmp_path):
    monkeypatch.setenv("TAVILY_ONLY", "1")
    monkeypatch.setenv("TAVILY_API_KEY", "tvly-test-dummy")
    monkeypatch.delenv("TAVILY_DAILY_CAP", raising=False)
    monkeypatch.delenv("FRONTIER_BACKGROUND_SUPPLY", raising=False)
    # The billed-call count is persisted in SQLite; give every test its own.
    monkeypatch.setenv("TELEMETRY_DB", str(tmp_path / "usage.db"))
    web_search.reset_breakers()
    yield
    web_search.reset_breakers()


class FakeResponse:
    def __init__(self, payload=None, status_code=200):
        self._payload = payload
        self.status_code = status_code
        self.text = ""

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, response):
        self.response = response
        self.posts: list[tuple[str, dict]] = []

    def post(self, url, **kwargs):
        self.posts.append((url, kwargs))
        return self.response

    def get(self, url, **_kwargs):
        raise AssertionError(f"Tavily-only mode made a GET to {url}")


def _payload():
    return {"results": [
        {"url": "https://blog.example.com/rsi-mean-reversion", "title": "RSI(2) mean reversion",
         "content": "Buy when RSI(2) < 10, exit above the 5-day MA.", "score": 0.83},
        {"url": "ftp://bad.example.com/x", "title": "skip me", "content": ""},
    ]}


def test_tavily_is_the_only_enabled_provider():
    assert web_search.enabled_providers() == ["tavily"]


def test_no_key_means_no_providers_at_all(monkeypatch):
    monkeypatch.delenv("TAVILY_API_KEY")
    assert web_search.enabled_providers() == []


def test_legacy_pool_restored_when_tavily_only_is_off(monkeypatch):
    monkeypatch.setenv("TAVILY_ONLY", "0")
    names = web_search.enabled_providers()
    assert "tavily" not in names and "duckduckgo" in names


def test_legacy_backend_dispatch_is_inactive():
    assert web_search.search("duckduckgo", "momentum", session=FakeSession(None)) == []


def test_search_tavily_parses_results_and_sends_bearer_key():
    session = FakeSession(FakeResponse(_payload()))
    hits = web_search.search("tavily", "mean reversion stocks", session=session, limit=5)
    assert [h.url for h in hits] == ["https://blog.example.com/rsi-mean-reversion"]
    assert hits[0].provider == "tavily" and hits[0].authority == pytest.approx(0.83)
    url, kwargs = session.posts[0]
    assert url == web_search._TAVILY_ENDPOINT
    assert kwargs["headers"]["Authorization"] == "Bearer tvly-test-dummy"
    assert kwargs["json"]["max_results"] == 5


def test_daily_cap_stops_spending(monkeypatch):
    monkeypatch.setenv("TAVILY_DAILY_CAP", "1")
    session = FakeSession(FakeResponse(_payload()))
    assert web_search.search("tavily", "q", session=session)
    assert web_search.search("tavily", "q", session=session) == []
    assert len(session.posts) == 1
    assert web_search.enabled_providers() == []


def test_plan_exhausted_parks_tavily_for_the_day():
    session = FakeSession(FakeResponse({}, status_code=432))
    assert web_search.search("tavily", "q", session=session) == []
    assert not web_search.tavily_available()


def test_run_pass_skips_feeds_and_sitemaps(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("WEB_DISCOVERY", "1")
    monkeypatch.setattr(web_discovery, "maintain", lambda *_a, **_k: None)
    monkeypatch.setattr(web_discovery, "queue_candidates", lambda *_a, **_k: ["https://a.example.com/x"])
    monkeypatch.setattr(
        web_discovery, "poll_feeds",
        lambda *_a, **_k: pytest.fail("feed polling ran under TAVILY_ONLY"),
    )
    monkeypatch.setattr(
        web_discovery, "harvest_sitemaps",
        lambda *_a, **_k: pytest.fail("sitemap harvest ran under TAVILY_ONLY"),
    )
    session = FakeSession(FakeResponse(_payload()))
    urls = web_discovery.run_pass(db, queries=[("mean reversion", "mr")], session=session)
    assert urls == ["https://a.example.com/x"]
    assert len(session.posts) == 1


def test_github_and_grounded_producers_are_inactive(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    assert article_search.produce_github(db, session=FakeSession(None)) == []
    assert article_search.produce_grounded(db) == []


def test_legacy_frontier_rows_are_parked(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    store.frontier_add(db, ["https://old.example.com/a"], producer="web:duckduckgo")
    store.frontier_add(db, ["https://new.example.com/b"], producer="web:tavily")
    assert article_search._pending_count(db) == 1
    assert store.frontier_pending_count(db) == 2


def test_background_supply_off_by_default():
    assert article_search.background_supply_enabled() is False


def test_orchestrator_never_falls_back_to_legacy_crawl(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SEARCH_FRONTIER", "0")  # Tavily-only uses the frontier regardless
    pulled = []
    monkeypatch.setattr(article_search, "pull_source_docs", lambda **kw: pulled.append(kw) or [])
    monkeypatch.setattr(
        orchestrator, "scan_sources",
        lambda **_kw: pytest.fail("legacy site crawl ran under TAVILY_ONLY"),
    )
    result = orchestrator._scan_new_source_docs(
        db=db, sources=None, max_pages_per_source=1, max_sources_per_cycle=1, count=1,
    )
    assert result == [] and pulled


def test_scan_command_skips_default_pool(monkeypatch):
    monkeypatch.setattr(
        run_loop, "scan_sources", lambda **_kw: pytest.fail("default-pool crawl ran"),
    )
    assert run_loop.scan() == []


def test_daily_cap_is_shared_by_processes_and_survives_restarts(monkeypatch, tmp_path):
    # Each workflow lane is its own process and the loop restarts often; an
    # in-process counter gave every process (and every restart) a fresh cap.
    monkeypatch.setenv("TAVILY_DAILY_CAP", "2")
    session = FakeSession(FakeResponse(_payload()))
    assert web_search.search("tavily", "q", session=session)
    # Simulate a second process / restart: nothing in memory carries the count.
    import importlib

    fresh = importlib.reload(web_search)
    assert fresh.tavily_calls_today() == 1
    assert fresh.search("tavily", "q", session=session)
    assert fresh.search("tavily", "q", session=session) == []
    assert len(session.posts) == 2
    assert store.provider_day_usage(str(tmp_path / "usage.db"), "tavily", fresh.today_iso()) == (2, False)
