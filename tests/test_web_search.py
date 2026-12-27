"""Keyless search providers: query shaping, parsing, filtering, breakers.

No test here touches the network. Every provider is exercised through its
``session=`` seam with recorded response shapes (the ones the live smoke run
actually returned), so a parser regression fails here rather than silently
producing zero candidates in production.
"""
from __future__ import annotations

import pytest

import web_search


class FakeResponse:
    def __init__(self, text="", status_code=200, payload=None, headers=None):
        self.text = text
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        if self._payload is None:
            raise ValueError("no json")
        return self._payload


class FakeSession:
    """Records requests and replays canned responses in order."""

    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls: list[tuple[str, dict]] = []

    def get(self, url, **kwargs):
        self.calls.append((url, kwargs))
        if not self.responses:
            raise AssertionError(f"unexpected extra request to {url}")
        return self.responses.pop(0)


@pytest.fixture(autouse=True)
def _clean_breakers():
    web_search.reset_breakers()
    yield
    web_search.reset_breakers()


# --- 1. query shaping ------------------------------------------------------------

def test_shape_query_trims_to_each_providers_answerable_term_count():
    query = "mean reversion ETF trading strategy entry exit rules backtest results 2026"

    # Verified live: Mojeek and arXiv return ZERO results for the full string.
    assert web_search.shape_query("arxiv", query).split() == ["mean", "reversion", "ETF"]
    assert len(web_search.shape_query("mojeek", query).split()) == 4
    # The looser engines keep more terms, but filler ("trading", "strategy",
    # "results") is dropped everywhere -- it appears in every grid query and so
    # discriminates nothing.
    ddg = web_search.shape_query("duckduckgo", query).split()
    assert ddg[:3] == ["mean", "reversion", "ETF"] and 4 <= len(ddg) <= 8
    assert "strategy" not in ddg and "results" not in ddg
    # The year is always dropped: it makes queries brittle without narrowing them.
    assert "2026" not in web_search.shape_query("duckduckgo", query)


def test_shape_query_keeps_short_queries_intact():
    assert web_search.shape_query("mojeek", "pairs trading cointegration") == (
        "pairs trading cointegration"
    )


def test_shape_query_drops_filler_before_discriminating_terms():
    shaped = web_search.shape_query("arxiv", "the performance of momentum rules for futures")
    assert "momentum" in shaped and "futures" in shaped
    assert "the" not in shaped.split()


# --- 2. DuckDuckGo ---------------------------------------------------------------

DDG_HTML = """
<div class="result results_links">
  <a class="result__a" href="//duckduckgo.com/l/?uddg=https%3A%2F%2Fblog.example.com%2Fmomentum-rules&amp;rut=x">
    Momentum rules that survived a backtest</a>
  <a class="result__snippet">Entry and exit rules with Sharpe and drawdown by year.</a>
</div>
<div class="result results_links">
  <a class="result__a" href="https://direct.example.com/mean-reversion-study">Mean reversion study</a>
  <a class="result__snippet">A study of RSI(2) thresholds.</a>
</div>
"""


def test_duckduckgo_unwraps_redirects_and_keeps_snippets():
    session = FakeSession(FakeResponse(DDG_HTML))

    hits = web_search.search_duckduckgo("momentum", session=session)

    assert [hit.url for hit in hits] == [
        "https://blog.example.com/momentum-rules",
        "https://direct.example.com/mean-reversion-study",
    ]
    assert "Sharpe" in hits[0].snippet
    assert hits[0].title.startswith("Momentum rules")


def test_duckduckgo_anomaly_page_raises_so_the_breaker_can_see_it():
    session = FakeSession(FakeResponse("<html>anomaly detected in your request</html>"))

    with pytest.raises(RuntimeError):
        web_search.search_duckduckgo("momentum", session=session)


# --- 3. Mojeek -------------------------------------------------------------------

MOJEEK_HTML = """
<ul class="results-standard">
<li class="r1"><a href="https://www.quantifiedstrategies.com/mean-reversion-trading-strategy/" class="ob"></a>
<h2><a class="title" href="https://www.quantifiedstrategies.com/mean-reversion-trading-strategy/">
Mean Reversion Trading Strategies - Backtest</a></h2>
<p class="s">Traders using <strong>mean reversion</strong> strategies anticipate ...</p></li>
<li class="r2"><h2><a class="title" href="http://www.adaptrade.com/Newsletter/NL-MeanRevert.htm">
Adaptrade mean reversion</a></h2><p class="s">Rules and equity curve.</p></li>
</ul>
"""


def test_mojeek_parses_result_list():
    session = FakeSession(FakeResponse(MOJEEK_HTML))

    hits = web_search.search_mojeek("mean reversion", session=session)

    assert [hit.url for hit in hits] == [
        "https://www.quantifiedstrategies.com/mean-reversion-trading-strategy/",
        "http://www.adaptrade.com/Newsletter/NL-MeanRevert.htm",
    ]
    assert "mean reversion" in hits[0].snippet.lower()


def test_mojeek_rate_limit_status_raises():
    session = FakeSession(FakeResponse("", status_code=403))

    with pytest.raises(RuntimeError):
        web_search.search_mojeek("mean reversion", session=session)


# Mojeek answers a throttled client with 200 OK and a captcha page, which parses
# to zero results. Recorded live. Without this the caller books a SUCCESS,
# clears the breaker, and keeps handing slots to a provider that cannot answer.
MOJEEK_CAPTCHA_HTML = """
<!DOCTYPE html><html lang="en"><head><meta charset="UTF-8">
<title>Captcha</title></head><body><form action="/captcha"></form></body></html>
"""


def test_mojeek_captcha_page_behind_a_200_raises():
    session = FakeSession(FakeResponse(MOJEEK_CAPTCHA_HTML, status_code=200))

    with pytest.raises(RuntimeError, match="challenge"):
        web_search.search_mojeek("mean reversion", session=session)


def test_a_rate_limited_provider_parks_immediately_without_three_strikes(monkeypatch):
    def throttled(query, *, session=None, limit=15):
        raise RuntimeError("arxiv http 429")

    monkeypatch.setitem(
        web_search.PROVIDERS, "arxiv", web_search.Provider("arxiv", throttled, "scholar")
    )

    assert web_search.search("arxiv", "momentum") == []
    # One 429, not three failures: the provider already said what is wrong.
    assert not web_search.provider_available("arxiv")
    assert "arxiv" not in web_search.enabled_providers()


# --- 4. OpenAlex -----------------------------------------------------------------

OPENALEX_PAYLOAD = {
    "results": [
        {
            "display_name": "Pairs trading in crypto markets",
            "cited_by_count": 100,
            "publication_date": "2024-02-01",
            "primary_location": {"landing_page_url": "https://doi.org/10.1109/access.2020"},
            "locations": [
                {"landing_page_url": "https://doi.org/10.1109/access.2020"},
                {"landing_page_url": "http://arxiv.org/abs/2109.10662"},
            ],
            "abstract_inverted_index": {"Pairs": [0], "trading": [1], "works": [2]},
        },
        {
            # Only a DOI redirect and a blocked repository -> unusable, skipped.
            "display_name": "DOI only",
            "primary_location": {"landing_page_url": "https://doi.org/10.1000/x"},
            "locations": [
                {"landing_page_url": "https://doi.org/10.1000/x"},
                {"landing_page_url": "https://doaj.org/article/abc"},
            ],
        },
    ]
}


def test_openalex_prefers_a_readable_location_over_the_doi_redirect():
    session = FakeSession(FakeResponse(payload=OPENALEX_PAYLOAD))

    hits = web_search.search_openalex("pairs trading", session=session)

    assert [hit.url for hit in hits] == ["http://arxiv.org/abs/2109.10662"]
    assert hits[0].snippet == "Pairs trading works"
    # 100 citations of a 200 ceiling.
    assert hits[0].authority == pytest.approx(0.5)


def test_openalex_filters_to_finance_concepts_server_side():
    session = FakeSession(FakeResponse(payload={"results": []}))

    web_search.search_openalex("momentum", session=session)

    _url, kwargs = session.calls[0]
    assert "concepts.id:" in kwargs["params"]["filter"]
    assert "type:article" in kwargs["params"]["filter"]


# --- 5. arXiv --------------------------------------------------------------------

ARXIV_ATOM = """<?xml version='1.0' encoding='UTF-8'?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry>
    <id>http://arxiv.org/abs/2504.20116v1</id>
    <title>Optimal mean reversion trading</title>
    <summary>We derive an entry and exit rule.</summary>
    <published>2025-04-28T00:00:00Z</published>
  </entry>
</feed>
"""


def test_arxiv_restricts_categories_and_ands_single_terms():
    session = FakeSession(FakeResponse(ARXIV_ATOM))

    hits = web_search.search_arxiv("mean reversion ETF", session=session)

    _url, kwargs = session.calls[0]
    search_query = kwargs["params"]["search_query"]
    assert "cat:q-fin.TR" in search_query and "cat:econ.EM" in search_query
    # ANDed single terms, never one long quoted phrase (which matches nothing).
    assert 'all:"' not in search_query
    assert search_query.count("AND all:") == 3
    assert hits[0].url == "https://arxiv.org/abs/2504.20116v1"
    assert hits[0].authority > 0  # subject-classified finance is a strong prior


# --- 6. Hacker News --------------------------------------------------------------

HN_PAYLOAD = {
    "hits": [
        {"title": "A mean reversion trading system", "url": "https://blog.example.com/mr",
         "points": 120, "num_comments": 40, "created_at": "2025-01-01T00:00:00Z"},
        {"title": "Alzheimer's trial results lend momentum", "url": "https://news.example.com/x",
         "points": 200},
        {"title": "Low score trading post", "url": "https://blog.example.com/low", "points": 3},
        {"title": "Ask HN: your trading setup?", "points": 90},
    ]
}


def test_hn_keeps_only_upvoted_on_topic_stories_with_a_link():
    session = FakeSession(FakeResponse(payload=HN_PAYLOAD))

    hits = web_search.search_hn("mean reversion", session=session)

    assert [hit.url for hit in hits] == ["https://blog.example.com/mr"]
    assert hits[0].authority == pytest.approx(0.4)


def test_hn_query_is_trimmed_to_two_terms_because_it_indexes_titles_only():
    # Measured live: "mean reversion stocks" matches 2 HN stories, "mean
    # reversion" matches 41. The third term is the difference between a provider
    # that has never yielded a URL and one that yields.
    assert web_search.shape_query(
        "hn", "mean reversion stocks trading strategy backtest"
    ).split() == ["mean", "reversion"]


# --- 7. dispatch, breakers, provider pool ---------------------------------------

def test_search_shapes_the_query_before_calling_the_provider(monkeypatch):
    seen = {}

    def fake(query, *, session, limit):
        seen["query"] = query
        return []

    monkeypatch.setitem(
        web_search.PROVIDERS, "arxiv", web_search.Provider("arxiv", fake, "scholar")
    )
    web_search.search("arxiv", "mean reversion ETF trading strategy backtest 2026")

    assert seen["query"] == "mean reversion ETF"


def test_search_swallows_failures_and_trips_the_breaker(monkeypatch, capsys):
    # A generic fault, not a 429: those park the provider on the first call
    # instead, so this exercises the three-strike path.
    def boom(query, *, session, limit):
        raise RuntimeError("connection reset")

    monkeypatch.setitem(
        web_search.PROVIDERS, "mojeek", web_search.Provider("mojeek", boom, "serp")
    )
    for _ in range(3):
        assert web_search.search("mojeek", "momentum") == []

    assert not web_search.provider_available("mojeek")
    assert "mojeek" not in web_search.enabled_providers()
    # A tripped provider is skipped without another request.
    assert web_search.search("mojeek", "momentum") == []


def test_enabled_providers_excludes_searx_until_an_instance_is_configured(monkeypatch):
    monkeypatch.delenv("WEB_SEARCH_PROVIDERS", raising=False)
    monkeypatch.delenv("SEARX_URL", raising=False)
    assert "searx" not in web_search.enabled_providers()

    monkeypatch.setenv("SEARX_URL", "http://localhost:8080")
    assert "searx" in web_search.enabled_providers()


def test_provider_pool_can_be_pinned_by_env(monkeypatch):
    monkeypatch.setenv("WEB_SEARCH_PROVIDERS", "mojeek, arxiv, nonsense")
    assert web_search.enabled_providers() == ["mojeek", "arxiv"]


# --- 8. feeds --------------------------------------------------------------------

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel>
  <title>Quant blog</title>
  <item><title>A momentum rule</title><link>https://blog.example.com/momentum-rule</link>
    <description>Entry and exit with a 200 day filter.</description>
    <pubDate>2026-07-01T00:00:00Z</pubDate></item>
  <item><title>No link here</title></item>
</channel></rss>
"""

ATOM = """<?xml version="1.0"?>
<feed xmlns="http://www.w3.org/2005/Atom">
  <entry><title>Pairs trading study</title>
    <link rel="alternate" href="https://blog.example.com/pairs"/>
    <summary>&lt;p&gt;Cointegration test and rules.&lt;/p&gt;</summary></entry>
</feed>
"""


def test_parse_feed_handles_rss_and_atom_and_skips_linkless_items():
    rss_hits = web_search.parse_feed(RSS, source="https://blog.example.com/feed")
    atom_hits = web_search.parse_feed(ATOM)

    assert [hit.url for hit in rss_hits] == ["https://blog.example.com/momentum-rule"]
    assert rss_hits[0].published == "2026-07-01"
    assert "200 day filter" in rss_hits[0].snippet
    assert [hit.url for hit in atom_hits] == ["https://blog.example.com/pairs"]
    assert "<p>" not in atom_hits[0].snippet  # markup stripped


def test_parse_feed_tolerates_malformed_xml():
    assert web_search.parse_feed("<rss><channel><item>") == []


def test_fetch_feed_sends_validators_and_reports_304_without_hits():
    session = FakeSession(FakeResponse("", status_code=304, headers={"ETag": "v2"}))

    status, hits, etag, modified = web_search.fetch_feed(
        "https://blog.example.com/feed", session=session,
        etag="v1", last_modified="Wed, 01 Jul 2026 00:00:00 GMT",
    )

    _url, kwargs = session.calls[0]
    assert kwargs["headers"]["If-None-Match"] == "v1"
    assert kwargs["headers"]["If-Modified-Since"] == "Wed, 01 Jul 2026 00:00:00 GMT"
    assert (status, hits, etag) == (304, [], "v2")
    assert modified == "Wed, 01 Jul 2026 00:00:00 GMT"


def test_fetch_feed_returns_hits_and_new_validators():
    session = FakeSession(FakeResponse(RSS, headers={"ETag": "abc", "Last-Modified": "Thu"}))

    status, hits, etag, modified = web_search.fetch_feed(
        "https://blog.example.com/feed", session=session
    )

    assert status == 200 and etag == "abc" and modified == "Thu"
    assert [hit.url for hit in hits] == ["https://blog.example.com/momentum-rule"]


def test_discover_feed_urls_finds_autodiscovery_links():
    html = (
        '<link rel="alternate" type="application/rss+xml" href="/feed/">'
        '<link rel="stylesheet" href="/style.css">'
    )
    assert web_search.discover_feed_urls("https://blog.example.com/", html) == [
        "https://blog.example.com/feed/"
    ]
