"""Article-level source discovery: indexes are never strategy documents."""
from __future__ import annotations

import base64
import json
import os
from types import SimpleNamespace

import source_scanner
import store


def _article_html(title: str = "Momentum Strategy") -> str:
    mechanics = (
        "This quantitative trading strategy uses momentum and a backtest. "
        "The entry signal buys when the moving average confirms the breakout. "
        "The exit signal sells on reversal, with a stop loss, take profit, and position sizing. "
    )
    return f"<html><head><title>{title}</title></head><body><article>{mechanics * 8}</article></body></html>"


def test_generic_homepage_is_discovery_only(monkeypatch):
    root = "https://quant.example.com"
    index_html = """
      <html><body>
        <a href="/blog">Blog index</a>
        <a href="/blog/momentum-trading-strategy">Momentum trading strategy</a>
      </body></html>
    """
    monkeypatch.setattr(source_scanner, "_request", lambda _url: SimpleNamespace(text=index_html))
    monkeypatch.setattr(
        source_scanner,
        "fetch_all",
        lambda urls, **_kwargs: [(url, _article_html()) for url in urls],
    )

    docs = source_scanner._generic_site_docs(root, max_pages=2)

    assert [doc.url for doc in docs] == [f"{root}/blog/momentum-trading-strategy"]
    assert all(doc.url.rstrip("/") != root for doc in docs)


def test_github_readme_is_only_an_index_to_specific_articles(monkeypatch):
    repo = "https://github.com/example/awesome-quant"
    readme = """
      [Specific momentum strategy](https://research.example.com/articles/momentum-trading-strategy)
      [Repository code](https://github.com/example/code)
    """
    payload = {"content": base64.b64encode(readme.encode()).decode()}
    monkeypatch.setattr(source_scanner, "_request", lambda _url: SimpleNamespace(json=lambda: payload))
    monkeypatch.setattr(
        source_scanner,
        "fetch_all",
        lambda urls: [(url, _article_html()) for url in urls],
    )

    docs = source_scanner._github_article_docs(repo, max_pages=4)

    assert len(docs) == 1
    assert docs[0].url == "https://research.example.com/articles/momentum-trading-strategy"
    assert docs[0].source == repo
    assert docs[0].url != repo


def test_github_self_contained_readme_is_emitted_as_a_doc(monkeypatch):
    repo = "https://github.com/example/rsi-mean-reversion"
    readme = (
        "# RSI(2) mean reversion strategy\n\n"
        "Entry: go long when RSI(2) closes below 10 and price is above the 200-day "
        "moving average. Exit when RSI(2) closes above 60 or after 5 bars. Stop-loss "
        "at 2 ATR. Position sizing risks 1% of equity per trade. Backtested on SPY "
        "with 0.1% commission; the rules and parameters are described in full below.\n"
    ) * 3
    payload = {"content": base64.b64encode(readme.encode()).decode()}
    monkeypatch.setattr(source_scanner, "_request", lambda _url: SimpleNamespace(json=lambda: payload))
    monkeypatch.setattr(source_scanner, "fetch_all", lambda urls: [])

    docs = source_scanner._github_article_docs(repo, max_pages=4)

    assert len(docs) == 1
    assert docs[0].url == repo  # the README itself, not an outbound link
    assert "RSI" in docs[0].text


def test_github_non_repo_url_returns_nothing_without_api_call(monkeypatch):
    called = {"n": 0}

    def _boom(_url):
        called["n"] += 1
        raise AssertionError("must not hit the GitHub API for a non-repo URL")

    monkeypatch.setattr(source_scanner, "_request", _boom)
    # Org landing page (single path segment) and a reserved topic route.
    assert source_scanner._github_article_docs("https://github.com/quantrocket-llc", max_pages=4) == []
    assert source_scanner._github_article_docs("https://github.com/topics/momentum", max_pages=4) == []
    assert called["n"] == 0


def test_record_github_rate_limit_persists_the_bucket_snapshot(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("TELEMETRY_DB", db)
    resp = SimpleNamespace(headers={
        "X-RateLimit-Resource": "core",
        "X-RateLimit-Limit": "5000",
        "X-RateLimit-Remaining": "4321",
        "X-RateLimit-Used": "679",
        "X-RateLimit-Reset": "1700000000",
    })

    source_scanner.record_github_rate_limit(resp, authenticated=True)

    conn = store.connect(db)
    row = conn.execute(
        "SELECT resource, limit_val, remaining, used, reset_ts, authenticated FROM github_rate_limit"
    ).fetchone()
    assert row == ("core", 5000, 4321, 679, "1700000000", 1)


def test_record_github_rate_limit_is_a_noop_without_ratelimit_headers(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("TELEMETRY_DB", db)

    source_scanner.record_github_rate_limit(SimpleNamespace(headers={}), authenticated=False)

    conn = store.connect(db)
    assert conn.execute("SELECT COUNT(*) FROM github_rate_limit").fetchone()[0] == 0


def test_request_records_github_rate_limit_only_for_github_host(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("TELEMETRY_DB", db)
    monkeypatch.setenv("GITHUB_TOKEN", "test-token")

    def fake_get(url, headers=None, timeout=None):
        resp = SimpleNamespace(
            headers={
                "X-RateLimit-Resource": "core",
                "X-RateLimit-Limit": "5000",
                "X-RateLimit-Remaining": "4999",
            },
            status_code=200,
        )
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr(source_scanner.requests, "get", fake_get)

    source_scanner._request("https://api.github.com/repos/foo/bar/readme")

    conn = store.connect(db)
    row = conn.execute("SELECT resource, remaining, authenticated FROM github_rate_limit").fetchone()
    assert row == ("core", 4999, 1)

    # A non-GitHub host must never touch the rate-limit table.
    def fake_get_other(url, headers=None, timeout=None):
        resp = SimpleNamespace(headers={}, status_code=200)
        resp.raise_for_status = lambda: None
        return resp

    monkeypatch.setattr(source_scanner.requests, "get", fake_get_other)
    source_scanner._request("https://example.com/page")
    assert conn.execute("SELECT COUNT(*) FROM github_rate_limit").fetchone()[0] == 1


def test_strategy_article_filter_requires_mechanics_not_marketing_copy():
    marketing = source_scanner.SourceDoc(
        url="https://example.com/product",
        title="Quantitative trading platform",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text="Our quantitative platform is fast. " * 100,
    )
    article = source_scanner.SourceDoc(
        url="https://example.com/blog/rsi-strategy",
        title="RSI trading strategy backtest",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text=("Entry signal buy RSI; exit signal sell; stop loss and backtest. " * 20),
    )

    assert not source_scanner._looks_like_strategy_article(marketing)
    assert source_scanner._looks_like_strategy_article(article)


def test_article_with_strategy_only_in_body_is_now_accepted():
    # R4: a genuine post whose strategy keyword lives in the body (not the title
    # or URL) used to be rejected by the over-strict topic gate. It should pass
    # now; downstream OOS gating is the real quality filter. The fixture text
    # carries the kind of concrete detail a real strategy post has (entry/exit
    # pair, a numeric parameter, backtest evidence) so it also clears the
    # stricter multi-signal gate, not just the old length+keyword check.
    article = source_scanner.SourceDoc(
        url="https://example.com/blog/our-latest-research-note",
        title="Our latest research note",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text=(
            "This systematic trading approach enters on a 20-day momentum signal "
            "and exits on reversal with a stop loss, validated with a backtest and "
            "position sizing. The strategy rules: buy when the signal turns positive "
            "and sell when it turns negative. Backtested results show a Sharpe ratio "
            "of 0.8 and a maximum drawdown of 15%. " * 6
        ),
    )
    assert source_scanner._looks_like_strategy_article(article)


def test_marketing_copy_still_rejected_after_relaxation():
    marketing = source_scanner.SourceDoc(
        url="https://example.com/product",
        title="Quantitative trading platform",
        source="https://example.com",
        fetched_at="2026-06-27T00:00:00+00:00",
        text="Our quantitative platform is fast and reliable. " * 100,
    )
    assert not source_scanner._looks_like_strategy_article(marketing)


def test_arxiv_qfin_abstract_is_accepted_without_explicit_mechanics():
    # R1: q-fin abstracts rarely say "stop loss"/"entry"; the generic filter
    # rejected them all. The arxiv-specific check keeps relevant abstracts.
    paper = source_scanner.SourceDoc(
        url="http://arxiv.org/abs/2406.01234",
        title="Cross-sectional momentum and factor timing in equity markets",
        source="https://arxiv.org/list/q-fin/recent",
        fetched_at="2026-06-27T00:00:00+00:00",
        text=(
            "We study a cross-sectional momentum portfolio and document return "
            "predictability across asset classes using a systematic factor model. " * 6
        ),
    )
    assert source_scanner._is_arxiv_strategy_paper(paper)
    # The generic article filter would still reject it (no mechanics, no slug),
    # which is exactly why arxiv needs its own acceptance path.
    off_topic = source_scanner.SourceDoc(
        url="http://arxiv.org/abs/2406.09999",
        title="A note on measure-theoretic foundations",
        source="https://arxiv.org/list/q-fin/recent",
        fetched_at="2026-06-27T00:00:00+00:00",
        text="We prove a lemma about sigma-algebras and integrability. " * 6,
    )
    assert not source_scanner._is_arxiv_strategy_paper(off_topic)


def test_academic_research_gate_requires_topic_rule_and_evidence():
    accepted = source_scanner.SourceDoc(
        url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=123",
        title="Cross-sectional momentum portfolio formation",
        source="https://www.ssrn.com/index.cfm/en/fen/",
        fetched_at="2026-01-01T00:00:00+00:00",
        text=(
            "We empirically rank stocks on twelve-month momentum, form a long-short "
            "portfolio, rebalance monthly, and report out-of-sample Sharpe after "
            "transaction costs. The sample contains daily return data. " * 8
        ),
    )
    theory = source_scanner.SourceDoc(
        url="https://papers.ssrn.com/sol3/papers.cfm?abstract_id=456",
        title="A theoretical equilibrium model",
        source="https://www.ssrn.com/index.cfm/en/fen/",
        fetched_at="2026-01-01T00:00:00+00:00",
        text="We prove a general equilibrium existence theorem with no empirical application. " * 12,
    )
    assert source_scanner._looks_like_strategy_article(accepted)
    assert not source_scanner._looks_like_strategy_article(theory)


def test_financially_relevant_pure_theory_is_accepted_as_hypothesis_material():
    theory = source_scanner.SourceDoc(
        url="https://arxiv.org/abs/2601.55555",
        title="Stochastic control of optimal execution under liquidity risk",
        source="https://arxiv.org/list/q-fin/recent",
        fetched_at="2026-01-01T00:00:00+00:00",
        text=(
            "We derive a theoretical stochastic control model for optimal execution "
            "in a financial market with liquidity and volatility risk. The dynamic "
            "programming solution characterizes trading and portfolio decisions. " * 8
        ),
    )
    unrelated = source_scanner.SourceDoc(
        url="https://arxiv.org/abs/2601.66666",
        title="A theorem on abstract topological groups",
        source="https://arxiv.org/list/q-fin/recent",
        fetched_at="2026-01-01T00:00:00+00:00",
        text="We prove an abstract theorem about compact topological groups and rings. " * 12,
    )
    assert source_scanner._looks_like_strategy_article(theory)
    assert source_scanner._is_arxiv_strategy_paper(theory)
    assert not source_scanner._looks_like_strategy_article(unrelated)
    assert not source_scanner._is_arxiv_strategy_paper(unrelated)


def test_academic_landing_page_url_shapes_are_specific_articles():
    assert source_scanner._specific_article_url(
        "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=123"
    )
    assert source_scanner._specific_article_url("https://arxiv.org/abs/2601.12345")
    assert source_scanner._specific_article_url(
        "https://ideas.repec.org/p/example/paper123.html"
    )


def test_arxiv_api_query_is_limited_to_high_signal_categories(monkeypatch):
    requested = []
    xml = '<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom"></feed>'
    monkeypatch.setattr(
        source_scanner, "_request",
        lambda url: requested.append(url) or type("Response", (), {"text": xml})(),
    )
    assert source_scanner._arxiv_docs(max_pages=1) == []
    query = requested[0]
    for category in ("q-fin.TR", "q-fin.ST", "q-fin.PM", "q-fin.CP", "stat.ME"):
        assert category.replace("-", "%2D") in query or category in query
    assert "cat%3Aq-fin%2A" not in query


def test_quant_domain_name_does_not_make_navigation_pages_articles():
    assert not source_scanner._specific_article_url("https://quantpedia.com/resources", "Resources")
    assert not source_scanner._specific_article_url("https://quantpedia.com/how-it-works", "How it works")
    assert source_scanner._specific_article_url(
        "https://quantpedia.com/blog/momentum-factor-trading-strategy",
        "Momentum factor trading strategy",
    )


def test_article_cursor_rotates_specific_articles_between_scans(tmp_path, monkeypatch):
    source = "https://research.example.com/articles/"
    links = "".join(
        f'<a href="/articles/momentum-strategy-{number}">Momentum strategy {number}</a>'
        for number in range(10)
    )
    index_html = f"<html><body>{links}</body></html>"
    monkeypatch.setattr(source_scanner, "_request", lambda _url: SimpleNamespace(text=index_html))
    monkeypatch.setattr(
        source_scanner,
        "fetch_all",
        lambda urls, **_kwargs: [
            (url, _article_html(f"Momentum Strategy {url[-1]}")) for url in urls
        ],
    )
    monkeypatch.setattr(source_scanner.time, "sleep", lambda _seconds: None)

    first = source_scanner.scan_sources(
        [source], max_pages_per_source=1, max_sources=1, out_dir=tmp_path,
    )
    second = source_scanner.scan_sources(
        [source], max_pages_per_source=1, max_sources=1, out_dir=tmp_path,
    )

    assert first[0].url.endswith("momentum-strategy-0")
    assert second[0].url.endswith("momentum-strategy-1")
    cursor = json.loads((tmp_path / "article_cursor.json").read_text())
    assert cursor[source] == 2


def test_article_cursor_does_not_advance_when_discovery_fails(tmp_path, monkeypatch):
    source = "https://research.example.com/articles/"
    (tmp_path / "article_cursor.json").write_text(json.dumps({source: 12}))
    monkeypatch.setattr(
        source_scanner,
        "_generic_site_docs",
        lambda *_args, **_kwargs: [],
    )
    monkeypatch.setattr(source_scanner.time, "sleep", lambda _seconds: None)

    source_scanner.scan_sources(
        [source], max_pages_per_source=1, max_sources=1, out_dir=tmp_path,
    )

    cursor = json.loads((tmp_path / "article_cursor.json").read_text())
    assert cursor[source] == 12


def test_arxiv_failure_does_not_abort_source_rotation(tmp_path, monkeypatch):
    arxiv = "https://arxiv.org/list/q-fin/recent"
    healthy = "https://research.example.com/articles/"
    monkeypatch.setattr(
        source_scanner,
        "_arxiv_docs",
        lambda **_kwargs: (_ for _ in ()).throw(ConnectionError("temporary outage")),
    )
    monkeypatch.setattr(
        source_scanner,
        "_generic_site_docs",
        lambda *_args, **_kwargs: [source_scanner.SourceDoc(
            url=f"{healthy}momentum-strategy",
            title="Momentum trading strategy",
            source=healthy,
            fetched_at="2026-06-27T00:00:00+00:00",
            text=("Momentum trading strategy entry signal buy exit sell backtest. " * 20),
        )],
    )
    monkeypatch.setattr(source_scanner.time, "sleep", lambda _seconds: None)

    docs = source_scanner.scan_sources(
        [arxiv, healthy], max_pages_per_source=1, out_dir=tmp_path,
    )

    assert len(docs) == 1
    assert docs[0].url.endswith("momentum-strategy")


def test_pagination_reaches_deeper_index_pages(monkeypatch):
    root = "https://quant.example.com/blog"
    pages = {
        root: """
          <html><body>
            <a href="/blog/momentum-strategy-1">Momentum strategy 1</a>
            <a rel="next" href="/blog/page/2">Older posts</a>
          </body></html>
        """,
        "https://quant.example.com/blog/page/2": """
          <html><body>
            <a href="/blog/momentum-strategy-2">Momentum strategy 2</a>
            <a rel="next" href="/blog/page/3">Older posts</a>
          </body></html>
        """,
        "https://quant.example.com/blog/page/3": """
          <html><body>
            <a href="/blog/momentum-strategy-3">Momentum strategy 3</a>
          </body></html>
        """,
    }
    monkeypatch.setattr(
        source_scanner, "_request",
        lambda url: SimpleNamespace(text=pages[url]),
    )

    links = source_scanner._collect_index_article_links(
        root, limit=50, max_index_pages=5, index_cache=None,
    )

    # Articles from page 2 and 3 are only reachable by following pagination.
    assert [link.split("/")[-1] for link in links] == [
        "momentum-strategy-1",
        "momentum-strategy-2",
        "momentum-strategy-3",
    ]


def test_sitemap_discovery_reaches_back_catalogue(monkeypatch):
    origin = "https://quant.example.com"
    responses = {
        f"{origin}/robots.txt": "User-agent: *\nSitemap: https://quant.example.com/sitemap.xml\n",
        f"{origin}/sitemap.xml": (
            "<sitemapindex>"
            "<sitemap><loc>https://quant.example.com/post-sitemap.xml</loc></sitemap>"
            "</sitemapindex>"
        ),
        f"{origin}/sitemap_index.xml": "<urlset></urlset>",
        f"{origin}/post-sitemap.xml": (
            "<urlset>"
            "<url><loc>https://quant.example.com/blog/momentum-strategy-deep</loc></url>"
            "<url><loc>https://quant.example.com/tag/ignored</loc></url>"
            "<url><loc>https://other.example.com/blog/off-domain</loc></url>"
            "</urlset>"
        ),
    }

    def _fake_request(url):
        if url not in responses:
            raise RuntimeError(f"404 {url}")
        return SimpleNamespace(text=responses[url])

    monkeypatch.setattr(source_scanner, "_request", _fake_request)

    links = source_scanner._sitemap_article_links(
        f"{origin}/blog", limit=50, index_cache=None,
    )

    # Only the same-domain article URL survives; tag pages and other domains drop.
    assert links == ["https://quant.example.com/blog/momentum-strategy-deep"]


def test_pagination_depth_is_bounded(monkeypatch):
    """A site that always advertises a next page must stop at the page limit."""
    seen: list[str] = []

    def _fake_request(url):
        seen.append(url)
        nxt = f"https://loop.example.com/blog?page={len(seen) + 1}"
        return SimpleNamespace(
            text=f'<html><body><a href="/blog/strategy-{len(seen)}">x</a>'
            f'<a rel="next" href="{nxt}">next</a></body></html>'
        )

    monkeypatch.setattr(source_scanner, "_request", _fake_request)
    links = source_scanner._collect_index_article_links(
        "https://loop.example.com/blog", limit=50, max_index_pages=3, index_cache=None,
    )
    assert len(seen) == 3  # never crawled more than the page limit
    assert len(links) == 3


def test_junk_hosts_are_rejected_by_host_alone():
    # These hosts never serve mechanical strategy articles regardless of path
    # or content, so the reject happens on the host before any keyword check
    # runs — cheaper, and it can't be fooled by an ad-redirect page that
    # happens to mention "trading" somewhere in its tracking params.
    amazon_ad_redirect = "https://aax-us-east-retail-direct.amazon.com/x/c/JHzABCdef123"
    linkedin_post = "https://www.linkedin.com/posts/someone_momentum-trading-strategy-activity-123"
    wikipedia_page = "https://en.wikipedia.org/wiki/Momentum_investing"
    product_blog = "https://www.fxreplay.com/learn/backtesting-trading-strategies-a-step-by-step-guide"

    for url in (amazon_ad_redirect, linkedin_post, wikipedia_page, product_blog):
        assert source_scanner.is_junk_source_url(url), url
        assert not source_scanner._specific_article_url(url, "Momentum trading strategy"), url

    # A non-junk host with an otherwise-valid article slug is unaffected.
    assert not source_scanner.is_junk_source_url(
        "https://research.example.com/articles/momentum-trading-strategy"
    )


def test_forex_content_farm_signal_post_is_rejected():
    # "Today's signal" content-farm posts use the same buy/sell/RSI vocabulary
    # as a real strategy article, but the title shape (forex analysis/signal)
    # is a hard reject regardless of how many keyword hits the body racks up.
    doc = source_scanner.SourceDoc(
        url="https://fxsignals.example.com/gbpusd-forex-analysis-2026",
        title="GBP/USD Forex Analysis: Bearish Divergence and Trading Strategies (2026)",
        source="https://fxsignals.example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=(
            "Today's signal for GBP/USD points to further downside. Traders should "
            "watch the RSI for a buy or sell entry and exit near key support and "
            "resistance levels. Momentum and trend following continue to dominate "
            "market sentiment as the pair reacts to macro news. " * 8
        ),
    )
    assert not source_scanner._looks_like_strategy_article(doc)


def test_amazon_book_listing_with_commerce_copy_is_rejected():
    doc = source_scanner.SourceDoc(
        url="https://www.amazon.com/Trading-Strategy-Book/dp/B01234567",
        title="Momentum Trading Strategy: The Complete Guide (Paperback)",
        source="https://www.amazon.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=(
            "This bestseller explains a systematic trading and momentum backtest "
            "approach with entry and exit signals. Add to cart now for 20% off. "
            "Free trial of Kindle Unlimited. See customer reviews below. " * 8
        ),
    )
    assert not source_scanner._looks_like_strategy_article(doc)


def test_genuine_strategy_article_with_rules_and_backtest_stats_is_accepted():
    doc = source_scanner.SourceDoc(
        url="https://research.example.com/articles/rsi-mean-reversion-strategy",
        title="A Simple RSI Mean Reversion Trading Strategy",
        source="https://research.example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=(
            "This systematic trading strategy is a mean reversion approach tested "
            "with a full backtest. Trading rules: buy when the 14-day RSI drops "
            "below 30, and exit at the 20-day high. Use a stop loss of 5% to limit "
            "risk. Backtest results: Sharpe ratio 0.9, max drawdown 18%, win rate "
            "54%. The strategy was validated out-of-sample across multiple assets. " * 4
        ),
    )
    assert source_scanner._looks_like_strategy_article(doc)


def test_strict_article_gate_disabled_restores_legacy_thin_doc_acceptance(monkeypatch):
    # A thin doc that clears the old len>=400 + one relevance + one mechanics
    # term bar, but not the stricter >=700 char floor / two-signal bar.
    thin = source_scanner.SourceDoc(
        url="https://example.com/blog/short-momentum-note",
        title="Momentum note",
        source="https://example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=(
            "This momentum trading strategy uses a simple buy signal and a backtest "
            "to validate results over time. " * 6
        ),
    )
    assert len(thin.text.strip()) < 700

    monkeypatch.setenv("STRICT_ARTICLE_GATE", "0")
    assert source_scanner._looks_like_strategy_article(thin)

    monkeypatch.setenv("STRICT_ARTICLE_GATE", "1")
    assert not source_scanner._looks_like_strategy_article(thin)


def test_sitemap_and_feed_urls_are_rejected():
    # A sitemap XML full of strategy-post titles reads like an article to the
    # keyword gates (observed leak: quantconnect.com/research.posts.sitemap.xml),
    # so feed/sitemap URL shapes are rejected before any content check.
    assert not source_scanner._specific_article_url(
        "https://www.quantconnect.com/research.posts.sitemap.xml", "research posts"
    )
    assert not source_scanner._specific_article_url(
        "https://blog.example.com/feed.rss", "Momentum strategy blog"
    )
    assert not source_scanner._specific_article_url(
        "https://blog.example.com/sitemap/strategies", "Strategy sitemap"
    )


def test_promo_adjective_listicle_titles_are_rejected_but_bare_counts_kept():
    # "10 Profitable ..." / "10 Proven Tactics" are promo listicles (observed
    # leaks), but a bare leading count like "3 Trend Following Strategies for
    # Stocks" is a legitimate multi-strategy post shape and must stay accepted.
    body = (
        "Trading strategy rules: buy when the 14-day RSI drops below 30 and the "
        "close is above the 200-day moving average; exit at the 20-day high or "
        "on a 2% stop loss. The backtest shows a Sharpe ratio of 0.9 with a "
        "maximum drawdown of 18% out-of-sample. " * 6
    )
    listicle = source_scanner.SourceDoc(
        url="https://cryptoblog.example.com/profitable-crypto-trading-strategies",
        title="10 Profitable Crypto Trading Strategies for 2026",
        source="https://cryptoblog.example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=body,
    )
    proven = source_scanner.SourceDoc(
        url="https://cryptoblog.example.com/best-crypto-trading-strategies",
        title="Best Crypto Trading Strategies for 2026: 10 Proven Tactics",
        source="https://cryptoblog.example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=body,
    )
    genuine = source_scanner.SourceDoc(
        url="https://quantblog.example.com/3-trend-following-strategies-for-stocks",
        title="3 Trend Following Strategies for Stocks",
        source="https://quantblog.example.com",
        fetched_at="2026-07-15T00:00:00+00:00",
        text=body,
    )
    assert not source_scanner._looks_like_strategy_article(listicle)
    assert not source_scanner._looks_like_strategy_article(proven)
    assert source_scanner._looks_like_strategy_article(genuine)


def test_high_signal_seeds_are_interleaved_with_original_fallbacks(monkeypatch):
    monkeypatch.setattr(source_scanner, "load_discovered_sources", lambda: [])
    monkeypatch.setattr(source_scanner, "load_blocklist", lambda: set())
    pool = source_scanner.all_sources()
    assert pool[0] == source_scanner.HIGH_SIGNAL_SEED_SOURCES[0]
    assert pool[1] == source_scanner.DEFAULT_SOURCES[0]
    assert pool[2] == source_scanner.HIGH_SIGNAL_SEED_SOURCES[1]
    assert pool[3] == source_scanner.DEFAULT_SOURCES[1]


# --- non-financial arXiv rejection -----------------------------------------
# The search frontier (grounded / GitHub / link-graph producers) surfaces
# arbitrary arXiv abstracts, not just the q-fin listing. Machine-learning,
# medical-signal and astronomy papers were reaching the builders as "trading
# strategies" -- the article cache literally held KAN, ECG-NAT and AudioMosaic
# papers -- because "machine learning" and "time series" counted as quant-finance
# topics and generic words like "data"/"results" satisfied the evidence branch.

_ML_ABSTRACT = (
    "Inspired by the Kolmogorov-Arnold representation theorem, we propose "
    "Kolmogorov-Arnold Networks as alternatives to Multi-Layer Perceptrons. "
    "Our results on machine learning benchmarks and time series data show "
    "substantial empirical gains, and experiments demonstrate faster scaling. "
) * 4
_MEDICAL_ABSTRACT = (
    "We present a self-supervised architecture for electrocardiogram "
    "classification, trained on a cohort study of patient recordings and "
    "evaluated for clinical diagnosis. Our time series machine learning "
    "approach can forecast physiological signals, and empirical results on "
    "held-out sample data show state-of-the-art accuracy above the threshold. "
) * 4


def _arxiv_doc(title, text, url="https://arxiv.org/abs/2404.19756"):
    return source_scanner.SourceDoc(
        url=url, title=title, source="https://arxiv.org/list/q-fin/recent",
        fetched_at="2026-07-25T00:00:00+00:00", text=text,
    )


def test_generic_ml_and_medical_arxiv_papers_are_rejected_on_text_alone():
    # With the category check unavailable (offline / arXiv down), the text gate
    # alone must still reject these: a method topic no longer counts as a
    # finance topic without a real financial-market anchor.
    assert not source_scanner._looks_like_implementable_quant_research(
        _arxiv_doc("KAN: Kolmogorov-Arnold Networks", _ML_ABSTRACT)
    )
    assert not source_scanner._looks_like_implementable_quant_research(
        _arxiv_doc("ECG-NAT: A Neural Architecture for Cardiac Signals", _MEDICAL_ABSTRACT)
    )
    assert not source_scanner._looks_like_strategy_article(
        _arxiv_doc("KAN: Kolmogorov-Arnold Networks", _ML_ABSTRACT)
    )


def test_quant_finance_arxiv_paper_still_passes_the_text_gate():
    finance = _arxiv_doc(
        "Deep reinforcement learning for market-neutral portfolios",
        "We train an agent to trade a market-neutral portfolio of stocks and "
        "report the out-of-sample Sharpe ratio, excess return and drawdown from "
        "a backtest net of transaction cost. Empirical results document that the "
        "strategy beats a buy-and-hold benchmark across sample periods. " * 4,
        url="https://arxiv.org/abs/2607.18001",
    )
    assert source_scanner._looks_like_implementable_quant_research(finance)


def test_arxiv_subject_class_is_authoritative_in_both_directions(monkeypatch):
    monkeypatch.setenv("ARXIV_CATEGORY_CHECK", "1")
    monkeypatch.setitem(source_scanner._ARXIV_CATEGORY_CACHE, "2404.19756", ("cs.lg", "cs.ai", "stat.ml"))
    monkeypatch.setitem(source_scanner._ARXIV_CATEGORY_CACHE, "2607.19005", ("q-fin.st", "cs.ce"))
    assert source_scanner._arxiv_is_finance_classified("https://arxiv.org/abs/2404.19756") is False
    assert source_scanner._arxiv_is_finance_classified("https://arxiv.org/abs/2607.19005") is True
    # Non-arXiv hosts are never category-checked.
    assert source_scanner._arxiv_is_finance_classified("https://papers.ssrn.com/x") is None

    # A cs.LG paper is rejected even when its abstract is stuffed with market
    # vocabulary that would otherwise clear the text gate.
    disguised = _arxiv_doc(
        "A neural architecture evaluated on stock data",
        "We evaluate on stock market data and report portfolio Sharpe ratio, "
        "excess return, transaction cost and drawdown from a backtest. " * 6,
    )
    assert source_scanner._looks_like_implementable_quant_research(disguised) is False
    # ...and a q-fin paper is admitted without needing the keyword heuristics.
    terse = source_scanner.SourceDoc(
        url="https://arxiv.org/abs/2607.19005", title="Observable matrix dynamics",
        source="https://arxiv.org/list/q-fin/recent", fetched_at="",
        text="We track the spectrum of a fixed-size distance matrix over three decades. " * 10,
    )
    assert source_scanner._looks_like_implementable_quant_research(terse) is True


def test_arxiv_id_parsing_handles_versions_and_legacy_ids():
    assert source_scanner._arxiv_paper_id("https://arxiv.org/abs/2607.20002v1") == "2607.20002"
    assert source_scanner._arxiv_paper_id("http://arxiv.org/pdf/1406.2572") == "1406.2572"
    assert source_scanner._arxiv_paper_id("https://arxiv.org/abs/math/0605123") == "math/0605123"
    assert source_scanner._arxiv_paper_id("https://example.com/abs/1234.5678") == ""


def test_arxiv_category_check_fails_open_when_the_api_is_unreachable(monkeypatch):
    # An arXiv outage must degrade to the text gate, not reject every paper.
    monkeypatch.setenv("ARXIV_CATEGORY_CHECK", "1")
    monkeypatch.setattr(source_scanner, "_ARXIV_CATEGORY_CACHE", {})
    monkeypatch.setattr(source_scanner, "_ARXIV_API_MIN_INTERVAL", 0.0)
    monkeypatch.setattr(
        source_scanner, "_ARXIV_API_STATE", {"last_call": 0.0, "consecutive_failures": 0}
    )
    calls = []

    def _boom(url, timeout=12):
        calls.append(url)
        raise RuntimeError("arxiv is down")

    monkeypatch.setattr(source_scanner, "_request", _boom)
    assert source_scanner._arxiv_is_finance_classified("https://arxiv.org/abs/2607.19005") is None
    assert len(calls) == 2  # one retry, then give up
    # Repeated failures trip the breaker so a degraded arXiv cannot stall fills.
    for _ in range(source_scanner._ARXIV_API_MAX_FAILURES):
        source_scanner._arxiv_categories("2607.00001")
    before = len(calls)
    source_scanner._arxiv_categories("2607.00002")
    assert len(calls) == before
