"""Search-first article discovery frontier: query grid, producers, consumer.

No test in this module may touch the network. Producers are exercised through
their injection seams (transport=, session=, fetch_all=) or with the
network-touching helper (_resolve_grounding_uri / is_safe_source_url)
monkeypatched, exactly as the module docstring promises callers.
"""
from __future__ import annotations

import random

import article_search
import orchestrator
import source_scanner
import store
from source_scanner import SourceDoc


def _doc(number: int) -> SourceDoc:
    return SourceDoc(
        url=f"https://example.com/{number}", title=f"Article {number}",
        source="test", fetched_at="2026-06-27T00:00:00+00:00", text=f"strategy article {number}",
    )


GOOD_HTML = (
    "<html><head><title>Momentum Trading Strategy</title></head><body>"
    "<p>This momentum trading strategy uses moving average entry and exit "
    "signals with a stop loss and take profit to trade breakouts. "
    + ("Backtest results across a decade show consistent risk-adjusted returns. " * 8)
    + "</p>"
    '<a href="https://other.example.com/a-breakout-trading-strategy-guide">'
    "A breakout trading strategy guide</a>"
    "</body></html>"
)


# --- 1. query grid --------------------------------------------------------------

def test_build_query_formats_year_and_key_stays_qualifier_stable():
    import datetime as dt

    text, key = article_search.build_query("momentum", "ETF", "quantitative strategy blog {year}")
    year = dt.datetime.now(dt.timezone.utc).year

    assert str(year) in text
    assert "{year}" not in text
    # The key preserves the raw, UNformatted qualifier -- it never embeds the
    # resolved year, so it stays the same key regardless of what year the grid
    # is built in.
    assert key == "momentum|ETF|quantitative strategy blog {year}"


def test_query_grid_size_is_at_least_600_and_keys_unique():
    grid = article_search.iter_queries()
    broad_size = len(article_search.FAMILIES) * len(article_search.INSTRUMENTS) * len(article_search.QUALIFIERS)
    assert len(grid) == broad_size + len(article_search.HIGH_SIGNAL_QUERIES)
    assert len(grid) >= 600
    keys = {article_search.build_query(*combo)[1] for combo in grid}
    assert len(keys) == len(grid)  # every combo has a distinct key


def test_high_signal_queries_are_general_topics_not_domain_locks():
    material = " ".join(" ".join(query) for query in article_search.HIGH_SIGNAL_QUERIES).lower()
    assert "market microstructure" in material
    assert "econometric time series" in material
    assert "institutional quant research" in material
    assert "ssrn.com" not in material and "arxiv.org" not in material


# --- 2. pick_query yield-weighted sampling ---------------------------------------

def test_pick_query_every_key_reachable_with_empty_yield_table(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    rng = random.Random(42)
    grid_keys = {article_search.build_query(*combo)[1] for combo in article_search.iter_queries()}

    seen: set[str] = set()
    for _ in range(10_000):
        _, key = article_search.pick_query(db, rng=rng)
        seen.add(key)

    assert seen == grid_keys


def test_pick_query_prefers_higher_survival_rate(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    # Shrink the grid to exactly two combos so the weighting difference is not
    # diluted across the full ~600-key grid.
    monkeypatch.setattr(article_search, "FAMILIES", ["mean reversion", "momentum"])
    monkeypatch.setattr(article_search, "INSTRUMENTS", ["stocks"])
    monkeypatch.setattr(article_search, "QUALIFIERS", ["backtest results"])
    monkeypatch.setattr(article_search, "HIGH_SIGNAL_QUERIES", [])

    _, good_key = article_search.build_query("mean reversion", "stocks", "backtest results")
    _, bad_key = article_search.build_query("momentum", "stocks", "backtest results")

    conn = store.connect(db)
    conn.execute(
        "INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used) "
        "VALUES ('grounded', ?, 10, 8, '')",
        (good_key,),
    )
    conn.execute(
        "INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used) "
        "VALUES ('grounded', ?, 10, 0, '')",
        (bad_key,),
    )
    conn.commit()
    conn.close()

    rng = random.Random(7)
    good_count = bad_count = 0
    for _ in range(500):
        _, key = article_search.pick_query(db, rng=rng)
        if key == good_key:
            good_count += 1
        elif key == bad_key:
            bad_count += 1

    assert good_count > bad_count


def test_pick_query_mean_reversion_family_prior_biases_sampling(tmp_path, monkeypatch):
    # Track C: with EQUAL yields, the mean-reversion family prior tips sampling
    # toward the higher-frequency family (which clears the trade gate + beats a
    # bull benchmark on risk-adjusted terms more readily).
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(article_search, "FAMILIES", ["mean reversion", "momentum"])
    monkeypatch.setattr(article_search, "INSTRUMENTS", ["stocks"])
    monkeypatch.setattr(article_search, "QUALIFIERS", ["backtest results"])
    monkeypatch.setattr(article_search, "HIGH_SIGNAL_QUERIES", [])
    monkeypatch.setenv("MEAN_REVERSION_FAMILY_PRIOR", "3.0")

    _, mr_key = article_search.build_query("mean reversion", "stocks", "backtest results")
    _, mo_key = article_search.build_query("momentum", "stocks", "backtest results")
    rng = random.Random(11)
    mr = mo = 0
    for _ in range(600):
        _, key = article_search.pick_query(db, rng=rng)
        if key == mr_key:
            mr += 1
        elif key == mo_key:
            mo += 1
    assert mr > mo


def test_mean_reversion_family_prior_disabled_at_one(monkeypatch):
    monkeypatch.setenv("MEAN_REVERSION_FAMILY_PRIOR", "1")
    assert article_search._mean_reversion_family_prior() == 1.0
    monkeypatch.setenv("MEAN_REVERSION_FAMILY_PRIOR", "garbage")
    assert article_search._mean_reversion_family_prior() == 1.6  # fallback default


def test_pick_query_uses_each_producers_own_yield_lane(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    monkeypatch.setattr(article_search, "FAMILIES", ["mean reversion", "momentum"])
    monkeypatch.setattr(article_search, "INSTRUMENTS", ["stocks"])
    monkeypatch.setattr(article_search, "QUALIFIERS", ["backtest results"])
    monkeypatch.setattr(article_search, "HIGH_SIGNAL_QUERIES", [])

    _, key_a = article_search.build_query("mean reversion", "stocks", "backtest results")
    _, key_b = article_search.build_query("momentum", "stocks", "backtest results")

    # Opposite winners per producer: key_a pans out on GitHub, key_b in
    # grounded search. Each lane must follow its OWN survivals.
    conn = store.connect(db)
    for producer, good, bad in (("github", key_a, key_b), ("grounded", key_b, key_a)):
        conn.execute(
            "INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used) "
            "VALUES (?, ?, 10, 8, '')",
            (producer, good),
        )
        conn.execute(
            "INSERT INTO frontier_yield (producer, query, urls_added, urls_survived, last_used) "
            "VALUES (?, ?, 10, 0, '')",
            (producer, bad),
        )
    conn.commit()
    conn.close()

    rng = random.Random(11)
    counts = {"github": {key_a: 0, key_b: 0}, "grounded": {key_a: 0, key_b: 0}}
    for producer in ("github", "grounded"):
        for _ in range(500):
            _, key = article_search.pick_query(db, rng=rng, producer=producer)
            counts[producer][key] += 1

    assert counts["github"][key_a] > counts["github"][key_b]
    assert counts["grounded"][key_b] > counts["grounded"][key_a]


def test_produce_github_picks_query_from_its_own_lane(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    seen = {}

    def fake_pick(db, rng=None, producer="grounded"):
        seen["producer"] = producer
        return ("momentum stocks backtest results", "momentum|stocks|backtest results")

    monkeypatch.setattr(article_search, "pick_query", fake_pick)
    session = _FakeGithubSession(_FakeGithubResponse(200, {"items": []}))

    article_search.produce_github(db, session=session)

    assert seen["producer"] == "github"


# --- 3. frontier_add --------------------------------------------------------------

def test_frontier_add_dedupes_variants_and_skips_known_source_docs(tmp_path):
    db = str(tmp_path / "results.db")
    conn = store.connect(db)
    known = SourceDoc(
        url="https://known.example.com/a", title="Known", source="x",
        fetched_at="", text="already scanned",
    )
    store.log_source_docs(conn, [known], status="scanned")
    conn.close()

    urls = [
        "https://new.example.com/a",
        "https://new.example.com/a/",       # trailing slash -> same url_key
        "https://new.example.com/a#frag",   # fragment -> same url_key
        "https://known.example.com/a",      # already in source_docs -> skipped
    ]
    added = store.frontier_add(db, urls, producer="grounded", query="qkey")

    assert added == 1
    pending = store.frontier_pending(db, limit=10)
    assert len(pending) == 1
    assert pending[0]["url"] in urls[:3]
    assert store.frontier_yield_weights(db)[("grounded", "qkey")] == (1, 0)


# --- 4/5. produce_grounded --------------------------------------------------------

def _reset_grounded_state(monkeypatch):
    """Grounded quota-parking state is module-level; reset it so tests are
    order-independent."""
    monkeypatch.setattr(article_search, "_grounded_dead_until", None)
    monkeypatch.setattr(article_search, "_grounded_calls_today", 0)
    monkeypatch.setattr(article_search, "_grounded_calls_day", None)


def test_produce_grounded_happy_path_filters_unsafe_and_index_urls(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _reset_grounded_state(monkeypatch)

    chunks = [
        {"uri": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc", "title": "Redirect"},
        {"uri": "https://goodsite.example.com/a-momentum-rotation-system", "title": "Direct"},
        {"uri": "http://localhost/x", "title": "Unsafe"},
        {"uri": "https://x.com/blog", "title": "Index"},
    ]

    captured = {}

    def fake_transport(model, system, prompt):
        captured.update(model=model, prompt=prompt)
        return chunks

    def fake_resolve(uri):
        if "vertexaisearch" in uri:
            return "https://resolved.example.com/a-breakout-strategy-guide"
        return uri

    monkeypatch.setattr(article_search, "_resolve_grounding_uri", fake_resolve)
    monkeypatch.setattr(article_search, "grounded_available", lambda: True)
    monkeypatch.setattr(source_scanner, "is_safe_source_url", lambda url: "localhost" not in url)

    urls = article_search.produce_grounded(db, workflow_id="A", transport=fake_transport)

    assert set(urls) == {
        "https://resolved.example.com/a-breakout-strategy-guide",
        "https://goodsite.example.com/a-momentum-rotation-system",
    }
    assert captured["model"] == "gemini-3.8-flash"
    assert "exactly four distinct" in captured["prompt"]
    pending = store.frontier_pending(db, limit=10)
    assert {row["url"] for row in pending} == set(urls)
    assert all(row["producer"] == "grounded" for row in pending)


def test_produce_grounded_quota_failure_disables_grounded_for_the_day(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _reset_grounded_state(monkeypatch)

    calls = {"n": 0}

    def boom(model, system, prompt):
        calls["n"] += 1
        raise RuntimeError("429 RESOURCE_EXHAUSTED: quota exceeded")

    first = article_search.produce_grounded(db, workflow_id="A", transport=boom)
    assert first == []
    assert calls["n"] == 1
    assert article_search.grounded_available() is False

    second = article_search.produce_grounded(db, workflow_id="A", transport=boom)
    assert second == []
    assert calls["n"] == 1  # gate short-circuited: no second transport call


def test_grounded_daily_cap_parks_after_budget_spent(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _reset_grounded_state(monkeypatch)
    monkeypatch.setenv("GROUNDED_CALLS_PER_DAY", "1")

    calls = {"n": 0}

    def fake_transport(model, system, prompt):
        calls["n"] += 1
        return []

    # The first (and only budgeted) call still goes through the transport...
    first = article_search.produce_grounded(db, workflow_id="A", transport=fake_transport)
    assert first == []
    assert calls["n"] == 1
    # ...and spends the whole daily budget, parking grounded for the UTC day.
    assert article_search.grounded_available() is False

    second = article_search.produce_grounded(db, workflow_id="A", transport=fake_transport)
    assert second == []
    assert calls["n"] == 1  # daily cap short-circuited: transport untouched


# --- 6. produce_github -------------------------------------------------------------

class _FakeGithubResponse:
    def __init__(self, status_code=200, payload=None, headers=None):
        self.status_code = status_code
        self._payload = payload or {}
        self.headers = headers or {}

    def raise_for_status(self):
        pass

    def json(self):
        return self._payload


class _FakeGithubSession:
    def __init__(self, response):
        self.response = response
        self.calls: list[str] = []

    def get(self, url, headers=None, timeout=None):
        self.calls.append(url)
        return self.response


def test_github_search_query_uses_discriminating_terms_not_boilerplate():
    # Broad grid key: family + terse instrument, boilerplate qualifier dropped,
    # repo-quality qualifiers appended.
    q = article_search._github_search_query("momentum|index|backtest results")
    assert q.startswith("momentum index ")
    assert "backtest results" not in q.split("in:")[0]
    assert "in:name,description,readme" in q and "stars:>2" in q and "fork:false" in q
    # High-signal key: the second component is a long doc-type phrase, so only the
    # family topic is kept as the core search term.
    q2 = article_search._github_search_query(
        "market microstructure order flow|academic working paper|empirical signal"
    )
    assert q2.startswith("market microstructure order flow in:")
    # Year placeholder never leaks into the query.
    assert "{year}" not in article_search._github_search_query("gap trading|futures|strategy performance {year}")


def test_produce_github_inserts_repo_urls(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    payload = {"items": [
        {"html_url": "https://github.com/foo/bar",
         "description": "momentum trading strategy backtests"},
        {"html_url": "https://github.com/baz/qux",
         "topics": ["quant", "mean-reversion"]},
    ]}
    session = _FakeGithubSession(_FakeGithubResponse(200, payload))

    urls = article_search.produce_github(db, session=session)

    assert urls == ["https://github.com/foo/bar", "https://github.com/baz/qux"]
    assert len(session.calls) == 1  # at most one call per invocation
    pending = store.frontier_pending(db, limit=10)
    assert {row["url"] for row in pending} == set(urls)
    assert all(row["producer"] == "github" for row in pending)


def test_produce_github_drops_link_dumps_and_untopical_repos(tmp_path):
    """The observed failure mode: repo search filled the frontier with
    bot-refreshed star dumps and directories instead of strategy projects."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    payload = {"items": [
        # Link dumps -- on-topic words, but nothing to read.
        {"html_url": "https://github.com/dick318/awesome-stars",
         "full_name": "dick318/awesome-stars", "description": "my starred trading repos"},
        {"html_url": "https://github.com/johe123qwe/github-trending",
         "full_name": "johe123qwe/github-trending", "description": "daily trending quant repos"},
        {"html_url": "https://github.com/pulkitxm/claude-directory",
         "full_name": "pulkitxm/claude-directory", "description": "a directory of trading skills"},
        # No self-description at all.
        {"html_url": "https://github.com/someone/scratch", "full_name": "someone/scratch"},
        # Off-topic.
        {"html_url": "https://github.com/drwiiche/google-trend-morocco",
         "description": "scrape google trends for morocco"},
        # The one real project.
        {"html_url": "https://github.com/quantguy/pairs-lab",
         "full_name": "quantguy/pairs-lab",
         "description": "statistical arbitrage pairs strategy with walk-forward backtests"},
    ]}
    session = _FakeGithubSession(_FakeGithubResponse(200, payload))

    urls = article_search.produce_github(db, session=session)

    assert urls == ["https://github.com/quantguy/pairs-lab"]
    assert {row["url"] for row in store.frontier_pending(db, limit=10)} == set(urls)


def test_produce_github_caps_how_many_repos_it_queues(tmp_path):
    """A backup producer must not out-supply keyless web discovery: one search
    used to queue all 30 hits, which is how repos came to dominate the frontier."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    payload = {"items": [
        {"html_url": f"https://github.com/quant/strategy-{n}",
         "description": "momentum trading strategy backtest"}
        for n in range(30)
    ]}
    session = _FakeGithubSession(_FakeGithubResponse(200, payload))

    urls = article_search.produce_github(db, session=session)

    assert len(urls) == article_search._GITHUB_URLS_PER_SEARCH < 30
    assert store.frontier_pending_count(db) == len(urls)


def test_github_search_does_not_rank_by_recency(tmp_path):
    """sort=updated ranked bot-repushed link dumps above real projects."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    session = _FakeGithubSession(_FakeGithubResponse(200, {"items": []}))

    article_search.produce_github(db, session=session)

    assert "sort=updated" not in session.calls[0]


def test_produce_github_rate_limited_returns_empty(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    session = _FakeGithubSession(_FakeGithubResponse(403, {}))

    urls = article_search.produce_github(db, session=session)

    assert urls == []
    assert store.frontier_pending_count(db) == 0


def test_produce_github_records_its_search_rate_limit_bucket(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("TELEMETRY_DB", db)
    headers = {
        "X-RateLimit-Resource": "search",
        "X-RateLimit-Limit": "30",
        "X-RateLimit-Remaining": "17",
        "X-RateLimit-Used": "13",
        "X-RateLimit-Reset": "1700000000",
    }
    session = _FakeGithubSession(_FakeGithubResponse(200, {"items": []}, headers=headers))

    article_search.produce_github(db, session=session)

    conn = store.connect(db)
    row = conn.execute(
        "SELECT resource, limit_val, remaining, used FROM github_rate_limit"
    ).fetchone()
    assert row == ("search", 30, 17, 13)


# --- 7. harvest_links ---------------------------------------------------------------

def test_harvest_links_keeps_only_cross_domain_strategy_anchored_articles():
    html = """
    <html><body>
      <a href="/about">About us</a>
      <a href="/tag/momentum">Momentum tag</a>
      <a href="https://blog.example.com/a-momentum-trading-strategy">A momentum trading strategy</a>
      <a href="/a-local-momentum-article-page">Local strategy article (same domain)</a>
      <a href="https://blog.example.com/contact">Contact</a>
    </body></html>
    """
    links = article_search.harvest_links("https://source.example.com/index", html)

    assert links == ["https://blog.example.com/a-momentum-trading-strategy"]


def test_pull_source_docs_harvests_links_only_from_gated_pages(tmp_path, monkeypatch):
    """Link harvest only runs for pages that pass the strategy gate.

    A fetched page that FAILS _looks_like_strategy_article should NOT have its
    links harvested and added to the frontier. Only pages that PASS the gate
    should contribute links to the link_graph producer.
    """
    db = str(tmp_path / "results.db")
    store.connect(db)

    gated_url = "https://goodsite.example.com/a-momentum-trading-strategy-guide"
    rejected_url = "https://junksite.example.com/thin-page-about-trading"

    store.frontier_add(db, [gated_url], producer="grounded", query="qkey1")
    store.frontier_add(db, [rejected_url], producer="grounded", query="qkey2")

    # gated_url will pass the strategy gate (GOOD_HTML has lots of content)
    # rejected_url will fail the gate (JUNK_HTML is too thin/low-content)
    JUNK_HTML = (
        "<html><head><title>Trading</title></head><body>"
        "<p>Some trading thoughts.</p>"
        '<a href="https://junklink.example.com/spam-strategy">Spam strategy</a>'
        "</body></html>"
    )

    def fake_fetch_all(urls):
        result = []
        for u in urls:
            if u == gated_url:
                result.append((u, GOOD_HTML))
            elif u == rejected_url:
                result.append((u, JUNK_HTML))
            else:
                result.append((u, None))
        return result

    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=10, workflow_id="A", use_gemini=False, fetch_all=fake_fetch_all,
    )

    # Only the gated page should be returned as a doc
    assert len(docs) == 1
    assert docs[0].url == gated_url

    # Check frontier: gated page should have harvested links, rejected should not
    harvested = store.frontier_pending(db, limit=50, producers=("link_graph",))
    harvested_urls = {row["url"] for row in harvested}

    # The good page's links (from GOOD_HTML) should be in frontier
    assert any(row["url"].endswith("a-breakout-trading-strategy-guide") for row in harvested)

    # The junk page's links (the "Spam strategy" link) should NOT be harvested
    assert "https://junklink.example.com/spam-strategy" not in harvested_urls


# --- 8. pull_source_docs end-to-end --------------------------------------------------

def test_pull_source_docs_end_to_end(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    good_url = "https://goodsite.example.com/a-momentum-trading-strategy-guide"
    dead_url = "https://deadsite.example.com/a-vanished-trading-strategy-page"
    store.frontier_add(db, [good_url], producer="grounded", query="qkey1")
    store.frontier_add(db, [dead_url], producer="grounded", query="qkey2")

    def fake_fetch_all(urls):
        return [(u, GOOD_HTML if u == good_url else None) for u in urls]

    # Top-up must not touch the network: the pending count (2) is below the
    # top-up target, so without this stub the loop would call produce_github
    # for real. use_gemini=False already keeps produce_grounded out of it.
    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=1, workflow_id="A", use_gemini=False, fetch_all=fake_fetch_all,
    )

    assert len(docs) == 1
    doc = docs[0]
    assert doc.url == good_url
    assert doc.title == "Momentum Trading Strategy"
    assert doc.source == "https://goodsite.example.com"

    conn = store.connect(db)
    try:
        status_by_url = {row[0]: row[1] for row in conn.execute("SELECT url, status FROM frontier").fetchall()}
    finally:
        conn.close()
    assert status_by_url[good_url] == "fetched"
    assert status_by_url[dead_url] == "dead"

    weights = store.frontier_yield_weights(db)
    assert weights[("grounded", "qkey1")][1] == 1  # urls_survived bumped

    harvested = store.frontier_pending(db, limit=10, producers=("link_graph",))
    assert any(row["url"].endswith("a-breakout-trading-strategy-guide") for row in harvested)


def test_pull_source_docs_early_stops_and_reverts_surplus_to_pending(tmp_path, monkeypatch):
    """Validated articles beyond `count` must be handed back, not stranded.

    With count=4 the chunk size is 8 and the pending pull is 16: the first
    chunk is fetched (4 collected, 4 surplus reverted to 'pending' with
    consumed_at cleared and NO survival credit) and the second chunk is never
    fetched at all.
    """
    db = str(tmp_path / "results.db")
    store.connect(db)

    urls = [f"https://site{n}.example.com/a-momentum-trading-strategy-guide" for n in range(10)]
    store.frontier_add(db, urls, producer="grounded", query="qkey")

    fetch_calls: list[list[str]] = []

    def fake_fetch_all(batch):
        batch = list(batch)
        fetch_calls.append(batch)
        return [(u, GOOD_HTML) for u in batch]

    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=4, workflow_id="A", use_gemini=False, fetch_all=fake_fetch_all,
    )

    assert len(docs) == 4
    # Early-stop: only the first chunk (8 of 10) was ever fetched.
    assert len(fetch_calls) == 1
    assert len(fetch_calls[0]) == 8

    conn = store.connect(db)
    try:
        rows = conn.execute(
            "SELECT status, consumed_at FROM frontier WHERE producer = 'grounded'"
        ).fetchall()
    finally:
        conn.close()
    statuses = [row[0] for row in rows]
    assert statuses.count("fetched") == 4
    # 4 fetched-but-surplus reverted + 2 never fetched -> all 'pending'.
    assert statuses.count("pending") == 6
    assert all(row[1] == "" for row in rows if row[0] == "pending")  # consumed_at cleared
    # Survival credit only for the docs actually served.
    assert store.frontier_yield_weights(db)[("grounded", "qkey")][1] == 4


def test_pull_source_docs_known_docs_marked_fetched_but_do_not_count(tmp_path, monkeypatch):
    """A gated doc the DB already terminally knows is consumed ('fetched') but
    must not count toward `count` -- claiming would drop it anyway."""
    db = str(tmp_path / "results.db")
    store.connect(db)

    known_url = "https://known.example.com/a-momentum-trading-strategy-guide"
    fresh_url = "https://fresh.example.com/a-momentum-trading-strategy-guide"
    # The parsed doc's hash is sha256(url|title); pre-log the known article
    # terminally under the exact url+title GOOD_HTML parses to.
    conn = store.connect(db)
    store.log_source_docs(
        conn,
        [SourceDoc(url=known_url, title="Momentum Trading Strategy",
                   source="x", fetched_at="", text="x")],
        status="used",
    )
    conn.close()
    # frontier_add skips exact source_docs.url matches; force-insert the known
    # URL to simulate it arriving through a normalization variant.
    conn = store.connect(db)
    conn.execute(
        "INSERT INTO frontier (url, url_key, producer, query, status, discovered_at) "
        "VALUES (?, ?, 'grounded', 'qknown', 'pending', 'ts')",
        (known_url, store.frontier_url_key(known_url) + "?v=1"),
    )
    conn.commit()
    conn.close()
    store.frontier_add(db, [fresh_url], producer="grounded", query="qfresh")

    def fake_fetch_all(batch):
        return [(u, GOOD_HTML) for u in batch]

    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=1, workflow_id="A", use_gemini=False, fetch_all=fake_fetch_all,
    )

    assert [doc.url for doc in docs] == [fresh_url]
    conn = store.connect(db)
    try:
        status_by_url = {
            row[0]: row[1]
            for row in conn.execute("SELECT url, status FROM frontier WHERE producer='grounded'").fetchall()
        }
    finally:
        conn.close()
    # Both rows were consumed, but only the fresh one counted and survived.
    assert status_by_url[known_url] == "fetched"
    assert status_by_url[fresh_url] == "fetched"
    weights = store.frontier_yield_weights(db)
    assert weights[("grounded", "qfresh")][1] == 1
    assert weights.get(("grounded", "qknown"), (0, 0))[1] == 0


def test_pull_source_docs_skips_github_when_article_rows_suffice(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    article_url = "https://goodsite.example.com/a-momentum-trading-strategy-guide"
    repo_url = "https://github.com/foo/bar"
    store.frontier_add(db, [article_url], producer="grounded", query="qkey")
    store.frontier_add(db, [repo_url], producer="github", query="gkey")

    def never_expand(*_a, **_kw):
        raise AssertionError("github expansion must not run when article rows cover count")

    monkeypatch.setattr(source_scanner, "_github_article_docs", never_expand)
    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=1, workflow_id="A", use_gemini=False,
        fetch_all=lambda urls: [(u, GOOD_HTML) for u in urls],
    )

    assert [doc.url for doc in docs] == [article_url]
    conn = store.connect(db)
    try:
        repo_status = conn.execute(
            "SELECT status FROM frontier WHERE url = ?", (repo_url,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert repo_status == "pending"  # untouched, available for a later fill


def test_github_expansion_docs_pay_the_content_quality_gate(tmp_path, monkeypatch):
    """README expansions used to bypass article_quality entirely, so repo
    boilerplate reached research while ordinary web articles were being gated."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    repo_url = "https://github.com/foo/bar"
    store.frontier_add(db, [repo_url], producer="github", query="gkey")

    junk = SourceDoc(
        url=repo_url, title="foo/bar README", source=repo_url,
        fetched_at="2026-07-25T00:00:00+00:00",
        text=("Install with pip install foo. See the docs for the trading strategy "
              "config options and the entry point. " * 12),
    )
    monkeypatch.setattr(
        source_scanner, "_github_article_docs", lambda *_a, **_kw: [junk],
    )
    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])
    monkeypatch.setattr(article_search, "_quality_verdict", lambda *_a, **_kw: (False, 0.0))

    docs = article_search.pull_source_docs(
        db, count=1, workflow_id="A", use_gemini=False,
        fetch_all=lambda urls: [(u, GOOD_HTML) for u in urls],
    )

    assert docs == []
    conn = store.connect(db)
    try:
        status = conn.execute(
            "SELECT status FROM frontier WHERE url = ?", (repo_url,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert status == "rejected"


def test_four_url_gemini_batches_fill_summarizer_without_github(tmp_path, monkeypatch):
    # Grounded search is opt-in now that keyless web discovery is the primary
    # producer; this test covers the operator who turns it back on.
    monkeypatch.setenv("GROUNDED_SEARCH", "1")
    db = str(tmp_path / "results.db")
    store.connect(db)
    calls = {"gemini": 0, "github": 0}

    def fake_grounded(db, **_kwargs):
        batch = calls["gemini"]
        calls["gemini"] += 1
        urls = [
            f"https://research.example.com/strategy-article-{batch}-{idx}"
            for idx in range(4)
        ]
        store.frontier_add(db, urls, producer="grounded", query=f"q{batch}")
        return urls

    def unexpected_github(*_args, **_kwargs):
        calls["github"] += 1
        return []

    monkeypatch.setattr(article_search, "grounded_available", lambda: True)
    monkeypatch.setattr(article_search, "produce_grounded", fake_grounded)
    monkeypatch.setattr(article_search, "produce_github", unexpected_github)

    docs = article_search.pull_source_docs(
        db,
        count=4,
        workflow_id="A",
        use_gemini=True,
        fetch_all=lambda urls: [(url, GOOD_HTML) for url in urls],
    )

    assert len(docs) == 4
    assert calls == {"gemini": 2, "github": 0}


def test_pull_source_docs_expands_github_capped_to_the_shortfall(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    repo_url = "https://github.com/foo/bar"
    store.frontier_add(db, [repo_url], producer="github", query="gkey")

    gh_doc = SourceDoc(
        url="https://blog.example.com/a-momentum-strategy-writeup",
        title="A momentum strategy writeup", source=repo_url,
        fetched_at="",
        # Real prose, not a repeated phrase: the content quality gate now runs on
        # repo expansions too, and it rejects degenerate/spun text.
        text=(
            "This momentum strategy ranks the S&P 500 universe on 12-month "
            "returns and rebalances monthly. Entry is at the open after the "
            "signal fires; the exit rule closes any position whose 20-day "
            "z-score falls below -1. A 2% stop loss caps single-name risk. "
            "Backtest results from 2005 through 2024 on daily bars show a "
            "Sharpe of 0.94, maximum drawdown of 18%, profit factor 1.4, and "
            "roughly 340 out-of-sample trades after 5 bps of transaction "
            "costs. Walk-forward analysis across six folds keeps expectancy "
            "positive, though degradation versus the in-sample equity curve "
            "is visible during the 2018 volatility regime. " * 3
        ),
    )
    seen = {}

    def fake_expand(url, max_pages):
        seen["url"] = url
        seen["max_pages"] = max_pages
        return [gh_doc]

    monkeypatch.setattr(source_scanner, "_github_article_docs", fake_expand)
    monkeypatch.setattr(article_search, "produce_github", lambda db, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=2, workflow_id="A", use_gemini=False,
        fetch_all=lambda urls: [(u, None) for u in urls],
    )

    # No article rows contributed, so the whole shortfall (2) goes to the repo.
    assert seen == {"url": repo_url, "max_pages": 2}
    assert [doc.url for doc in docs] == [gh_doc.url]
    conn = store.connect(db)
    try:
        repo_status = conn.execute(
            "SELECT status FROM frontier WHERE url = ?", (repo_url,)
        ).fetchone()[0]
    finally:
        conn.close()
    assert repo_status == "fetched"
    assert store.frontier_yield_weights(db)[("github", "gkey")][1] == 1


# --- 10. orchestrator integration ----------------------------------------------------

def test_orchestrator_scan_prefers_frontier_when_enabled(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SEARCH_FRONTIER", "1")

    fake_docs = [_doc(1), _doc(2)]
    monkeypatch.setattr(article_search, "pull_source_docs", lambda **_kw: fake_docs)

    def boom(**_kwargs):
        raise AssertionError("legacy scan_sources must not run when the frontier supplies docs")

    monkeypatch.setattr(orchestrator, "scan_sources", boom)

    result = orchestrator._scan_new_source_docs(
        db=db, sources=None, max_pages_per_source=1, max_sources_per_cycle=1, count=2,
    )

    assert {d.url for d in result} == {d.url for d in fake_docs}


def test_orchestrator_scan_falls_back_to_legacy_when_frontier_disabled(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SEARCH_FRONTIER", "0")

    called = {"n": 0}

    def fake_pull(**_kw):
        called["n"] += 1
        return []

    monkeypatch.setattr(article_search, "pull_source_docs", fake_pull)
    monkeypatch.setattr(orchestrator, "scan_sources", lambda **_kwargs: [_doc(1)])

    result = orchestrator._scan_new_source_docs(
        db=db, sources=None, max_pages_per_source=1, max_sources_per_cycle=1, count=1,
    )

    assert called["n"] == 0  # frontier not even attempted when disabled
    assert [d.url for d in result] == ["https://example.com/1"]


def test_orchestrator_scan_falls_back_when_enabled_frontier_is_empty(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SEARCH_FRONTIER", "1")
    monkeypatch.setattr(article_search, "pull_source_docs", lambda **_kw: [])
    seen = {}

    def legacy(**kwargs):
        seen["sources"] = list(kwargs["sources"])
        return [_doc(1)]

    monkeypatch.setattr(orchestrator, "scan_sources", legacy)
    result = orchestrator._scan_new_source_docs(
        db=db, sources=None, max_pages_per_source=1, max_sources_per_cycle=1, count=1,
    )
    assert [doc.url for doc in result] == ["https://example.com/1"]
    assert seen["sources"]  # high-signal + original rotating pool was supplied


# --- 6. background frontier supply ----------------------------------------------

def test_background_supply_tops_the_frontier_up_to_its_target(tmp_path, monkeypatch):
    # Provider pacing (5-20s between calls) is why the buffer is built off the
    # critical path: a fill must not wait on it.
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("WEB_DISCOVERY", "1")
    monkeypatch.setenv("FRONTIER_BACKGROUND_SUPPLY", "1")
    monkeypatch.setenv("FRONTIER_TARGET_PENDING", "3")
    monkeypatch.setenv("FRONTIER_BACKGROUND_PASSES", "5")

    passes = {"n": 0}

    def fake_produce_web(_db, **_kwargs):
        passes["n"] += 1
        urls = [f"https://example.com/bg-{passes['n']}"]
        store.frontier_add(_db, urls, producer="web:test", query="q")
        return urls

    monkeypatch.setattr(article_search, "produce_web", fake_produce_web)

    assert article_search.start_background_supply(db) is True
    article_search._supply_thread.join(timeout=10)

    assert store.frontier_pending_count(db) == 3
    assert passes["n"] == 3  # stops at the target, does not spend the whole budget


def test_background_supply_stops_when_a_pass_finds_nothing(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("WEB_DISCOVERY", "1")
    monkeypatch.setenv("FRONTIER_BACKGROUND_SUPPLY", "1")
    monkeypatch.setenv("FRONTIER_TARGET_PENDING", "10")
    monkeypatch.setenv("FRONTIER_BACKGROUND_PASSES", "5")
    passes = {"n": 0}

    def barren(_db, **_kwargs):
        passes["n"] += 1
        return []

    monkeypatch.setattr(article_search, "produce_web", barren)
    article_search.start_background_supply(db)
    article_search._supply_thread.join(timeout=10)

    assert passes["n"] == 1  # a dry pass will not do better on the next try


def test_background_supply_is_off_when_web_discovery_is_disabled(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("FRONTIER_BACKGROUND_SUPPLY", "1")
    monkeypatch.setenv("WEB_DISCOVERY", "0")
    assert article_search.start_background_supply(db) is False
