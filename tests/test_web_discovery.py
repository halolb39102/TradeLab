"""Keyless discovery engine: ranking, robots, feeds, reputation, wiring.

Network-free: every provider/session is injected, and the SSRF host resolution
inside ``is_safe_source_url`` is stubbed (example.com subdomains do not resolve).
"""
from __future__ import annotations

import random

import pytest

import article_quality
import article_search
import source_scanner
import store
import web_discovery
import web_search
from web_search import SearchHit


@pytest.fixture(autouse=True)
def _discovery_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_DISCOVERY", "1")
    monkeypatch.setenv("RESPECT_ROBOTS", "0")  # per-test opt-in below
    monkeypatch.setattr(
        source_scanner, "is_safe_source_url",
        lambda url: str(url).startswith(("http://", "https://")),
    )
    article_quality.reset_model(tmp_path / "prefilter_model.json")
    web_discovery.reset_robots_cache()
    web_search.reset_breakers()
    yield
    web_discovery.reset_robots_cache()
    web_search.reset_breakers()


class FakeResponse:
    def __init__(self, text="", status_code=200, payload=None, headers=None):
        self.text = text
        self.status_code = status_code
        self._payload = payload
        self.headers = headers or {}

    def json(self):
        return self._payload


class FakeSession:
    def __init__(self, routes: dict | None = None, default=None):
        self.routes = routes or {}
        self.default = default
        self.calls: list[str] = []

    def get(self, url, **kwargs):
        self.calls.append(url)
        for prefix, response in self.routes.items():
            if url.startswith(prefix):
                return response
        if self.default is None:
            raise AssertionError(f"unexpected request to {url}")
        return self.default


def _article_html(title: str = "A momentum strategy") -> str:
    """A realistic strategy write-up: both sides of the trade, numeric
    parameters, measured results, varied prose (verbatim repetition is itself a
    rejected shape, so a repeated fixture would exercise the wrong path)."""
    return (
        f"<html><head><title>{title}</title></head><body><p>"
        "This breakout system trades liquid index futures on daily bars between "
        "2004 and 2024. Entry: go long when the close exceeds the highest high "
        "of the prior 20 sessions while the 100-day slope is positive. Exit: "
        "sell when price closes beneath a 2 ATR trailing stop loss, or after 60 "
        "sessions without a new high. Position sizing risks 0.75% of equity per "
        "trade, scaled by realized volatility over the previous month. "
        "Measured results: Sharpe 1.18, CAGR 9.4%, maximum drawdown 16.8%, win "
        "rate 41%, profit factor 1.7, and an out-of-sample window starting in "
        "2018 that retains most of the edge. Commissions of 5 basis points per "
        "side plus half the quoted spread are charged on every fill. "
        "Sensitivity: shortening the breakout window below 15 sessions raises "
        "turnover sharply without improving expectancy, while lengthening it "
        "past 40 leaves too few trades to judge. Removing the slope filter costs "
        "roughly a third of risk-adjusted performance, concentrated in choppy "
        "regimes such as 2015 and the second half of 2018. Execution notes: "
        "orders are assumed filled at the next open, and gap risk around "
        "scheduled macro releases explains the fattest left tail in the "
        "distribution of trade outcomes."
        "</p></body></html>"
    )


def _hit(url, title="A mean reversion strategy with entry and exit rules",
         snippet="Backtest results 2005-2024: Sharpe 1.2, drawdown 14%, RSI entry.", **kw):
    return SearchHit(url=url, title=title, snippet=snippet, provider="test", **kw)


# --- 1. robots.txt ----------------------------------------------------------------

def test_robots_disallow_is_honoured(monkeypatch):
    monkeypatch.setenv("RESPECT_ROBOTS", "1")
    session = FakeSession(default=FakeResponse("User-agent: *\nDisallow: /private/\n"))

    assert web_discovery.robots_allowed("https://site.example.com/public/a", session=session)
    assert not web_discovery.robots_allowed("https://site.example.com/private/a", session=session)
    # robots.txt is fetched once per host, then cached.
    assert len(session.calls) == 1


def test_missing_robots_txt_is_permissive(monkeypatch):
    monkeypatch.setenv("RESPECT_ROBOTS", "1")
    session = FakeSession(default=FakeResponse("", status_code=404))

    assert web_discovery.robots_allowed("https://site.example.com/a", session=session)


def test_unreachable_robots_txt_does_not_block_discovery(monkeypatch):
    monkeypatch.setenv("RESPECT_ROBOTS", "1")

    class Broken:
        def get(self, *a, **kw):
            raise RuntimeError("dns failure")

    assert web_discovery.robots_allowed("https://site.example.com/a", session=Broken())


def test_robots_can_be_switched_off(monkeypatch):
    monkeypatch.setenv("RESPECT_ROBOTS", "0")

    class Never:
        def get(self, *a, **kw):
            raise AssertionError("robots must not be fetched when disabled")

    assert web_discovery.robots_allowed("https://site.example.com/private/a", session=Never())


def test_disallowed_candidates_are_not_queued(tmp_path, monkeypatch):
    monkeypatch.setenv("RESPECT_ROBOTS", "1")
    db = str(tmp_path / "results.db")
    store.connect(db)
    session = FakeSession(default=FakeResponse("User-agent: *\nDisallow: /\n"))

    queued = web_discovery.queue_candidates(
        db, [_hit("https://blocked.example.com/a-momentum-strategy-writeup")],
        producer="web:test", session=session,
    )

    assert queued == []
    assert store.frontier_pending_count(db) == 0


# --- 2. ranking and queueing -------------------------------------------------------

def test_queue_candidates_scores_ranks_and_records_domains(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        _hit("https://strong.example.com/a-mean-reversion-strategy-with-rules"),
        _hit("https://weak.example.com/a-general-market-thoughts-page",
             title="Some market thoughts", snippet="A few opinions about markets."),
    ]

    queued = web_discovery.queue_candidates(db, hits, producer="web:test", query="qkey")

    assert "https://strong.example.com/a-mean-reversion-strategy-with-rules" in queued
    rows = store.frontier_pending(db, best_first=True)
    assert rows[0]["url"] == "https://strong.example.com/a-mean-reversion-strategy-with-rules"
    assert rows[0]["score"] > 0
    reputation = store.domain_reputation(db)
    assert reputation["strong.example.com"]["candidates"] == 1


def test_queue_candidates_drops_hard_rejects_and_below_threshold_hits(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        _hit("https://www.youtube.com/watch?v=abc", title="Momentum strategy explained"),
        _hit("https://blog.example.com/", title="Home", snippet=""),
        _hit("https://blog.example.com/my-trading-vlog-episode-3",
             title="Trading vlog episode 3", snippet="live trading"),
    ]

    assert web_discovery.queue_candidates(db, hits, producer="web:test") == []
    assert store.frontier_pending_count(db) == 0


def test_queue_candidates_canonicalizes_and_dedupes(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        _hit("https://blog.example.com/a-momentum-strategy-writeup?utm_source=x"),
        _hit("https://blog.example.com/a-momentum-strategy-writeup?utm_source=y"),
    ]

    queued = web_discovery.queue_candidates(db, hits, producer="web:test")

    assert queued == ["https://blog.example.com/a-momentum-strategy-writeup"]


def test_queue_candidates_caps_two_per_domain_to_keep_a_pass_diverse(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        _hit(f"https://prolific.example.com/a-momentum-strategy-writeup-{n}")
        for n in range(5)
    ]

    queued = web_discovery.queue_candidates(db, hits, producer="web:test")

    assert len(queued) == 2


def test_queue_candidates_respects_the_per_call_limit(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        _hit(f"https://site{n}.example.com/a-momentum-strategy-writeup") for n in range(6)
    ]

    queued = web_discovery.queue_candidates(db, hits, producer="web:test", limit=3)

    assert len(queued) == 3


# --- 3. provider bandit -------------------------------------------------------------

def test_choose_provider_favours_the_provider_that_yields_survivors(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_search, "enabled_providers", lambda: ["good", "bad"])
    store.frontier_add(db, [f"https://a.example.com/{n}" for n in range(20)],
                       producer="web:good", query="q")
    store.frontier_record_survivals(db, [("web:good", "q")] * 18)
    store.frontier_add(db, [f"https://b.example.com/{n}" for n in range(20)],
                       producer="web:bad", query="q")

    rng = random.Random(7)
    picks = [web_discovery.choose_provider(db, rng) for _ in range(200)]

    assert picks.count("good") > picks.count("bad") * 3
    assert picks.count("bad") > 0  # never fully starved -- it can win its slot back


def test_choose_provider_without_any_provider_returns_empty(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_search, "enabled_providers", lambda: [])

    assert web_discovery.choose_provider(db) == ""


def test_discover_queues_provider_hits(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_search, "enabled_providers", lambda: ["mojeek"])
    monkeypatch.setattr(
        web_search, "search",
        lambda provider, query, **kw: [
            _hit("https://blog.example.com/a-mean-reversion-strategy-with-rules")
        ],
    )

    urls = web_discovery.discover(db, query_text="mean reversion", query_key="k")

    assert urls == ["https://blog.example.com/a-mean-reversion-strategy-with-rules"]
    rows = store.frontier_pending(db)
    assert rows[0]["producer"] == "web:mojeek"
    assert rows[0]["query"] == "k"


def test_run_pass_is_a_no_op_when_discovery_is_disabled(tmp_path, monkeypatch):
    monkeypatch.setenv("WEB_DISCOVERY", "0")
    db = str(tmp_path / "results.db")
    store.connect(db)

    def explode(*a, **kw):
        raise AssertionError("no provider call when discovery is off")

    monkeypatch.setattr(web_search, "search", explode)

    assert web_discovery.run_pass(db, queries=[("momentum", "k")]) == []


def test_run_pass_survives_a_provider_that_raises(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "maintain", lambda *a, **kw: None)
    monkeypatch.setattr(web_search, "enabled_providers", lambda: ["mojeek"])

    def boom(*a, **kw):
        raise RuntimeError("provider down")

    monkeypatch.setattr(web_search, "search", boom)
    monkeypatch.setattr(web_discovery, "poll_feeds", lambda *a, **kw: [])

    assert web_discovery.run_pass(db, queries=[("momentum", "k")]) == []


def test_run_pass_fans_queries_out_over_distinct_providers_concurrently(
    tmp_path, monkeypatch
):
    # Provider pacing is per-provider, so three queries on three providers cost
    # one provider-interval, not three. Running them serially is what made a
    # discovery pass take most of a minute.
    import threading

    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "maintain", lambda *a, **kw: None)
    monkeypatch.setattr(web_discovery, "poll_feeds", lambda *a, **kw: [])
    monkeypatch.setattr(
        web_search, "enabled_providers", lambda: ["duckduckgo", "mojeek", "arxiv"]
    )
    monkeypatch.setenv("WEB_SEARCH_CALLS_PER_FILL", "3")

    barrier = threading.Barrier(3, timeout=10)
    seen: list[tuple[str, str]] = []
    lock = threading.Lock()

    def fake_search(provider, query, *, session=None, limit=15):
        barrier.wait()  # all three must be in flight at once, or this times out
        with lock:
            seen.append((provider, query))
        return [SearchHit(
            url=f"https://blog.example.com/{provider}-momentum-entry-exit-rules",
            title=f"{provider} momentum strategy backtest",
            snippet="Entry and exit rules with a 200 day filter and Sharpe 1.1.",
            provider=provider,
        )]

    monkeypatch.setattr(web_search, "search", fake_search)

    urls = web_discovery.run_pass(
        db,
        queries=[("momentum a", "ka"), ("momentum b", "kb"), ("momentum c", "kc")],
        rng=random.Random(7),
    )

    assert sorted(provider for provider, _query in seen) == [
        "arxiv", "duckduckgo", "mojeek",
    ]
    assert len(urls) == 3
    # The frontier still has a single writer, so every candidate landed.
    assert store.frontier_pending_count(db) == 3


# --- 4. feeds ------------------------------------------------------------------------

RSS = """<?xml version="1.0"?>
<rss version="2.0"><channel>
<item><title>A momentum rule</title>
  <link>https://blog.example.com/a-momentum-rule-with-entry-and-exit</link>
  <description>Entry and exit rules with a 200 day filter, Sharpe 1.1.</description></item>
</channel></rss>
"""


def test_poll_feeds_queues_items_and_stores_validators(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", ("https://blog.example.com/feed/",))
    session = FakeSession(default=FakeResponse(RSS, headers={"ETag": "e1"}))

    queued = web_discovery.poll_feeds(db, session=session, limit=1)

    assert queued == ["https://blog.example.com/a-momentum-rule-with-entry-and-exit"]
    state = store.feed_states(db)["https://blog.example.com/feed/"]
    assert state["etag"] == "e1" and state["items_added"] == 1 and state["last_status"] == 200


def test_poll_feeds_sends_conditional_headers_and_handles_304(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", ("https://blog.example.com/feed/",))
    store.feed_state_update(db, "https://blog.example.com/feed/", etag="e1", status=200)

    sent = {}

    class Recorder:
        def get(self, url, **kwargs):
            sent.update(kwargs.get("headers") or {})
            return FakeResponse("", status_code=304)

    # The stored poll timestamp is fresh, so nothing is due yet.
    assert web_discovery.poll_feeds(db, session=Recorder(), limit=1) == []

    store.feed_state_update(db, "https://blog.example.com/feed/", etag="e1", status=200)
    conn = store.connect(db)
    conn.execute("UPDATE feed_state SET last_polled = '2020-01-01T00:00:00+00:00'")
    conn.commit()
    conn.close()

    assert web_discovery.poll_feeds(db, session=Recorder(), limit=1) == []
    assert sent["If-None-Match"] == "e1"
    assert store.feed_states(db)["https://blog.example.com/feed/"]["last_status"] == 304


def test_poll_feeds_backs_off_after_failures(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", ("https://dead.example.com/feed/",))

    class Broken:
        def get(self, *a, **kw):
            raise RuntimeError("connection reset")

    assert web_discovery.poll_feeds(db, session=Broken(), limit=1) == []
    state = store.feed_states(db)["https://dead.example.com/feed/"]
    assert state["failures"] == 1
    # A just-failed feed is not immediately re-polled.
    assert web_discovery.poll_feeds(db, session=Broken(), limit=1) == []


def test_feed_polling_budget_is_configurable(tmp_path, monkeypatch):
    monkeypatch.setenv("FEED_POLLS_PER_FILL", "0")
    db = str(tmp_path / "results.db")
    store.connect(db)

    class Never:
        def get(self, *a, **kw):
            raise AssertionError("no feed poll when the budget is zero")

    assert web_discovery.poll_feeds(db, session=Never()) == []


def _set_feed_poll_age(db, url, *, hours):
    when = (
        __import__("datetime").datetime.now(__import__("datetime").timezone.utc)
        - __import__("datetime").timedelta(hours=hours)
    ).isoformat()
    conn = store.connect(db)
    conn.execute("UPDATE feed_state SET last_polled = ? WHERE url = ?", (when, url))
    conn.commit()
    conn.close()


def test_a_productive_feed_is_polled_far_more_often_than_a_barren_one(tmp_path, monkeypatch):
    """Cadence follows productivity: a conditional GET is nearly free, so a feed
    that actually delivers articles is worth checking on a short beat, while one
    that never has must not keep consuming the poll budget."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    productive = "https://busy.example.com/feed/"
    barren = "https://quiet.example.com/feed/"
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", (productive, barren))
    store.feed_state_update(db, productive, status=200, items_added=3)
    store.feed_state_update(db, barren, status=200, items_added=0)
    for url in (productive, barren):
        _set_feed_poll_age(db, url, hours=5)

    polled: list[str] = []

    class Recorder:
        def get(self, url, **kwargs):
            polled.append(url)
            return FakeResponse("", status_code=304)

    web_discovery.poll_feeds(db, session=Recorder(), limit=5)

    assert polled == [productive]


def test_poll_feeds_covers_every_due_feed_in_one_pass(tmp_path, monkeypatch):
    """Feeds live on different hosts, so a pass fetches them concurrently; every
    due feed inside the budget must still be polled and recorded."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    feeds = tuple(f"https://blog{n}.example.com/feed/" for n in range(4))
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", feeds)
    session = FakeSession(default=FakeResponse("", status_code=304))

    web_discovery.poll_feeds(db, session=session, limit=4)

    assert set(store.feed_states(db)) == set(feeds)
    assert sorted(session.calls) == sorted(feeds)


# --- 5. reputation-driven promotion / demotion ---------------------------------------

def test_promote_domains_subscribes_to_a_proven_domains_feed(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", ())
    store.record_domain_gate(db, [("proven.example.com", True, 0.7)] * 3)
    session = FakeSession(default=FakeResponse(
        '<link rel="alternate" type="application/rss+xml" href="/feed/">'
    ))

    promoted = web_discovery.promote_domains(db, session=session)

    assert promoted == ["https://proven.example.com/feed/"]
    assert "https://proven.example.com/feed/" in store.feed_states(db)


def test_promote_domains_ignores_domains_that_mostly_fail_the_gate(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(web_discovery, "SEED_FEEDS", ())
    store.record_domain_gate(
        db, [("noisy.example.com", True, 0.5)] + [("noisy.example.com", False, 0.0)] * 5
    )

    class Never:
        def get(self, *a, **kw):
            raise AssertionError("unproven domain must not be crawled for a feed")

    assert web_discovery.promote_domains(db, session=Never()) == []


def test_demote_domains_mutes_a_domain_that_never_produces(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    store.record_domain_gate(db, [("farm.example.com", False, 0.0)] * 8)

    assert web_discovery.demote_domains(db) == ["farm.example.com"]

    reputation = store.domain_reputation(db)
    assert reputation["farm.example.com"]["muted_until"] > ""
    # And the ranker now refuses its candidates outright.
    verdict = article_quality.prefilter(
        "https://farm.example.com/a-momentum-strategy-writeup", "Momentum strategy",
        "entry exit sharpe", reputation=reputation,
    )
    assert verdict.reject == "domain muted"


def test_reputation_learns_from_backtest_outcomes(tmp_path):
    """The loop that makes discovery compound: a domain is judged by whether the
    strategies written from its articles cleared the alpha gate."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    conn = store.connect(db)
    for index, (url, passed, sharpe) in enumerate((
        ("https://good.example.com/a", 1, 1.4),
        ("https://good.example.com/b", 0, 0.3),
        ("https://bad.example.com/c", 0, -0.2),
    )):
        conn.execute(
            "INSERT INTO runs (ts, name, family, template, symbol, timeframe, source_url, "
            "params_json, spec_json, trials, max_trials, is_sharpe, is_return_pct, "
            "is_max_drawdown_pct, is_trades, oos_sharpe, oos_return_pct, oos_max_drawdown_pct, "
            "oos_win_rate_pct, oos_trades, oos_expectancy_pct, passed_alpha_gate, degradation, "
            "score, passes_filters, decision) "
            "VALUES ('t', ?, 'f', 'tpl', 'SPY', '1d', ?, '{}', '{}', 1, 1, 0, 0, 0, 0, ?, 0, 0, "
            "0, 0, 0, ?, 0, 0, 1, 'keep')",
            (f"run{index}", url, sharpe, passed),
        )
    conn.commit()
    conn.close()

    assert store.refresh_domain_reputation_from_runs(db) == 2

    reputation = store.domain_reputation(db)
    assert reputation["good.example.com"]["strategies"] == 2
    assert reputation["good.example.com"]["alpha_passes"] == 1
    assert reputation["good.example.com"]["best_oos_sharpe"] == pytest.approx(1.4)
    assert reputation["bad.example.com"]["alpha_passes"] == 0


def test_maintain_is_self_throttled_so_a_pass_can_always_call_it(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    calls = {"n": 0}
    monkeypatch.setattr(web_discovery, "_last_maintenance", 0.0)
    monkeypatch.setattr(web_discovery, "promote_domains", lambda *a, **kw: [])
    monkeypatch.setattr(web_discovery, "demote_domains", lambda *a, **kw: [])
    monkeypatch.setattr(
        store, "refresh_domain_reputation_from_runs",
        lambda *a, **kw: calls.__setitem__("n", calls["n"] + 1),
    )

    web_discovery.maintain(db)
    web_discovery.maintain(db)

    assert calls["n"] == 1  # second call inside the interval is a no-op


def test_maintain_never_raises_even_when_every_step_fails(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)

    def boom(*a, **kw):
        raise RuntimeError("nope")

    monkeypatch.setattr(web_discovery, "_last_maintenance", 0.0)

    monkeypatch.setattr(store, "refresh_domain_reputation_from_runs", boom)
    monkeypatch.setattr(web_discovery, "demote_domains", boom)
    monkeypatch.setattr(web_discovery, "promote_domains", boom)

    web_discovery.maintain(db, force=True)  # must not raise


# --- 6. wiring into the frontier -----------------------------------------------------

def test_produce_web_samples_distinct_queries_on_its_own_yield_lane(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    seen = {}

    def fake_run_pass(db_arg, *, queries, session=None, rng=None):
        seen["queries"] = queries
        return ["https://blog.example.com/x"]

    monkeypatch.setattr(web_discovery, "run_pass", fake_run_pass)
    monkeypatch.setenv("WEB_SEARCH_CALLS_PER_FILL", "3")

    urls = article_search.produce_web(db, rng=random.Random(3))

    assert urls == ["https://blog.example.com/x"]
    keys = [key for _text, key in seen["queries"]]
    assert len(keys) == 3 and len(set(keys)) == 3


def test_pull_source_docs_uses_keyless_discovery_and_leaves_gemini_alone(tmp_path, monkeypatch):
    """The replacement contract: a fill reaches for keyless discovery, and never
    spends a grounded Gemini call unless the operator opts back in."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    calls = {"web": 0}

    def fake_produce_web(db_arg, **_kwargs):
        calls["web"] += 1
        store.frontier_add(
            db_arg, ["https://blog.example.com/a-momentum-strategy-writeup"],
            producer="web:mojeek", query="k",
        )
        return ["https://blog.example.com/a-momentum-strategy-writeup"]

    def unexpected_grounded(*_a, **_kw):
        raise AssertionError("grounded search must not run unless GROUNDED_SEARCH=1")

    monkeypatch.setattr(article_search, "produce_web", fake_produce_web)
    monkeypatch.setattr(article_search, "produce_grounded", unexpected_grounded)
    monkeypatch.setattr(article_search, "produce_github", lambda db_arg, **_kw: [])

    docs = article_search.pull_source_docs(
        db, count=1, use_gemini=True,
        fetch_all=lambda urls: [(url, _article_html()) for url in urls],
    )

    assert calls["web"] >= 1
    assert [doc.url for doc in docs] == ["https://blog.example.com/a-momentum-strategy-writeup"]
    # Gate outcome was recorded for the ranker's next pass.
    assert store.domain_reputation(db)["blog.example.com"]["gate_pass"] == 1


def test_pull_source_docs_rejects_a_video_page_and_remembers_the_domain(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    store.frontier_add(db, ["https://vlogger.example.com/my-momentum-strategy-writeup"],
                       producer="web:mojeek", query="k")
    monkeypatch.setattr(article_search, "produce_web", lambda *a, **kw: [])
    monkeypatch.setattr(article_search, "produce_github", lambda db_arg, **_kw: [])

    body = (
        "In this video I walk through my momentum trading strategy: a 20-day "
        "breakout entry, a 2 ATR stop loss exit, and backtest results showing "
        "Sharpe 1.4 with a 12% drawdown across index futures since 2004. "
        "Timestamps: 0:00 intro, 3:20 the entry rule, 8:05 sizing, 14:40 the "
        "equity curve and what broke in 2018. Subscribe to my channel for the "
        "weekly walkthroughs, and the link in the description has every "
        "spreadsheet, screenshot and configuration file mentioned above."
    )
    html = f'<html><head><title>Momentum strategy</title></head><body><iframe src="https://www.youtube.com/embed/x"></iframe><p>{body}</p></body></html>'

    docs = article_search.pull_source_docs(
        db, count=1, use_gemini=False,
        fetch_all=lambda urls: [(url, html) for url in urls],
    )

    assert docs == []
    reputation = store.domain_reputation(db)
    assert reputation["vlogger.example.com"]["gate_reject"] == 1


def test_pull_source_docs_drops_a_near_duplicate_of_an_article_already_served(
    tmp_path, monkeypatch
):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setattr(article_search, "produce_web", lambda *a, **kw: [])
    monkeypatch.setattr(article_search, "produce_github", lambda db_arg, **_kw: [])

    original = "https://origin.example.com/a-momentum-strategy-writeup"
    copy = "https://scraper.example.com/a-momentum-strategy-writeup"
    store.frontier_add(db, [original], producer="web:mojeek", query="k")

    first = article_search.pull_source_docs(
        db, count=1, use_gemini=False,
        fetch_all=lambda urls: [(url, _article_html()) for url in urls],
    )
    assert [doc.url for doc in first] == [original]

    store.frontier_add(db, [copy], producer="web:mojeek", query="k")
    second = article_search.pull_source_docs(
        db, count=1, use_gemini=False,
        fetch_all=lambda urls: [
            (url, _article_html("Momentum strategy - reposted")) for url in urls
        ],
    )

    assert second == []
