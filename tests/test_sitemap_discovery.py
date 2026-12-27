"""Bulk sitemap discovery: slug titles, domain selection, harvesting, wiring.

Network-free: the sitemap harvester is injected (the real one fetches through
source_scanner's own requests session, which a test cannot reach), and the SSRF
host resolution inside ``is_safe_source_url`` is stubbed.
"""
from __future__ import annotations

import datetime as dt

import pytest

import article_quality
import source_scanner
import store
import web_discovery


@pytest.fixture(autouse=True)
def _sitemap_env(monkeypatch, tmp_path):
    monkeypatch.setenv("WEB_DISCOVERY", "1")
    monkeypatch.setenv("SITEMAP_DISCOVERY", "1")
    monkeypatch.setenv("RESPECT_ROBOTS", "0")
    monkeypatch.setattr(
        source_scanner, "is_safe_source_url",
        lambda url: str(url).startswith(("http://", "https://")),
    )
    article_quality.reset_model(tmp_path / "prefilter_model.json")
    web_discovery.reset_robots_cache()
    yield
    web_discovery.reset_robots_cache()


def _hours_ago(hours: float) -> str:
    return (
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    ).isoformat()


def _proven(db: str, domain: str, *, gate_pass: int = 5, gate_reject: int = 1,
            alpha_passes: int = 0) -> None:
    """Give ``domain`` a reputation row that qualifies it for bulk harvesting."""
    conn = store.connect(db)
    try:
        conn.execute(
            """
            INSERT INTO domain_reputation
                (domain, gate_pass, gate_reject, alpha_passes, first_seen, last_seen)
            VALUES (?, ?, ?, ?, '', '')
            ON CONFLICT(domain) DO UPDATE SET
                gate_pass = excluded.gate_pass,
                gate_reject = excluded.gate_reject,
                alpha_passes = excluded.alpha_passes
            """,
            (domain, gate_pass, gate_reject, alpha_passes),
        )
        conn.commit()
    finally:
        conn.close()


# --- 1. slug titles ---------------------------------------------------------------

@pytest.mark.parametrize("url,expected", [
    ("https://site.example.com/rsi-2-strategy-backtest/", "rsi strategy backtest"),
    ("https://site.example.com/2024/05/mean-reversion-rules", "mean reversion rules"),
    ("https://site.example.com/posts/momentum_trading_system.html",
     "momentum trading system"),
])
def test_slug_title_recovers_topical_words_from_the_path(url, expected):
    assert web_discovery.slug_title(url) == expected


@pytest.mark.parametrize("url", [
    "https://site.example.com/",
    "https://site.example.com/2024/05/",
    "https://site.example.com/page/7/",
    "https://site.example.com/12345",
])
def test_slug_title_is_empty_when_the_path_carries_no_prose(url):
    """A bare id, date or pagination segment is not a title. Returning "" leaves
    such a candidate to be scored on nothing, so the quality floor drops it --
    the slug trick must not become a way past the gate."""
    assert web_discovery.slug_title(url) == ""


def test_a_sitemap_url_with_no_strategy_vocabulary_is_still_rejected(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "site.example.com")

    queued = web_discovery.harvest_sitemaps(
        db,
        harvest=lambda root, limit: [
            "https://site.example.com/our-company-history-page",
            "https://site.example.com/contact-us-today-form",
        ],
        domains=[("site.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert queued == []


# --- 2. which domains get harvested -----------------------------------------------

def test_candidates_prefer_domains_whose_articles_produced_alpha(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "good.example.com", gate_pass=4, alpha_passes=0)
    _proven(db, "best.example.com", gate_pass=4, alpha_passes=3)

    picks = web_discovery.sitemap_candidate_domains(db, limit=2)

    assert [domain for domain, _rep in picks][0] == "best.example.com"


def test_a_recently_harvested_domain_is_not_rewalked(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "fresh.example.com")
    store.mark_sitemap_polled(db, "fresh.example.com")

    picks = web_discovery.sitemap_candidate_domains(db, limit=5)

    assert "fresh.example.com" not in [domain for domain, _rep in picks]


def test_a_domain_becomes_due_again_once_the_recrawl_window_passes(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "stale.example.com")
    conn = store.connect(db)
    try:
        conn.execute(
            "UPDATE domain_reputation SET sitemap_polled = ? WHERE domain = ?",
            (_hours_ago(48), "stale.example.com"),
        )
        conn.commit()
    finally:
        conn.close()
    monkeypatch.setenv("SITEMAP_RECRAWL_HOURS", "24")

    picks = web_discovery.sitemap_candidate_domains(db, limit=5)

    assert "stale.example.com" in [domain for domain, _rep in picks]


def test_muted_and_net_negative_domains_are_never_harvested(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "junk.example.com", gate_pass=1, gate_reject=9)
    _proven(db, "muted.example.com", gate_pass=9, gate_reject=1)
    store.mute_domain(db, "muted.example.com", days=30)

    picks = [domain for domain, _rep in web_discovery.sitemap_candidate_domains(db, limit=9)]

    assert "junk.example.com" not in picks
    assert "muted.example.com" not in picks


def test_seed_domains_bootstrap_harvesting_before_any_reputation_exists(tmp_path):
    """With an empty reputation table there is nothing proven to mine, so the
    producer must fall back to the domains behind the seed feeds or it can never
    start compounding."""
    db = str(tmp_path / "results.db")
    store.connect(db)

    picks = web_discovery.sitemap_candidate_domains(db, limit=3)

    assert len(picks) == 3
    seed_domains = {article_quality.domain_of(feed) for feed in web_discovery.SEED_FEEDS}
    assert {domain for domain, _rep in picks} <= seed_domains


# --- 3. harvesting ----------------------------------------------------------------

def test_harvest_queues_many_urls_from_one_proven_domain(tmp_path):
    """The whole point of the bulk producer: a search pass is capped at two URLs
    per domain to stay diverse, but a sitemap harvest is deliberately mining ONE
    domain and must not be throttled to the same two."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "proven.example.com")
    links = [
        f"https://proven.example.com/mean-reversion-strategy-backtest-{n}"
        for n in range(12)
    ]

    queued = web_discovery.harvest_sitemaps(
        db,
        harvest=lambda root, limit: links,
        domains=[("proven.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert len(queued) == 12
    assert store.frontier_pending_count(db) == 12
    rows = store.frontier_pending(db)
    assert {row["producer"] for row in rows} == {"sitemap"}


def test_harvest_respects_the_per_domain_url_budget(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SITEMAP_URLS_PER_DOMAIN", "4")
    links = [
        f"https://proven.example.com/mean-reversion-strategy-backtest-{n}"
        for n in range(20)
    ]

    queued = web_discovery.harvest_sitemaps(
        db,
        harvest=lambda root, limit: links,
        domains=[("proven.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert len(queued) == 4


def test_an_empty_harvest_still_stamps_the_cursor(tmp_path):
    """A domain with no readable sitemap must not be retried on every pass --
    otherwise the pass burns its whole budget on the same dead domain."""
    db = str(tmp_path / "results.db")
    store.connect(db)
    _proven(db, "nomap.example.com")

    web_discovery.harvest_sitemaps(
        db,
        harvest=lambda root, limit: [],
        domains=[("nomap.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert store.domain_reputation(db)["nomap.example.com"]["sitemap_polled"] != ""


def test_a_harvester_that_raises_does_not_break_the_pass(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)

    def _boom(root, limit):
        raise RuntimeError("sitemap 500")

    queued = web_discovery.harvest_sitemaps(
        db, harvest=_boom,
        domains=[("broken.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert queued == []


def test_harvest_covers_several_domains_in_one_pass(tmp_path):
    db = str(tmp_path / "results.db")
    store.connect(db)

    def _harvest(root, limit):
        host = root.split("//", 1)[1].strip("/")
        return [f"https://{host}/mean-reversion-strategy-backtest-{n}" for n in range(3)]

    queued = web_discovery.harvest_sitemaps(
        db, harvest=_harvest,
        domains=[
            ("a.example.com", {"gate_pass": 5, "gate_reject": 1}),
            ("b.example.com", {"gate_pass": 5, "gate_reject": 1}),
        ],
    )

    assert len(queued) == 6
    assert {article_quality.domain_of(url) for url in queued} == {
        "a.example.com", "b.example.com",
    }


def test_robots_disallow_blocks_a_domains_harvest(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("RESPECT_ROBOTS", "1")
    monkeypatch.setattr(web_discovery, "robots_allowed", lambda url, session=None: False)

    queued = web_discovery.harvest_sitemaps(
        db,
        harvest=lambda root, limit: ["https://blocked.example.com/momentum-strategy-rules"],
        domains=[("blocked.example.com", {"gate_pass": 5, "gate_reject": 1})],
    )

    assert queued == []


def test_sitemap_discovery_can_be_switched_off(tmp_path, monkeypatch):
    db = str(tmp_path / "results.db")
    store.connect(db)
    monkeypatch.setenv("SITEMAP_DISCOVERY", "0")

    def _unexpected(root, limit):
        raise AssertionError("harvester ran while disabled")

    assert web_discovery.harvest_sitemaps(
        db, harvest=_unexpected,
        domains=[("proven.example.com", {"gate_pass": 5, "gate_reject": 1})],
    ) == []


# --- 4. search passes stay diverse ------------------------------------------------

def test_a_search_pass_is_still_capped_at_two_per_domain(tmp_path):
    """Raising the cap is opt-in for bulk producers; the default that keeps a
    SERP pass diverse must be unchanged."""
    from web_search import SearchHit

    db = str(tmp_path / "results.db")
    store.connect(db)
    hits = [
        SearchHit(
            url=f"https://prolific.example.com/a-momentum-strategy-writeup-{n}",
            title="A mean reversion strategy with entry and exit rules",
            snippet="Backtest results 2005-2024: Sharpe 1.2, drawdown 14%, RSI entry.",
            provider="test",
        )
        for n in range(6)
    ]

    assert len(web_discovery.queue_candidates(db, hits, producer="web:test")) == 2
