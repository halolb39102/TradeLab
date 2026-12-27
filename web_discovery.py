"""Keyless article discovery engine -- the replacement for grounded LLM search.

``article_search.produce_grounded`` spent a metered Gemini grounded-search call
to obtain four URLs, and the whole discovery lane stalled until midnight Pacific
once that project-wide budget was gone. This module gets URLs from search
engines and open scholarly APIs directly (see ``web_search``), ranks them with a
learned, no-LLM quality model (see ``article_quality``), and queues only the
candidates worth a fetch.

What it adds beyond a like-for-like replacement:

* **Multi-provider bandit.** Providers are sampled Thompson-style from their own
  historical survival rate, so the pass spends its calls on whatever is actually
  producing usable documents this week.
* **Pre-fetch ranking.** Candidates are scored from URL + title + snippet before
  anything is downloaded, and the frontier is drained best-first. Fetches, not
  searches, are the expensive resource.
* **Feed subscriptions.** Domains that prove themselves get their RSS/Atom feed
  polled with conditional GETs, which is near-free and catches new articles the
  day they are published instead of when a query happens to surface them.
* **Reputation memory.** Per-domain outcomes (gate pass rate, and the alpha-gate
  results of strategies written from that domain) feed back into ranking, and
  chronically useless domains are muted.
* **robots.txt compliance and pacing**, because this crawls the open web now,
  not a fixed list of ten friendly blogs.

Every entry point is best-effort: discovery failing is a quiet, empty pass.
"""
from __future__ import annotations

import datetime as dt
import os
import random
import re
import time
import urllib.robotparser as robotparser
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Iterable
from urllib.parse import urlparse

import requests

import article_quality
import source_scanner
import store
import web_search

# --------------------------------------------------------------------------- #
# Feature flag                                                                 #
# --------------------------------------------------------------------------- #
def enabled() -> bool:
    """Keyless web discovery is on by default; ``WEB_DISCOVERY=0`` rolls back to
    whatever other producers are configured (GitHub, and grounded search if the
    operator re-enables it)."""
    return os.environ.get("WEB_DISCOVERY", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def calls_per_pass() -> int:
    """Search calls per pass. These run concurrently on distinct providers (see
    ``run_pass``), so the pass costs one provider-interval rather than N of them
    and the useful ceiling is roughly the number of live providers."""
    try:
        return max(1, int(os.environ.get("WEB_SEARCH_CALLS_PER_FILL", "4")))
    except ValueError:
        return 4


def max_candidates_per_call() -> int:
    try:
        return max(1, int(os.environ.get("WEB_CANDIDATES_PER_CALL", "8")))
    except ValueError:
        return 8


# --------------------------------------------------------------------------- #
# robots.txt                                                                   #
# --------------------------------------------------------------------------- #
_ROBOTS_CACHE: dict[str, tuple[float, Any]] = {}
_ROBOTS_TTL = 24 * 3600.0
_ROBOTS_AGENT = "*"


def respect_robots() -> bool:
    return os.environ.get("RESPECT_ROBOTS", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def robots_allowed(url: str, *, session=requests) -> bool:
    """Whether robots.txt permits fetching ``url``.

    Cached per host for a day. Unreachable robots.txt is treated as permissive
    (the conventional reading, and the same behaviour the legacy scanner already
    had by never checking); an explicit Disallow is honoured.
    """
    if not respect_robots():
        return True
    try:
        parsed = urlparse(url)
        host_key = f"{parsed.scheme}://{parsed.netloc}"
        if not parsed.netloc:
            return True
        cached = _ROBOTS_CACHE.get(host_key)
        now = time.monotonic()
        if cached is None or now - cached[0] > _ROBOTS_TTL:
            parser = robotparser.RobotFileParser()
            try:
                resp = session.get(
                    f"{host_key}/robots.txt",
                    headers=source_scanner.HEADERS,
                    timeout=8,
                )
                if int(getattr(resp, "status_code", 200)) >= 400:
                    parser = None  # nothing published -> unrestricted
                else:
                    parser.parse((getattr(resp, "text", "") or "").splitlines())
            except Exception:  # noqa: BLE001 - unreachable robots.txt is permissive
                parser = None
            _ROBOTS_CACHE[host_key] = (now, parser)
            cached = _ROBOTS_CACHE[host_key]
        parser = cached[1]
        if parser is None:
            return True
        return bool(parser.can_fetch(_ROBOTS_AGENT, url))
    except Exception:  # noqa: BLE001 - never let robots handling block discovery
        return True


def reset_robots_cache() -> None:
    _ROBOTS_CACHE.clear()


# --------------------------------------------------------------------------- #
# Provider selection (Thompson sampling over per-producer survival)            #
# --------------------------------------------------------------------------- #
_EXPLORATION_RATE = 0.10


def producer_name(provider: str) -> str:
    """Frontier producer label for a search provider (``web:duckduckgo``)."""
    return f"web:{provider}"


def choose_provider(db: str, rng: random.Random | None = None) -> str:
    """Sample a provider in proportion to how likely it is to yield a survivor.

    Beta(survived + 1, added - survived + 1) per provider: unproven providers
    have a wide posterior and get explored, providers whose URLs keep failing
    the gate quietly stop being chosen -- without ever being switched off, so a
    site that starts publishing again can win its slot back.
    """
    rng = rng or random.Random()
    names = web_search.enabled_providers()
    if not names:
        return ""
    # Exploration floor. With enough recorded failures a Beta posterior collapses
    # so far that a provider is never sampled again -- including one that was
    # merely unlucky early, or that has since started indexing better material.
    # A flat 10% of passes go to a uniformly random provider so recovery is
    # always possible.
    ranked = rank_providers(db, rng=rng, names=names)
    return ranked[0] if ranked else ""


def rank_providers(
    db: str, *, rng: random.Random | None = None, names: list[str] | None = None
) -> list[str]:
    """Every eligible provider, best posterior draw first.

    Same Beta sampling as :func:`choose_provider`; returning the whole order
    lets a caller run several providers in one pass and still spend its best
    queries on the provider most likely to yield.
    """
    rng = rng or random.Random()
    names = list(names if names is not None else web_search.enabled_providers())
    if not names:
        return []
    if rng.random() < _EXPLORATION_RATE:
        rng.shuffle(names)
        return names
    yields = store.frontier_producer_yield(db)
    draws: list[tuple[float, str]] = []
    for name in names:
        added, survived = yields.get(producer_name(name), (0, 0))
        alpha = float(survived) + 1.0
        beta = float(max(0, added - survived)) + 1.0
        draws.append((rng.betavariate(alpha, beta), name))
    draws.sort(reverse=True)
    return [name for _draw, name in draws]


# --------------------------------------------------------------------------- #
# One discovery call                                                           #
# --------------------------------------------------------------------------- #
def discover(
    db: str,
    *,
    query_text: str,
    query_key: str = "",
    provider: str = "",
    session=requests,
    rng: random.Random | None = None,
    limit: int | None = None,
) -> list[str]:
    """Run ONE keyless search call and queue the candidates that survive ranking.

    Returns the URLs actually added to the frontier (already canonicalized,
    prefiltered, robots-checked and scored).
    """
    provider = provider or choose_provider(db, rng)
    if not provider:
        return []
    hits = web_search.search(
        provider, query_text, session=session, limit=(limit or max_candidates_per_call()) * 2
    )
    if not hits:
        return []
    return queue_candidates(
        db, hits, producer=producer_name(provider), query=query_key or query_text,
        session=session, limit=limit or max_candidates_per_call(),
    )


def queue_candidates(
    db: str,
    hits: Iterable[web_search.SearchHit],
    *,
    producer: str,
    query: str = "",
    session=requests,
    limit: int = 8,
    per_domain: int = 2,
    min_score: float | None = None,
) -> list[str]:
    """Prefilter, rank and enqueue search hits. Never raises.

    ``per_domain`` caps how many candidates one domain may contribute. The
    default of 2 keeps a search pass diverse; bulk producers that deliberately
    harvest a single proven domain (see :func:`harvest_sitemaps`) raise it.

    ``min_score`` overrides the quality floor. It exists because the default
    floor is calibrated for SERP hits, which arrive with a title AND a snippet;
    several of the prefilter's signals (evidence terms, numeric rules) read
    mostly from the snippet, so a candidate that has no snippet to offer scores
    systematically lower for having less evidence available rather than worse
    evidence. A producer that knows its candidates are evidence-poor -- and that
    carries its own compensating prior, e.g. a domain whose measured gate pass
    rate already justifies the fetch -- passes its own floor.
    """
    try:
        reputation = store.domain_reputation(db)
    except Exception as exc:  # noqa: BLE001 - reputation is a prior, not a requirement
        print(f"[discovery] reputation unavailable: {exc!r}")
        reputation = {}
    scored: list[tuple[float, str, str]] = []
    seen: set[str] = set()
    rejects: dict[str, int] = {}
    for hit in hits:
        url = article_quality.canonical_url(hit.url)
        if not url or url in seen:
            continue
        seen.add(url)
        verdict = article_quality.prefilter(
            url, hit.title, hit.snippet, authority=hit.authority, reputation=reputation,
        )
        if not verdict.ok:
            rejects[verdict.reject] = rejects.get(verdict.reject, 0) + 1
            continue
        floor = (
            article_quality.prefilter_threshold() if min_score is None else min_score
        )
        if verdict.score < floor:
            rejects["below threshold"] = rejects.get("below threshold", 0) + 1
            continue
        scored.append((verdict.score, url, article_quality.domain_of(url)))
    scored.sort(reverse=True)
    kept: list[str] = []
    domains: list[str] = []
    domain_counts: dict[str, int] = {}
    for score, url, domain in scored:
        # One prolific blog must not crowd out the diversity that makes a search
        # pass worth running -- unless the caller is deliberately mining a single
        # proven domain and says so.
        if domain_counts.get(domain, 0) >= per_domain:
            continue
        if not robots_allowed(url, session=session):
            rejects["robots"] = rejects.get("robots", 0) + 1
            continue
        domain_counts[domain] = domain_counts.get(domain, 0) + 1
        kept.append(url)
        domains.append(domain)
        if len(kept) >= limit:
            break
    if not kept:
        print(f"[discovery] {producer} '{query}' yielded no usable candidates ({rejects})")
        return []
    scores = {url: score for score, url, _domain in scored}
    try:
        added = store.frontier_add(db, kept, producer=producer, query=query, scores=scores)
        store.record_domain_candidates(db, domains)
    except Exception as exc:  # noqa: BLE001 - a queue failure is not fatal
        print(f"[discovery] could not queue candidates: {exc!r}")
        return []
    print(
        f"[discovery] {producer} '{query}' kept {len(kept)} of {len(list(seen))} "
        f"candidate(s), {added} new to the frontier"
    )
    return kept


def run_pass(
    db: str,
    *,
    queries: list[tuple[str, str]],
    session=requests,
    rng: random.Random | None = None,
) -> list[str]:
    """One discovery pass: a few provider calls plus a feed poll.

    ``queries`` is a list of (query_text, query_key) the caller sampled from its
    own grid -- keeping query selection in ``article_search`` avoids a circular
    import and keeps one yield-weighted grid for every producer.
    """
    if not enabled():
        return []
    rng = rng or random.Random()
    maintain(db, session=session)
    wanted = queries[: calls_per_pass()]
    if not wanted:
        return []

    # One provider per query, best posterior first, and no provider twice in a
    # pass: the pacing that dominates a pass (5-20s between two calls to the SAME
    # provider) costs nothing across DIFFERENT providers, so distinct providers
    # can search at the same time. Searching is pure network I/O; ranking and
    # queueing stay on this thread so the frontier still has a single writer.
    order = rank_providers(db, rng=rng)
    if not order:
        return []
    assignments = [
        (order[index % len(order)], query_text, query_key)
        for index, (query_text, query_key) in enumerate(wanted)
    ]

    def _search(assignment: tuple[str, str, str]) -> tuple[str, str, list]:
        provider, query_text, query_key = assignment
        try:
            hits = web_search.search(
                provider, query_text, session=session,
                limit=max_candidates_per_call() * 2,
            )
        except Exception as exc:  # noqa: BLE001 - one dead provider is not a pass
            print(f"[discovery] {provider} call failed for {query_text!r}: {exc!r}")
            hits = []
        return provider, query_key or query_text, hits

    urls: list[str] = []
    if len(assignments) == 1:
        results = [_search(assignments[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(assignments)) as pool:
            results = list(pool.map(_search, assignments))
    for provider, query, hits in results:
        if not hits:
            continue
        try:
            urls.extend(queue_candidates(
                db, hits, producer=producer_name(provider), query=query,
                session=session, limit=max_candidates_per_call(),
            ))
        except Exception as exc:  # noqa: BLE001 - discovery is best-effort
            print(f"[discovery] pass failed for {query!r}: {exc!r}")
    if web_search.tavily_only():
        # Feeds and sitemaps are not Tavily: kept, but inactive under TAVILY_ONLY.
        return urls
    try:
        urls.extend(poll_feeds(db, session=session))
    except Exception as exc:  # noqa: BLE001
        print(f"[discovery] feed poll failed: {exc!r}")
    # Bulk harvest last: it is the highest-volume producer, so running it after
    # the search fan-out means a pass that already met demand from cheap sources
    # still pays for it, but a pass that came up short gets hundreds of URLs
    # rather than the handful a SERP call can return.
    try:
        urls.extend(harvest_sitemaps(db, session=session))
    except Exception as exc:  # noqa: BLE001
        print(f"[discovery] sitemap harvest failed: {exc!r}")
    return urls


# --------------------------------------------------------------------------- #
# Feed subscriptions                                                           #
# --------------------------------------------------------------------------- #
# Seed feeds for sources this system already trusts (source_scanner's default
# pool) plus open research streams. Polling these is nearly free and surfaces
# new articles on publication day; the pool grows on its own as domains earn
# promotion (see promote_domains).
# A feed poll is the cheapest URL in the system: conditional GET means a feed
# with nothing new answers 304 in a few hundred bytes, and there is no pacing,
# no captcha and no quota. So the seed list is deliberately BROAD -- breadth
# costs almost nothing here, and every entry is a standing subscription that
# keeps paying without a search call. Feeds that 404 or move back off
# exponentially on their own (see `poll_feeds`), so a stale entry is self-
# correcting rather than something to prune by hand.
SEED_FEEDS = (
    # Practitioner quant blogs.
    "https://www.quantifiedstrategies.com/feed/",
    "https://quantpedia.com/feed/",
    "https://alphaarchitect.com/feed/",
    "https://robotwealth.com/feed/",
    "https://www.pyquantnews.com/feed",
    "https://blog.quantinsti.com/rss/",
    "https://quantdare.com/feed/",
    "https://cssanalytics.wordpress.com/feed/",
    "https://mathinvestor.org/feed/",
    "https://www.turingtrader.com/blog/feed/",
    "https://www.quantstart.com/articles/feed/",
    "https://www.followingthetrend.com/feed/",
    "https://www.priceactionlab.com/Blog/feed/",
    "https://epchan.blogspot.com/feeds/posts/default",
    "https://www.marketcalls.in/feed",
    "https://blog.quantopian.com/feed/",
    # Aggregators -- one subscription that fans out to the wider quant blogroll.
    "https://quantocracy.com/feed/",
    # arXiv q-fin, per category. Each is its own stream, so subscribing to the
    # subcategories rather than the roll-up multiplies the daily supply and
    # keeps the highest-precision producer in the system off the throttled
    # export search API.
    "https://rss.arxiv.org/rss/q-fin",
    "https://rss.arxiv.org/rss/q-fin.CP",
    "https://rss.arxiv.org/rss/q-fin.PM",
    "https://rss.arxiv.org/rss/q-fin.ST",
    "https://rss.arxiv.org/rss/q-fin.TR",
    "https://rss.arxiv.org/rss/q-fin.RM",
    "https://rss.arxiv.org/rss/q-fin.MF",
    "https://rss.arxiv.org/rss/q-fin.PR",
    "https://rss.arxiv.org/rss/q-fin.GN",
    "https://rss.arxiv.org/rss/q-fin.EC",
    "https://rss.arxiv.org/rss/stat.ML",
    "https://rss.arxiv.org/rss/econ.EM",
    # Institutional / academic working-paper streams.
    "https://www.nber.org/rss/new.xml",
    "https://www.bis.org/doclist/wppubls.rss",
    "https://www.federalreserve.gov/feeds/working_papers.xml",
    "https://libertystreeteconomics.newyorkfed.org/feed/",
    "https://ideas.repec.org/rss/nep-fmk.rss",
    "https://ideas.repec.org/rss/nep-rmg.rss",
)


def feeds_per_pass() -> int:
    """Feeds polled per pass. Higher than the search fan-out on purpose: a poll
    is a conditional GET, so the marginal cost of checking one more feed is far
    below the cost of one more SERP call."""
    try:
        return max(0, int(os.environ.get("FEED_POLLS_PER_FILL", "10")))
    except ValueError:
        return 10


def known_feeds(db: str) -> dict[str, dict[str, Any]]:
    """Seed feeds merged with everything promotion has registered."""
    states = store.feed_states(db)
    for url in SEED_FEEDS:
        states.setdefault(url, {
            "url": url, "domain": article_quality.domain_of(url), "etag": "",
            "last_modified": "", "last_polled": "", "last_status": 0,
            "items_added": 0, "failures": 0,
        })
    return states


def poll_feeds(db: str, *, session=requests, limit: int | None = None) -> list[str]:
    """Conditional-GET the stalest feeds and queue their new items.

    Feeds that keep failing are polled ever more rarely (exponential backoff on
    the failure count) rather than dropped, because a feed URL usually comes
    back after a site migration.
    """
    budget = feeds_per_pass() if limit is None else limit
    if budget <= 0:
        return []
    states = known_feeds(db)
    now = dt.datetime.now(dt.timezone.utc)

    def due(state: dict[str, Any]) -> bool:
        failures = int(state.get("failures") or 0)
        if not state.get("last_polled"):
            return True
        try:
            last = dt.datetime.fromisoformat(str(state["last_polled"]))
        except ValueError:
            return True
        # Cadence follows productivity: a feed that has actually delivered items
        # is worth checking often, one that never has gets a slow beat so it
        # cannot crowd the budget. Then double per consecutive failure, capped
        # at a week.
        base = 3.0 if int(state.get("items_added") or 0) > 0 else 12.0
        hours = min(168.0, base * (2 ** min(failures, 5)))
        return (now - last) >= dt.timedelta(hours=hours)

    candidates = [state for state in states.values() if due(state)]
    candidates.sort(key=lambda state: str(state.get("last_polled") or ""))
    wanted = candidates[:budget]
    if not wanted:
        return []

    def _fetch(state: dict[str, Any]) -> tuple[str, Any]:
        url = str(state["url"])
        try:
            return url, web_search.fetch_feed(
                url, session=session,
                etag=str(state.get("etag") or ""),
                last_modified=str(state.get("last_modified") or ""),
            )
        except Exception as exc:  # noqa: BLE001 - one dead feed is not a failure
            print(f"[discovery] feed {url} failed: {exc!r}")
            return url, exc

    # Feeds live on different hosts, so polling them concurrently costs nothing
    # in politeness terms. Queueing stays on this thread: the frontier has a
    # single writer (same split as run_pass).
    if len(wanted) == 1:
        results = [_fetch(wanted[0])]
    else:
        with ThreadPoolExecutor(max_workers=min(len(wanted), 8)) as pool:
            results = list(pool.map(_fetch, wanted))

    queued: list[str] = []
    for url, outcome in results:
        domain = article_quality.domain_of(url)
        if isinstance(outcome, Exception):
            store.feed_state_update(db, url, domain=domain, status=0, failed=True)
            continue
        status, hits, etag, modified = outcome
        added: list[str] = []
        if hits:
            added = queue_candidates(
                db, hits, producer="feed", query=url, session=session,
                limit=max_candidates_per_call(),
            )
        store.feed_state_update(
            db, url, domain=domain, etag=etag, last_modified=modified,
            status=status, items_added=len(added), failed=status >= 400,
        )
        queued.extend(added)
    return queued


# --------------------------------------------------------------------------- #
# Bulk producer: XML sitemaps of domains that already proved themselves        #
# --------------------------------------------------------------------------- #
# A SERP call costs a 5-20s provider interval and yields ~1-2 keepers. One
# sitemap fetch against a domain this system has ALREADY validated enumerates
# that domain's whole back-catalogue -- hundreds of article URLs for the same
# single request. That is the difference between scaling discovery by tuning
# pacing and scaling it by changing the unit of discovery from "a query" to
# "a domain", and it is the only lever here that moves the rate by an order of
# magnitude rather than a factor.
#
# The catch is precision: a sitemap gives a bare URL with no title or snippet,
# and `article_quality.prefilter` scores mostly on title/snippet evidence, so
# raw sitemap URLs would score ~0.14 and be rejected wholesale by the 0.30
# floor. `slug_title` recovers the missing signal from the URL slug itself
# (`/rsi-2-strategy-backtest/` -> "rsi 2 strategy backtest"), which is real
# topical evidence rather than a way around the threshold: a slug with no
# strategy vocabulary still scores below the floor and is still dropped.
_SLUG_NOISE = re.compile(
    r"^(?:\d+|index|home|default|blog|posts?|articles?|news|p|page|en|amp)$", re.I
)
_SLUG_STRIP_EXT = re.compile(r"\.(?:html?|php|aspx?|jsp)$", re.I)


def sitemap_enabled() -> bool:
    """``SITEMAP_DISCOVERY=0`` disables the bulk producer."""
    return os.environ.get("SITEMAP_DISCOVERY", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def sitemap_domains_per_pass() -> int:
    try:
        return max(0, int(os.environ.get("SITEMAP_DOMAINS_PER_PASS", "3")))
    except ValueError:
        return 3


def sitemap_urls_per_domain() -> int:
    try:
        return max(1, int(os.environ.get("SITEMAP_URLS_PER_DOMAIN", "25")))
    except ValueError:
        return 25


def sitemap_min_score() -> float:
    """Quality floor for slug-only sitemap candidates.

    Lower than the SERP floor because these candidates have no snippet to score
    (see ``queue_candidates``), and the risk that gap would otherwise carry is
    already covered upstream: harvesting only ever runs against domains whose
    measured gate pass rate -- or standing seed trust -- has earned the fetch.
    The slug must still show real topical vocabulary; a contact page or company
    bio scores near zero and is dropped either way.
    """
    try:
        return float(os.environ.get("SITEMAP_PREFILTER_MIN_SCORE", "0.21"))
    except ValueError:
        return 0.21


def sitemap_recrawl_hours() -> float:
    """How long before a domain's sitemap is worth walking again. A blog does
    not publish hourly, so re-walking is nearly pure waste; the cursor exists to
    push the pass on to a domain that has something new."""
    try:
        return max(1.0, float(os.environ.get("SITEMAP_RECRAWL_HOURS", "24")))
    except ValueError:
        return 24.0


def slug_title(url: str) -> str:
    """Best-effort article title recovered from a URL slug.

    Returns "" when the path carries no word-like segment (bare ids, dates,
    pagination), which leaves such a candidate to be scored on nothing and
    dropped -- the correct outcome.
    """
    try:
        segments = [seg for seg in urlparse(url).path.split("/") if seg]
    except Exception:  # noqa: BLE001
        return ""
    for segment in reversed(segments):
        segment = _SLUG_STRIP_EXT.sub("", segment)
        if not segment or _SLUG_NOISE.match(segment):
            continue
        words = [word for word in re.split(r"[-_+.%]+", segment) if word]
        # Keep only slugs that read like prose: a single token, or a string of
        # hex/id characters, is not a title.
        words = [word for word in words if not word.isdigit()]
        if len(words) < 2:
            continue
        return " ".join(words)
    return ""


def _sitemap_authority(rep: dict[str, Any]) -> float:
    """Laplace-smoothed gate pass RATE for a domain, as a 0..1 prior.

    This is a genuine pre-fetch quality signal (how often this domain's pages
    have survived the content gate), which is exactly what ``SearchHit.authority``
    means for the other producers.
    """
    passes = int(rep.get("gate_pass", 0) or 0)
    rejects = int(rep.get("gate_reject", 0) or 0)
    return (passes + 1.0) / (passes + rejects + 2.0)


def sitemap_candidate_domains(db: str, *, limit: int) -> list[tuple[str, dict[str, Any]]]:
    """Proven (or seed-trusted) domains whose sitemap is due for a harvest.

    Ranked by alpha-gate outcomes first, then gate passes: a domain whose
    articles produced strategies that actually survived out-of-sample is the
    best place to spend a bulk harvest.
    """
    if limit <= 0:
        return []
    try:
        reputation = store.domain_reputation(db)
    except Exception as exc:  # noqa: BLE001 - bulk harvesting is best-effort
        print(f"[discovery] sitemap candidates unavailable: {exc!r}")
        return []
    now = article_quality._now_iso()
    cutoff = (
        dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=sitemap_recrawl_hours())
    ).isoformat()

    def due(rep: dict[str, Any]) -> bool:
        if str(rep.get("muted_until") or "") > now:
            return False
        return str(rep.get("sitemap_polled") or "") <= cutoff

    proven = [
        (domain, rep) for domain, rep in reputation.items()
        if domain
        and int(rep.get("gate_pass", 0) or 0) >= 1
        and int(rep.get("gate_pass", 0) or 0) > int(rep.get("gate_reject", 0) or 0)
        and due(rep)
    ]
    proven.sort(
        key=lambda item: (
            int(item[1].get("alpha_passes", 0) or 0),
            int(item[1].get("gate_pass", 0) or 0),
        ),
        reverse=True,
    )
    picks = proven[:limit]
    # Bootstrap: before any domain has earned a reputation there is nothing to
    # mine, so fall back to the domains behind the seed feeds -- sources this
    # system already trusts enough to subscribe to.
    if len(picks) < limit:
        taken = {domain for domain, _rep in picks}
        for feed in SEED_FEEDS:
            if len(picks) >= limit:
                break
            domain = article_quality.domain_of(feed)
            if not domain or domain in taken:
                continue
            rep = reputation.get(domain, {})
            if not due(rep):
                continue
            taken.add(domain)
            picks.append((domain, rep))
    return picks


def _default_sitemap_harvest(root_url: str, limit: int) -> list[str]:
    return source_scanner._sitemap_article_links(root_url, limit, {})


def harvest_sitemaps(
    db: str,
    *,
    session=requests,
    harvest: Any = None,
    domains: list[tuple[str, dict[str, Any]]] | None = None,
) -> list[str]:
    """Walk the sitemaps of a few proven domains and queue what survives ranking.

    Domains are harvested concurrently: the per-domain politeness spacing that
    dominates fetching costs nothing across DIFFERENT hosts, exactly as in
    :func:`run_pass`. Never raises.
    """
    if not sitemap_enabled():
        return []
    harvest = harvest or _default_sitemap_harvest
    picks = (
        domains if domains is not None
        else sitemap_candidate_domains(db, limit=sitemap_domains_per_pass())
    )
    if not picks:
        return []
    per_domain = sitemap_urls_per_domain()

    def _one(pick: tuple[str, dict[str, Any]]) -> tuple[str, dict[str, Any], list[str]]:
        domain, rep = pick
        home = f"https://{domain}/"
        try:
            if not robots_allowed(home, session=session):
                return domain, rep, []
            # Over-fetch: `_specific_article_url` inside the harvester is a shape
            # check only, so ask for more than needed and let the ranker choose.
            links = harvest(home, per_domain * 4) or []
        except Exception as exc:  # noqa: BLE001 - one dead sitemap is not a pass
            print(f"[discovery] sitemap harvest failed for {domain}: {exc!r}")
            links = []
        return domain, rep, list(links)

    if len(picks) == 1:
        results = [_one(picks[0])]
    else:
        with ThreadPoolExecutor(max_workers=len(picks)) as pool:
            results = list(pool.map(_one, picks))

    urls: list[str] = []
    for domain, rep, links in results:
        # Stamp even an empty harvest: a domain with no readable sitemap must not
        # be retried on every single pass.
        try:
            store.mark_sitemap_polled(db, domain)
        except Exception as exc:  # noqa: BLE001
            print(f"[discovery] sitemap cursor update failed for {domain}: {exc!r}")
        if not links:
            continue
        authority = _sitemap_authority(rep)
        hits = [
            web_search.SearchHit(
                url=link, title=slug_title(link), provider="sitemap", authority=authority,
            )
            for link in links
        ]
        try:
            urls.extend(queue_candidates(
                db, hits, producer="sitemap", query=domain, session=session,
                limit=per_domain, per_domain=per_domain,
                min_score=sitemap_min_score(),
            ))
        except Exception as exc:  # noqa: BLE001
            print(f"[discovery] sitemap queueing failed for {domain}: {exc!r}")
    return urls


# --------------------------------------------------------------------------- #
# Reputation-driven promotion / demotion                                       #
# --------------------------------------------------------------------------- #
def promote_domains(db: str, *, session=requests, limit: int = 4) -> list[str]:
    """Subscribe to feeds of domains that have proven themselves.

    A domain that has supplied documents which cleared the content gate is worth
    a standing subscription: from then on its new articles arrive without
    spending a search call at all. This is the compounding part of the system --
    search finds a good source once, feeds keep it forever.
    """
    try:
        reputation = store.domain_reputation(db)
        existing = {
            article_quality.domain_of(url) for url in known_feeds(db)
        }
    except Exception as exc:  # noqa: BLE001
        print(f"[discovery] promotion skipped: {exc!r}")
        return []
    ranked = sorted(
        (
            rep for domain, rep in reputation.items()
            if domain and domain not in existing
            and rep.get("gate_pass", 0) >= 2
            and rep.get("gate_pass", 0) > rep.get("gate_reject", 0)
        ),
        key=lambda rep: (rep.get("alpha_passes", 0), rep.get("gate_pass", 0)),
        reverse=True,
    )
    promoted: list[str] = []
    for rep in ranked[:limit]:
        domain = str(rep["domain"])
        home = f"https://{domain}/"
        try:
            if not robots_allowed(home, session=session):
                continue
            resp = session.get(home, headers=source_scanner.HEADERS, timeout=12)
            html = getattr(resp, "text", "") or ""
        except Exception as exc:  # noqa: BLE001
            print(f"[discovery] feed autodiscovery failed for {domain}: {exc!r}")
            continue
        for feed_url in web_search.discover_feed_urls(home, html, limit=1):
            store.feed_state_update(db, feed_url, domain=domain, status=0)
            promoted.append(feed_url)
            print(f"[discovery] promoted {domain} -> subscribed to {feed_url}")
    return promoted


def demote_domains(db: str, *, min_attempts: int = 8, days: int = 30) -> list[str]:
    """Mute domains whose pages keep failing the content gate.

    Expiring rather than permanent: a site can change, and a hard block would
    need operator action to undo.
    """
    muted: list[str] = []
    try:
        reputation = store.domain_reputation(db)
    except Exception as exc:  # noqa: BLE001
        print(f"[discovery] demotion skipped: {exc!r}")
        return []
    now = article_quality._now_iso()
    for domain, rep in reputation.items():
        attempts = rep.get("gate_pass", 0) + rep.get("gate_reject", 0)
        if (
            attempts >= min_attempts
            and rep.get("gate_pass", 0) == 0
            and str(rep.get("muted_until") or "") <= now
        ):
            store.mute_domain(db, domain, days=days)
            muted.append(domain)
            print(f"[discovery] muted {domain} for {days}d ({attempts} fetches, 0 usable)")
    return muted


_last_maintenance = 0.0


def maintenance_interval() -> float:
    try:
        return max(60.0, float(os.environ.get("DISCOVERY_MAINTENANCE_SECONDS", "21600")))
    except ValueError:
        return 21600.0


def maintain(db: str, *, session=requests, force: bool = False) -> None:
    """Periodic housekeeping: fold run outcomes into reputation, promote proven
    domains, mute dead ones.

    Self-throttled (6h by default) so the discovery pass can call it every time
    without the caller having to own a schedule; ``force=True`` runs it now.
    """
    global _last_maintenance
    now = time.monotonic()
    if not force and _last_maintenance and now - _last_maintenance < maintenance_interval():
        return
    _last_maintenance = now
    steps = [
        ("reputation refresh", lambda: store.refresh_domain_reputation_from_runs(db)),
        ("demotion", lambda: demote_domains(db)),
    ]
    if not web_search.tavily_only():
        # Promotion crawls domain homepages for feed autodiscovery -- inactive
        # under TAVILY_ONLY, like feed polling itself.
        steps.append(("promotion", lambda: promote_domains(db, session=session)))
    for step, fn in steps:
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 - housekeeping never blocks a cycle
            print(f"[discovery] {step} failed: {exc!r}")


__all__ = [
    "enabled", "discover", "run_pass", "queue_candidates", "poll_feeds",
    "promote_domains", "demote_domains", "maintain", "robots_allowed",
    "choose_provider", "rank_providers", "producer_name", "SEED_FEEDS",
    "harvest_sitemaps", "sitemap_candidate_domains", "sitemap_enabled",
    "slug_title",
]
