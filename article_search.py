"""Search-first article discovery frontier.

Flips the unit of discovery from "site to crawl" (source_scanner's fixed
DEFAULT_SOURCES pool) to "search query to run": a deterministic grid of
{strategy family} x {instrument} x {qualifier} queries, sampled yield-
weighted, fans out to several producers -- KEYLESS web search and feed polling
(``produce_web`` -> ``web_discovery``, the primary supply), GitHub repository
search (``produce_github``), zero-network link-graph harvesting off pages
already fetched (``harvest_links``), and the now-optional Gemini grounded
search (``produce_grounded``, off unless ``GROUNDED_SEARCH=1``). Candidate URLs
land in the ``frontier`` table and are consumed (``pull_source_docs``) through
the EXISTING source_scanner gates (``is_safe_source_url``,
``_specific_article_url``, ``_parse_html``, ``_looks_like_strategy_article``)
plus the quality gate in ``article_quality``, so everything downstream of a
``SourceDoc`` -- ``store.log_source_docs``, claiming, research -- is
unchanged. A saturated fixed source list stops finding fresh material; a
search query grid does not.

Every producer and the consumer are best-effort: none of them may raise into
the caller. Supply failing for a cycle must never abort a cycle.
"""
from __future__ import annotations

import datetime as dt
import os
import random
import re
import threading
from typing import Any, Callable
from zoneinfo import ZoneInfo
from urllib.parse import quote, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import article_quality
import llm
import source_scanner
import store
import web_discovery
import web_search

# --------------------------------------------------------------------------- #
# Deterministic query grid (no LLM involved in building it -- only in         #
# answering it, see produce_grounded).                                        #
# --------------------------------------------------------------------------- #
FAMILIES = [
    "mean reversion", "momentum", "breakout", "trend following", "pairs trading",
    "statistical arbitrage", "carry", "volatility premium", "seasonality",
    "overnight edge", "RSI", "moving average crossover", "opening range",
    "gap trading", "factor investing",
]
INSTRUMENTS = ["stocks", "ETF", "futures", "crypto", "forex", "index", "commodities", "options"]
QUALIFIERS = [
    "backtest results", "trading strategy entry exit rules",
    "quantitative strategy blog {year}", "systematic trading rules",
    "strategy performance {year}",
]

# A compact, high-signal addition to the broad 600-query strategy grid. These
# are topic/context combinations rather than fixed URLs, so grounded discovery
# can reach new repositories, universities, central banks, exchanges, and quant
# research desks as they appear. The original grid remains intact and is still
# sampled/yield-weighted when these topics are exhausted or unproductive.
HIGH_SIGNAL_QUERIES = [
    ("market microstructure order flow price impact", "academic working paper", "empirical signal transaction costs"),
    ("algorithmic execution limit order book", "quantitative finance preprint", "out-of-sample trading evidence"),
    ("cointegration mean reversion statistical arbitrage", "econometric time series research", "portfolio formation backtest"),
    ("return predictability regime switching", "statistics methodology applied to finance", "out-of-sample forecast"),
    ("cross-sectional momentum value quality low volatility", "institutional quant research", "factor portfolio construction"),
    ("systematic macro trend carry", "asset manager research paper", "risk-adjusted backtest transaction costs"),
    ("volatility forecasting tail risk drawdown", "risk management working paper", "implementable portfolio rule"),
    ("Kelly criterion risk parity allocation", "portfolio management research", "constrained position sizing"),
    ("machine learning financial time series", "computational finance preprint", "strict out-of-sample transaction costs"),
    ("change point detection bootstrap time series", "statistical methodology research", "financial trading application"),
    ("liquidity premium order imbalance", "exchange or central bank research", "empirical return predictor"),
    ("factor timing anomaly robustness", "buy-side quantitative research", "replication after costs"),
]
_HIGH_SIGNAL_PRIOR_MULTIPLIER = 3.0

# Track C -- widen the achievable Sharpe/frequency frontier by steering discovery
# toward families that produce MANY-SMALL-WIN, higher-Sharpe, higher-frequency
# strategies (mean reversion, oscillator resets, intraday edges). These clear the
# OOS trade-count gate and beat a bull benchmark on risk-adjusted terms far more
# readily than the low-frequency trend-following families that dominated the
# funnel. A mild prior only -- the yield-weighting still lets any family win on
# its own survivals. Set MEAN_REVERSION_FAMILY_PRIOR=1 to disable.
_HIGH_FREQUENCY_FAMILIES = frozenset({
    "mean reversion", "RSI", "opening range", "gap trading", "overnight edge",
    "volatility premium",
})


def _mean_reversion_family_prior() -> float:
    try:
        return max(1.0, float(os.environ.get("MEAN_REVERSION_FAMILY_PRIOR", "1.6")))
    except (TypeError, ValueError):
        return 1.6

# Per-fill producer call budgets (see pull_source_docs). GitHub search is a
# fixed cap; grounded search defaults to the same number but is env-tunable
# since it is the quota-sensitive producer.
_DEFAULT_GROUNDED_CALLS_PER_FILL = 2
_GITHUB_CALLS_PER_FILL = 2

# Set to today's Pacific date the moment a grounded call smells like a quota
# outage, so the rest of the day's pulls skip straight past it instead of
# re-discovering the same 429 on every fill (discovery is paid once).
_grounded_dead_until: dt.date | None = None
# Local per-Pacific-day budget across the two URL-finding Flash-Lite rungs.
# 3.5 Flash-Lite and 3.1 Flash-Lite each carry 500 RPD, so the same research key
# can make up to 1,000 URL-finding calls after the first model ladders to the
# second. Once both rungs are exhausted, discovery parks and the GitHub-token
# producer becomes the last-resort URL source.
_grounded_calls_today = 0
_grounded_calls_day: dt.date | None = None

_PACIFIC = ZoneInfo("America/Los_Angeles")


def _pacific_today() -> dt.date:
    """Current date in America/Los_Angeles -- the boundary Google's free-tier
    daily quota resets on (midnight Pacific)."""
    return dt.datetime.now(dt.timezone.utc).astimezone(_PACIFIC).date()


def _grounded_daily_cap() -> int:
    return int(os.environ.get("GROUNDED_CALLS_PER_DAY", "1000"))


def iter_queries() -> list[tuple[str, str, str]]:
    """The full (family, instrument, qualifier) grid, deterministic order."""
    broad = [
        (family, instrument, qualifier)
        for family in FAMILIES
        for instrument in INSTRUMENTS
        for qualifier in QUALIFIERS
    ]
    return broad + [query for query in HIGH_SIGNAL_QUERIES if query not in broad]


def build_query(family: str, instrument: str, qualifier: str) -> tuple[str, str]:
    """(query_text, query_key). The key leaves the qualifier UNformatted so it
    stays stable across years; the text substitutes the current UTC year."""
    year = dt.datetime.now(dt.timezone.utc).year
    query_key = f"{family}|{instrument}|{qualifier}"
    query_text = f"{family} {instrument} {qualifier.format(year=year)}"
    return query_text, query_key


def pick_query(db: str, rng: random.Random | None = None, producer: str = "grounded") -> tuple[str, str]:
    """Yield-weighted sample over the query grid.

    weight = (survived + 0.5) / (added + 2.0) per query_key, keyed off
    frontier_yield rows for the given ``producer`` -- each producer is steered
    by its OWN survivals (a query that pans out on GitHub may be a dud in
    grounded search and vice versa). A query never tried gets the exploration
    prior 0.5/2.0 = 0.25, so every key stays reachable even once the grid has
    favorites.
    """
    rng = rng or random.Random()
    weights = store.frontier_yield_weights(db)
    combos = iter_queries()
    grid = [build_query(family, instrument, qualifier) for family, instrument, qualifier in combos]
    high_signal_set = frozenset(HIGH_SIGNAL_QUERIES)
    family_prior = _mean_reversion_family_prior()
    sample_weights = []
    for combo, (_query_text, query_key) in zip(combos, grid, strict=True):
        added, survived = weights.get((producer, query_key), (0, 0))
        prior = _HIGH_SIGNAL_PRIOR_MULTIPLIER if combo in high_signal_set else 1.0
        # Nudge (but never force) discovery toward high-frequency / mean-reversion
        # families; combo[0] is the family for broad grid queries.
        if combo[0] in _HIGH_FREQUENCY_FAMILIES:
            prior *= family_prior
        sample_weights.append(prior * (survived + 0.5) / (added + 2.0))
    return rng.choices(grid, weights=sample_weights, k=1)[0]


def active_producers() -> tuple[str, ...] | None:
    """Frontier producers whose rows may be drained, or None for all of them.

    Under ``TAVILY_ONLY`` rows queued earlier by the inactive producers (keyless
    SERPs, feeds, sitemaps, GitHub, link graph) stay parked in the table: they
    neither count toward the pending target nor get fetched.
    """
    return (web_discovery.producer_name("tavily"),) if web_search.tavily_only() else None


def _pending_count(db: str) -> int:
    return store.frontier_pending_count(db, producers=active_producers())


def produce_web(
    db: str,
    *,
    session=requests,
    rng: random.Random | None = None,
    calls: int | None = None,
) -> list[str]:
    """PRIMARY producer: keyless web search + feed polling.

    Samples the same yield-weighted query grid the other producers use (on its
    own ``web`` lane) and hands the queries to ``web_discovery``, which picks a
    search provider by Thompson sampling, ranks the hits before any fetch, and
    queues the survivors. No API key, no daily model quota, and no midnight-
    Pacific stall.
    """
    if not web_discovery.enabled():
        return []
    rng = rng or random.Random()
    wanted = calls if calls is not None else web_discovery.calls_per_pass()
    queries: list[tuple[str, str]] = []
    seen_keys: set[str] = set()
    # Distinct queries per pass: repeating one query across providers returns
    # the same pages and wastes the pass.
    for _ in range(wanted * 3):
        if len(queries) >= wanted:
            break
        query_text, query_key = pick_query(db, rng=rng, producer="web")
        if query_key in seen_keys:
            continue
        seen_keys.add(query_key)
        queries.append((query_text, query_key))
    try:
        return web_discovery.run_pass(db, queries=queries, session=session, rng=rng)
    except Exception as exc:  # noqa: BLE001 - discovery producer is best-effort
        print(f"[frontier] keyless web discovery failed: {exc!r}")
        return []


# --------------------------------------------------------------------------- #
# Background frontier supply                                                   #
# --------------------------------------------------------------------------- #
# Searching is keyless and cheap, but it is not FAST: providers are paced 5-20s
# apart, so a six-call top-up costs the better part of a minute. Paying that on
# the critical path of a cache fill made the research lane as slow as the search
# pacing, which was tolerable only while builders were the slow half of the
# pipeline. Instead, keep a standing buffer of ranked candidates topped up off
# the critical path, so a fill normally finds the frontier already deep and just
# drains it.
_supply_thread: threading.Thread | None = None
_supply_lock = threading.Lock()


def background_supply_enabled() -> bool:
    """Off-critical-path top-up; ``FRONTIER_BACKGROUND_SUPPLY=0`` disables it.

    The thread always searches with the real ``requests`` session (it outlives
    whatever call started it), so it is switched off for tests, which inject
    their own sessions and promise not to touch the network.
    """
    configured = os.environ.get("FRONTIER_BACKGROUND_SUPPLY")
    if configured is None:
        # The buffer exists to hide keyless-provider pacing (5-20s per call).
        # Tavily answers in a second or two and bills per call, so under
        # TAVILY_ONLY it is off unless the operator asks for it explicitly.
        return not web_search.tavily_only()
    return configured.strip().lower() not in {"0", "false", "no", "off"}


def frontier_target_pending() -> int:
    """How many ranked candidates to keep queued ahead of demand.

    This is the cap that decides the discovery duty cycle: background supply
    stops the moment the frontier holds this many pending rows, so it is what
    binds once producers are fast enough to refill quickly. A pending row costs
    a table row and nothing else -- it is only a candidate, not a fetch -- so
    the buffer is kept deep enough that a builder never waits on search pacing.
    """
    try:
        return max(0, int(os.environ.get("FRONTIER_TARGET_PENDING", "60")))
    except ValueError:
        return 60


def background_supply_passes() -> int:
    try:
        return max(1, int(os.environ.get("FRONTIER_BACKGROUND_PASSES", "4")))
    except ValueError:
        return 4


def _refill_frontier(db: str, target: int) -> None:
    passes = background_supply_passes()
    while passes > 0 and _pending_count(db) < target:
        passes -= 1
        try:
            if not produce_web(db):
                break  # a pass that found nothing will not do better immediately
        except Exception as exc:  # noqa: BLE001 - background supply is best-effort
            print(f"[frontier] background top-up failed: {exc!r}")
            break


def start_background_supply(db: str, *, target: int | None = None) -> bool:
    """Kick off an off-critical-path frontier top-up. Returns False if one is
    already running (only ever one per process; the frontier is shared state and
    two concurrent refills would just duplicate each other's queries)."""
    global _supply_thread
    if not web_discovery.enabled() or not background_supply_enabled():
        return False
    target = frontier_target_pending() if target is None else target
    if target <= 0:
        return False
    with _supply_lock:
        if _supply_thread is not None and _supply_thread.is_alive():
            return False
        thread = threading.Thread(
            target=_refill_frontier,
            args=(db, target),
            name="frontier-background-supply",
            daemon=True,
        )
        _supply_thread = thread
    thread.start()
    return True


def grounded_enabled() -> bool:
    """Gemini grounded search is OFF by default now that keyless discovery
    covers URL finding; ``GROUNDED_SEARCH=1`` brings it back as an extra
    producer (it still costs a metered, project-wide grounded call)."""
    return os.environ.get("GROUNDED_SEARCH", "0").strip().lower() in {"1", "true", "yes", "on"}


def grounded_available() -> bool:
    """False for the rest of the Pacific day once a quota outage was seen or the
    local GROUNDED_CALLS_PER_DAY cap (see _grounded_daily_cap) was reached; a fresh Pacific day
    resets both -- matching Google's midnight-Pacific free-tier quota reset."""
    today = _pacific_today()
    if _grounded_dead_until is not None and today <= _grounded_dead_until:
        return False
    return not (
        _grounded_calls_day == today
        and _grounded_calls_today >= _grounded_daily_cap()
    )


def _resolve_grounding_uri(uri: str) -> str:
    """Resolve a vertexaisearch grounding redirect to the real article URL.

    Non-redirect URIs (already a direct article link) pass through unchanged.
    A separate function so tests can monkeypatch the resolver instead of
    faking `requests` -- no network happens in this module during a test run.
    """
    parsed = urlparse(uri or "")
    if parsed.netloc.lower() != "vertexaisearch.cloud.google.com":
        return uri
    resp = requests.get(uri, timeout=15, allow_redirects=True, stream=True)
    try:
        return resp.url
    finally:
        resp.close()


def produce_grounded(db: str, *, workflow_id: str = "A", transport: Callable | None = None) -> list[str]:
    """One grounded-search Gemini call for a yield-weighted query; article
    URLs pass the safety + specific-article gates before being queued."""
    if web_search.tavily_only():
        return []
    global _grounded_dead_until, _grounded_calls_today, _grounded_calls_day
    if not grounded_available():
        return []
    query_text, query_key = pick_query(db)
    prompt = (
        f"Find exactly four distinct, recent, publicly readable research papers, working papers, or quantitative research posts about: {query_text}. "
        f"Prefer work with an implementable predictor, portfolio-formation, risk, or execution rule and empirical results. "
        f"Also include financially relevant pure theory or transferable time-series/statistical methodology when it can support a falsifiable trading hypothesis. "
        f"Prefer quantitative-finance/econometrics/statistics repositories and institutional research desks, but do not restrict results to named websites. "
        f"Exclude news, day-specific market forecasts or signal calls, product/book/course pages, "
        f"social-media posts, and theory with no plausible financial or time-series application. "
        f"Return four direct article URLs, not homepages, category indexes, or repository roots."
    )
    # Count the call BEFORE making it (a failed call still burned a request);
    # when the local daily cap is reached, park grounded for the rest of the
    # Pacific day exactly like a real 429 would. Discovery then falls through to
    # the GitHub-PAT producer for the rest of the day.
    today = _pacific_today()
    if _grounded_calls_day != today:
        _grounded_calls_day = today
        _grounded_calls_today = 0
    _grounded_calls_today += 1
    if _grounded_calls_today >= _grounded_daily_cap():
        _grounded_dead_until = today
        print(
            f"[frontier] grounded daily cap ({_grounded_daily_cap()}) reached; "
            "parking grounded search until midnight Pacific (research falls back to GitHub)"
        )
    try:
        chunks = llm.generate_grounded(
            prompt,
            workflow_id=workflow_id,
            agent_role="research",
            transport=transport,
            model_chain=llm.research_url_models(),
            max_results=4,
        )
    except Exception as exc:  # noqa: BLE001 - discovery producer is best-effort
        print(f"[frontier] grounded search failed: {exc!r}")
        msg = str(exc).lower()
        if any(token in msg for token in ("429", "quota", "resource_exhausted")):
            _grounded_dead_until = _pacific_today()
            print("[frontier] grounded search out of quota; parking until midnight Pacific (research falls back to GitHub)")
        return []
    urls: list[str] = []
    for chunk in chunks:
        uri = (chunk or {}).get("uri") or ""
        if not uri:
            continue
        try:
            resolved = _resolve_grounding_uri(uri)
        except Exception as exc:  # noqa: BLE001 - one bad redirect must not drop the batch
            print(f"[frontier] could not resolve grounding uri: {exc!r}")
            continue
        if not resolved or not source_scanner.is_safe_source_url(resolved):
            continue
        if not source_scanner._specific_article_url(resolved):
            continue
        if resolved not in urls:
            urls.append(resolved)
        if len(urls) >= 4:
            break
    added = store.frontier_add(db, urls, producer="grounded", query=query_key)
    if added:
        print(f"[frontier] grounded query '{query_key}' added {added} candidate url(s)")
    return urls


def _github_headers() -> dict[str, str]:
    """GitHub search headers, authenticated when a token is available.

    Unauthenticated GitHub search is capped at 60 requests/hour, which the
    frontier trips within a fill or two and then parks on repeated 403s --
    exactly the supply starvation that leaves lanes idle once grounded search
    has spent its daily quota. A ``GITHUB_TOKEN`` (or ``GH_TOKEN``) raises the
    ceiling to 5,000/hour, keeping the fallback producer alive as new-source
    supply. Token is read per call so it can be rotated without a restart.
    """
    headers = {**source_scanner.HEADERS, "Accept": "application/vnd.github+json"}
    token = source_scanner.github_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


# GitHub repo search ANDs every bare word in `q`, so feeding it the full
# "{family} {instrument} {qualifier} {year}" grid string (e.g. "momentum index
# backtest results 2026") matches almost nothing -- the trickle that starves the
# frontier once grounded is out of quota. Search instead on just the
# discriminating family (+ terse instrument) terms and add repo-quality
# qualifiers so the frontier gets real, non-trivial, live projects.
_GITHUB_QUALIFY = "in:name,description,readme stars:>2 fork:false archived:false"

# How many repo URLs one search may push into the frontier. GitHub returns 30
# per page and every one of them used to be queued, so a single last-resort
# search out-supplied a whole day of keyless web discovery and the frontier
# became mostly repos. It is a BACKUP producer, so it gets a backup-sized share.
_GITHUB_URLS_PER_SEARCH = 6

# Repo shapes that can never be a strategy write-up: star dumps, link
# directories, awesome-lists, scaffolding. These are exactly what `sort=updated`
# surfaced -- bots re-push them every day, so "most recently updated" ranked
# link farms above real quant projects (observed: awesome-stars, github-trending,
# claude-directory, github-bookmarks-stars).
_GITHUB_REPO_REJECT = re.compile(
    r"awesome|\bstars?\b|bookmark|trending|curated|directory|"
    r"\b(?:list|collection|index|catalog)[-_ ]?(?:of|s)?\b|"
    r"cheat[-_ ]?sheet|roadmap|dotfiles|interview|boilerplate|"
    r"\b(?:template|starter|scaffold|skeleton)\b|\bresources?\b|\blinks?\b",
    re.I,
)
# ...and the topical evidence a repo must show in its own name/description/topics
# before it is worth a README crawl. A repo that cannot say it is about trading
# in its own metadata is not the article supply this pipeline needs.
_GITHUB_REPO_TOPICAL = re.compile(
    r"trading|trade[rs]?\b|strateg|backtest|quant|alpha|portfolio|momentum|"
    r"mean[-_ ]?revers|arbitrage|market[-_ ]?mak|factor|signal|indicator|"
    r"algo|hft|futures|options|equit|stock|crypto|forex|fx\b|volatilit",
    re.I,
)


def _github_repo_is_useful(item: dict) -> bool:
    """True when a repo search hit looks like a real strategy project.

    Judged on the metadata the search already paid for (name, description,
    topics) -- no extra request. Both tests must pass: nothing that reads like a
    link dump, and something that reads like trading research.
    """
    name = str(item.get("full_name") or item.get("name") or "")
    description = str(item.get("description") or "")
    topics = " ".join(str(topic) for topic in (item.get("topics") or []))
    material = f"{name} {description} {topics}"
    if _GITHUB_REPO_REJECT.search(material):
        return False
    if not description.strip() and not topics.strip():
        # No self-description at all: nothing to judge, and in practice these are
        # personal scratch repos. Not worth a README fetch.
        return False
    return bool(_GITHUB_REPO_TOPICAL.search(material))


def _github_search_query(query_key: str) -> str:
    """Turn a pipe-delimited `family|instrument|qualifier` grid key into a
    GitHub-repo-search-friendly query: the family topic, plus the instrument
    only when it is a terse word (not a long high-signal doc-type phrase),
    followed by the repo-quality qualifiers."""
    parts = [p.strip() for p in query_key.split("|") if p.strip()]
    core = parts[0] if parts else query_key
    if len(parts) >= 2 and len(parts[1].split()) <= 2:
        core = f"{core} {parts[1]}"
    core = core.replace("{year}", "").strip()
    return f"{core} {_GITHUB_QUALIFY}".strip()


def produce_github(db: str, *, session=requests) -> list[str]:
    """One GitHub repo search for a yield-weighted query.

    Authenticated when ``GITHUB_TOKEN``/``GH_TOKEN`` is set (see
    ``_github_headers``), otherwise unauthenticated and subject to the 60/hour
    ceiling. Repo URLs are INDEXES, not articles -- pull_source_docs expands
    each one via source_scanner._github_article_docs before it can become a
    SourceDoc.
    """
    if web_search.tavily_only():
        return []
    query_text, query_key = pick_query(db, producer="github")
    # Relevance (GitHub's default best-match) rather than sort=updated: recency
    # ranking rewarded bot-refreshed link dumps, which is how the frontier filled
    # up with awesome-lists instead of strategy projects.
    url = (
        "https://api.github.com/search/repositories"
        f"?q={quote(_github_search_query(query_key))}&per_page=30"
    )
    headers = _github_headers()
    try:
        resp = session.get(url, headers=headers, timeout=15)
    except Exception as exc:  # noqa: BLE001 - discovery producer is best-effort
        print(f"[frontier] github search failed: {exc!r}")
        return []
    source_scanner.record_github_rate_limit(resp, authenticated="Authorization" in headers)
    status = getattr(resp, "status_code", 200)
    if status in (403, 429):
        print(f"[frontier] github search rate-limited ({status})")
        return []
    try:
        resp.raise_for_status()
        items = resp.json().get("items", []) or []
    except Exception as exc:  # noqa: BLE001 - malformed response is not fatal
        print(f"[frontier] github search response error: {exc!r}")
        return []
    kept = [
        item for item in items
        if item.get("html_url") and _github_repo_is_useful(item)
    ]
    dropped = len(items) - len(kept)
    urls = [item["html_url"] for item in kept][:_GITHUB_URLS_PER_SEARCH]
    added = store.frontier_add(db, urls, producer="github", query=query_key)
    if added or dropped:
        print(
            f"[frontier] github query '{query_key}' added {added} repo url(s) "
            f"({dropped} non-article repo(s) filtered)"
        )
    return urls


_LINK_HINT_RE = re.compile(r"strategy|backtest|momentum|reversion|breakout|trading|quant", re.I)


def harvest_links(page_url: str, html: str) -> list[str]:
    """Zero-network link-graph producer over already-fetched HTML.

    Keeps cross-domain http(s) anchors whose text or href hints at a strategy
    article and that pass the same _specific_article_url gate the legacy
    scanner uses for on-page links; caps at 20, deduped.
    """
    try:
        soup = BeautifulSoup(html or "", "html.parser")
    except Exception:  # noqa: BLE001 - malformed HTML yields nothing, not a crash
        return []
    host = urlparse(page_url).netloc.lower()
    seen: set[str] = set()
    out: list[str] = []
    for a in soup.find_all("a", href=True):
        href = a.get("href") or ""
        try:
            absolute = urljoin(page_url, href).split("#", 1)[0]
        except Exception:  # noqa: BLE001
            continue
        parsed = urlparse(absolute)
        if parsed.scheme not in {"http", "https"} or parsed.netloc.lower() == host:
            continue
        text = a.get_text(" ", strip=True)
        if not _LINK_HINT_RE.search(f"{text} {href}"):
            continue
        try:
            if not source_scanner._specific_article_url(absolute, text):
                continue
        except Exception:  # noqa: BLE001
            continue
        key = absolute.rstrip("/")
        if key in seen:
            continue
        seen.add(key)
        out.append(absolute)
        if len(out) >= 20:
            break
    return out


def _quality_verdict(
    url: str,
    html: str,
    doc: Any,
    *,
    reputation: dict[str, dict[str, Any]] | None = None,
    known_hashes: list[tuple[str, int]] | None = None,
) -> tuple[bool, float]:
    """``(passed, quality)`` for a fetched candidate.

    Both gates must agree: ``source_scanner._looks_like_strategy_article``
    decides "is this a strategy article at all" (unchanged contract), and
    ``article_quality.content_report`` decides "is it good enough to spend a
    research call on" -- it is what rejects video/vlog pages, paywall stubs,
    affiliate funnels and spun SEO copy that the keyword gate happily admits.
    Near-duplicates of documents already consumed are rejected here too.
    """
    try:
        if not source_scanner._looks_like_strategy_article(doc):
            return False, 0.0
    except Exception as exc:  # noqa: BLE001 - a gate crash rejects, never admits
        print(f"[frontier] strategy gate failed for {url}: {exc!r}")
        return False, 0.0
    if not article_quality.content_gate_enabled():
        return True, 1.0
    try:
        verdict = article_quality.content_report(
            url, html=html, text=doc.text, title=doc.title, reputation=reputation,
        )
    except Exception as exc:  # noqa: BLE001 - scoring must not drop a good doc
        print(f"[frontier] quality scoring failed for {url}: {exc!r}")
        return True, 0.0
    if not verdict.ok:
        print(f"[frontier] rejected {url}: {verdict.reject}")
        return False, 0.0
    if verdict.score < article_quality.content_threshold():
        print(f"[frontier] rejected {url}: quality {verdict.score:.2f} below floor")
        return False, verdict.score
    try:
        duplicate = article_quality.near_duplicate(
            article_quality.simhash(doc.text), known_hashes or [],
        )
    except Exception:  # noqa: BLE001
        duplicate = ""
    if duplicate:
        print(f"[frontier] rejected {url}: near-duplicate of {duplicate}")
        return False, verdict.score
    return True, verdict.score


def pull_source_docs(
    db: str,
    *,
    count: int,
    workflow_id: str = "A",
    use_gemini: bool = True,
    transport: Callable | None = None,
    fetch_all: Callable | None = None,
) -> list[Any]:
    """Top up the frontier if it is thin, then consume pending rows into
    SourceDoc objects through the existing scanner gates.

    Consumes only what it returns: at most ``count`` genuinely-usable (gated
    AND claimable) docs come back, and everything else stays ``pending`` --
    rows never fetched are untouched, and fetched surplus survivors are
    reverted to ``pending`` so a later fill re-serves them for free. Without
    that, validated articles beyond ``count`` would be stranded at ``fetched``
    forever (nothing re-crawls a consumed frontier row) and silently lost.

    Never raises: any unexpected failure is printed and whatever docs were
    already collected are returned, so supply can never abort a cycle.
    """
    fetch_all = fetch_all or source_scanner.fetch_all
    docs: list[Any] = []
    try:
        # Two four-URL Gemini calls are enough to provide a 2x validation buffer
        # for the four-document summarizer batch. A 4x/12-row target guaranteed
        # an unnecessary GitHub call even when Gemini returned all four requested
        # URLs, so GitHub was not truly the last-resort producer.
        target = max(count * 2, 8)
        grounded_budget = int(
            os.environ.get("GROUNDED_CALLS_PER_FILL", str(_DEFAULT_GROUNDED_CALLS_PER_FILL))
        )
        github_budget = _GITHUB_CALLS_PER_FILL
        if web_search.tavily_only():
            # Grounded and GitHub search are kept but inactive: Tavily (via
            # produce_web) is the only active web search method.
            grounded_budget = github_budget = 0

        # PRIMARY producer: keyless web search + feed polling. Costs no API key
        # and no model quota, so it runs first and, in the common case, alone --
        # and it gets a second pass (different providers, different queries)
        # before GitHub is reached at all. A pass that returns nothing stops the
        # loop so it cannot spin on a bad day.
        #
        # These inline passes only cover THIS fill's immediate need; the deeper
        # standing buffer is built by a background thread (see
        # start_background_supply below) so provider pacing stays off the
        # critical path of every fill.
        web_budget = int(os.environ.get("WEB_PASSES_PER_FILL", "2"))
        while (
            web_discovery.enabled()
            and web_budget > 0
            and _pending_count(db) < target
        ):
            web_budget -= 1
            if not produce_web(db):
                break

        # OPTIONAL producer: Gemini grounded URL search, only when the operator
        # re-enabled it (GROUNDED_SEARCH=1) and it still has quota today.
        while _pending_count(db) < target and grounded_budget > 0:
            if use_gemini and grounded_enabled() and grounded_available():
                grounded_budget -= 1
                produce_grounded(db, workflow_id=workflow_id, transport=transport)
            else:
                # Not usable this fill (Gemini off, opt-out, or quota-parked for
                # the day): stop retrying it so the loop cannot spin.
                grounded_budget = 0

        # BACKUP producer: only reach for GitHub search when grounded left the
        # frontier short (parked/off, or its queries came up dry this fill).
        # When grounded carries the fill, GitHub never fires -- keeping it a
        # fallback, not a co-equal source.
        while _pending_count(db) < target and github_budget > 0:
            github_budget -= 1
            if len(produce_github(db)) == 0:
                break

        # Best-first, not FIFO: the fetch is the expensive step, so spend it on
        # the highest-ranked candidates the producers queued (rows from
        # link-graph/GitHub carry score 0 and drain after the ranked ones).
        # The candidate POOL is wider than what will be fetched: ranking over
        # more rows picks better ones, and rows never reached stay pending at no
        # cost. The chunk size below, not this limit, is what bounds fetching.
        rows = store.frontier_pending(
            db, limit=max(count * 4, 24), producers=active_producers(), best_first=True,
        )
        survivals: list[tuple[str, str]] = []
        # Gate outcomes for this pull: (domain, passed, quality) rows feed the
        # per-domain reputation prior, and (url, title, passed) feeds the learned
        # pre-fetch model so the NEXT pull fetches fewer duds.
        gate_outcomes: list[tuple[str, bool, float]] = []
        served_domains: list[str] = []
        try:
            known_hashes = store.simhash_values(db)
        except Exception as exc:  # noqa: BLE001 - dedup memory is an optimization
            print(f"[frontier] simhash memory unavailable: {exc!r}")
            known_hashes = []
        try:
            reputation = store.domain_reputation(db)
        except Exception:  # noqa: BLE001
            reputation = {}

        github_rows = [row for row in rows if urlparse(row["url"]).netloc.lower() == "github.com"]
        article_rows = [row for row in rows if row not in github_rows]

        # Direct article rows first (one cheap fetch each), in chunks so a
        # fill that needs 1 doc does not consume 4x that in one gulp; the
        # early-stop below leaves un-fetched chunks pending for the next fill.
        # Deliberately demand-shaped, NOT sized to the fetch pool: a chunk is
        # fetched concurrently either way, so widening it does not make a fill
        # finish sooner -- it only fetches rows beyond `count`, and surplus
        # survivors are reverted to pending and re-fetched on a later fill.
        # Over-fetching here would mean paying for the same page twice.
        chunk_size = max(count * 2, 8)
        for start in range(0, len(article_rows), chunk_size):
            if len(docs) >= count:
                break  # rows never fetched stay 'pending', untouched
            chunk = article_rows[start:start + chunk_size]
            fetched_html = dict(fetch_all([row["url"] for row in chunk]))
            dead_ids: list[int] = []
            rejected_ids: list[int] = []
            fetched_ids: list[int] = []
            surplus_ids: list[int] = []
            gated: list[tuple[dict, Any]] = []
            for row in chunk:
                html = fetched_html.get(row["url"])
                if html is None:
                    dead_ids.append(row["id"])
                    continue
                try:
                    parsed = urlparse(row["url"])
                    doc = source_scanner._parse_html(row["url"], f"{parsed.scheme}://{parsed.netloc}", html)
                except Exception as exc:  # noqa: BLE001
                    print(f"[frontier] parse failed for {row['url']}: {exc!r}")
                    rejected_ids.append(row["id"])
                    continue
                passed, quality = _quality_verdict(
                    row["url"], html, doc, reputation=reputation, known_hashes=known_hashes,
                )
                gate_outcomes.append((article_quality.domain_of(row["url"]), passed, quality))
                try:
                    article_quality.model().observe(row["url"], doc.title, "", passed)
                except Exception as exc:  # noqa: BLE001 - learning is a bonus
                    print(f"[frontier] prefilter model update failed: {exc!r}")
                if passed:
                    gated.append((row, doc))
                    # Link-graph harvest runs only for pages that passed the strategy gate:
                    # junk pages link to junk (spam amplification), so restrict harvesting
                    # to gated survivors even though the fetch was already paid for.
                    try:
                        links = [] if web_search.tavily_only() else harvest_links(row["url"], html)
                        if links:
                            store.frontier_add(db, links, producer="link_graph")
                    except Exception as exc:  # noqa: BLE001 - link harvest is a bonus, not required
                        print(f"[frontier] link harvest failed for {row['url']}: {exc!r}")
                else:
                    rejected_ids.append(row["id"])
            # Docs the DB already knows (terminal/claimed doc or duplicate
            # content) would be dropped at claim time anyway, so they must not
            # count toward `count` -- returning them would starve the caller.
            claimable_ids = {
                id(doc) for doc in store.claimable_source_docs(db, [doc for _row, doc in gated])
            }
            for row, doc in gated:
                if id(doc) not in claimable_ids:
                    # Consumed (the fetch happened), just already known.
                    fetched_ids.append(row["id"])
                elif len(docs) < count:
                    docs.append(doc)
                    fetched_ids.append(row["id"])
                    survivals.append((row["producer"], row["query"]))
                    served_domains.append(article_quality.domain_of(doc.url))
                    try:
                        value = article_quality.simhash(doc.text)
                        if value:
                            store.simhash_add(db, store.frontier_url_key(doc.url), value)
                            known_hashes.append((store.frontier_url_key(doc.url), value))
                    except Exception as exc:  # noqa: BLE001 - dedup memory is optional
                        print(f"[frontier] simhash record failed: {exc!r}")
                else:
                    # Surplus survivor in the final chunk: hand it back to the
                    # frontier instead of stranding it at 'fetched' -- a later
                    # fill re-fetches it for free (zero producer/quota cost).
                    # No survival credit until it is actually served.
                    surplus_ids.append(row["id"])
            if dead_ids:
                store.frontier_mark(db, dead_ids, "dead")
            if rejected_ids:
                store.frontier_mark(db, rejected_ids, "rejected")
            if fetched_ids:
                store.frontier_mark(db, fetched_ids, "fetched")
            if surplus_ids:
                store.frontier_mark(db, surplus_ids, "pending")

        # GitHub repo rows are the secondary channel: each expansion crawls a
        # README plus several linked articles, so expand only to cover a
        # shortfall the direct article rows could not, capped to exactly that
        # shortfall. A repo's deeper unused articles are an accepted bounded
        # loss here -- re-expanding the repo later would repeat the whole
        # README + article crawl for material that is mostly consumed.
        if len(docs) < count:
            for row in github_rows:
                if len(docs) >= count:
                    break  # remaining repo rows stay 'pending'
                try:
                    article_docs = source_scanner._github_article_docs(
                        row["url"], max_pages=count - len(docs),
                    )
                except Exception as exc:  # noqa: BLE001 - one bad repo must not drop the batch
                    print(f"[frontier] github expand failed for {row['url']}: {exc!r}")
                    article_docs = []
                # Repo expansions used to skip the quality gate entirely (they
                # only saw source_scanner's keyword check), which is why README
                # boilerplate reached the research agent while ordinary web
                # articles were being rejected for far less. Same gate, no HTML.
                gated_docs = []
                for doc in article_docs:
                    passed, quality = _quality_verdict(
                        doc.url, "", doc, reputation=reputation, known_hashes=known_hashes,
                    )
                    gate_outcomes.append((article_quality.domain_of(doc.url), passed, quality))
                    if passed:
                        gated_docs.append(doc)
                kept = store.claimable_source_docs(db, gated_docs)[: count - len(docs)]
                if kept:
                    store.frontier_mark(db, [row["id"]], "fetched")
                    docs.extend(kept)
                    survivals.extend([(row["producer"], row["query"])] * len(kept))
                else:
                    store.frontier_mark(db, [row["id"]], "rejected")

        if survivals:
            store.frontier_record_survivals(db, survivals)
        # Feed everything this pull learned back into the priors the NEXT pull
        # ranks with: per-domain gate outcomes, per-domain documents served, and
        # the learned token model.
        if gate_outcomes:
            store.record_domain_gate(db, gate_outcomes)
        if served_domains:
            store.record_domain_docs_used(db, served_domains)
        try:
            article_quality.model().save()
        except Exception as exc:  # noqa: BLE001 - persistence is a bonus
            print(f"[frontier] prefilter model save failed: {exc!r}")
    except Exception as exc:  # noqa: BLE001 - supply must never crash a cycle
        print(f"[frontier] pull_source_docs failed: {exc!r}")

    # This fill has taken what it needs; rebuild the standing buffer in the
    # background so the NEXT fill finds a deep frontier instead of paying for
    # search pacing itself. Builders are busy the whole time this runs.
    try:
        start_background_supply(db)
    except Exception as exc:  # noqa: BLE001 - a buffer top-up is never required
        print(f"[frontier] background supply could not start: {exc!r}")

    seen_hash: set[str] = set()
    unique_docs: list[Any] = []
    for doc in docs:
        doc_hash = store.source_doc_hash(doc)
        if doc_hash in seen_hash:
            continue
        seen_hash.add(doc_hash)
        unique_docs.append(doc)
    return unique_docs


def frontier_enabled() -> bool:
    """Search-first frontier is on by default; set SEARCH_FRONTIER=0 to roll
    back to the legacy site-crawl discovery path (same style as
    triage.triage_enabled)."""
    return os.environ.get("SEARCH_FRONTIER", "1").strip().lower() not in {"0", "false", "no", "off"}
