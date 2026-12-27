"""Keyless web search providers for article discovery.

Replaces the Gemini-grounded URL finder (``article_search.produce_grounded``)
with a pool of search backends that need NO API key and no per-day model quota:

  ``duckduckgo``  HTML endpoint of DuckDuckGo (no key, no JS)
  ``mojeek``      independent crawler+index, permissive to plain HTTP clients
  ``searx``       any SearXNG instance the operator points ``SEARX_URL`` at
  ``openalex``    OpenAlex works API -- open scholarly metadata + citation counts
  ``arxiv``       arXiv Atom API restricted to q-fin/econ subject classes
  ``hn``          Hacker News (Algolia) search -- community score as a prior
  ``tavily``      Tavily search API (needs ``TAVILY_API_KEY``, billed per call)

``TAVILY_ONLY`` (default on) makes Tavily the ONLY active web search method:
the keyless backends above, feed polling, sitemap harvesting, link-graph
harvesting, GitHub repo search, grounded search and the legacy site crawl are
all kept in the code but never run. ``TAVILY_ONLY=0`` restores them.

Every provider returns the same ``SearchHit`` shape so the ranker downstream
does not care where a candidate came from, and every provider is best-effort:
a failure returns ``[]`` and trips a per-provider circuit breaker instead of
raising. Providers are paced (one request per provider per few seconds) so a
discovery pass looks like a person browsing, not like a scraper.

Nothing here fetches article bodies -- that is the caller's (budgeted) job.
Search results are cheap; article fetches are not.
"""
from __future__ import annotations

import datetime as dt
import html as html_lib
import os
import re
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import Any, Callable
from urllib.parse import parse_qs, urlparse

import requests
from bs4 import BeautifulSoup

import source_scanner

# --------------------------------------------------------------------------- #
# Result shape                                                                 #
# --------------------------------------------------------------------------- #
@dataclass
class SearchHit:
    """One candidate URL plus whatever free pre-fetch signal the provider gave.

    ``authority`` is the provider's own quality signal normalized to 0..1
    (citation count for OpenAlex, points for Hacker News, 0 when a provider has
    none). ``snippet`` matters as much as the URL: it lets the ranker predict
    whether an article is worth a fetch before paying for one.
    """

    url: str
    title: str = ""
    snippet: str = ""
    provider: str = ""
    published: str = ""
    authority: float = 0.0
    extra: dict[str, Any] = field(default_factory=dict)


# --------------------------------------------------------------------------- #
# Pacing + per-provider circuit breaker                                        #
# --------------------------------------------------------------------------- #
# Seconds between two calls to the SAME provider. SERP scrapers are the ones
# that care; the JSON APIs are documented as open but still get a small gap.
_MIN_INTERVAL = {
    "duckduckgo": 5.0,
    "mojeek": 8.0,
    "searx": 3.0,
    "openalex": 1.0,
    # arXiv's export API throttles on the source IP far more aggressively than
    # its documented "one request per 3 seconds" -- verified live: two calls 5s
    # apart both answered `429 Rate exceeded`. The q-fin RSS feed carries the
    # same material for free, so this provider can afford to be very patient.
    "arxiv": 20.0,
    "hn": 1.0,
    # Tavily is a paid JSON API with no scraping etiquette to honour.
    "tavily": 0.5,
}
_DEFAULT_INTERVAL = 2.0
_last_call: dict[str, float] = {}
# provider -> (consecutive failures, monotonic time the cooldown ends)
_breaker: dict[str, tuple[int, float]] = {}
_BREAKER_TRIP = 3
_BREAKER_COOLDOWN = 900.0  # 15 minutes
# A 429 is not an error to accumulate strikes against -- it is the provider
# telling us exactly what is wrong. Park it at once, for longer than the
# ordinary failure cooldown, instead of spending two more requests proving it.
_RATE_LIMIT_COOLDOWN = 3600.0


def _interval(provider: str) -> float:
    override = os.environ.get("WEB_SEARCH_MIN_INTERVAL")
    if override is not None:
        try:
            return max(0.0, float(override))
        except ValueError:
            pass
    return _MIN_INTERVAL.get(provider, _DEFAULT_INTERVAL)


def _pace(provider: str) -> None:
    gap = _interval(provider)
    if gap <= 0:
        return
    wait = _last_call.get(provider, 0.0) + gap - time.monotonic()
    if wait > 0:
        time.sleep(wait)
    _last_call[provider] = time.monotonic()


def provider_available(provider: str) -> bool:
    """False while a provider is in its post-failure cooldown."""
    failures, until = _breaker.get(provider, (0, 0.0))
    return not (failures >= _BREAKER_TRIP and time.monotonic() < until)


def note_failure(provider: str, exc: Exception | str) -> None:
    failures, _until = _breaker.get(provider, (0, 0.0))
    failures += 1
    _breaker[provider] = (failures, time.monotonic() + _BREAKER_COOLDOWN)
    if failures == _BREAKER_TRIP:
        print(f"[websearch] {provider} tripped after {failures} failures; cooling down 15m ({exc})")


def note_rate_limited(provider: str, detail: str = "") -> None:
    """Park a provider that answered 429 for a full hour, immediately."""
    _breaker[provider] = (_BREAKER_TRIP, time.monotonic() + _RATE_LIMIT_COOLDOWN)
    print(f"[websearch] {provider} rate-limited; parked for 1h ({detail})")


def note_success(provider: str) -> None:
    _breaker.pop(provider, None)


def reset_breakers() -> None:
    """Clear pacing and breaker state (tests, and the loop's daily boundary)."""
    _breaker.clear()
    _last_call.clear()


# --------------------------------------------------------------------------- #
# Shared helpers                                                               #
# --------------------------------------------------------------------------- #
def _get(session, url: str, *, timeout: int = 15, **kwargs):
    headers = {**source_scanner.HEADERS, **(kwargs.pop("headers", None) or {})}
    return session.get(url, headers=headers, timeout=timeout, **kwargs)


def _text_of(resp) -> str:
    return getattr(resp, "text", "") or ""


def _status_of(resp) -> int:
    return int(getattr(resp, "status_code", 200) or 200)


def _clean(text: str, limit: int = 400) -> str:
    return re.sub(r"\s+", " ", html_lib.unescape(str(text or ""))).strip()[:limit]


# SERP scrapers do not get an HTTP error when they are being throttled: they get
# 200 OK and a captcha/anomaly page that parses to zero results. Verified live --
# Mojeek answered `200 <title>Captcha</title>` to a paced request, which the
# caller then recorded as a SUCCESSFUL search returning nothing. That is the
# worst possible outcome: the breaker never trips, the bandit never learns, and
# the provider keeps winning slots it cannot serve. Treat a challenge page as the
# failure it is.
_CHALLENGE_RE = re.compile(
    r"<title>\s*(?:captcha|challenge|attention required|just a moment|access denied)"
    r"|\banomaly\b|unusual traffic|rate exceeded|too many requests",
    re.I,
)


def _reject_challenge(provider: str, body: str, hits: list[SearchHit]) -> None:
    """Raise when a 200-OK response is really a bot challenge, not results."""
    if hits:
        return
    if _CHALLENGE_RE.search(body or ""):
        raise RuntimeError(f"{provider} served a challenge/anomaly page (rate limited)")


def _unwrap_redirect(href: str) -> str:
    """Turn a DuckDuckGo ``/l/?uddg=<encoded>`` wrapper into the real URL."""
    if not href:
        return ""
    if href.startswith("//"):
        href = "https:" + href
    parsed = urlparse(href)
    if "duckduckgo.com" in (parsed.netloc or "") and parsed.path.startswith("/l/"):
        target = parse_qs(parsed.query).get("uddg", [""])[0]
        return target or ""
    return href


# Every backend here ANDs the terms it is given, so the long grid query
# ("mean reversion stocks trading strategy entry exit rules backtest 2026")
# matches almost nothing on the stricter indexes -- verified live: Mojeek and
# arXiv both return ZERO results for the full string and good results for its
# first three or four terms. Each provider therefore gets the query trimmed to
# as many discriminating terms as it can actually answer.
_QUERY_TERM_CAP = {
    "duckduckgo": 8,
    "mojeek": 4,
    "searx": 6,
    "openalex": 8,
    "arxiv": 3,
    # Hacker News indexes story TITLES only, so its corpus for any three-term
    # query is essentially empty -- measured live: "mean reversion stocks" has
    # 2 stories total, "mean reversion" has 41 (8 of them upvoted, on-topic and
    # linked). Two terms is the difference between a provider that has never
    # contributed a single URL and one that contributes.
    "hn": 2,
    # Tavily ranks natural-language queries rather than ANDing terms.
    "tavily": 12,
}
_QUERY_FILLER = frozenset({
    "the", "and", "for", "with", "a", "an", "of", "in", "on", "to",
    "results", "rules", "blog", "post", "article", "guide", "performance",
    "systematic", "quantitative", "trading", "strategy", "strategies",
})


def shape_query(provider: str, query: str) -> str:
    """Trim a grid query to the term count ``provider`` can answer.

    The leading terms of the grid query are the discriminating ones (family,
    then instrument), so truncation keeps the signal; filler is dropped first,
    and only then are the remaining terms cut from the tail.
    """
    cap = _QUERY_TERM_CAP.get(provider, 6)
    terms = [term for term in re.split(r"\s+", str(query or "").strip()) if term]
    terms = [term for term in terms if not re.fullmatch(r"(?:19|20)\d{2}", term)]
    if len(terms) <= cap:
        return " ".join(terms)
    kept = [term for term in terms if term.lower() not in _QUERY_FILLER]
    if len(kept) < 2:
        # Filler is only put back when dropping it would leave a query too vague
        # to search at all; adding "the" to an ANDed query narrows nothing.
        for term in terms:
            if term not in kept:
                kept.append(term)
            if len(kept) >= 2:
                break
    return " ".join(kept[:cap])


def _http_url(url: str) -> bool:
    try:
        parsed = urlparse(url or "")
    except Exception:  # noqa: BLE001
        return False
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


# --------------------------------------------------------------------------- #
# SERP providers                                                               #
# --------------------------------------------------------------------------- #
def search_duckduckgo(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """DuckDuckGo's no-JavaScript HTML endpoint.

    The lite endpoint is tried when the HTML one answers with its anomaly page,
    which is DuckDuckGo's way of asking a client to slow down rather than a hard
    block; both parse into the same hits.
    """
    resp = _get(
        session, "https://html.duckduckgo.com/html/",
        params={"q": query, "kl": "us-en"},
    )
    body = _text_of(resp)
    if _status_of(resp) >= 400:
        raise RuntimeError(f"duckduckgo http {_status_of(resp)}")
    hits = _parse_duckduckgo_html(body, limit)
    _reject_challenge("duckduckgo", body, hits)
    return hits


def _parse_duckduckgo_html(body: str, limit: int) -> list[SearchHit]:
    soup = BeautifulSoup(body or "", "html.parser")
    hits: list[SearchHit] = []
    for result in soup.select("div.result, div.web-result, tr"):
        anchor = result.select_one("a.result__a, a.result-link")
        if anchor is None:
            continue
        url = _unwrap_redirect(anchor.get("href") or "")
        if not _http_url(url):
            continue
        snippet_el = result.select_one(".result__snippet, .result-snippet, td.result-snippet")
        hits.append(SearchHit(
            url=url,
            title=_clean(anchor.get_text(" ", strip=True), 300),
            snippet=_clean(snippet_el.get_text(" ", strip=True) if snippet_el else ""),
            provider="duckduckgo",
        ))
        if len(hits) >= limit:
            break
    return hits


def search_mojeek(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """Mojeek runs its own independent crawler, so it surfaces small quant blogs
    the big engines bury under SEO content -- exactly the material this pipeline
    wants, and it is friendly to plain HTTP clients."""
    resp = _get(session, "https://www.mojeek.com/search", params={"q": query})
    if _status_of(resp) >= 400:
        raise RuntimeError(f"mojeek http {_status_of(resp)}")
    body = _text_of(resp)
    soup = BeautifulSoup(body, "html.parser")
    hits: list[SearchHit] = []
    for result in soup.select("ul.results-standard li, li.r, div.result"):
        anchor = result.select_one("h2 a, a.ob")
        if anchor is None:
            continue
        url = anchor.get("href") or ""
        if url.startswith("/out?"):
            url = parse_qs(urlparse(url).query).get("url", [""])[0]
        if not _http_url(url):
            continue
        snippet_el = result.select_one("p.s, p.desc")
        hits.append(SearchHit(
            url=url,
            title=_clean(anchor.get_text(" ", strip=True), 300),
            snippet=_clean(snippet_el.get_text(" ", strip=True) if snippet_el else ""),
            provider="mojeek",
        ))
        if len(hits) >= limit:
            break
    _reject_challenge("mojeek", body, hits)
    return hits


def searx_url() -> str:
    """A SearXNG instance to meta-search through, if the operator runs one.

    Left empty by default: public instances rate-limit anonymous JSON hard, and
    a self-hosted one is the only configuration that is both polite and
    reliable. ``SEARX_URL=http://localhost:8080`` turns this provider on.
    """
    return (os.environ.get("SEARX_URL") or "").strip().rstrip("/")


def search_searx(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    base = searx_url()
    if not base:
        return []
    resp = _get(
        session, f"{base}/search",
        params={"q": query, "format": "json", "safesearch": "0"},
    )
    if _status_of(resp) >= 400:
        raise RuntimeError(f"searx http {_status_of(resp)}")
    payload = resp.json() if hasattr(resp, "json") else {}
    hits: list[SearchHit] = []
    for item in (payload or {}).get("results", [])[: limit * 2]:
        url = str(item.get("url") or "")
        if not _http_url(url):
            continue
        hits.append(SearchHit(
            url=url,
            title=_clean(item.get("title") or "", 300),
            snippet=_clean(item.get("content") or ""),
            provider="searx",
            published=str(item.get("publishedDate") or "")[:10],
        ))
        if len(hits) >= limit:
            break
    return hits


# --------------------------------------------------------------------------- #
# Scholarly providers                                                          #
# --------------------------------------------------------------------------- #
# OpenAlex concept ids that mark a work as financial-economics research. Used as
# a server-side filter so irrelevant fields never reach the ranker at all.
_OPENALEX_FINANCE_CONCEPTS = (
    "C10138342",  # Finance
    "C165556158",  # Financial economics
    "C139719470",  # Macroeconomics
    "C149782125",  # Econometrics
)
_OPENALEX_MAX_CITATIONS = 200.0


def openalex_mailto() -> str:
    """OpenAlex asks anonymous callers for a contact address to join its faster
    'polite pool'. Optional -- the API works without it."""
    return (os.environ.get("OPENALEX_MAILTO") or "").strip()


def search_openalex(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """Open scholarly metadata, keyless, with citation counts as an authority
    prior and open-access links so the fetched page is the paper itself."""
    params = {
        "search": query,
        "per-page": str(min(50, max(5, limit * 2))),
        "filter": (
            "type:article,is_paratext:false,"
            f"concepts.id:{'|'.join(_OPENALEX_FINANCE_CONCEPTS)}"
        ),
        "sort": "relevance_score:desc",
    }
    mailto = openalex_mailto()
    if mailto:
        params["mailto"] = mailto
    resp = _get(session, "https://api.openalex.org/works", params=params)
    if _status_of(resp) >= 400:
        raise RuntimeError(f"openalex http {_status_of(resp)}")
    payload = resp.json() if hasattr(resp, "json") else {}
    hits: list[SearchHit] = []
    for work in (payload or {}).get("results", []):
        url = _openalex_url(work)
        if not _http_url(url):
            continue
        citations = float(work.get("cited_by_count") or 0)
        hits.append(SearchHit(
            url=url,
            title=_clean(work.get("display_name") or "", 300),
            snippet=_clean(_openalex_abstract(work)),
            provider="openalex",
            published=str(work.get("publication_date") or "")[:10],
            authority=min(1.0, citations / _OPENALEX_MAX_CITATIONS),
            extra={"cited_by_count": citations},
        ))
        if len(hits) >= limit:
            break
    return hits


# Landing pages that are redirectors or bare metadata records: they carry no
# readable article text, and doi.org is a junk host for the downstream gates.
_OPENALEX_SKIP_HOSTS = (
    "doi.org", "hdl.handle.net", "pubmed.ncbi.nlm.nih.gov", "www.nusl.cz",
    "econpapers.repec.org", "ideas.repec.org", "semanticscholar.org",
    # doaj.org answers 403 to every non-browser fetch, so its landing pages are
    # candidates that can only ever fail -- verified live during the smoke run.
    "doaj.org",
)
# Repositories whose landing page is genuinely readable, best first.
_OPENALEX_PREFERRED_HOSTS = ("arxiv.org", "ssrn.com", "mdpi.com")


def _openalex_url(work: dict) -> str:
    """Pick the most readable location OpenAlex knows for a work.

    OpenAlex's ``primary_location`` is usually the publisher DOI redirect, which
    the article gates reject as a junk host and which serves no text anyway.
    The ``locations`` list almost always also carries a real, fetchable page
    (arXiv abstract, an OA repository, the journal's own HTML).
    """
    locations = [loc for loc in (work.get("locations") or []) if isinstance(loc, dict)]
    for preferred in (work.get("best_oa_location"), work.get("primary_location")):
        if isinstance(preferred, dict):
            locations.insert(0, preferred)
    candidates: list[str] = []
    for location in locations:
        # OpenAlex landing pages are crowd-supplied metadata and some carry the
        # markup they were scraped out of -- verified live: a strathprints record
        # came back as `...1449875.html>`. urlparse accepts that happily, so the
        # junk survives all the way to a guaranteed-404 fetch unless it is
        # trimmed here.
        url = str(location.get("landing_page_url") or "").strip().strip("<>\"'")
        if not _http_url(url):
            continue
        host = (urlparse(url).hostname or "").lower()
        if any(host == skip or host.endswith("." + skip) for skip in _OPENALEX_SKIP_HOSTS):
            continue
        candidates.append(url)
    if not candidates:
        return ""
    def rank(url: str) -> int:
        host = (urlparse(url).hostname or "").lower()
        for index, preferred in enumerate(_OPENALEX_PREFERRED_HOSTS):
            if host == preferred or host.endswith("." + preferred):
                return index
        return len(_OPENALEX_PREFERRED_HOSTS)
    return sorted(candidates, key=rank)[0]


def _openalex_abstract(work: dict) -> str:
    """OpenAlex ships abstracts as an inverted index (token -> positions)."""
    index = work.get("abstract_inverted_index") or {}
    if not isinstance(index, dict) or not index:
        return ""
    positions: list[tuple[int, str]] = []
    for token, spots in index.items():
        for spot in spots or []:
            try:
                positions.append((int(spot), str(token)))
            except (TypeError, ValueError):
                continue
    positions.sort()
    return " ".join(token for _pos, token in positions[:120])


# arXiv subject classes worth searching: quantitative finance plus econometrics.
# Restricting the QUERY (not just the gate) means arXiv never spends a slot on
# the machine-learning and physics papers the text gates then have to reject.
_ARXIV_CATEGORIES = (
    "q-fin.TR", "q-fin.ST", "q-fin.PM", "q-fin.CP", "q-fin.MF",
    "q-fin.RM", "q-fin.PR", "q-fin.GN", "q-fin.EC", "econ.EM",
)


def search_arxiv(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """arXiv's Atom API, restricted to q-fin/econ.EM subject classes."""
    # ANDed single terms, not one long quoted phrase: arXiv treats a quoted
    # phrase as an exact match, and anything past ~3 words matches no paper.
    terms = re.findall(r"[A-Za-z][A-Za-z\-]{2,}", query)[:3]
    categories = " OR ".join(f"cat:{cat}" for cat in _ARXIV_CATEGORIES)
    search_query = f"({categories})" + "".join(f" AND all:{term}" for term in terms)
    resp = _get(
        session, "https://export.arxiv.org/api/query",
        params={
            "search_query": search_query,
            "start": "0",
            "max_results": str(min(40, max(5, limit * 2))),
            "sortBy": "relevance",
            "sortOrder": "descending",
        },
        timeout=25,
    )
    if _status_of(resp) >= 400:
        raise RuntimeError(f"arxiv http {_status_of(resp)}")
    root = ET.fromstring(_text_of(resp))
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    hits: list[SearchHit] = []
    for entry in root.findall("atom:entry", ns):
        link = entry.find("atom:id", ns)
        url = _clean(link.text if link is not None else "", 300)
        if not _http_url(url):
            continue
        title = entry.find("atom:title", ns)
        summary = entry.find("atom:summary", ns)
        published = entry.find("atom:published", ns)
        hits.append(SearchHit(
            url=url.replace("http://", "https://"),
            title=_clean(title.text if title is not None else "", 300),
            snippet=_clean(summary.text if summary is not None else ""),
            provider="arxiv",
            published=_clean(published.text if published is not None else "")[:10],
            # arXiv hits are already subject-classified as finance, which is the
            # single strongest pre-fetch signal any provider here can give.
            authority=0.6,
        ))
        if len(hits) >= limit:
            break
    return hits


# --------------------------------------------------------------------------- #
# Community-curated provider                                                   #
# --------------------------------------------------------------------------- #
# Ten points is a high bar on a title-only corpus this small; five still means a
# story cleared /new and was upvoted by people, and it roughly doubles the pool.
_HN_MIN_POINTS = 5
_HN_MAX_POINTS = 300.0
# HN's search is lexical and loose -- "momentum strategy" returns pharmaceutical
# trial coverage -- so every hit must independently look like markets content
# before it is allowed to cost a fetch.
_HN_TOPIC_RE = re.compile(
    r"\b(trading|trader|market|quant|backtest|portfolio|stock|equit|futures|"
    r"options?|volatility|alpha|hedge|arbitrage|momentum strateg|mean reversion|"
    r"finance|financial|investing)\b",
    re.I,
)


def search_hn(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """Hacker News search (Algolia, keyless).

    Human upvotes are a cheap, hard-to-fake quality prior: a quant blog post
    that reached double-digit points was read and vetted by an audience that
    argues about backtest methodology for sport.
    """
    resp = _get(
        session, "https://hn.algolia.com/api/v1/search",
        params={
            "query": query,
            "tags": "story",
            "hitsPerPage": str(min(50, max(5, limit * 3))),
        },
    )
    if _status_of(resp) >= 400:
        raise RuntimeError(f"hn http {_status_of(resp)}")
    payload = resp.json() if hasattr(resp, "json") else {}
    hits: list[SearchHit] = []
    for item in (payload or {}).get("hits", []):
        url = str(item.get("url") or "")
        if not _http_url(url):
            continue  # Ask-HN/self posts have no article behind them
        points = float(item.get("points") or 0)
        if points < _HN_MIN_POINTS:
            continue
        title = str(item.get("title") or "")
        if not _HN_TOPIC_RE.search(f"{title} {url}"):
            continue
        hits.append(SearchHit(
            url=url,
            title=_clean(title, 300),
            snippet=_clean(item.get("story_text") or ""),
            provider="hn",
            published=str(item.get("created_at") or "")[:10],
            authority=min(1.0, points / _HN_MAX_POINTS),
            extra={"points": points, "comments": int(item.get("num_comments") or 0)},
        ))
        if len(hits) >= limit:
            break
    return hits


# --------------------------------------------------------------------------- #
# Tavily -- the ONLY active web search method while ``TAVILY_ONLY`` is on      #
# --------------------------------------------------------------------------- #
_TAVILY_ENDPOINT = "https://api.tavily.com/search"
# Tavily answers 432 when the plan's credits are spent and 433 when a pay-as-
# you-go spend cap is hit: neither clears within the hour, so both park the
# provider until the next UTC day instead of retrying into a wall.
_TAVILY_QUOTA_STATUSES = {432, 433}


def _usage_db() -> str:
    """The SQLite file that holds the billed-call count (the loop's results DB)."""
    return os.environ.get("TELEMETRY_DB", "results.db")


def tavily_only() -> bool:
    """Tavily is the sole active web search method; ``TAVILY_ONLY=0`` restores
    the legacy keyless pool, feeds, sitemaps, GitHub search and site crawls.

    The legacy code is kept intact -- this switch only stops it from running.
    """
    return os.environ.get("TAVILY_ONLY", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def tavily_api_key() -> str:
    return (os.environ.get("TAVILY_API_KEY") or "").strip()


def tavily_daily_cap() -> int:
    """Max Tavily searches per UTC day (each basic search costs one credit).

    The default of 33 keeps the free tier's 1,000 credits/month from running
    dry mid-month; ``TAVILY_DAILY_CAP=0`` removes the cap.
    """
    try:
        return max(0, int(os.environ.get("TAVILY_DAILY_CAP", "33")))
    except ValueError:
        return 33


def tavily_calls_today() -> int:
    import store

    return store.provider_day_usage(_usage_db(), "tavily", today_iso())[0]


def _tavily_reserve_call() -> bool:
    """Count one call against today's cap; False when the cap is spent.

    The count lives in SQLite, shared by both workflow processes and kept across
    loop restarts. An in-process counter gave each process its own cap (twice
    the intended spend) and reset to zero on every restart.
    """
    import store

    return store.reserve_provider_call(_usage_db(), "tavily", today_iso(), tavily_daily_cap())


def tavily_available() -> bool:
    """A key is configured and today's credit cap is not spent."""
    if not tavily_api_key():
        return False
    import store

    calls, exhausted = store.provider_day_usage(_usage_db(), "tavily", today_iso())
    cap = tavily_daily_cap()
    return not exhausted and (not cap or calls < cap)


def search_tavily(query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    key = tavily_api_key()
    if not key:
        return []
    if not _tavily_reserve_call():
        print(f"[websearch] tavily daily cap of {tavily_daily_cap()} reached; skipping")
        return []
    resp = session.post(
        _TAVILY_ENDPOINT,
        headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"},
        json={
            "query": query,
            "search_depth": os.environ.get("TAVILY_SEARCH_DEPTH", "basic"),
            "topic": "general",
            "max_results": max(1, min(20, int(limit))),
            "include_answer": False,
            "include_raw_content": False,
        },
        timeout=30,
    )
    status = _status_of(resp)
    if status in _TAVILY_QUOTA_STATUSES:
        import store

        # Treat the rest of the day as spent, for every process, so
        # tavily_available() goes False.
        store.mark_provider_exhausted(_usage_db(), "tavily", today_iso())
        raise RuntimeError(f"tavily http {status}: plan credits exhausted")
    if status >= 400:
        raise RuntimeError(f"tavily http {status}: {_clean(_text_of(resp), 200)}")
    payload = resp.json() if hasattr(resp, "json") else {}
    hits: list[SearchHit] = []
    for item in (payload or {}).get("results", []) or []:
        url = str(item.get("url") or "")
        if not _http_url(url):
            continue
        try:
            relevance = max(0.0, min(1.0, float(item.get("score") or 0.0)))
        except (TypeError, ValueError):
            relevance = 0.0
        hits.append(SearchHit(
            url=url,
            title=_clean(item.get("title") or "", 300),
            snippet=_clean(item.get("content") or ""),
            provider="tavily",
            published=str(item.get("published_date") or "")[:10],
            authority=relevance,
        ))
        if len(hits) >= limit:
            break
    return hits


# --------------------------------------------------------------------------- #
# Registry + dispatch                                                          #
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Provider:
    name: str
    fn: Callable[..., list[SearchHit]]
    kind: str  # "serp" | "scholar" | "social"


PROVIDERS: dict[str, Provider] = {
    "duckduckgo": Provider("duckduckgo", search_duckduckgo, "serp"),
    "mojeek": Provider("mojeek", search_mojeek, "serp"),
    "searx": Provider("searx", search_searx, "serp"),
    "openalex": Provider("openalex", search_openalex, "scholar"),
    "arxiv": Provider("arxiv", search_arxiv, "scholar"),
    "hn": Provider("hn", search_hn, "social"),
    "tavily": Provider("tavily", search_tavily, "api"),
}


def enabled_providers() -> list[str]:
    """Providers usable right now: configured on, not in breaker cooldown.

    While ``TAVILY_ONLY`` is on (the default) the pool is Tavily alone, and
    empty without a ``TAVILY_API_KEY`` or once today's credit cap is spent.
    Otherwise ``WEB_SEARCH_PROVIDERS`` (comma-separated) pins the pool
    explicitly, or every keyless provider is eligible except ``searx``, which
    needs an instance URL.
    """
    if tavily_only():
        return ["tavily"] if tavily_available() and provider_available("tavily") else []
    configured = (os.environ.get("WEB_SEARCH_PROVIDERS") or "").strip()
    names = (
        [n.strip() for n in configured.split(",") if n.strip() in PROVIDERS]
        if configured
        else [
            n for n in PROVIDERS
            if n != "tavily" and (n != "searx" or searx_url())
        ]
    )
    return [name for name in names if provider_available(name)]


def search(provider: str, query: str, *, session=requests, limit: int = 15) -> list[SearchHit]:
    """Run one provider, paced and breaker-guarded. Never raises."""
    spec = PROVIDERS.get(provider)
    if spec is None or not provider_available(provider):
        return []
    if tavily_only() and provider != "tavily":
        return []  # legacy backends are kept but inactive under TAVILY_ONLY
    try:
        _pace(provider)
        hits = spec.fn(shape_query(provider, query), session=session, limit=limit) or []
    except Exception as exc:  # noqa: BLE001 - a dead provider must not stop discovery
        if _is_rate_limited(exc):
            note_rate_limited(provider, repr(exc))
        else:
            note_failure(provider, exc)
            print(f"[websearch] {provider} failed for {query!r}: {exc!r}")
        return []
    note_success(provider)
    return hits


_RATE_LIMIT_SIGNAL_RE = re.compile(r"\b429\b|rate.?limit|rate exceeded|too many requests|challenge", re.I)


def _is_rate_limited(exc: Exception) -> bool:
    return bool(_RATE_LIMIT_SIGNAL_RE.search(repr(exc)))


# --------------------------------------------------------------------------- #
# Feeds (RSS/Atom) -- the cheapest possible supply of fresh articles           #
# --------------------------------------------------------------------------- #
def parse_feed(body: str, *, provider: str = "feed", source: str = "") -> list[SearchHit]:
    """Parse an RSS 2.0 or Atom document into hits. Tolerant by design: feeds in
    the wild are frequently malformed, and one bad feed must not cost a pass."""
    try:
        root = ET.fromstring((body or "").strip())
    except ET.ParseError:
        return []
    hits: list[SearchHit] = []
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    for item in root.iter():
        tag = item.tag.rsplit("}", 1)[-1].lower()
        if tag not in {"item", "entry"}:
            continue
        url, title, summary, published = "", "", "", ""
        for child in item:
            child_tag = child.tag.rsplit("}", 1)[-1].lower()
            if child_tag == "link":
                href = child.get("href")
                if href and child.get("rel", "alternate") == "alternate":
                    url = href
                elif not url:
                    url = (child.text or "").strip()
            elif child_tag == "title":
                title = _clean(child.text or "", 300)
            elif child_tag in {"description", "summary", "content"}:
                summary = _clean(re.sub(r"<[^>]+>", " ", child.text or ""))
            elif child_tag in {"pubdate", "published", "updated", "date"}:
                published = _clean(child.text or "", 40)[:10]
        if not _http_url(url):
            continue
        hits.append(SearchHit(
            url=url, title=title, snippet=summary, provider=provider,
            published=published, extra={"feed": source},
        ))
    return hits


def fetch_feed(
    url: str,
    *,
    session=requests,
    etag: str = "",
    last_modified: str = "",
) -> tuple[int, list[SearchHit], str, str]:
    """Conditional GET of one feed -> ``(status, hits, etag, last_modified)``.

    A 304 costs a few hundred bytes and yields no hits, which is what polling a
    quiet feed should cost.
    """
    headers: dict[str, str] = {}
    if etag:
        headers["If-None-Match"] = etag
    if last_modified:
        headers["If-Modified-Since"] = last_modified
    resp = _get(session, url, headers=headers)
    status = _status_of(resp)
    resp_headers = getattr(resp, "headers", None) or {}
    new_etag = str(resp_headers.get("ETag") or etag or "")
    new_modified = str(resp_headers.get("Last-Modified") or last_modified or "")
    if status == 304 or status >= 400:
        return status, [], new_etag, new_modified
    hits = parse_feed(_text_of(resp), provider="feed", source=url)
    return status, hits, new_etag, new_modified


_FEED_LINK_RE = re.compile(
    r"""<link[^>]+type=["']application/(?:rss|atom)\+xml["'][^>]*>""", re.I
)
_HREF_RE = re.compile(r"""href=["']([^"']+)["']""", re.I)


def discover_feed_urls(page_url: str, html: str, limit: int = 3) -> list[str]:
    """Feed autodiscovery: ``<link rel=alternate type=application/rss+xml>``.

    Called for domains that earn promotion, so a source that proves itself once
    becomes a standing, zero-search-cost subscription.
    """
    from urllib.parse import urljoin

    out: list[str] = []
    for tag in _FEED_LINK_RE.findall(html or ""):
        match = _HREF_RE.search(tag)
        if not match:
            continue
        url = urljoin(page_url, html_lib.unescape(match.group(1)))
        if _http_url(url) and url not in out:
            out.append(url)
        if len(out) >= limit:
            break
    return out


def today_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).date().isoformat()


__all__ = [
    "SearchHit", "Provider", "PROVIDERS", "search", "enabled_providers",
    "provider_available", "reset_breakers", "tavily_only", "search_tavily", "parse_feed", "fetch_feed",
    "discover_feed_urls",
]
