"""Public source scanner for strategy research material.

The scanner is deliberately conservative: it fetches public pages, GitHub
READMEs through the public API, and arXiv's public API. It stores short text
documents with source URLs so the Research Agent can cite where an idea came
from without copying code from the internet.
"""
from __future__ import annotations

import base64
import datetime as dt
import ipaddress
import json
import os
import re
import socket
import time
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import urlencode, urljoin, urlparse

import requests
from bs4 import BeautifulSoup

import site_profiles

CORPUS_DIR = Path("research_corpus")
SOURCE_CURSOR = CORPUS_DIR / "source_cursor.json"
ARTICLE_CURSOR = CORPUS_DIR / "article_cursor.json"
BLOCKLIST_PATH = CORPUS_DIR / "blocked_urls.json"
# Sources the Research Agent discovered online (beyond the fixed DEFAULT_SOURCES)
# and that passed the safety + live-content checks in source_discovery.py. They
# accumulate here so a saturated corpus keeps finding fresh, unique articles.
DISCOVERED_SOURCES_PATH = CORPUS_DIR / "discovered_sources.json"
# Cap the durable discovered-source pool so it cannot grow without bound across
# many cycles; oldest entries roll off first.
MAX_DISCOVERED_SOURCES = 500

# HTTP statuses that will not succeed on retry: the server is refusing or the
# resource is gone. Re-fetching these every batch/cycle is pure wasted time
# (e.g. alphaarchitect.com 403s the scraper on every article), so once seen a
# URL is parked in the persistent blocklist and skipped on later scans.
_PERMANENT_HTTP_STATUS = frozenset({401, 403, 404, 410, 451})
_BLOCKED_URLS: set[str] = set()
# Fetch failures accumulated this process, flushed to results.db at the end of a
# scan so the dashboard can surface them. Each entry: dict(url, domain, status,
# error, permanent).
_FETCH_FAILURES: list[dict[str, Any]] = []
ARTICLE_DISCOVERY_LIMIT = 200
ARTICLE_FETCH_MULTIPLIER = 4
# How many paginated index pages to crawl per source (page 1 + N-1 deeper pages).
# Index pages expose only the most recent posts; following pagination unlocks the
# deeper back-catalogue once the first page's articles are exhausted.
ARTICLE_INDEX_PAGE_LIMIT = 5

# The fixed scan pool, set to exactly the 15 operator-approved research sources.
# Homepages and index pages are discovery-only: the scanner crawls the real
# per-article URLs underneath them and validates each one before Gemini can see
# it (see source_discovery.py). The raw GitHub README is a direct markdown file.
DEFAULT_SOURCES = [
    # Pure rules-based archives
    "https://www.quantifiedstrategies.com",
    "https://quantpedia.com/blog/",
    "https://www.pyquantnews.com",
    "https://www.priceactionlab.com/Blog/",
    # Minimalist quant & math blogs
    "https://financial-hacker.com",
    "https://epchan.blogspot.com",
    "https://www.quantstart.com",
    "https://alphaarchitect.com",
    "https://robotwealth.com",
    "http://systematicinvestor.github.io",
    # Platform documentation & markdown engines
    "https://raw.githubusercontent.com/mementum/awesome-systematic-trading/master/README.md",
    "https://alpaca.markets/learn",
    "https://www.quantconnect.com/docs/v2/writing-algorithms/strategy-library",
    "https://blueshift.quantinsti.com/docs/",
    "https://www.turingtrader.com/blog/",
]

# Broad, high-signal seeds for academic preprints, econometric working papers,
# and institutional quantitative research. These are discovery starting points,
# not an allowlist: the search frontier and dynamic source discovery can still
# find research on any safe public domain, while the original sources remain the
# automatic fallback pool.
HIGH_SIGNAL_SEED_SOURCES = [
    "https://arxiv.org/list/q-fin/recent",
    "https://www.ssrn.com/index.cfm/en/fen/",
    "https://ideas.repec.org/n/nep-mst.html",
    "https://ideas.repec.org/n/nep-ets.html",
    "https://www.man.com/insights",
    "https://www.aqr.com/Insights/Research",
    "https://www.robeco.com/en-int/themes/quantitative-research",
]

# Many research blogs (e.g. Cloudflare-fronted alphaarchitect.com) reject
# non-browser User-Agents with 403 Forbidden, which would otherwise blocklist
# whole high-quality sources permanently. Present as a normal browser; fetches
# stay polite (1 req/sec/domain) and read only public article pages.
HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    ),
    "Accept": (
        "text/html,application/xhtml+xml,application/xml;q=0.9,"
        "image/avif,image/webp,*/*;q=0.8"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}


@dataclass
class SourceDoc:
    url: str
    title: str
    source: str
    fetched_at: str
    text: str


def _clean_text(text: str, max_chars: int = 10_000) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return text[:max_chars]


def github_token() -> str:
    """The GitHub API token, if configured. Read per call so it can be rotated
    without a restart. Empty string means unauthenticated (60 req/hour)."""
    return (os.environ.get("GITHUB_TOKEN") or os.environ.get("GH_TOKEN") or "").strip()


def record_github_rate_limit(resp: requests.Response, *, authenticated: bool) -> None:
    """Persist the X-RateLimit-* snapshot from a GitHub API response.

    GitHub reports the full bucket state (limit/remaining/reset) on every
    api.github.com response, tagged by resource ("core" for REST reads like the
    README fetch, "search" for produce_github's repo search -- each is its own
    separate quota). Best-effort: telemetry must never break a scan/search.
    """
    headers = getattr(resp, "headers", None) or {}
    limit = headers.get("X-RateLimit-Limit")
    if limit is None:
        return
    try:
        import store
        # TELEMETRY_DB (see conftest.py) redirects this to a throwaway path in
        # tests so it never writes into the operator's live results.db.
        db = os.environ.get("TELEMETRY_DB", store.DEFAULT_DB)
        store.log_github_rate_limit(
            db,
            resource=headers.get("X-RateLimit-Resource", "core") or "core",
            limit=int(limit),
            remaining=int(headers.get("X-RateLimit-Remaining", 0)),
            used=int(headers.get("X-RateLimit-Used", 0)),
            reset_ts=headers.get("X-RateLimit-Reset", ""),
            authenticated=authenticated,
        )
    except Exception as exc:  # noqa: BLE001 - telemetry must never abort a scan
        print(f"[scan] could not persist github rate limit: {exc}")


def _request(url: str, timeout: int = 12) -> requests.Response:
    headers = HEADERS
    # Authenticate ONLY GitHub API calls, and never leak the token to any other
    # host: unauthenticated GitHub search/readme is capped at 60 req/hour, which
    # the frontier trips within a fill or two, leaving lanes idle. A token lifts
    # it to 5,000/hour.
    is_github = urlparse(url).netloc.lower() == "api.github.com"
    token = ""
    if is_github:
        token = github_token()
        if token:
            headers = {**HEADERS, "Authorization": f"Bearer {token}"}
    resp = requests.get(url, headers=headers, timeout=timeout)
    if is_github:
        record_github_rate_limit(resp, authenticated=bool(token))
    resp.raise_for_status()
    return resp


def _index_html(url: str, cache: dict[str, str] | None) -> str:
    """Fetch a discovery index page, reusing ``cache`` when supplied.

    Within one cache-fill cycle the same index pages are visited many times (the
    claim loop rescans up to ~36x per attempt across several rounds). Index HTML
    does not change minute-to-minute, so the caller can pass a dict to memoize it
    for the cycle and avoid re-downloading the same category pages. Only the
    article_cursor slice rotates between visits, applied after this fetch.
    """
    if cache is not None and url in cache:
        return cache[url]
    text = _request(url).text
    if cache is not None:
        cache[url] = text
    return text


def _normalize_skip_urls(skip_urls: Iterable[str] | None) -> set[str]:
    return {str(u).rstrip("/") for u in (skip_urls or ()) if u}


def _permanent_http_status(exc: Exception) -> int | None:
    """Return the HTTP status if ``exc`` is a non-retryable error, else None.

    Handles both ``requests.HTTPError`` (``.response.status_code``) and aiohttp's
    ``ClientResponseError`` (``.status``) without importing aiohttp at module load.
    """
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status is None:
        status = getattr(exc, "status", None)
    if isinstance(status, int) and status in _PERMANENT_HTTP_STATUS:
        return status
    return None


def _note_fetch_failure(url: str, exc: Exception) -> None:
    """Park permanent HTTP errors and record every failure for the dashboard."""
    status = _permanent_http_status(exc)
    permanent = status is not None
    if permanent:
        _BLOCKED_URLS.add(url.rstrip("/"))
    # Capture transient statuses too (e.g. timeouts have no .status), so the
    # dashboard shows the full fetch-failure picture, not just blocklisted URLs.
    if status is None:
        raw = getattr(getattr(exc, "response", None), "status_code", None)
        raw = raw if isinstance(raw, int) else getattr(exc, "status", None)
        status = raw if isinstance(raw, int) else None
    _FETCH_FAILURES.append({
        "url": url,
        "domain": urlparse(url).netloc,
        "status": status,
        "error": str(exc)[:500],
        "permanent": 1 if permanent else 0,
    })


def flush_fetch_failures(db: str | Path) -> int:
    """Persist this process's accumulated fetch failures to ``db`` and clear them."""
    if not _FETCH_FAILURES:
        return 0
    try:
        import store
        written = store.log_fetch_failures(db, failures=_FETCH_FAILURES)
    except Exception as exc:  # noqa: BLE001 - telemetry must never abort a scan
        print(f"[scan] could not persist fetch failures: {exc}")
        return 0
    _FETCH_FAILURES.clear()
    return written


def load_blocklist(path: Path | str = BLOCKLIST_PATH) -> set[str]:
    """Load previously blocked URLs (permanent HTTP failures) from disk."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - missing/corrupt blocklist is non-fatal
        return set()
    return {str(u).rstrip("/") for u in data if u} if isinstance(data, list) else set()


def save_blocklist(path: Path | str = BLOCKLIST_PATH) -> None:
    """Persist the union of the on-disk blocklist and this run's new blocks."""
    if not _BLOCKED_URLS:
        return
    path = Path(path)
    merged = load_blocklist(path) | _BLOCKED_URLS
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(sorted(merged), indent=2), encoding="utf-8")


# Hostnames that must never be scanned: link shorteners hide their real target,
# and the suffixes below resolve to private/internal networks.
_URL_SHORTENERS = frozenset({
    "bit.ly", "tinyurl.com", "t.co", "goo.gl", "ow.ly", "buff.ly", "is.gd",
    "rebrand.ly", "cutt.ly", "shorturl.at",
})
_BLOCKED_HOST_SUFFIXES = (".local", ".internal", ".localdomain", ".lan")


def is_safe_source_url(url: str) -> bool:
    """True only for a public, fetchable http(s) URL that is safe to scrape.

    This is the gate for *model-suggested* sources (see ``source_discovery``).
    Beyond requiring a normal web scheme, it guards against SSRF: embedded
    credentials, non-standard ports, link shorteners, and — crucially — hosts
    that resolve to private, loopback, link-local, or otherwise non-global IPs
    (e.g. ``127.0.0.1``, ``192.168.*``, the ``169.254.169.254`` cloud metadata
    endpoint) are all rejected, so a hallucinated URL can never point the
    scanner at internal infrastructure.
    """
    try:
        parsed = urlparse((url or "").strip())
    except Exception:  # noqa: BLE001 - malformed input is just unsafe
        return False
    if parsed.scheme not in {"http", "https"}:
        return False
    if parsed.username or parsed.password:
        return False
    host = (parsed.hostname or "").lower()
    if not host or "." not in host or host == "localhost":
        return False
    if host.endswith(_BLOCKED_HOST_SUFFIXES) or host in _URL_SHORTENERS:
        return False
    try:
        port = parsed.port
    except ValueError:
        return False
    # Only the default web ports; odd ports are a classic SSRF vector.
    if port not in (None, 80, 443):
        return False
    # Resolve the host and require every returned address to be globally
    # routable. A domain that resolves to any private/reserved range is refused.
    try:
        infos = socket.getaddrinfo(host, port or 443, proto=socket.IPPROTO_TCP)
    except Exception:  # noqa: BLE001 - unresolvable host is unsafe to add
        return False
    if not infos:
        return False
    for info in infos:
        try:
            addr = ipaddress.ip_address(info[4][0])
        except ValueError:
            return False
        if addr.is_multicast or not addr.is_global:
            return False
    return True


def load_discovered_sources(path: Path | str = DISCOVERED_SOURCES_PATH) -> list[str]:
    """Load the durable list of online-discovered source URLs."""
    try:
        data = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:  # noqa: BLE001 - missing/corrupt list is non-fatal
        return []
    return [str(u) for u in data if u] if isinstance(data, list) else []


def save_discovered_sources(
    urls: Iterable[str], path: Path | str = DISCOVERED_SOURCES_PATH
) -> list[str]:
    """Merge ``urls`` into the durable discovered-source list and persist it.

    Order is preserved (existing first, then new) and capped at
    ``MAX_DISCOVERED_SOURCES`` so the pool cannot grow unbounded. Returns the
    merged list.
    """
    merged = load_discovered_sources(path)
    seen = {u.rstrip("/") for u in merged}
    for url in urls:
        key = str(url).rstrip("/")
        if key and key not in seen:
            seen.add(key)
            merged.append(str(url))
    if len(merged) > MAX_DISCOVERED_SOURCES:
        merged = merged[-MAX_DISCOVERED_SOURCES:]
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(merged, indent=2), encoding="utf-8")
    return merged


def all_sources() -> list[str]:
    """The full scan pool: interleaved high-signal, original, and discovered sources.

    Permanently blocked URLs are filtered out and order is stable
    so the round-robin source cursor stays predictable. Interleaving matters:
    one blocked academic index is followed by a proven original source instead
    of making the crawler wait through every new seed before it can fall back.
    """
    blocked = load_blocklist()
    out: list[str] = []
    seen: set[str] = set()
    fixed: list[str] = []
    for index in range(max(len(HIGH_SIGNAL_SEED_SOURCES), len(DEFAULT_SOURCES))):
        if index < len(HIGH_SIGNAL_SEED_SOURCES):
            fixed.append(HIGH_SIGNAL_SEED_SOURCES[index])
        if index < len(DEFAULT_SOURCES):
            fixed.append(DEFAULT_SOURCES[index])
    for url in (*fixed, *load_discovered_sources()):
        key = url.rstrip("/")
        if key in seen or key in blocked:
            continue
        seen.add(key)
        out.append(url)
    return out


# GitHub paths whose first segment is a reserved route, NOT an owner/repo. A URL
# like github.com/topics/momentum or github.com/quantrocket-llc (org landing page)
# has no README to expand, so treating its segments as owner/repo produces a
# /repos/<x>//readme 404 that wastes a request and pollutes the log.
_GITHUB_RESERVED_OWNERS = frozenset({
    "topics", "search", "marketplace", "sponsors", "orgs", "users", "about",
    "features", "collections", "trending", "settings", "notifications", "explore",
    "pulls", "issues", "new", "login", "join", "apps", "customer-stories",
    "readme", "site", "contact", "pricing", "security", "team", "enterprise",
})


def _github_repo_parts(url: str) -> tuple[str, str] | None:
    parsed = urlparse(url)
    if parsed.netloc.lower() != "github.com":
        return None
    parts = [part for part in parsed.path.split("/") if part]
    if len(parts) < 2:
        return None
    if parts[0].lower() in _GITHUB_RESERVED_OWNERS:
        return None
    return parts[0], parts[1]


def _github_readme(url: str) -> SourceDoc:
    owner, repo = _github_repo_parts(url) or ("", "")
    api = f"https://api.github.com/repos/{owner}/{repo}/readme"
    resp = _request(api)
    payload = resp.json()
    raw = base64.b64decode(payload["content"]).decode("utf-8", errors="replace")
    return SourceDoc(
        url=url,
        title=f"{owner}/{repo} README",
        source=url,
        fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        text=_clean_text(raw, max_chars=14_000),
    )


# Hosts that structurally never carry a mechanical strategy article: social
# platforms, commerce/ad surfaces, reference wikis, paywalled news, video.
# Suffix-matched the same way ``site_profiles.profile_for`` matches its
# per-site profile keys, so a subdomain (e.g. the Amazon ad-redirect host
# aax-us-east-retail-direct.amazon.com) is caught by its registrable domain.
# seekingalpha.com and trade-ideas.com are deliberately NOT here: they do
# publish genuine strategy content and are instead screened by the content
# gate (_looks_like_strategy_article) / site_profiles reject-URL patterns.
_JUNK_HOST_SUFFIXES: tuple[str, ...] = (
    "amazon.com",
    "linkedin.com",
    "facebook.com",
    "twitter.com",
    "x.com",
    "youtube.com",
    "instagram.com",
    "pinterest.com",
    "quora.com",
    "wikipedia.org",
    "wikimedia.org",
    "slideshare.net",
    "researchgate.net",
    "doi.org",
    "web.archive.org",
    "reuters.com",
    "bloomberg.com",
    "cnbc.com",
    "marketwatch.com",
    "forbes.com",
    "businessinsider.com",
    "finance.yahoo.com",
    "news.yahoo.com",
    # Product blog farming SEO content around its trading simulator: every
    # observed doc was marketing or backtesting meta-advice, never a strategy.
    "fxreplay.com",
)


def is_junk_source_url(url: str) -> bool:
    """True when the host can never serve a mechanical strategy article.

    Social platforms, commerce/ad redirects, reference wikis, video sites and
    paywalled news outlets don't publish entry/exit rules regardless of the
    path — rejecting on host alone is cheaper and more reliable than trying
    to keyword-filter their content, and it stops these hosts from consuming
    a scan slot or a Gemini research call at all.
    """
    try:
        host = (urlparse(url or "").hostname or "").lower()
    except Exception:  # noqa: BLE001 - malformed URL is not a junk host here
        return False
    if not host:
        return False
    return any(host == suffix or host.endswith("." + suffix) for suffix in _JUNK_HOST_SUFFIXES)


def strict_article_gate() -> bool:
    """Rollback flag for the scored content gate (default on).

    Mirrors ``article_search.frontier_enabled``'s style: an operator can set
    STRICT_ARTICLE_GATE=0 to fall back to the legacy length/keyword check if
    the stricter gate turns out to reject too much real content.
    """
    return os.environ.get("STRICT_ARTICLE_GATE", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


# Legacy relevance terms, shared by both the strict and the fallback gate.
_STRATEGY_TERMS = (
    "trading strategy", "systematic trading", "backtest", "alpha", "momentum",
    "mean reversion", "trend following", "breakout", "pairs trading", "quantitative",
)


def _legacy_looks_like_strategy_article(doc: SourceDoc) -> bool:
    """Pre-strict-gate behaviour, kept for STRICT_ARTICLE_GATE=0 rollback.

    Weak on purpose: len>=400 + one relevance term + one mechanics-or-concrete
    term. This is the gate that let junk (book ads, content-farm "signal"
    posts, etc.) through, which is why it's no longer the default.
    """
    material = f"{doc.title} {doc.text}".lower()
    topic = f"{doc.title} {urlparse(doc.url).path}".lower()
    mechanics_terms = (
        "entry", "exit", "signal", "buy", "sell", "stop loss", "take profit",
        "moving average", "rsi", "bollinger", "donchian", "indicator", "position sizing",
    )
    concrete_strategy_terms = (
        "momentum", "mean reversion", "reversal", "trend following", "trend-following",
        "breakout", "arbitrage", "pairs trading", "carry trade", "factor investing",
        "value strategy", "volatility strategy", "seasonal", "contrarian", "moving average",
        "rsi", "bollinger", "donchian", "macd", "overnight", "intraday strategy",
        "asset allocation", "asset class trend", "portfolio strategy",
    )
    has_relevance = any(term in material for term in _STRATEGY_TERMS)
    has_mechanics = any(term in material for term in mechanics_terms)
    has_concrete = any(term in topic for term in concrete_strategy_terms) or any(
        term in material for term in concrete_strategy_terms
    )
    return (
        len(doc.text.strip()) >= 400
        and has_relevance
        and (has_mechanics or has_concrete)
    )


# Entry/exit vocabulary for the mechanics_pair signal: a genuine strategy
# article names both sides of a trade, not just "signal"/"buy"/"sell" in
# isolation (those words alone are also common in news commentary).
_ENTRY_TERMS = ("entry", "enter ", "buy when", "buy if", "go long", "buy signal")
_EXIT_TERMS = (
    "exit", "sell when", "sell if", "stop loss", "stop-loss", "take profit",
    "go short", "close the position",
)

# Regex evidence of concrete numeric parameters (lookback windows, indicator
# thresholds, percentage rules) — the thing that separates a real mechanical
# rule from a vague description ("buy on strength", no number given).
_PARAMETER_PATTERNS = (
    re.compile(r"\b\d{1,3}\s*[-–]?\s*(?:day|week|month|bar|period|minute|hour)s?\b", re.I),
    re.compile(r"\b(?:rsi|sma|ema|atr|macd|adx|cci|z-?score|lookback|donchian|bollinger)\W{0,3}\d", re.I),
    re.compile(r"\b\d+(?:\.\d+)?\s*%"),
)

_BACKTEST_EVIDENCE_TERMS = (
    "sharpe", "drawdown", "cagr", "win rate", "profit factor", "annualized",
    "equity curve", "out-of-sample", "walk-forward",
)

# Hard negative rejects: content shapes that are never a mechanical strategy
# article no matter how many positive signals they accidentally trip (a
# forex "today's signal" post says "buy", "RSI", and "entry" too).
_TITLE_REJECT_PATTERNS = (
    re.compile(
        r"(price forecast|price prediction|forex analysis|forex (?:trading )?signal"
        r"|market outlook|weekly (?:market )?(?:report|recap|outlook)"
        r"|technical analysis for)",
        re.I,
    ),
    re.compile(r"^\s*(?:top|best)\s+\d+\b", re.I),
    # Promo-adjective listicles ("10 Profitable Crypto Trading Strategies",
    # "10 Proven Tactics"). A bare leading count is NOT rejected: posts like
    # "3 Trend Following Strategies for Stocks" state real rules per item.
    re.compile(r"\b\d+\s+(?:profitable|proven|powerful|effective|popular|easy)\b", re.I),
    re.compile(r"\breview\b", re.I),
)

_COMMERCE_TERMS = (
    "add to cart", "buy now", "% off", "customer reviews", "bestseller",
    "free trial", "enroll now", "limited time offer",
)

_ACADEMIC_HOST_SUFFIXES = (
    "arxiv.org", "ssrn.com", "repec.org", "econpapers.repec.org",
)
_INSTITUTIONAL_RESEARCH_HOST_SUFFIXES = (
    "man.com", "aqr.com", "robeco.com",
)
# Topics that can ONLY be about financial markets. Membership here is enough to
# make a document topically relevant on its own.
_FINANCE_ONLY_TOPICS = (
    "algorithmic trading", "market microstructure", "order flow", "price impact",
    "optimal execution", "portfolio optimization", "statistical arbitrage",
    "return predictab", "factor premium", "factor investing", "trend following",
    "portfolio construction", "asset allocation", "risk parity", "tail risk",
    "quantitative finance", "systematic strateg", "mean reversion", "cointegration",
    "volatility model", "drawdown", "carry trade", "momentum strateg", "kelly criterion",
)
# Method-shaped topics that are heavily used OUTSIDE finance. On their own these
# admitted machine-learning, medical-signal, astronomy and speech papers from
# arXiv -- e.g. a Kolmogorov-Arnold Network paper trips "machine learning", an
# ECG classifier trips "time series", and both then cleared the empirical branch
# on generic words like "data" and "results". They now only count as relevant
# when the document also has a real financial-market anchor.
_METHOD_TOPICS = (
    "liquidity", "stochastic control", "cross-sectional", "momentum", "carry",
    "kelly", "regime switching", "time series", "machine learning",
)
_QUANT_RESEARCH_TOPICS = (*_FINANCE_ONLY_TOPICS, *_METHOD_TOPICS)

# Concrete evidence the document is about tradable financial markets. These are
# deliberately specific: bare words like "return", "market" or "risk" appear in
# almost every quantitative paper regardless of field, so they live in
# _FINANCIAL_MECHANISM_TERMS (used for the theory branch) and are NOT anchors.
_FINANCIAL_MARKET_ANCHORS = (
    "stock", "equity market", "equities", "asset price", "asset return",
    "financial market", "stock market", "portfolio", "trading strateg", "trader",
    "exchange rate", "futures contract", "futures price", "option pricing",
    "options market", "option price", "implied volatility", "volatility surface",
    "bond yield", "credit risk", "cryptocurrency", "bitcoin", "foreign exchange",
    "hedge fund", "s&p", "nasdaq", "limit order book", "market maker",
    "risk premi", "sharpe ratio", "backtest", "investor", "commodity price",
    "excess return", "buy-and-hold", "long-short", "share price", "asset class",
    "capital market", "trading volume", "bid-ask", "transaction cost",
    "financial crisis", "market factor", "sector rotation", "return correlation",
    "financial time series", "stock price", "market index", "illiquid asset",
    "energy market", "spot volatility", "crack-spread", "market microstructure",
)
# Subject matter that is decisively not financial-market research. Presence is
# not an automatic reject (a paper CAN use an LLM for market sentiment), but a
# document that reads more off-domain than financial is thrown out.
_OFF_DOMAIN_TERMS = (
    "patient", "clinical", "electrocardiogram", "ecg signal", "eeg", "diagnosis",
    "tumor", "cancer", "protein", "genome", "gene expression", "disease",
    "medical imaging", "biomedical", "physiological", "in vivo", "cohort study",
    "speech recognition", "audio signal", "music generation", "speaker",
    "image classification", "semantic segmentation", "object detection",
    "language model", "machine translation", "question answering",
    "reinforcement learning agent", "robot", "autonomous driving",
    "molecul", "quantum circuit", "particle physics", "astronom", "cosmolog",
    "galax", "protein folding", "recommender system", "social network",
)
_IMPLEMENTABLE_RESEARCH_TERMS = (
    "trading signal", "predictor", "predictab", "forecast", "rank", "sort", "threshold",
    "portfolio formation", "rebalance", "long-short", "long short", "buy-and-hold",
    "out-of-sample", "backtest", "transaction cost", "execution cost", "sharpe",
    "alpha", "return premium", "anomaly", "cointegration", "order imbalance",
)
_EMPIRICAL_EVIDENCE_TERMS = (
    "empirical", "data", "sample", "simulation", "results", "evidence",
    "out-of-sample", "backtest", "historical", "experiment", "we find",
    "we document", "document return", "we estimate",
)
_THEORETICAL_METHOD_TERMS = (
    "theoretical", "theorem", "model", "equilibrium", "stochastic process",
    "stochastic control", "optimal control", "dynamic programming", "derive",
    "analytical", "closed-form", "prove", "mean-field", "mean field",
    "optimization", "utility maximization",
)
_FINANCIAL_MECHANISM_TERMS = (
    "asset price", "financial market", "market microstructure", "trading",
    "portfolio", "liquidity", "order book", "execution", "market making",
    "volatility", "return", "risk", "hedging", "arbitrage", "allocation",
)
_TRANSFERABLE_TIME_SERIES_THEORY_TERMS = (
    "time series", "change point", "regime", "cointegration", "forecast",
    "signal processing", "sequential detection", "online learning",
)


def _research_source_host(url: str) -> bool:
    host = (urlparse(url or "").hostname or "").lower()
    return any(host == suffix or host.endswith("." + suffix) for suffix in (
        *_ACADEMIC_HOST_SUFFIXES, *_INSTITUTIONAL_RESEARCH_HOST_SUFFIXES,
    ))


def _financial_anchor_count(material: str) -> int:
    """How many DISTINCT financial-market anchors the document contains."""
    return sum(1 for term in _FINANCIAL_MARKET_ANCHORS if term in material)


def _off_domain_count(material: str) -> int:
    return sum(1 for term in _OFF_DOMAIN_TERMS if term in material)


def _has_usable_quant_research_basis(material: str) -> bool:
    anchors = _financial_anchor_count(material)
    # A method topic ("machine learning", "time series") only makes a document
    # relevant when it is also anchored in financial markets; a finance-only
    # topic stands on its own.
    relevant = any(term in material for term in _FINANCE_ONLY_TOPICS) or (
        anchors >= 1 and any(term in material for term in _METHOD_TOPICS)
    )
    if not relevant:
        return False
    # Two independent anchors, so a single incidental mention ("we evaluate on
    # stock data" in an otherwise generic optimizer paper) is not enough.
    if anchors < 2:
        return False
    # More off-domain subject matter than financial subject matter means the
    # paper is about something else that happens to name a market once.
    if _off_domain_count(material) >= anchors:
        return False
    empirical = (
        any(term in material for term in _IMPLEMENTABLE_RESEARCH_TERMS)
        and any(term in material for term in _EMPIRICAL_EVIDENCE_TERMS)
    )
    theoretical = (
        any(term in material for term in _THEORETICAL_METHOD_TERMS)
        and (
            any(term in material for term in _FINANCIAL_MECHANISM_TERMS)
            or any(term in material for term in _TRANSFERABLE_TIME_SERIES_THEORY_TERMS)
        )
    )
    return relevant and (empirical or theoretical)


# arXiv subject classes whose papers are about financial markets or the
# economics of them. `stat.AP`/`stat.ME` are admitted only as SECONDARY classes
# alongside one of these, because on their own they carry medical, ecological
# and industrial work.
_ARXIV_FINANCE_CATEGORY_PREFIXES = ("q-fin", "econ")
_ARXIV_SUPPORTING_CATEGORIES = ("stat.ap", "stat.me", "stat.co", "cs.ce")
_ARXIV_ID_RE = re.compile(r"arxiv\.org/(?:abs|pdf)/([0-9]{4}\.[0-9]{4,5}|[a-z-]+/[0-9]{7})", re.I)
# id -> tuple of category terms, or () when arXiv said the paper has none.
# None is never cached, so a network failure is retried rather than remembered.
_ARXIV_CATEGORY_CACHE: dict[str, tuple[str, ...]] = {}


def arxiv_category_check_enabled() -> bool:
    return os.environ.get("ARXIV_CATEGORY_CHECK", "1").strip().lower() not in {"0", "false", "no"}


def _arxiv_paper_id(url: str) -> str:
    match = _ARXIV_ID_RE.search(url or "")
    if not match:
        return ""
    # Strip the version suffix so v1/v2 of one paper share a cache entry.
    return re.sub(r"v\d+$", "", match.group(1))


# arXiv asks API clients to pace themselves; back-to-back calls get slow reads
# rather than a clean 429. Pace requests, retry once, and stop trying entirely
# after repeated failures so a degraded arXiv cannot stall every cache fill.
_ARXIV_API_MIN_INTERVAL = 3.0
_ARXIV_API_STATE = {"last_call": 0.0, "consecutive_failures": 0}
_ARXIV_API_MAX_FAILURES = 4


def _arxiv_categories(paper_id: str) -> tuple[str, ...] | None:
    """Subject classes arXiv itself assigned, or None when unknown.

    Uses the free public arXiv API (no key, and already the source of the q-fin
    listing scan). Returning None means "could not verify" and the caller falls
    back to the text gate rather than rejecting.
    """
    if not paper_id:
        return None
    if paper_id in _ARXIV_CATEGORY_CACHE:
        return _ARXIV_CATEGORY_CACHE[paper_id]
    if _ARXIV_API_STATE["consecutive_failures"] >= _ARXIV_API_MAX_FAILURES:
        return None
    query = f"https://export.arxiv.org/api/query?{urlencode({'id_list': paper_id, 'max_results': 1})}"
    root = None
    for attempt in range(2):
        wait = _ARXIV_API_MIN_INTERVAL - (time.monotonic() - float(_ARXIV_API_STATE["last_call"]))
        if wait > 0:
            time.sleep(wait)
        try:
            resp = _request(query, timeout=25)
            _ARXIV_API_STATE["last_call"] = time.monotonic()
            root = ET.fromstring(resp.text)
            break
        except Exception as exc:  # noqa: BLE001 - unverifiable, not disqualifying
            _ARXIV_API_STATE["last_call"] = time.monotonic()
            if attempt:
                _ARXIV_API_STATE["consecutive_failures"] = int(_ARXIV_API_STATE["consecutive_failures"]) + 1
                print(f"[scan] arXiv category lookup failed for {paper_id}: {exc}")
                return None
    if root is None:
        return None
    _ARXIV_API_STATE["consecutive_failures"] = 0
    ns = {"atom": "http://www.w3.org/2005/Atom", "arxiv": "http://arxiv.org/schemas/atom"}
    entry = root.find("atom:entry", ns)
    if entry is None:
        return None
    terms = [
        str(node.get("term", "")).lower()
        for node in entry.findall("atom:category", ns)
        if node.get("term")
    ]
    primary = entry.find("arxiv:primary_category", ns)
    if primary is not None and primary.get("term"):
        terms.insert(0, str(primary.get("term")).lower())
    categories = tuple(dict.fromkeys(terms))
    _ARXIV_CATEGORY_CACHE[paper_id] = categories
    return categories


def _arxiv_is_finance_classified(url: str) -> bool | None:
    """True/False when arXiv's own classification decides it; None if unknown.

    This is the decisive filter for the search frontier. The grounded, GitHub and
    link-graph producers surface arbitrary arXiv abstracts -- machine-learning,
    medical-signal and astronomy papers were reaching the builders as "trading
    strategies" -- and no amount of keyword tuning reliably separates those from
    quantitative-finance work. arXiv's assigned subject class does.
    """
    if not arxiv_category_check_enabled():
        return None
    host = (urlparse(url or "").hostname or "").lower()
    if not (host == "arxiv.org" or host.endswith(".arxiv.org")):
        return None
    categories = _arxiv_categories(_arxiv_paper_id(url))
    if categories is None:
        return None
    if not categories:
        return False
    if any(term.startswith(_ARXIV_FINANCE_CATEGORY_PREFIXES) for term in categories):
        return True
    # A supporting statistics/computational-engineering class only counts when
    # paired with a finance class, which the check above already covers -- so
    # reaching here with only supporting classes is a reject.
    return False


def _looks_like_implementable_quant_research(doc: SourceDoc) -> bool:
    """Admit empirical or financially applicable theoretical research.

    Academic abstracts rarely say "buy when" and "sell when". On recognized
    research hosts, empirical work can qualify through a stated implementable
    concept plus evidence. Pure theory can qualify through a financial mechanism
    or transferable time-series method from which the Research Agent may derive
    a clearly labeled hypothesis. Irrelevant mathematics and generic ML still fail.

    For arXiv specifically, the site's own subject classification is checked
    first and is authoritative in both directions: a cs.LG/eess.SP/astro-ph
    paper is rejected no matter how much market vocabulary its abstract borrows.
    """
    if not _research_source_host(doc.url) and not _research_source_host(doc.source):
        return False
    classified = _arxiv_is_finance_classified(doc.url)
    if classified is False:
        return False
    material = f"{doc.title} {doc.text}".lower()
    if len((doc.text or "").strip()) < 500:
        return False
    # arXiv confirmed a q-fin/econ class: the text heuristics are redundant and
    # would only reject genuinely relevant work for using unusual vocabulary.
    if classified is True:
        return True
    return _has_usable_quant_research_basis(material)


def _looks_like_strategy_article(doc: SourceDoc) -> bool:
    """Reject homepages/indexes/junk and keep documents with mechanical strategy content.

    A multi-signal scored gate, not a single keyword check: the discovery
    pipeline was letting through Amazon book ads, LinkedIn promo posts, forex
    content-farm "today's signal" posts, Wikipedia overviews and news
    articles because the old check only needed len>=400 + one relevance term
    + one mechanics word, all of which junk content trivially contains.
    Requiring TWO independent positive signals (entry+exit pair, numeric
    parameters, rule-section markers, backtest evidence) plus a hard length
    floor and explicit negative rejects makes it much harder for prose that
    merely *mentions* trading to pass, while still accepting anything that
    actually states rules.
    """
    if not strict_article_gate():
        return _legacy_looks_like_strategy_article(doc)

    text = doc.text or ""
    if len(text.strip()) < 700:
        return False

    title = doc.title or ""
    material = f"{title} {text}".lower()

    if any(pattern.search(title) for pattern in _TITLE_REJECT_PATTERNS):
        return False
    if any(term in material for term in _COMMERCE_TERMS):
        return False

    if _looks_like_implementable_quant_research(doc):
        return True

    if not any(term in material for term in _STRATEGY_TERMS):
        return False

    mechanics_pair = any(term in material for term in _ENTRY_TERMS) and any(
        term in material for term in _EXIT_TERMS
    )
    parameterized_rules = any(pattern.search(material) for pattern in _PARAMETER_PATTERNS)
    rule_patterns = site_profiles.profile_for(doc.url).rule_patterns()
    rule_markers = any(pattern.search(text) for pattern in rule_patterns)
    backtest_evidence = any(term in material for term in _BACKTEST_EVIDENCE_TERMS)

    signal_count = sum((mechanics_pair, parameterized_rules, rule_markers, backtest_evidence))
    return signal_count >= 2


def _specific_article_url(url: str, label: str = "") -> bool:
    if is_junk_source_url(url):
        return False
    parsed = urlparse(url)
    path = parsed.path.rstrip("/").lower()
    if not path or path in {"/blog", "/research", "/articles", "/posts", "/strategies"}:
        return False
    # Feed/sitemap/asset files are indexes or binaries, never articles; a
    # sitemap XML full of strategy-post titles reads like an article to the
    # keyword gates, so it must be rejected on URL shape.
    if any(path.endswith(ext) for ext in (
        ".png", ".jpg", ".jpeg", ".gif", ".svg", ".zip", ".xml", ".rss", ".atom",
    )):
        return False
    if "sitemap" in path:
        return False
    rejected = (
        "/tag/", "/category/", "/author/", "/login", "/signup", "/about", "/contact",
        "/pricing", "/resources", "how-it-works", "/course", "bootcamp", "/product",
        "getting-started", "ebook", "awards", "/docs", "documentation", "tutorial",
    )
    if any(token in path for token in rejected):
        return False
    # Site-specific never-a-strategy URL shapes (podcast recaps, ETF fact
    # sheets, weekly market reports, ...) — rejected before they can consume a
    # scan slot or a Gemini research call.
    if site_profiles.is_rejected_article_url(url):
        return False
    host = (parsed.hostname or "").lower()
    if (
        (host.endswith("arxiv.org") and path.startswith("/abs/"))
        or (host.endswith("ssrn.com") and "papers.cfm" in path and "abstract_id=" in parsed.query)
        or (host.endswith("repec.org") and path.endswith(".html") and len(path.split("/")) >= 4)
    ):
        return True
    # Do not search the hostname: domains such as quantpedia.com would make
    # every navigation link look like a quantitative-strategy article.
    material = f"{parsed.path} {label}"
    article_hint = re.search(
        r"(strategy|trading|quant|backtest|momentum|reversion|breakout|portfolio|alpha|research|paper|indicator)",
        material,
        re.I,
    )
    dated_path = re.search(r"/20\d{2}/(?:0?[1-9]|1[0-2])(?:/|$)", path)
    # A multi-word hyphenated final segment is the canonical shape of a blog
    # article slug (e.g. /a-momentum-rotation-system). Accept it even without an
    # explicit keyword — the rejected-token list above already screens out nav
    # pages — so generically-titled posts are no longer dropped at discovery.
    slug = path.rsplit("/", 1)[-1]
    looks_like_article_slug = slug.count("-") >= 2 and len(slug) >= 12
    return bool(article_hint or dated_path or looks_like_article_slug) and len(
        [part for part in path.split("/") if part]
    ) >= 1


def _github_article_docs(url: str, max_pages: int, article_offset: int = 0) -> list[SourceDoc]:
    """Expand a repository README into SourceDocs: the README itself when it reads
    like a strategy writeup (many quant repos describe the whole strategy inline),
    plus any linked external articles it indexes. Non-repo GitHub URLs (org/user
    landing pages, topic/search routes) have no README and return nothing."""
    parts = _github_repo_parts(url)
    if parts is None:
        return []
    owner, repo = parts
    api = f"https://api.github.com/repos/{owner}/{repo}/readme"
    payload = _request(api).json()
    raw = base64.b64decode(payload["content"]).decode("utf-8", errors="replace")
    docs: list[SourceDoc] = []
    # (1) The README as a document in its own right, when it carries mechanical
    # strategy content -- previously discarded, which zeroed out every repo whose
    # strategy lives in the README rather than in outbound links.
    readme_doc = SourceDoc(
        url=url,
        title=f"{owner}/{repo} README",
        source=url,
        fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        text=_clean_text(raw, max_chars=14_000),
    )
    if _looks_like_strategy_article(readme_doc):
        docs.append(readme_doc)
    # (2) External articles the README links to, as before.
    candidates: list[str] = []
    seen: set[str] = set()
    for label, target in re.findall(r"\[([^\]]+)\]\((https?://[^)\s]+)\)", raw):
        target = target.split("#", 1)[0].rstrip(".,)")
        parsed = urlparse(target)
        if parsed.netloc.lower() == "github.com" or not _specific_article_url(target, label):
            continue
        if "arxiv.org/pdf/" in target:
            target = target.replace("arxiv.org/pdf/", "arxiv.org/abs/").removesuffix(".pdf")
        if target not in seen:
            candidates.append(target)
            seen.add(target)
        if len(candidates) >= ARTICLE_DISCOVERY_LIMIT:
            break
    if candidates and len(docs) < max_pages:
        offset = article_offset % len(candidates)
        candidates = (candidates[offset:] + candidates[:offset])[
            : max_pages * ARTICLE_FETCH_MULTIPLIER
        ]
    else:
        candidates = []
    for link, html in fetch_all(candidates):
        if html is None:
            continue
        try:
            doc = _parse_html(link, url, html)
            if _looks_like_strategy_article(doc):
                docs.append(doc)
        except Exception as exc:  # noqa: BLE001
            print(f"[scan] skipped linked article {link}: {exc}")
        if len(docs) >= max_pages:
            break
    return [doc for doc in docs if _looks_like_strategy_article(doc)]


def _parse_html(url: str, source: str, html: str) -> SourceDoc:
    """Build a SourceDoc from already-fetched HTML (no network)."""
    soup = BeautifulSoup(html, "html.parser")
    for tag in soup(["script", "style", "noscript", "svg"]):
        tag.decompose()
    title = soup.title.get_text(" ", strip=True) if soup.title else url
    text = ""
    try:
        import trafilatura

        # Tables stay in: quant blogs routinely put the actual trading rules
        # and parameters in tables, and dropping them handed the Research
        # Agent articles with the mechanics missing (site_profiles can opt a
        # site back out). The stored body is capped above the old 10k because
        # several sources state their rules late in the article; the prompt
        # budget is enforced separately by site_profiles.focused_excerpt.
        text = trafilatura.extract(
            html,
            url=url,
            include_comments=False,
            include_tables=site_profiles.include_tables(url),
        ) or ""
    except Exception:  # noqa: BLE001 - keep the scanner useful without trafilatura
        text = ""
    if not text:
        text = soup.get_text(" ", strip=True)
    return SourceDoc(
        url=url,
        title=_clean_text(title, max_chars=240),
        source=source,
        fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
        text=_clean_text(text, max_chars=16_000),
    )


def _html_doc(url: str, source: str) -> SourceDoc:
    return _parse_html(url, source, _request(url).text)


# --------------------------------------------------------------------------- #
# Parallel article fetching (I/O-bound). asyncio + aiohttp when available,     #
# otherwise sequential requests.get -- identical output either way.            #
# --------------------------------------------------------------------------- #
def fetch_one(url: str, timeout: int = 12) -> tuple[str, str | None]:
    """Fetch a single URL with requests; (url, html) or (url, None) on failure."""
    try:
        return url, _request(url, timeout=timeout).text
    except Exception as exc:  # noqa: BLE001 - one bad URL must not abort a scan
        print(f"[scan] fetch failed {url}: {exc}")
        _note_fetch_failure(url, exc)
        return url, None


def fetch_all(
    urls: Iterable[str],
    max_concurrent: int | None = None,
    per_domain_rps: float = 1.0,
    timeout: int = 12,
) -> list[tuple[str, str | None]]:
    """
    Fetch many URLs concurrently (I/O-bound), politely rate-limited to ~1
    request/sec/domain, returning [(url, html|None)] in input order.

    Uses aiohttp when installed and falls back to sequential ``requests.get``
    only when aiohttp is unavailable. A failed asynchronous batch returns
    misses so a slow domain cannot stall the unattended loop for minutes.
    """
    urls = list(urls)
    if not urls:
        return []
    if max_concurrent is None:
        try:
            from parallel import fetch_concurrency
            max_concurrent = fetch_concurrency()
        except Exception:  # noqa: BLE001
            max_concurrent = 8
    try:
        import asyncio
        import aiohttp  # noqa: F401
    except Exception:  # aiohttp not installed -> sequential
        return [fetch_one(u, timeout=timeout) for u in urls]
    try:
        return asyncio.run(
            _fetch_all_async(urls, max_concurrent, per_domain_rps, timeout)
        )
    except Exception as exc:  # noqa: BLE001
        # A sequential retry can multiply one bad domain into N*timeout and
        # stall the unattended loop for minutes. Individual async requests
        # already fail independently, so return misses and rotate sources.
        print(f"[scan] async fetch batch failed ({exc}); rotating source")
        return [(u, None) for u in urls]


async def _fetch_all_async(
    urls: list[str], max_concurrent: int, per_domain_rps: float, timeout: int
) -> list[tuple[str, str | None]]:
    import asyncio

    import aiohttp

    sem = asyncio.Semaphore(max_concurrent)
    domain_lock: dict[str, "asyncio.Lock"] = {}
    domain_next: dict[str, float] = {}
    results: dict[str, str | None] = {}
    spacing = 1.0 / per_domain_rps if per_domain_rps > 0 else 0.0
    loop = asyncio.get_event_loop()

    async def _one(session: "aiohttp.ClientSession", url: str) -> None:
        domain = urlparse(url).netloc
        lock = domain_lock.setdefault(domain, asyncio.Lock())
        async with sem:
            # Politeness: at most one request/sec per domain.
            async with lock:
                wait = domain_next.get(domain, 0.0) - loop.time()
                if wait > 0:
                    await asyncio.sleep(wait)
                domain_next[domain] = loop.time() + spacing
            try:
                async with session.get(
                    url, headers=HEADERS,
                    timeout=aiohttp.ClientTimeout(total=timeout),
                ) as resp:
                    resp.raise_for_status()
                    results[url] = await resp.text()
            except Exception as exc:  # noqa: BLE001
                # Cloudflare-fronted sites (e.g. alphaarchitect.com) fingerprint
                # aiohttp's client and 403 it even with browser headers, yet serve
                # plain `requests` fine. On a permanent HTTP error, retry the one
                # URL via requests in a thread before giving up.
                if _permanent_http_status(exc) is not None:
                    try:
                        results[url] = (
                            await asyncio.to_thread(_request, url, timeout)
                        ).text
                        return
                    except Exception as exc2:  # noqa: BLE001
                        exc = exc2
                print(f"[scan] fetch failed {url}: {exc}")
                _note_fetch_failure(url, exc)
                results[url] = None

    # aiohttp does not pick up certifi's CA bundle the way requests does, so on
    # some interpreters HTTPS verification fails outright. Pin certifi explicitly.
    try:
        import ssl
        import certifi
        ssl_ctx = ssl.create_default_context(cafile=certifi.where())
        connector = aiohttp.TCPConnector(ssl=ssl_ctx)
    except Exception:  # noqa: BLE001 - fall back to aiohttp's default context
        connector = None

    async with aiohttp.ClientSession(connector=connector) as session:
        batch_budget = timeout + spacing * len(urls) + 5.0
        await asyncio.wait_for(
            asyncio.gather(*[_one(session, u) for u in urls]),
            timeout=batch_budget,
        )
    return [(u, results.get(u)) for u in urls]


def _rss_docs(url: str, source: str, max_pages: int, article_offset: int = 0) -> list[SourceDoc]:
    resp = _request(url)
    root = ET.fromstring(resp.text)
    docs: list[SourceDoc] = []
    for item in root.findall(".//item")[:ARTICLE_DISCOVERY_LIMIT]:
        title = _clean_text(item.findtext("title", default="RSS item"), max_chars=240)
        link = item.findtext("link", default=url)
        description = item.findtext("description", default="")
        encoded = item.findtext("{http://purl.org/rss/1.0/modules/content/}encoded", default="")
        text = BeautifulSoup(encoded or description, "html.parser").get_text(" ", strip=True)
        docs.append(
            SourceDoc(
                url=link,
                title=title,
                source=source,
                fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                text=_clean_text(text),
            )
        )
    if not docs:
        ns = {"atom": "http://www.w3.org/2005/Atom"}
        for entry in root.findall("atom:entry", ns)[:ARTICLE_DISCOVERY_LIMIT]:
            title = _clean_text(entry.findtext("atom:title", default="Atom entry", namespaces=ns), max_chars=240)
            link_el = entry.find("atom:link", ns)
            link = link_el.attrib.get("href", url) if link_el is not None else url
            summary = entry.findtext("atom:summary", default="", namespaces=ns)
            docs.append(
                SourceDoc(
                    url=link,
                    title=title,
                    source=source,
                    fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                    text=_clean_text(summary),
                )
            )

    if docs:
        offset = article_offset % len(docs)
        docs = (docs[offset:] + docs[:offset])[
            : max_pages * ARTICLE_FETCH_MULTIPLIER
        ]
    by_url = {doc.url: doc for doc in docs}
    article_docs: list[SourceDoc] = []
    for link, html in fetch_all(list(by_url)):
        fallback = by_url[link]
        try:
            doc = _parse_html(link, source, html) if html is not None else fallback
        except Exception:
            doc = fallback
        if _looks_like_strategy_article(doc):
            article_docs.append(doc)
    return article_docs[:max_pages]


def _same_domain_links(url: str, html: str, limit: int) -> list[str]:
    parsed = urlparse(url)
    soup = BeautifulSoup(html, "html.parser")
    links: list[str] = []
    seen = {url.rstrip("/")}
    interesting = re.compile(r"(blog|post|article|research|strategy|trading|quant|paper|backtest)", re.I)
    for a in soup.find_all("a", href=True):
        href = urljoin(url, a["href"]).split("#", 1)[0]
        p = urlparse(href)
        key = href.rstrip("/")
        if p.scheme not in {"http", "https"} or p.netloc != parsed.netloc or key in seen:
            continue
        anchor = a.get_text(" ", strip=True)
        label = f"{href} {anchor}"
        if interesting.search(label) and _specific_article_url(href, anchor):
            links.append(href)
            seen.add(key)
        if len(links) >= limit:
            break
    return links


_PAGE_NUM_RE = re.compile(r"(?:/page/|[?&](?:page|paged)=)(\d+)", re.I)


def _next_index_page_url(current_url: str, html: str) -> str | None:
    """Return the next pagination page of an index, or None if there isn't one.

    Detects an explicit ``rel="next"`` link first, then falls back to the
    smallest same-domain ``/page/N`` or ``?page=N``/``?paged=N`` anchor whose
    number is greater than the current page. Sites without numbered pagination
    simply yield None, leaving single-page behaviour unchanged.
    """
    parsed = urlparse(current_url)
    soup = BeautifulSoup(html, "html.parser")
    cur_match = _PAGE_NUM_RE.search(current_url)
    cur_num = int(cur_match.group(1)) if cur_match else 1
    numbered: dict[int, str] = {}
    for a in soup.find_all("a", href=True):
        href = urljoin(current_url, a["href"]).split("#", 1)[0]
        p = urlparse(href)
        if p.scheme not in {"http", "https"} or p.netloc != parsed.netloc:
            continue
        if "next" in (a.get("rel") or []) and href.rstrip("/") != current_url.rstrip("/"):
            return href
        match = _PAGE_NUM_RE.search(href)
        if match:
            num = int(match.group(1))
            if num > cur_num:
                numbered.setdefault(num, href)
    if numbered:
        return numbered[min(numbered)]
    return None


def _collect_index_article_links(
    url: str,
    limit: int,
    max_index_pages: int,
    index_cache: dict[str, str] | None,
) -> list[str]:
    """Aggregate unique article links across paginated index pages of ``url``."""
    links: list[str] = []
    seen: set[str] = set()
    page_url: str | None = url
    visited: set[str] = set()
    for _ in range(max(1, max_index_pages)):
        if not page_url or page_url.rstrip("/") in visited:
            break
        visited.add(page_url.rstrip("/"))
        try:
            html = _index_html(page_url, index_cache)
        except Exception as exc:  # noqa: BLE001
            print(f"[scan] index page failed {page_url}: {exc}")
            break
        # Resolve links relative to the original index so article URLs stay
        # consistent regardless of which pagination page they were found on.
        for link in _same_domain_links(url, html, limit):
            key = link.rstrip("/")
            if key not in seen:
                seen.add(key)
                links.append(link)
        if len(links) >= limit:
            return links[:limit]
        page_url = _next_index_page_url(page_url, html)
    return links[:limit]


_SITEMAP_LOC_RE = re.compile(r"<loc>\s*(?:<!\[CDATA\[)?(.*?)(?:\]\]>)?\s*</loc>", re.I | re.S)
# Cap how many sitemap documents (index + nested) are fetched per source so a
# huge or self-referential sitemap tree can't stall a scan.
SITEMAP_DOC_LIMIT = 8


def _sitemap_article_links(
    root_url: str,
    limit: int,
    index_cache: dict[str, str] | None,
) -> list[str]:
    """Discover article URLs from a site's XML sitemap(s).

    Sitemaps enumerate the full back-catalogue even when the HTML index is
    JS-rendered or paginated client-side (e.g. Quantpedia's blog lists ~hundreds
    of posts in its sitemap but only ~30 in the static index). Returns same-domain
    URLs that look like specific articles, capped at ``limit``. Any site without a
    readable sitemap yields an empty list, so callers fall back to HTML crawling.
    """
    parsed = urlparse(root_url)
    origin = f"{parsed.scheme}://{parsed.netloc}"
    queue = [f"{origin}/sitemap.xml", f"{origin}/sitemap_index.xml"]
    try:
        robots = _index_html(f"{origin}/robots.txt", index_cache)
        queue.extend(
            line.split(":", 1)[1].strip()
            for line in robots.splitlines()
            if line.lower().startswith("sitemap:")
        )
    except Exception:  # noqa: BLE001
        pass

    queue = list(dict.fromkeys(queue))
    links: list[str] = []
    seen: set[str] = set()
    queued: set[str] = set(queue)
    fetched = 0
    while queue and len(links) < limit and fetched < SITEMAP_DOC_LIMIT:
        sm_url = queue.pop(0)
        try:
            body = _index_html(sm_url, index_cache)
        except Exception:  # noqa: BLE001
            continue
        fetched += 1
        locs = _SITEMAP_LOC_RE.findall(body)
        if not locs:
            continue
        # A <sitemapindex> points to nested sitemaps rather than pages; expand it.
        if "<sitemapindex" in body.lower():
            for loc in locs:
                loc = loc.strip()
                if urlparse(loc).netloc == parsed.netloc and loc not in queued:
                    queue.append(loc)
                    queued.add(loc)
            continue
        for loc in locs:
            loc = loc.strip()
            key = loc.rstrip("/")
            if urlparse(loc).netloc != parsed.netloc or key in seen:
                continue
            if _specific_article_url(loc):
                seen.add(key)
                links.append(loc)
                if len(links) >= limit:
                    break
    return links


def _discover_article_links(
    url: str,
    limit: int,
    max_index_pages: int,
    index_cache: dict[str, str] | None,
) -> list[str]:
    """Combine sitemap and paginated-HTML discovery into one ordered link list.

    Sitemap URLs come first (they reach the deepest back-catalogue); HTML
    pagination then backfills anything the sitemap missed. Order is stable across
    scans so the article_offset cursor walks predictably through the pool.
    """
    links: list[str] = []
    seen: set[str] = set()
    for found in (
        _sitemap_article_links(url, limit, index_cache),
        _collect_index_article_links(url, limit, max_index_pages, index_cache),
    ):
        for link in found:
            key = link.rstrip("/")
            if key not in seen:
                seen.add(key)
                links.append(link)
        if len(links) >= limit:
            break
    return links[:limit]


def _generic_site_docs(
    url: str,
    max_pages: int,
    article_offset: int = 0,
    skip_urls: set[str] | None = None,
    index_cache: dict[str, str] | None = None,
) -> list[SourceDoc]:
    docs: list[SourceDoc] = []
    skip = skip_urls or set()
    try:
        if url.rstrip("/").endswith("feed"):
            return _rss_docs(url, url, max_pages=max_pages, article_offset=article_offset)
        html = _index_html(url, index_cache)
        parsed_root = urlparse(url)
        root_source = f"{parsed_root.scheme}://{parsed_root.netloc}"
        if url.rstrip("/") not in skip:
            root_doc = _parse_html(url, root_source, html)
            if _specific_article_url(url, root_doc.title) and _looks_like_strategy_article(root_doc):
                docs.append(root_doc)
                if len(docs) >= max_pages:
                    return docs
        # The root page is discovery-only. Gemini must receive a specific post,
        # never a homepage, category page, or repository index. Discovery reaches
        # the deep back-catalogue via the site's sitemap, then paginated index
        # pages, once the first page's articles have all been consumed.
        links = _discover_article_links(
            url, ARTICLE_DISCOVERY_LIMIT, ARTICLE_INDEX_PAGE_LIMIT, index_cache,
        )
        # Drop already-consumed articles BEFORE the fetch window so the
        # candidate slice spends its bandwidth on genuinely new posts instead of
        # re-downloading bodies the DB will immediately discard.
        if skip:
            links = [link for link in links if link.rstrip("/") not in skip]
        if links:
            offset = article_offset % len(links)
            links = (links[offset:] + links[:offset])[
                : max_pages * ARTICLE_FETCH_MULTIPLIER
            ]
        # Fetch the discovered same-domain links concurrently (I/O-bound),
        # rate-limited to ~1 request/sec/domain.
        for link, html in fetch_all(links, max_concurrent=4, timeout=12):
            if html is None:
                continue
            try:
                doc = _parse_html(link, url, html)
                if _looks_like_strategy_article(doc):
                    docs.append(doc)
            except Exception as exc:  # noqa: BLE001
                print(f"[scan] skipped {link}: {exc}")
            if len(docs) >= max_pages:
                break
    except Exception as exc:  # noqa: BLE001
        print(f"[scan] skipped {url}: {exc}")
    return [doc for doc in docs if _looks_like_strategy_article(doc)]


# arXiv q-fin papers are inherently strategy/markets research, so the generic
# article filter (which demands explicit mechanics like "stop loss") wrongly
# rejected every abstract and left a near-infinite, free, SSRF-safe source
# producing nothing. Accept relevant abstracts without literal entry/exit prose,
# but still require either implementable empirical evidence or financially
# applicable theory so category membership alone cannot promote irrelevant work.
_ARXIV_RELEVANCE_TERMS = (
    "strategy", "trading", "portfolio", "momentum", "mean reversion", "reversal",
    "trend", "breakout", "factor", "carry", "volatility", "arbitrage", "alpha",
    "backtest", "signal", "predictab", "cross-section", "anomaly", "return",
    "asset allocation", "risk premi", "systematic", "hedging", "market",
)


def _is_arxiv_strategy_paper(doc: SourceDoc) -> bool:
    material = f"{doc.title} {doc.text}".lower()
    return (
        len(doc.text.strip()) >= 300
        and any(term in material for term in _ARXIV_RELEVANCE_TERMS)
        and _has_usable_quant_research_basis(material)
    )


def _arxiv_docs(max_pages: int, article_offset: int = 0) -> list[SourceDoc]:
    categories = ("q-fin.TR", "q-fin.ST", "q-fin.PM", "q-fin.CP", "stat.ME")
    params = urlencode({
        "search_query": " OR ".join(f"cat:{category}" for category in categories),
        "sortBy": "submittedDate",
        "sortOrder": "descending",
        "start": max(0, article_offset),
        "max_results": max_pages * 8,
    })
    query = f"https://export.arxiv.org/api/query?{params}"
    resp = _request(query)
    root = ET.fromstring(resp.text)
    ns = {"atom": "http://www.w3.org/2005/Atom"}
    docs = []
    for entry in root.findall("atom:entry", ns):
        title = _clean_text(entry.findtext("atom:title", default="", namespaces=ns), max_chars=240)
        summary = _clean_text(entry.findtext("atom:summary", default="", namespaces=ns), max_chars=6000)
        link = entry.findtext("atom:id", default=query, namespaces=ns)
        # This response already carries each paper's subject classes, so prime
        # the cache and spare _arxiv_is_finance_classified a second round trip.
        terms = tuple(dict.fromkeys(
            str(node.get("term", "")).lower()
            for node in entry.findall("atom:category", ns) if node.get("term")
        ))
        paper_id = _arxiv_paper_id(link)
        if paper_id and terms:
            _ARXIV_CATEGORY_CACHE[paper_id] = terms
        docs.append(
            SourceDoc(
                url=link,
                title=title or "arXiv q-fin paper",
                source="https://arxiv.org/list/q-fin/recent",
                fetched_at=dt.datetime.now(dt.timezone.utc).isoformat(),
                text=summary,
            )
        )
    return [doc for doc in docs if _is_arxiv_strategy_paper(doc)]


def refetch_articles(specs: Iterable[Any]) -> list[SourceDoc]:
    """Re-fetch specific article URLs into SourceDocs by direct URL.

    ``scan_sources`` discovers articles through index pages and a forward-only
    per-source cursor, so it almost never revisits a URL it has already passed.
    Docs whose research failed transiently (see ``store.retryable_source_docs``)
    must therefore be re-fetched here, by URL, to get their retry. Each spec is a
    ``{"url", "title"}`` mapping (or a ``(url, title)`` pair); the stored title is
    preserved so the rebuilt doc hashes to the same id as the original
    ``source_docs`` row -- a fresh re-claim then increments that row's attempts
    instead of forking a brand-new doc.
    """
    pairs: list[tuple[str, str]] = []
    seen: set[str] = set()
    for spec in specs or ():
        if isinstance(spec, dict):
            url, title = str(spec.get("url", "")), str(spec.get("title", ""))
        else:
            url = str(spec[0])
            title = str(spec[1]) if len(spec) > 1 else ""
        url = url.strip()
        if not url or url in seen:
            continue
        seen.add(url)
        pairs.append((url, title))
    skip = load_blocklist() | _BLOCKED_URLS
    pairs = [(u, t) for (u, t) in pairs if u.rstrip("/") not in skip]
    if not pairs:
        return []
    titles = dict(pairs)
    docs: list[SourceDoc] = []
    for link, html in fetch_all([u for u, _ in pairs], max_concurrent=4, timeout=12):
        if html is None:
            continue
        try:
            parsed = urlparse(link)
            source = f"{parsed.scheme}://{parsed.netloc}"
            doc = _parse_html(link, source, html)
            stored_title = titles.get(link, "")
            if stored_title:
                doc.title = stored_title
            if _looks_like_strategy_article(doc):
                docs.append(doc)
        except Exception as exc:  # noqa: BLE001 - one bad URL must not abort the retry batch
            print(f"[scan] retry re-fetch skipped {link}: {exc}")
    return docs


def scan_sources(
    sources: Iterable[str] | None = None,
    max_pages_per_source: int = 3,
    max_sources: int | None = None,
    out_dir: Path | str = CORPUS_DIR,
    skip_urls: Iterable[str] | None = None,
    index_cache: dict[str, str] | None = None,
    db: str | Path = "results.db",
) -> list[SourceDoc]:
    out_path = Path(out_dir)
    out_path.mkdir(exist_ok=True)
    docs: list[SourceDoc] = []
    # Fold the persistent blocklist (URLs that returned permanent HTTP errors on
    # earlier scans) and any blocks seen so far this process into the skip set so
    # discovery drops them before the fetch window instead of re-hitting them.
    skip = _normalize_skip_urls(skip_urls) | load_blocklist() | _BLOCKED_URLS
    sources = list(sources or DEFAULT_SOURCES)
    if max_sources is not None and max_sources > 0 and sources:
        cursor_path = Path(out_dir) / "source_cursor.json"
        cursor = 0
        if cursor_path.exists():
            try:
                cursor = int(json.loads(cursor_path.read_text(encoding="utf-8")).get("next_index", 0))
            except Exception:
                cursor = 0
        selected = [sources[(cursor + i) % len(sources)] for i in range(min(max_sources, len(sources)))]
        cursor_path.write_text(
            json.dumps({"next_index": (cursor + len(selected)) % len(sources), "source_count": len(sources)}, indent=2),
            encoding="utf-8",
        )
        sources = selected

    article_cursor_path = out_path / "article_cursor.json"
    try:
        article_cursor = json.loads(article_cursor_path.read_text(encoding="utf-8")) if article_cursor_path.exists() else {}
    except Exception:
        article_cursor = {}

    for source in sources:
        print(f"[scan] {source}")
        article_offset = int(article_cursor.get(source, 0) or 0)
        docs_before = len(docs)
        if "arxiv.org/list/q-fin/recent" in source:
            try:
                docs.extend(_arxiv_docs(
                    max_pages=max_pages_per_source,
                    article_offset=article_offset,
                ))
            except Exception as exc:  # noqa: BLE001
                print(f"[scan] skipped {source}: {exc}")
        elif _github_repo_parts(source):
            try:
                docs.extend(_github_article_docs(
                    source, max_pages=max_pages_per_source, article_offset=article_offset,
                ))
            except Exception as exc:  # noqa: BLE001
                print(f"[scan] skipped {source}: {exc}")
        else:
            docs.extend(_generic_site_docs(
                source, max_pages=max_pages_per_source, article_offset=article_offset,
                skip_urls=skip, index_cache=index_cache,
            ))
        # Advance only after successful discovery. A transient network miss
        # must not skip unseen articles on the next cycle. We deliberately
        # advance by the requested result count, not the larger candidate-fetch
        # window: overlap is harmless because SQLite deduplicates it, while
        # advancing by the window could jump over valid unselected articles.
        if len(docs) > docs_before:
            article_cursor[source] = article_offset + max(
                1, max_pages_per_source,
            )
        time.sleep(0.35)

    article_cursor_path.write_text(json.dumps(article_cursor, indent=2, sort_keys=True), encoding="utf-8")
    save_blocklist()
    flush_fetch_failures(db)

    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
    jsonl = out_path / f"sources_{stamp}.jsonl"
    with jsonl.open("w", encoding="utf-8") as f:
        for doc in docs:
            f.write(json.dumps(asdict(doc), ensure_ascii=False) + "\n")
    latest = out_path / "latest.jsonl"
    latest.write_text(jsonl.read_text(encoding="utf-8"), encoding="utf-8")
    print(f"[scan] wrote {len(docs)} document(s) to {jsonl}")
    return docs


def load_latest_corpus(path: Path | str = CORPUS_DIR / "latest.jsonl", limit: int | None = None) -> list[SourceDoc]:
    corpus_path = Path(path)
    if not corpus_path.exists():
        return []
    docs = []
    with corpus_path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            payload = json.loads(line)
            doc = SourceDoc(**payload)
            if doc.url.rstrip("/") == doc.source.rstrip("/"):
                continue
            if not _looks_like_strategy_article(doc):
                continue
            if not _specific_article_url(doc.url, doc.title) and "arxiv.org/abs/" not in doc.url:
                continue
            docs.append(doc)
            if limit is not None and len(docs) >= limit:
                break
    return docs
