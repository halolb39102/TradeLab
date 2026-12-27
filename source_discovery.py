"""Online discovery of NEW safe research sources for the Research Agent.

The fixed ``source_scanner.DEFAULT_SOURCES`` list saturates: once every article
behind those domains has been cached, the scanner spins without finding anything
unique, which stalls cache fills and drags out the termination sequence.

This module lets the Gemini Research Agent propose brand-new sources from
anywhere online, then gates every candidate through the same SSRF-safe
``source_scanner.is_safe_source_url`` check **plus a live-content probe** before
persisting it to the durable discovered-source pool
(``source_scanner.save_discovered_sources``). Accepted sources flow into
``source_scanner.all_sources()`` on the next scan, so a saturated corpus keeps
finding fresh, unique strategy articles instead of looping forever.

Discovery is best-effort: any model/parse/network failure (including an exhausted
daily request budget) returns an empty list rather than aborting the cycle.
"""
from __future__ import annotations

import json
from typing import Callable
from urllib.parse import urlparse

import source_scanner

DISCOVERY_SYSTEM_PROMPT = """You are a research librarian for a quantitative
trading lab. Propose publicly reachable research indexes, working-paper
repositories, institutional quantitative-research desks, websites, and GitHub
repositories that publish CONCRETE, testable market ideas. Prioritize empirical
quantitative finance, econometric time series, market microstructure/execution,
systematic factors, portfolio construction, statistical methodology applied to
markets, and drawdown/tail-risk research. SSRN/arXiv/RePEc and major quant asset
manager research are examples of the desired quality, not an allowlist: find
other credible public sources too.

Hard requirements for every URL you return:
- A real, currently-online http(s) site or GitHub repo — no login wall, no
  paywall, no PDF-only host, no social media, no link shorteners.
- A homepage, paper/category index, blog index, /research or /articles index, or a GitHub repo URL —
  NOT a single article and NOT a private/internal host.
- Genuinely about systematic investing, quantitative finance, econometrics,
  statistics useful for financial time series, execution, or risk management.
- Prefer sources whose papers expose implementable predictors, portfolio
  formation, thresholds, rebalancing, execution rules, or empirical tests.
  Also include financially relevant pure theory and transferable time-series or
  statistical methodology that could generate falsifiable trading hypotheses;
  exclude general economics/news and mathematics with no market application.

Return STRICT JSON only: an array of objects like
[{"url": "https://example.com/blog", "why": "quant strategy blog"}].
No prose outside the JSON."""

# How many candidates to ask the model for per call. The pool itself is bounded
# by source_scanner.MAX_DISCOVERED_SOURCES. Asking for more per call raises the
# odds of clearing the known-domain / live-probe gates with genuinely novel
# sources, which is what keeps a saturated corpus growing.
DEFAULT_REQUEST_COUNT = 24
# Keep at least this many online-discovered sources on hand so the scan pool
# never collapses back to the fixed defaults. When the proactive top-up does run,
# it refills the pool toward this target.
TARGET_DISCOVERED_POOL = 40
# Only spend a Gemini research call on discovery when the discovered pool has
# fallen BELOW this floor. Above it there is already ample fresh material to
# scan, so re-discovering every cycle just burns the workflow's research quota
# that ``propose_strategy_batch`` needs to actually turn articles into strategies.
DISCOVERY_REFILL_FLOOR = 12
# Live-probe: a real index/homepage returns a non-trivial HTML body. Anything
# smaller is a redirect stub, an empty SPA shell, or an error page.
_MIN_LIVE_HTML_CHARS = 800


def _known_domains(limit: int = 60) -> list[str]:
    """Domains already in the scan pool, so the model proposes something new."""
    domains: list[str] = []
    seen: set[str] = set()
    for url in source_scanner.all_sources():
        host = (urlparse(url).hostname or "").lower()
        if host and host not in seen:
            seen.add(host)
            domains.append(host)
        if len(domains) >= limit:
            break
    return domains


def _discovery_prompt(count: int) -> str:
    known = _known_domains()
    return (
        f"{DISCOVERY_SYSTEM_PROMPT}\n\n"
        f"Propose {count} NEW sources. Do not return any URL on these already-known "
        f"domains:\n{json.dumps(sorted(known))}\n\n"
        f"Return a JSON array of exactly {count} objects."
    )


def _parse_candidate_urls(text: str) -> list[str]:
    """Pull candidate URLs out of a model response (array or object payload)."""
    start = text.find("[")
    obj_start = text.find("{")
    if start < 0 or (0 <= obj_start < start):
        start = obj_start
    if start < 0:
        return []
    end = max(text.rfind("]"), text.rfind("}"))
    if end <= start:
        return []
    try:
        payload = json.loads(text[start : end + 1])
    except Exception:  # noqa: BLE001 - a malformed model reply yields no sources
        return []
    if isinstance(payload, dict):
        payload = payload.get("sources") or payload.get("urls") or payload.get("items") or []
    if not isinstance(payload, list):
        return []
    urls: list[str] = []
    for item in payload:
        if isinstance(item, str):
            url = item.strip()
        elif isinstance(item, dict):
            url = str(item.get("url") or item.get("link") or "").strip()
        else:
            url = ""
        if url:
            urls.append(url)
    return urls


def _is_live_source(url: str, fetch: Callable[[str], tuple[str, str | None]]) -> bool:
    """True if ``url`` serves a non-trivial HTML page right now."""
    try:
        _, html = fetch(url)
    except Exception:  # noqa: BLE001 - an unreachable candidate is simply rejected
        return False
    return bool(html) and len(html) >= _MIN_LIVE_HTML_CHARS


def discover_sources(
    *,
    count: int = DEFAULT_REQUEST_COUNT,
    model: str = "gemini-3.8-flash",
    workflow_id: str = "A",
    transport: Callable[..., str] | None = None,
    verify: bool = True,
    fetch: Callable[[str], tuple[str, str | None]] | None = None,
) -> list[str]:
    """Ask the Research Agent for new safe sources, validate them, and persist them.

    Returns the list of newly added source URLs (empty if none passed the gates
    or the model/network was unavailable). Newly added sources are merged into
    the durable pool via ``source_scanner.save_discovered_sources`` and will be
    picked up by ``source_scanner.all_sources()`` on the next scan.
    """
    fetch = fetch or source_scanner.fetch_one
    try:
        import llm

        text = llm.generate(
            _discovery_prompt(count),
            workflow_id=workflow_id,
            agent_role="research",
            thinking_level="low",
            transport=transport,
            model_chain=llm.research_url_models(),
        )
    except Exception as exc:  # noqa: BLE001 - discovery must never abort a cycle
        print(f"[discovery] model unavailable; no new sources ({exc!r})")
        return []

    candidates = _parse_candidate_urls(text)
    if not candidates:
        return []

    # Reject anything already in the pool (default + previously discovered) so we
    # only spend the live-probe budget on genuinely novel domains.
    known = {u.rstrip("/") for u in source_scanner.all_sources()}
    accepted: list[str] = []
    seen: set[str] = set()
    for url in candidates:
        key = url.rstrip("/")
        if key in known or key in seen:
            continue
        seen.add(key)
        if not source_scanner.is_safe_source_url(url):
            print(f"[discovery] rejected unsafe candidate: {url}")
            continue
        if verify and not _is_live_source(url, fetch):
            print(f"[discovery] rejected dead/empty candidate: {url}")
            continue
        accepted.append(url)

    if accepted:
        source_scanner.save_discovered_sources(accepted)
        print(f"[discovery] added {len(accepted)} new source(s): {', '.join(accepted)}")
    return accepted


def top_up_discovered_sources(
    *,
    target: int = TARGET_DISCOVERED_POOL,
    floor: int = DISCOVERY_REFILL_FLOOR,
    model: str = "gemini-3.8-flash",
    workflow_id: str = "A",
    transport: Callable[..., str] | None = None,
    verify: bool = True,
    fetch: Callable[[str], tuple[str, str | None]] | None = None,
) -> list[str]:
    """Proactively grow the discovered-source pool when it is running low.

    Called once at the start of a cycle so fresh sources are in the scan pool
    *before* any lane runs short. To avoid burning the workflow's research quota
    every cycle (which would starve ``propose_strategy_batch``), it acts only when
    the pool has fallen BELOW ``floor``; it then refills toward ``target``. A
    no-op (returns ``[]``) when the pool is at/above ``floor`` or when discovery
    is unavailable. Best-effort: never raises, so it cannot abort a cycle.
    """
    try:
        current = len(source_scanner.load_discovered_sources())
    except Exception:  # noqa: BLE001 - a missing/corrupt pool just means "empty"
        current = 0
    if current >= floor:
        return []
    need = target - current
    try:
        return discover_sources(
            count=max(DEFAULT_REQUEST_COUNT, min(need * 2, 50)),
            model=model,
            workflow_id=workflow_id,
            transport=transport,
            verify=verify,
            fetch=fetch,
        )
    except Exception as exc:  # noqa: BLE001 - discovery must never abort a cycle
        print(f"[discovery] proactive top-up skipped: {exc!r}")
        return []
