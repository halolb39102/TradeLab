"""Single-threaded baton-pass orchestration for Gemini strategy optimization."""
from __future__ import annotations

import os
import hashlib
import json
import shutil
import threading
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import article_search
import gsheets
import triage
import web_search
from builder_agent import (
    STRATEGY_TIMEFRAME,
    canonical_signal_timeframe,
    resolve_lookback_start,
)
from data import get_market_data, get_sp500_benchmark
from handoff import strategy_id, write_qualified_handoff
from market_universe import basket_for_asset, research_batch, resolve_asset_class
from research_agent import is_index_doc, propose_strategy_batch
from selection import pick_best, printable_columns
from source_scanner import DEFAULT_SOURCES, all_sources, scan_sources
from store import (
    begin_strategy_cache_batch,
    claimable_source_docs,
    claim_cached_strategies,
    claim_source_docs,
    connect,
    exhausted_source_urls,
    export_xlsx,
    fail_strategy_cache_batch,
    log_run,
    log_source_docs,
    log_strategy_failure,
    mark_cached_strategy_complete,
    mark_cached_strategy_started,
    mark_source_docs_used,
    pending_cache_strategy_count,
    release_source_docs_after_error,
    retryable_source_docs,
    source_doc_hash,
    store_strategy_cache_batch,
)


WORKFLOW_IDS = ("A", "B")
STRATEGIES_PER_WORKFLOW = 4
# Total strategies across both workflows' independent caches (for messaging only).
RESEARCH_BATCH_SIZE = STRATEGIES_PER_WORKFLOW * len(WORKFLOW_IDS)


def _cache_low_water() -> int:
    """How many cached strategies may remain before the next fill is kicked off.

    Sized against how long a builder takes per strategy versus the ~1-2 minutes a
    research fill takes: the faster the builders, the more of the cache tail must
    still be unbuilt when research starts, or the lane finishes the batch and
    stalls on the fill. ``1`` is the historical behaviour (fill only once the
    final strategy has started).
    """
    try:
        return max(1, min(STRATEGIES_PER_WORKFLOW, int(
            os.environ.get("STRATEGY_CACHE_LOW_WATER", "2")
        )))
    except ValueError:
        return 2


def _count_strategies(rows: list[dict[str, Any]]) -> int:
    """Distinct strategies in a result set."""
    return len({r.get("strategy_id") or r.get("id") or r.get("name") for r in rows})


def _tested_summary(rows: list[dict[str, Any]]) -> str:
    """Human-facing count for aggregate batch results."""
    n = _count_strategies(rows)
    return f"{n} strateg{'y' if n == 1 else 'ies'} ({len(rows)} batch row(s))"


def _asset_jobs(
    spec: dict[str, Any],
    symbols: list[str] | None,
    assets_per_strategy: int,
    period: str | None,
    interval: str | None,
    start: str | None,
    end: str | None,
    offline: bool,
) -> list[dict[str, Any]]:
    # Test the batch the source implied: its own tickers when named, the whole
    # class when class-wide, or a blind cross-asset sampler when unspecified.
    basket = research_batch(spec, cli_symbols=symbols, max_assets=assets_per_strategy)
    if not basket:
        intended_class = resolve_asset_class(spec.get("asset_class"), spec.get("universe"))
        basket = basket_for_asset(intended_class, max_assets=assets_per_strategy)
    workflow_id = spec.get("_workflow_id", "A")
    # Every strategy is backtested on 1-day candlesticks, whatever cadence the
    # source used and whatever --interval was passed: daily bars only.
    requested_timeframe = STRATEGY_TIMEFRAME
    if interval and canonical_signal_timeframe(interval) != STRATEGY_TIMEFRAME:
        print(
            f"[workflow {spec.get('_workflow_id', 'A')}] ignoring --interval {interval}: "
            f"all backtests run on {STRATEGY_TIMEFRAME} candles"
        )
    eff_interval = STRATEGY_TIMEFRAME
    print(f"[workflow {workflow_id}] {spec['name']} -> testing {len(basket)} asset(s): {', '.join(basket)}")
    # Size the lookback to the strategy's own trade-holding period rather than
    # one flat default, unless the operator explicitly pinned a start/period.
    eff_start, eff_period, lookback_days = resolve_lookback_start(
        spec.get("holding_period_days"), start, period, end=end,
    )
    print(
        f"[workflow {workflow_id}] {spec['name']} -> lookback {lookback_days}d "
        f"(holding_period_days={spec.get('holding_period_days')}, source={spec.get('holding_period_source')})"
    )
    # Set on the shared spec (the caller logs this same object, not a per-asset
    # copy) so the run record captures the lookback actually used.
    spec["lookback_days"] = lookback_days
    jobs: list[dict[str, Any]] = []
    for symbol in basket:
        try:
            df, market = get_market_data(symbol, period=eff_period, interval=eff_interval, start=eff_start, end=end, offline=offline)
            asset_spec = dict(spec)
            asset_spec["universe"] = [market.symbol]
            asset_spec["asset_class"] = market.asset_class
            asset_spec["data_provider"] = market.data_provider
            # Preserve the strategy's decision cadence. ``data_interval`` is the
            # provider resolution used before any required local aggregation.
            asset_spec["timeframe"] = requested_timeframe
            asset_spec["data_interval"] = eff_interval
            jobs.append({"df": df, "spec": asset_spec})
        except Exception as exc:  # noqa: BLE001
            print(f"[workflow {workflow_id}] {spec['name']} / {symbol}: DATA ERROR {exc!r}")
    if len(jobs) != len(basket):
        print(
            f"[workflow {workflow_id}] {spec['name']}: full asset batch unavailable "
            f"({len(jobs)}/{len(basket)} loaded)"
        )
        return []
    if jobs:
        # The S&P 500 is secondary context (SPY return columns, chart overlay);
        # the gates compare against each asset's own buy-and-hold. A ^GSPC
        # download hiccup therefore must not discard a researched strategy.
        try:
            combined_index = jobs[0]["df"].index
            for job in jobs[1:]:
                combined_index = combined_index.union(job["df"].index)
            benchmark_df = get_sp500_benchmark(combined_index, offline=offline)
        except Exception as exc:  # noqa: BLE001
            print(
                f"[workflow {workflow_id}] {spec['name']}: S&P 500 reference unavailable "
                f"({exc!r}); continuing without the SPY overlay"
            )
            benchmark_df = None
        for job in jobs:
            job["benchmark_df"] = benchmark_df
    return jobs


def _scan_new_source_docs(
    *,
    db: str,
    sources: Iterable[str] | None,
    max_pages_per_source: int,
    max_sources_per_cycle: int | None,
    count: int,
    workflow_id: str = "A",
    use_gemini: bool = True,
) -> list[Any]:
    # Frontier-first supply: when the caller left the source pool at its
    # default (sources is None) and the search-first frontier is enabled, try
    # it before falling back to the legacy site-crawl scan below. Frontier
    # already self-tops-up (grounded search + GitHub repo search + link-graph
    # harvest), so a saturated site pool no longer stalls discovery.
    tavily_only = sources is None and web_search.tavily_only()
    if sources is None and (tavily_only or article_search.frontier_enabled()):
        try:
            frontier_docs = article_search.pull_source_docs(
                db=db, count=count, workflow_id=workflow_id, use_gemini=use_gemini,
            )
        except Exception as exc:  # noqa: BLE001 - frontier supply must never abort a cycle
            print(f"[frontier] pull_source_docs errored: {exc!r}")
            frontier_docs = []
        if frontier_docs:
            deduped: dict[tuple[str, str], Any] = {}
            seen_content: set[str] = set()
            for doc in frontier_docs:
                content_hash = hashlib.sha256(
                    str(getattr(doc, "text", "") or "").encode("utf-8")
                ).hexdigest()[:16]
                if content_hash in seen_content:
                    continue
                deduped[(source_doc_hash(doc), content_hash)] = doc
                seen_content.add(content_hash)
            available = claimable_source_docs(db, list(deduped.values()))[:count]
            if available:
                conn = connect(db)
                try:
                    log_source_docs(conn, available, status="scanned")
                finally:
                    conn.close()
                return available
        # Frontier came up empty this pass -> fall through to the legacy scan
        # loop unchanged below, exactly as if the frontier were disabled --
        # unless Tavily is the only active web search method, in which case the
        # legacy site crawl stays inactive and this pass is simply short.
        if tavily_only:
            return []

    docs: list[Any] = []
    # When the caller pins an explicit source list, honour it. Otherwise scan the
    # full live pool -- DEFAULT_SOURCES plus any sources the Research Agent has
    # discovered online -- so a saturated default list keeps finding fresh
    # articles instead of looping. all_sources() can be empty only if everything
    # is blocklisted; fall back to the fixed defaults in that case.
    source_pool = list(sources) if sources else (all_sources() or list(DEFAULT_SOURCES))
    sources_per_scan = (
        len(source_pool)
        if max_sources_per_cycle is None or max_sources_per_cycle <= 0
        else min(max_sources_per_cycle, len(source_pool))
    )
    scans_per_rotation = max(1, (len(source_pool) + sources_per_scan - 1) // sources_per_scan)
    # Two full rotations let article cursors move beyond index-page links that
    # are irrelevant or temporarily unavailable. The environment may raise or
    # lower this explicit bound, but production no longer stops before one full
    # pass through the configured source list.
    default_attempts = max(12, scans_per_rotation * 2)
    scan_attempts = max(
        1,
        int(os.environ.get("WORKFLOW_SCAN_TOPUP_ATTEMPTS", str(default_attempts))),
    )
    # Reuse fetched index HTML across this call's rescan attempts; a fresh dict
    # per call means the next claim round re-fetches indexes so concurrently
    # added articles still surface.
    index_cache: dict[str, str] = {}
    # Saturation guard: once a full rotation through the source pool adds no new
    # claimable article, the configured back-catalogue is exhausted for now.
    # Scanning past that point only re-walks the same already-used URLs (each
    # scan writes a 0-document batch), so bail instead of burning the rest of the
    # amplified budget (scan_attempts is ~2 rotations, and the caller retries
    # this whole call several times). Fresh posts surface on a later cycle.
    best_available = 0
    stale_scans = 0
    for _attempt in range(scan_attempts):
        docs.extend(scan_sources(
            sources=source_pool,
            max_pages_per_source=max_pages_per_source,
            max_sources=max_sources_per_cycle,
            skip_urls=exhausted_source_urls(db),
            index_cache=index_cache,
            db=db,
        ))
        deduped: dict[tuple[str, str], Any] = {}
        seen_content: set[str] = set()
        for doc in docs:
            content_hash = hashlib.sha256(
                str(getattr(doc, "text", "") or "").encode("utf-8")
            ).hexdigest()[:16]
            if content_hash in seen_content:
                continue
            deduped[(source_doc_hash(doc), content_hash)] = doc
            seen_content.add(content_hash)
        docs = list(deduped.values())
        available = claimable_source_docs(db, docs)
        if len(available) >= count:
            docs = available[:count]
            break
        if len(available) > best_available:
            best_available = len(available)
            stale_scans = 0
        else:
            stale_scans += 1
            if stale_scans >= scans_per_rotation:
                print(
                    f"[cache] source pool saturated: {len(available)}/{count} new "
                    "source article(s) after a full rotation with no gain; "
                    "stopping scan"
                )
                break
        print(
            f"[cache] found {len(available)}/{count} new source article(s); "
            "scanning another source batch"
        )
    docs = claimable_source_docs(db, docs)[:count]
    conn = connect(db)
    try:
        log_source_docs(conn, docs, status="scanned")
    finally:
        conn.close()
    return docs


def _strategy_fingerprint(spec: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps({
        "asset_class": spec.get("asset_class"),
        "template": spec.get("template"),
        "entry_rules": spec.get("entry_rules"),
        "exit_rules": spec.get("exit_rules"),
        "params": spec.get("params"),
    }, sort_keys=True).encode("utf-8")).hexdigest()[:16]


def _perturb_until_distinct(spec: dict[str, Any], seen: set[str]) -> dict[str, Any]:
    """Last-resort: nudge a numeric param until the fingerprint is unique.

    Only reached if curated variety is exhausted (more colliding slots than
    curated specs), which cannot happen for the four-per-lane batch. Kept so the
    de-dup is total and never has to fall back to discarding the batch.
    """
    spec = dict(spec)
    params = dict(spec.get("params") or {})
    numeric_keys = [k for k, v in params.items() if isinstance(v, (int, float)) and not isinstance(v, bool)]
    for bump in range(1, 50):
        if numeric_keys:
            key = numeric_keys[bump % len(numeric_keys)]
            base = params[key]
            params[key] = int(base) + bump if isinstance(base, int) else float(base) + bump * 0.01
        else:
            params["_dedupe_nonce"] = bump
        spec["params"] = params
        if _strategy_fingerprint(spec) not in seen:
            return spec
    return spec


def _dedupe_strategy_specs(
    specs: list[dict[str, Any]], *, workflow_id: str
) -> list[dict[str, Any]]:
    """Guarantee mechanically-distinct specs, index-aligned with the input.

    Duplicate mechanical strategies (most often several invalid model slots
    collapsing to the same default curated fallback) used to make the whole
    research batch get discarded, leaving the lane idle. Instead, replace each
    colliding slot with an unused curated spec (all curated specs have distinct
    fingerprints), preserving the slot's article linkage downstream. Falls back
    to a deterministic param nudge only if curated variety is exhausted.
    """
    from research_agent import curated_alternatives

    alternatives = curated_alternatives()
    seen: set[str] = set()
    repaired = 0
    out: list[dict[str, Any]] = []
    for spec in specs:
        fingerprint = _strategy_fingerprint(spec)
        if fingerprint not in seen:
            seen.add(fingerprint)
            out.append(spec)
            continue
        repaired += 1
        replacement: dict[str, Any] | None = None
        for candidate in alternatives:
            if _strategy_fingerprint(candidate) not in seen:
                replacement = dict(candidate)
                break
        if replacement is None:
            # A param-nudged copy of this slot's own spec: still the article's idea.
            replacement = _perturb_until_distinct(spec, seen)
            replacement["source_evidence"] = (
                spec.get("source_evidence")
                or "Distinct substitute for a duplicate mechanical strategy."
            )
        else:
            # A curated strategy is not derived from this article, so it must not
            # inherit the article's evidence (curated_alternatives tags its
            # fidelity curated_fallback for the same reason).
            replacement["source_evidence"] = (
                "Curated fallback substituted for a duplicate mechanical strategy from this article."
            )
        # The caller re-links the source doc (url/title/hash/id) when it builds
        # the cache entries.
        for carry in ("source_url", "source_title"):
            if spec.get(carry):
                replacement[carry] = spec[carry]
        seen.add(_strategy_fingerprint(replacement))
        out.append(replacement)
    if repaired:
        print(
            f"[cache {workflow_id}] de-duplicated {repaired} identical mechanical "
            f"strategy(ies) into distinct specs instead of discarding the batch",
            flush=True,
        )
    return out


def _retire_index_doc(db: str, doc: Any, workflow_id: str) -> None:
    """Permanently retire a homepage/repository index that slipped into a claim.

    ``source_scanner`` expands an index into the articles it links to; the index
    itself carries no strategy. One reaching the research prompt used to raise
    mid-batch AFTER the Gemini summarization call had been paid for, voiding all
    four specs in the batch (observed twice on 2026-07-26 with a GitHub repo
    root). Marking it used keeps it out of every future claim.
    """
    url = getattr(doc, "url", "") if not isinstance(doc, dict) else doc.get("url", "")
    print(
        f"[research {workflow_id}] skipping homepage/repository index {url!r}; not an article",
        flush=True,
    )
    try:
        mark_source_docs_used(
            db,
            docs=[doc],
            workflow_id=workflow_id,
            notes="homepage/repository index; not a strategy article",
        )
    except Exception as exc:  # noqa: BLE001 - retiring is best-effort
        print(f"[research {workflow_id}] could not retire index doc: {exc!r}")


def _claim_workflow_source_docs(
    *,
    db: str,
    workflow_id: str,
    sources: Iterable[str] | None,
    max_pages_per_source: int,
    max_sources_per_cycle: int | None,
    count: int,
    use_gemini: bool = True,
) -> list[Any]:
    """Scan and atomically claim ``count`` unique articles for one workflow.

    Claiming marks each doc ``in_use`` for this workflow, so the other workflow
    cannot research the same article (and content-hash dedup blocks the same
    article reached through a different URL). The scan+claim is retried because a
    concurrently running workflow may claim some of the docs this lane just
    scanned, leaving it short for that pass.
    """
    claimed: list[Any] = []
    seen: set[str] = set()
    # Drain the retry backlog first. Docs whose research failed transiently are
    # parked at retry_pending, and the forward-only article cursor will not
    # re-surface them, so re-fetch their URLs directly and re-claim before
    # spending bandwidth discovering fresh articles. Only on a default-pool fill
    # (sources is None) -- the source-discovery fallback passes its own fresh
    # source list and must not pull in the backlog. Bounded to this fill's need
    # so one cycle cannot stall on a large backlog.
    if sources is None:
        try:
            retry_specs = retryable_source_docs(db, limit=count)
            if retry_specs:
                from source_scanner import refetch_articles

                retry_docs = refetch_articles(retry_specs)
                for doc in claim_source_docs(
                    db, docs=retry_docs, workflow_id=workflow_id, count=count,
                ):
                    doc_hash = source_doc_hash(doc)
                    if doc_hash in seen:
                        continue
                    if is_index_doc(doc):
                        _retire_index_doc(db, doc, workflow_id)
                        continue
                    seen.add(doc_hash)
                    claimed.append(doc)
                if claimed:
                    print(
                        f"[research {workflow_id}] re-claimed {len(claimed)} stalled "
                        f"retry_pending article(s) from the backlog",
                        flush=True,
                    )
        except Exception as exc:  # noqa: BLE001 - retry injection is best-effort
            print(f"[research {workflow_id}] retry backlog re-fetch failed: {exc!r}")
    attempts = max(1, int(os.environ.get("WORKFLOW_CLAIM_TOPUP_ATTEMPTS", "6")))
    for _attempt in range(attempts):
        if len(claimed) >= count:
            break
        need = count - len(claimed)
        docs = _scan_new_source_docs(
            db=db,
            sources=sources,
            max_pages_per_source=max_pages_per_source,
            max_sources_per_cycle=max_sources_per_cycle,
            count=need,
            workflow_id=workflow_id,
            use_gemini=use_gemini,
        )
        if not docs:
            # _scan_new_source_docs already exhausted a full rotation of the pool
            # before returning empty, so this is genuine saturation, not a race
            # (a race returns docs that another lane then claims out from under us,
            # leaving `docs` non-empty). Retrying only re-walks the same exhausted
            # back-catalogue, so stop here and let this lane go idle for the cycle.
            break
        for doc in claim_source_docs(db, docs=docs, workflow_id=workflow_id, count=need):
            doc_hash = source_doc_hash(doc)
            if doc_hash in seen:
                continue
            if is_index_doc(doc):
                _retire_index_doc(db, doc, workflow_id)
                continue
            seen.add(doc_hash)
            claimed.append(doc)
    return claimed[:count]


def _fill_workflow_cache(
    *,
    db: str,
    workflow_id: str,
    sources: Iterable[str] | None,
    max_pages_per_source: int,
    max_sources_per_cycle: int | None,
    model: str,
    use_gemini: bool,
    report_stage: bool = True,
) -> str | None:
    """Research ``STRATEGIES_PER_WORKFLOW`` unique-article strategies into ONE
    workflow's own durable cache.

    Each workflow holds its own four-strategy cache; the two caches never
    overlap because articles are claimed atomically per workflow before they are
    researched. Returns ``None`` if this workflow already has a batch filling or
    waiting to be claimed.
    """
    workflow_id = str(workflow_id).upper()
    batch_id = begin_strategy_cache_batch(
        db, workflow_id=workflow_id, expected_count=STRATEGIES_PER_WORKFLOW
    )
    if batch_id is None:
        return None
    claimed: list[Any] = []
    try:
        print(
            f"[cache {workflow_id}] filling {batch_id} with "
            f"{STRATEGIES_PER_WORKFLOW} new strategies",
            flush=True,
        )
        if report_stage:
            # Report the research stage *before* scanning begins. The scan prints
            # the URLs it visits to the terminal, so the dashboard must already
            # show "Research" while that is happening — not only once the articles
            # have been claimed below.
            try:
                from runtime_status import set_runtime_stage

                set_runtime_stage(
                    "research",
                    detail="Research Agent scanning public sources for new articles…",
                    workflow_id=workflow_id,
                )
            except Exception as exc:  # noqa: BLE001 - status update must never break the pipeline
                print(f"[status] runtime stage update failed: {exc!r}")
        claimed = _claim_workflow_source_docs(
            db=db,
            workflow_id=workflow_id,
            sources=sources,
            max_pages_per_source=max_pages_per_source,
            max_sources_per_cycle=max_sources_per_cycle,
            count=STRATEGIES_PER_WORKFLOW,
            use_gemini=use_gemini,
        )
        # Saturation recovery: the configured pool had no more unique articles.
        # Rather than spin on the same domains every cycle (which stalls progress
        # and slows termination), let the Research Agent discover NEW safe sources
        # online, then scan those fresh sources for the shortfall. Only when the
        # caller left the pool at its default (sources is None), Gemini is on,
        # and the frontier is NOT handling supply itself (it already self-tops-up
        # via produce_grounded/produce_github, so this would just burn a research-
        # key request for nothing).
        if (
            len(claimed) < STRATEGIES_PER_WORKFLOW
            and use_gemini
            and sources is None
            and not article_search.frontier_enabled()
            and not web_search.tavily_only()
        ):
            try:
                import source_discovery

                new_sources = source_discovery.discover_sources(
                    model=model, workflow_id=workflow_id,
                )
            except Exception as exc:  # noqa: BLE001 - discovery is best-effort
                print(f"[discovery {workflow_id}] source discovery failed: {exc!r}")
                new_sources = []
            if new_sources:
                seen = {source_doc_hash(doc) for doc in claimed}
                for doc in _claim_workflow_source_docs(
                    db=db,
                    workflow_id=workflow_id,
                    sources=new_sources,
                    max_pages_per_source=max_pages_per_source,
                    max_sources_per_cycle=None,
                    count=STRATEGIES_PER_WORKFLOW - len(claimed),
                ):
                    doc_hash = source_doc_hash(doc)
                    if doc_hash not in seen:
                        seen.add(doc_hash)
                        claimed.append(doc)
        # A short claim is thin supply, not a failure. Refusing anything under a
        # full batch threw away every article the scan had already fetched and
        # left the lane idle for a whole cycle -- the most expensive possible
        # response to "the frontier was one article light". Build what we have;
        # the next fill tops the cache back up.
        if not claimed:
            raise RuntimeError(
                f"workflow {workflow_id} needed up to {STRATEGIES_PER_WORKFLOW} unique "
                "new source articles; claimed none"
            )
        if len(claimed) < STRATEGIES_PER_WORKFLOW:
            print(
                f"[cache {workflow_id}] supply thin: filling a short batch of "
                f"{len(claimed)}/{STRATEGIES_PER_WORKFLOW} strategies",
                flush=True,
            )
        print(
            f"[workflow {workflow_id}] Research Agent claimed {len(claimed)} unique "
            f"article(s) for its own next cache",
            flush=True,
        )
        if report_stage:
            # Scan done — refine the research detail with the specific articles
            # now being read/proposed against.
            try:
                from runtime_status import set_runtime_stage

                titles = ", ".join(str(getattr(doc, "title", ""))[:70] for doc in claimed)
                set_runtime_stage(
                    "research",
                    detail=f"Research Agent reading {len(claimed)} specific articles: {titles}",
                    workflow_id=workflow_id,
                )
            except Exception as exc:  # noqa: BLE001 - status update must never break the pipeline
                print(f"[status] runtime stage update failed: {exc!r}")
        specs = propose_strategy_batch(
            claimed,
            count=len(claimed),
            use_gemini=use_gemini,
            model=model,
            workflow_id=workflow_id,
        )
        # Repair (never discard) any duplicate mechanical strategies so the lane
        # is not starved by an all-or-nothing refusal.
        specs = _dedupe_strategy_specs(specs, workflow_id=workflow_id)
        entries: list[dict[str, Any]] = []
        for position, (doc, spec) in enumerate(zip(claimed, specs, strict=True), start=1):
            spec = dict(spec)
            spec["_workflow_id"] = workflow_id
            spec["_source_doc_hash"] = source_doc_hash(doc)
            spec["_claimed_doc"] = {
                "url": getattr(doc, "url", ""),
                "title": getattr(doc, "title", ""),
                "source": getattr(doc, "source", ""),
                "fetched_at": getattr(doc, "fetched_at", ""),
                "text": "",
            }
            spec["source_url"] = spec.get("source_url") or getattr(doc, "url", "")
            spec["source_title"] = spec.get("source_title") or getattr(doc, "title", "")
            spec["id"] = strategy_id(spec)
            entries.append({
                "position": position,
                "workflow_id": workflow_id,
                "source_doc_hash": source_doc_hash(doc),
                "source_url": spec["source_url"],
                "source_title": spec["source_title"],
                "spec": spec,
            })
        store_strategy_cache_batch(db, batch_id=batch_id, entries=entries)
        print(
            f"[cache {workflow_id}] READY {batch_id}: "
            f"{len(entries)} strategies for workflow {workflow_id}",
            flush=True,
        )
        return batch_id
    except Exception as exc:  # noqa: BLE001
        fail_strategy_cache_batch(db, batch_id=batch_id, error=repr(exc))
        if claimed:
            release_source_docs_after_error(
                db, docs=claimed, workflow_id=workflow_id, error=repr(exc),
            )
        print(f"[cache {workflow_id}] FAILED {batch_id}: {exc!r}", flush=True)
        return None


def _cleanup_runtime_artifacts(max_age_seconds: float | None = None) -> None:
    """
    Bound cloud disk growth between strategies without touching durable output.

    Durable artifacts intentionally kept: results.db, results.xlsx, source docs,
    Gemini research cache, and qualified strategy/code archives.

    ``max_age_seconds`` deletes only cache files older than that, leaving the
    directories in place. The independent lanes need it: they share one market
    cache, and wiping the whole tree from the periodic reporter could delete a
    file another lane was writing (its atomic rename then fails as a data error).
    Cache keys carry the end date, so day-old files are never read again.
    """
    if os.environ.get("CLEAN_MARKET_CACHE_AFTER_STRATEGY", "1").lower() in {"0", "false", "no"}:
        return
    cwd = Path.cwd().resolve()
    cutoff = None if max_age_seconds is None else time.time() - max(0.0, float(max_age_seconds))
    for rel in (".data_cache", "mlbot/cache", "data/cache"):
        path = (cwd / rel).resolve()
        try:
            if not path.exists() or cwd not in path.parents:
                continue
            if cutoff is not None:
                if path.is_dir():
                    for item in path.rglob("*"):
                        if item.is_file() and item.stat().st_mtime < cutoff:
                            item.unlink(missing_ok=True)
                continue
            if path.is_dir():
                shutil.rmtree(path)
            else:
                path.unlink()
        except Exception as exc:  # noqa: BLE001
            print(f"[baton] cache cleanup skipped for {rel}: {exc!r}")


def run_baton_cycle(
    db: str = "results.db",
    sources: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    period: str | None = None,
    interval: str | None = None,
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    assets_per_strategy: int = 0,
    max_pages_per_source: int = 2,
    max_sources_per_cycle: int | None = 1,
    max_strategies: int = 4,
    offline: bool = False,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    export: str | None = "results.xlsx",
    workflow_id: str = "A",
    docs: list[Any] | None = None,
    cached_items: list[dict[str, Any]] | None = None,
    start_delay_seconds: float = 0.0,
    cleanup_after_strategy: bool = True,
) -> list[dict[str, Any]]:
    """
    Strict single-thread assembly line.

    One isolated workflow lane. Builder 1-4 run in baton order inside the lane;
    Workflow A/B parallelism is managed by ``run_parallel_baton_cycle``.
    """
    workflow_id = workflow_id.upper()
    if start_delay_seconds > 0:
        print(f"[workflow {workflow_id}] delayed start for {start_delay_seconds:.0f}s")
        time.sleep(start_delay_seconds)
    os.environ["TELEMETRY_DB"] = db
    from codegen_builder import evaluate_baton

    # Claim order (oldest batch first, then position). A claim can span two
    # batches; sorting by position alone interleaved them and built the newer
    # batch's strategies first.
    batch_order = {
        batch: rank
        for rank, batch in enumerate(dict.fromkeys(str(item["batch_id"]) for item in cached_items or []))
    }
    items = sorted(
        cached_items or [],
        key=lambda item: (batch_order[str(item["batch_id"])], int(item["position"])),
    )
    if not items:
        print(f"[workflow {workflow_id}] no cached strategies assigned; lane is idle")
        return []

    # Each workflow refills only its OWN cache. The refill starts when the cache
    # falls to its low-water mark rather than when the very last strategy starts:
    # research takes a fixed ~1-2 minutes regardless of how fast builders are, so
    # a builder that got faster would otherwise finish the batch and sit idle
    # waiting on a fill it could have overlapped. Low water 1 restores the old
    # last-strategy-only behaviour. Counted from the end of THIS unit's list, not
    # from cache positions: with a claim spanning two batches the position-based
    # mark fired on the first item, deferred (backlog), and never fired again.
    low_water = _cache_low_water()
    prefetch_from = max(0, len(items) - low_water)
    prefetch_thread: threading.Thread | None = None

    def start_next_cache_prefetch() -> None:
        nonlocal prefetch_thread
        if prefetch_thread is not None:
            return
        # Cached strategies stay top priority: never research ahead of a real
        # backlog (e.g. batches stranded by an interrupted cycle that this lane
        # has not drained yet), only ahead of the low-water tail this lane is
        # actively working through.
        remaining = pending_cache_strategy_count(db, workflow_id=workflow_id)
        if remaining > max(0, low_water - 1):
            print(
                f"[cache {workflow_id}] {remaining} cached strategy(ies) still pending; "
                "deferring new research until the cache drains to its low-water mark",
                flush=True,
            )
            return
        print(
            f"[cache {workflow_id}] cache down to its last {low_water} strategy(ies); "
            f"researching the next {STRATEGIES_PER_WORKFLOW} for this workflow in the background",
            flush=True,
        )
        prefetch_thread = threading.Thread(
            target=_fill_workflow_cache,
            kwargs={
                "db": db,
                "workflow_id": workflow_id,
                "sources": sources,
                "max_pages_per_source": max_pages_per_source,
                "max_sources_per_cycle": max_sources_per_cycle,
                "model": model,
                "use_gemini": use_gemini,
                "report_stage": False,
            },
            name=f"next-strategy-cache-prefetch-{workflow_id}",
            daemon=False,
        )
        prefetch_thread.start()

    results: list[dict[str, Any]] = []
    for index, item in enumerate(items):
        spec = dict(item["spec"])
        batch_id = str(item["batch_id"])
        position = int(item["position"])
        prefetch_due = index >= prefetch_from
        mark_cached_strategy_started(db, batch_id=batch_id, position=position)
        print(
            f"[workflow {workflow_id}] Cached strategy {position}/{STRATEGIES_PER_WORKFLOW}: "
            f"{spec['name']}"
        )
        claimed_doc = spec.get("_claimed_doc")
        claimed_docs = [_dict_to_doc(claimed_doc)] if isinstance(claimed_doc, dict) else []
        terminal_status = "failed"
        terminal_error = ""
        try:
            try:
                from runtime_status import set_runtime_stage

                set_runtime_stage(
                    "market_data",
                    detail=f"{spec['name']} · loading {spec.get('asset_class', 'matching')} history",
                    workflow_id=workflow_id,
                )
            except Exception as exc:  # noqa: BLE001 - status update must never break the pipeline
                print(f"[status] runtime stage update failed: {exc!r}")
            jobs = _asset_jobs(spec, symbols, assets_per_strategy, period, interval, start, end, offline)
            if not jobs:
                raise RuntimeError("no asset jobs could be prepared")
            # Free local proxy-backtest triage: if the spec's bounded template
            # cannot even trade on the in-sample slice, the codegen builders
            # would almost certainly fail the same viability gate after burning
            # ~4 Gemini calls. Reject it here for zero LLM cost. Conservative and
            # one-sided (see triage.py): only unambiguously untradeable specs are
            # dropped, so a viable idea is never killed for free.
            if triage.triage_enabled():
                verdict = triage.proxy_is_tradeable(spec, jobs)
                if not verdict["tradeable"]:
                    print(
                        f"[workflow {workflow_id}] PROXY TRIAGE skip {spec.get('name', '')}: "
                        f"{verdict['reason']} (saved ~4 builder LLM calls)"
                    )
                    log_strategy_failure(
                        db,
                        spec=spec,
                        stage="proxy_triage",
                        status="Skipped (untradeable template proxy)",
                        error=verdict["reason"],
                    )
                    # evaluate_baton would normally trigger the next-cache
                    # prefetch when the architect starts; since we skip it, kick
                    # that off directly on the final cached strategy so research
                    # for the next cycle still begins.
                    if prefetch_due:
                        start_next_cache_prefetch()
                    terminal_status = "triaged"
                    continue
            batch_results = evaluate_baton(
                jobs,
                spec,
                max_trials=max_trials,
                workflow_id=workflow_id,
                on_architect_start=start_next_cache_prefetch if prefetch_due else None,
            )
            if not batch_results:
                raise RuntimeError("baton produced 0 successful asset run(s)")
        except Exception as exc:  # noqa: BLE001
            log_strategy_failure(
                db,
                spec=spec,
                stage="baton_pipeline",
                status="Failed to Converge",
                error=repr(exc),
            )
            terminal_error = repr(exc)
            print(f"[workflow {workflow_id}] FAILED TO CONVERGE {spec.get('name', '')}: {exc!r}")
        else:
            conn = connect(db)
            try:
                for result in batch_results:
                    log_run(conn, spec, result)
                    results.append(result)
                    # The codegen learn/loop commands use this baton orchestrator,
                    # not run_loop.build_existing.  Mirror qualified results here
                    # as well so the production batch path cannot silently skip
                    # the workflow's Sheets tab.
                    if gsheets.upsert_winner(workflow_id, result):
                        print(
                            f"[gsheets {workflow_id}] saved best code for "
                            f"{result['name']} / {result['symbol']}"
                        )
                    print(
                        f"[workflow {workflow_id}] {result['name']} / "
                        f"{result['asset_class']} batch ({result['batch_size']} assets): "
                        f"average OOS Sharpe {result['oos_sharpe']:.2f}, "
                        f"return {result['oos_return_pct']:.1f}%, "
                        f"win rate {result['oos_win_rate_pct']:.1f}%, "
                        f"DD {result['oos_max_drawdown_pct']:.1f}%, "
                        f"trades {result['oos_trades']} -> {result['decision']}"
                    )
                    path = write_qualified_handoff(spec, result)
                    if path is not None:
                        print(f"[workflow {workflow_id}] archived qualified handoff: {path}")
                terminal_status = "built"
            finally:
                conn.close()
        finally:
            if claimed_docs:
                mark_source_docs_used(
                    db,
                    docs=claimed_docs,
                    workflow_id=workflow_id,
                    strategy_id=spec.get("id"),
                    notes=(
                        f"cache={batch_id} position={position} status={terminal_status} "
                        f"{terminal_error}"
                    ),
                )
            mark_cached_strategy_complete(
                db,
                batch_id=batch_id,
                position=position,
                status=terminal_status,
                error=terminal_error,
            )
            if cleanup_after_strategy:
                _cleanup_runtime_artifacts()

    if prefetch_thread is not None:
        print(
            f"[cache {workflow_id}] waiting for this workflow's next "
            f"{STRATEGIES_PER_WORKFLOW}-strategy cache to finish",
            flush=True,
        )
        prefetch_thread.join()

    if export:
        out = export_xlsx(db, export)
        print(f"[store] Exported {out}")
        best = pick_best(db)
        if best.empty:
            print("[select] No runs pass the risk/robustness gates.")
        else:
            print("\n[select] Current shortlist")
            print(best[printable_columns(best)].to_string(index=False))
    return results


def _dict_to_doc(payload: dict[str, Any]):
    from source_scanner import SourceDoc

    return SourceDoc(
        url=str(payload.get("url", "")),
        title=str(payload.get("title", "")),
        source=str(payload.get("source", "")),
        fetched_at=str(payload.get("fetched_at", "")),
        text=str(payload.get("text", "")),
    )


class _IdleUnit(list):
    """An empty unit result: the lane had nothing cached and research claimed nothing.

    A plain empty list cannot tell "built strategies that all failed" (real work)
    from "found nothing to do"; the persistent lane loop backs off only on this.
    """


def _workflow_worker(kwargs: dict[str, Any]) -> list[dict[str, Any]]:
    workflow_id = str(kwargs.get("workflow_id", "A")).upper()
    from runtime_status import finish_workflow, set_runtime_stage

    db = str(kwargs["db"])
    # Each lane is fully independent and runs concurrently with the other. It
    # claims its OWN cache and, only if that is empty, researches its own fresh
    # batch — all inside this parallel worker. Doing the research here (rather than
    # sequentially in the parent before any lane launches) is what lets Workflow A
    # build from its ready cache at the same time Workflow B is still researching:
    # neither lane waits on the other. The two lanes never research the same
    # article because source docs are claimed atomically per workflow in the DB.
    delay = float(kwargs.pop("start_delay_seconds", 0.0) or 0.0)
    if delay > 0:
        # Small stagger so that, in the rarer case where BOTH caches are empty and
        # both lanes scan at once, they don't hammer the shared source cursor in
        # lockstep. Correctness never depends on it (claims are atomic); it only
        # trims redundant fetches.
        print(f"[workflow {workflow_id}] delayed start for {delay:.0f}s", flush=True)
        time.sleep(delay)
    try:
        cached_items = claim_cached_strategies(
            db, workflow_id=workflow_id, count=STRATEGIES_PER_WORKFLOW
        )
        if not cached_items:
            set_runtime_stage(
                "cache_research",
                detail="Research Agent scanning public sources for new articles…",
                workflow_id=workflow_id,
            )
            print(
                f"[cache] workflow {workflow_id} cache is empty; researching a fresh "
                f"batch of {STRATEGIES_PER_WORKFLOW} (its own lane, not blocking the other)",
                flush=True,
            )
            _fill_workflow_cache(
                db=db,
                workflow_id=workflow_id,
                sources=kwargs.get("sources"),
                max_pages_per_source=int(kwargs.get("max_pages_per_source", 2)),
                max_sources_per_cycle=kwargs.get("max_sources_per_cycle"),
                model=str(kwargs.get("model", "gemini-3.8-flash")),
                use_gemini=bool(kwargs.get("use_gemini", True)),
            )
            cached_items = claim_cached_strategies(
                db, workflow_id=workflow_id, count=STRATEGIES_PER_WORKFLOW
            )
        kwargs["cached_items"] = cached_items
        set_runtime_stage(
            "cache_load", detail="loading assigned cached strategies", workflow_id=workflow_id
        )
        results = run_baton_cycle(**kwargs)
    except BaseException as exc:
        finish_workflow(workflow_id, status="failed", detail=repr(exc))
        raise
    finish_workflow(workflow_id, detail=f"cycle tested {_tested_summary(results)}")
    return results if cached_items else _IdleUnit()


def _idle_backoff_seconds(idle_streak: int) -> float:
    """Wait before a starved lane's next research attempt (exponential, capped).

    With no pacing, a lane whose cache was empty and whose fill claimed nothing
    restarted immediately: observed at ~27 failed fills per second (1,855 error
    batches in about a minute), each pass free to reach the billed Tavily search.
    ``LANE_IDLE_BACKOFF_SECONDS`` (default 30) doubles per consecutive idle unit
    up to ``LANE_IDLE_BACKOFF_MAX_SECONDS`` (default 600); 0 disables it.
    """
    try:
        base = float(os.environ.get("LANE_IDLE_BACKOFF_SECONDS", "30"))
    except ValueError:
        base = 30.0
    try:
        cap = float(os.environ.get("LANE_IDLE_BACKOFF_MAX_SECONDS", "600"))
    except ValueError:
        cap = 600.0
    if base <= 0 or idle_streak <= 0:
        return 0.0
    return min(max(base, cap), base * 2 ** (idle_streak - 1))


def run_parallel_baton_cycle(
    db: str = "results.db",
    sources: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    period: str | None = None,
    interval: str | None = None,
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    assets_per_strategy: int = 0,
    max_pages_per_source: int = 2,
    max_sources_per_cycle: int | None = 1,
    max_strategies: int = 4,
    offline: bool = False,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    export: str = "results.xlsx",
    workflow_b_delay_seconds: float | None = None,
) -> list[dict[str, Any]]:
    """
    Run Workflow A and Workflow B in parallel.

    Each workflow owns a separate, non-overlapping four-strategy cache (eight
    source-derived specs total). Articles are claimed atomically per workflow, so
    the two lanes never research the same article. Builders consume only their own
    cache; the last cached strategy in a lane triggers that lane's own refill.
    """
    os.environ["TELEMETRY_DB"] = db
    import parallel
    from runtime_status import finish_workflow, set_runtime_stage

    requested_workflows = parallel.workflow_pool_size()
    if requested_workflows != 2:
        raise RuntimeError(
            "Builder 1-4 baton mode requires WORKFLOW_POOL_SIZE=2 so both "
            "Workflow A and Workflow B run; refusing a silent one-lane run."
        )
    if max_strategies != STRATEGIES_PER_WORKFLOW:
        print(
            f"[cache] codegen uses {STRATEGIES_PER_WORKFLOW} strategies per workflow "
            f"({RESEARCH_BATCH_SIZE} total across both lanes); "
            f"ignoring --max-docs {max_strategies}",
            flush=True,
        )
    set_runtime_stage(
        "cache_research",
        detail=f"researching {STRATEGIES_PER_WORKFLOW} unique article strategies per workflow",
    )
    # Proactively widen the source pool BEFORE scanning so a saturated default
    # list keeps finding fresh, unique articles instead of spinning. Only when the
    # caller is relying on the default pool (sources is None), Gemini is on, and
    # the frontier is NOT already supplying articles itself (it self-tops-up, so
    # this would just burn a research-key request for nothing); best-effort, so a
    # model/quota failure never blocks the cycle.
    if (
        use_gemini
        and sources is None
        and not article_search.frontier_enabled()
        and not web_search.tavily_only()
    ):
        try:
            import source_discovery

            added = source_discovery.top_up_discovered_sources(model=model, workflow_id="A")
            if added:
                print(f"[discovery] pool topped up with {len(added)} new source(s)", flush=True)
        except Exception as exc:  # noqa: BLE001 - discovery must never abort a cycle
            print(f"[discovery] proactive top-up skipped: {exc!r}", flush=True)
    # Fully independent lanes. Launch Workflow A and Workflow B concurrently and
    # let EACH lane, inside its own worker, claim its own cache and — only if that
    # is empty — research its own fresh batch (see _workflow_worker). Neither lane
    # waits on the other's research: A builds from a ready cache at the same moment
    # B is still scanning public sources. Cached strategies stay top priority
    # per lane (a lane with pending cache builds it and does not research), and the
    # two lanes never touch the same article because source docs are claimed
    # atomically per workflow in the DB. A lane that finds no work (empty cache and
    # a saturated pool) simply returns no results and closes itself for the cycle.
    if workflow_b_delay_seconds is None:
        workflow_b_delay_seconds = float(os.environ.get("WORKFLOW_B_START_DELAY_SECONDS", "0"))

    common = {
        "db": db,
        "sources": sources,
        "symbols": symbols,
        "period": period,
        "interval": interval,
        "start": start,
        "end": end,
        "max_trials": max_trials,
        "assets_per_strategy": assets_per_strategy,
        "max_pages_per_source": max_pages_per_source,
        "max_sources_per_cycle": max_sources_per_cycle,
        "max_strategies": STRATEGIES_PER_WORKFLOW,
        "offline": offline,
        "use_gemini": use_gemini,
        "model": model,
        "export": None,
        "cleanup_after_strategy": False,
    }
    jobs = [
        {
            **common,
            "workflow_id": workflow_id,
            "start_delay_seconds": 0.0 if workflow_id == "A" else workflow_b_delay_seconds,
        }
        for workflow_id in WORKFLOW_IDS
    ]
    print(
        f"[workflow] launching Workflow {' and '.join(WORKFLOW_IDS)} concurrently; "
        "each lane builds its own cache or researches its own fresh batch independently",
        flush=True,
    )
    set_runtime_stage(
        "workflows",
        detail="Workflow " + " and ".join(WORKFLOW_IDS) + " running",
    )
    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(WORKFLOW_IDS)) as executor:
        futures = {executor.submit(_workflow_worker, job): job["workflow_id"] for job in jobs}
        for future in as_completed(futures):
            workflow_id = futures[future]
            try:
                lane_results = future.result()
                results.extend(lane_results)
                print(f"[workflow {workflow_id}] tested {_tested_summary(lane_results)}")
            except Exception as exc:  # noqa: BLE001
                print(f"[workflow {workflow_id}] failed but the other workflow can continue: {exc!r}")
                # The worker normally finalizes its own lane (run_baton_cycle's
                # except/finish_workflow). But an abrupt death — timeout kill,
                # OOM, segfault, BrokenProcessPool — bypasses that path and leaves
                # the lane stuck "running", so the dashboard shows a frozen
                # workflow forever. The parent shares the same runtime process_id,
                # so close the lane here as a backstop.
                finish_workflow(workflow_id, status="failed", detail=repr(exc))

    _cleanup_runtime_artifacts()

    # No synchronous end-of-cycle refill here: it would serialize the two lanes'
    # research (A then B) at the cycle boundary, which is exactly the coupling we
    # removed. Each lane refills its OWN cache independently — concurrently during
    # the build via the final-position Builder 1 prefetch, and otherwise at the
    # start of its next worker (which researches only if its cache is still empty).
    set_runtime_stage("export", detail="recording SQLite and results.xlsx output")
    out = export_xlsx(db, export)
    print(f"[store] Exported {out}")
    best = pick_best(db)
    if best.empty:
        print("[select] No runs pass the risk/robustness gates.")
    else:
        print("\n[select] Current shortlist")
        print(best[printable_columns(best)].to_string(index=False))
    return results


# --------------------------------------------------------------------------- #
# Fully independent, self-restarting lanes (no shared per-unit join barrier).  #
# --------------------------------------------------------------------------- #
def _lane_loop_worker(kwargs: dict[str, Any]) -> int:
    """Persistent single-lane loop.

    Repeatedly run one ``_workflow_worker`` unit (claim-or-research this lane's
    own cache, then build the batch) until the ``max_iterations`` budget is spent
    or termination is requested. This is what makes Workflow A and Workflow B
    fully independent: a lane that fails fast (empty cache, a Gemini 503 on its
    refill) immediately starts its *next* unit instead of idling behind the other
    lane's join. One failed unit never kills the lane.

    Returns the number of units completed. ``max_iterations=None`` loops until
    termination is requested via the shared DB flag.
    """
    from store import termination_requested

    workflow_id = str(kwargs.get("workflow_id", "A")).upper()
    db = str(kwargs["db"])
    max_iterations = kwargs.pop("max_iterations", None)
    pace = float(kwargs.pop("lane_pace_seconds", os.environ.get("LANE_PACE_SECONDS", "0")) or 0.0)

    completed = 0
    idle_streak = 0
    while max_iterations is None or completed < max_iterations:
        if termination_requested(db):
            print(
                f"[workflow {workflow_id}] termination requested — lane loop stopping "
                f"after {completed} unit(s)",
                flush=True,
            )
            break
        try:
            # Fresh copy per unit: _workflow_worker pops start_delay_seconds and
            # injects cached_items, so it must never mutate the loop's template.
            idle = isinstance(_workflow_worker(dict(kwargs)), _IdleUnit)
        except BaseException as exc:  # noqa: BLE001 - one bad unit must not end the lane
            print(
                f"[workflow {workflow_id}] lane unit failed but the lane continues: {exc!r}",
                flush=True,
            )
            # A unit that fails instantly would otherwise retry in a tight loop.
            idle = True
        completed += 1
        # The initial start stagger applies only to the first unit.
        kwargs["start_delay_seconds"] = 0.0
        if max_iterations is not None and completed >= max_iterations:
            break
        idle_streak = idle_streak + 1 if idle else 0
        wait = max(pace, _idle_backoff_seconds(idle_streak))
        if idle and wait > 0:
            print(
                f"[workflow {workflow_id}] nothing to build and no new articles; "
                f"next research attempt in {wait:.0f}s",
                flush=True,
            )
            try:
                from runtime_status import set_runtime_stage

                set_runtime_stage(
                    "waiting",
                    detail=f"no new articles; next research attempt in {wait / 60.0:.1f} min",
                    workflow_id=workflow_id,
                )
            except Exception:  # noqa: BLE001 - status is cosmetic
                pass
        if wait > 0:
            waited = 0.0
            while waited < wait and not termination_requested(db):
                step = min(3.0, wait - waited)
                time.sleep(step)
                waited += step
    return completed


def _report_shortlist(db: str, export: str, *, final: bool = False) -> None:
    """Best-effort export + shortlist print. Never raises into the caller."""
    try:
        # Both lanes are still running between reports, so only stale cache
        # files go; the full wipe waits for the final report.
        _cleanup_runtime_artifacts(None if final else 24 * 3600)
        out = export_xlsx(db, export)
        print(f"[store] Exported {out}")
        best = pick_best(db)
        if best.empty:
            if final:
                print("[select] No runs pass the risk/robustness gates.")
        else:
            print(f"\n[select] {'Final' if final else 'Current'} shortlist")
            print(best[printable_columns(best)].to_string(index=False))
    except Exception as exc:  # noqa: BLE001 - reporting must never abort the lanes
        print(f"[report] periodic export/select failed: {exc!r}")


def run_independent_baton_lanes(
    db: str = "results.db",
    sources: Iterable[str] | None = None,
    symbols: list[str] | None = None,
    period: str | None = None,
    interval: str | None = None,
    start: str | None = None,
    end: str | None = None,
    max_trials: int = 4,
    assets_per_strategy: int = 0,
    max_pages_per_source: int = 2,
    max_sources_per_cycle: int | None = 1,
    max_strategies: int = 4,
    offline: bool = False,
    use_gemini: bool = True,
    model: str = "gemini-3.8-flash",
    export: str = "results.xlsx",
    workflow_b_delay_seconds: float | None = None,
    max_iterations: int | None = None,
    report_interval_seconds: float = 60.0,
) -> None:
    """Run Workflow A and Workflow B as persistent, fully independent lanes.

    Unlike :func:`run_parallel_baton_cycle` — one bounded cycle that joins BOTH
    lanes before returning — each lane here runs its own ``research -> build ->
    refill`` loop with NO shared per-unit barrier. A lane that fails fast retries
    its own next unit immediately instead of waiting for the other lane to finish
    its long run. Reporting (export + shortlist) runs on its own cadence in the
    parent while both lanes keep working, and again once at the end.

    ``max_iterations`` bounds the units *per lane* (``None`` = until termination).
    """
    os.environ["TELEMETRY_DB"] = db
    import parallel
    from runtime_status import finish_workflow, set_runtime_stage
    from store import termination_requested

    requested_workflows = parallel.workflow_pool_size()
    if requested_workflows != 2:
        raise RuntimeError(
            "Builder 1-4 baton mode requires WORKFLOW_POOL_SIZE=2 so both "
            "Workflow A and Workflow B run; refusing a silent one-lane run."
        )
    if max_strategies != STRATEGIES_PER_WORKFLOW:
        print(
            f"[cache] codegen uses {STRATEGIES_PER_WORKFLOW} strategies per workflow "
            f"({RESEARCH_BATCH_SIZE} total across both lanes); "
            f"ignoring --max-docs {max_strategies}",
            flush=True,
        )
    set_runtime_stage(
        "cache_research",
        detail=f"researching {STRATEGIES_PER_WORKFLOW} unique article strategies per workflow",
    )
    # Same proactive source widening as the per-cycle path (best-effort).
    if (
        use_gemini
        and sources is None
        and not article_search.frontier_enabled()
        and not web_search.tavily_only()
    ):
        try:
            import source_discovery

            added = source_discovery.top_up_discovered_sources(model=model, workflow_id="A")
            if added:
                print(f"[discovery] pool topped up with {len(added)} new source(s)", flush=True)
        except Exception as exc:  # noqa: BLE001 - discovery must never abort a cycle
            print(f"[discovery] proactive top-up skipped: {exc!r}", flush=True)

    if workflow_b_delay_seconds is None:
        workflow_b_delay_seconds = float(os.environ.get("WORKFLOW_B_START_DELAY_SECONDS", "0"))

    common = {
        "db": db,
        "sources": sources,
        "symbols": symbols,
        "period": period,
        "interval": interval,
        "start": start,
        "end": end,
        "max_trials": max_trials,
        "assets_per_strategy": assets_per_strategy,
        "max_pages_per_source": max_pages_per_source,
        "max_sources_per_cycle": max_sources_per_cycle,
        "max_strategies": STRATEGIES_PER_WORKFLOW,
        "offline": offline,
        "use_gemini": use_gemini,
        "model": model,
        "export": None,
        "cleanup_after_strategy": False,
    }
    jobs = [
        {
            **common,
            "workflow_id": workflow_id,
            "start_delay_seconds": 0.0 if workflow_id == "A" else workflow_b_delay_seconds,
            "max_iterations": max_iterations,
        }
        for workflow_id in WORKFLOW_IDS
    ]
    print(
        f"[workflow] launching persistent independent Workflow {' and '.join(WORKFLOW_IDS)} "
        "lanes; each loops research->build->refill on its own cadence (no shared barrier)",
        flush=True,
    )
    set_runtime_stage(
        "workflows",
        detail="Workflow " + " and ".join(WORKFLOW_IDS) + " running independently",
    )

    report_interval = max(60.0, float(report_interval_seconds))
    with ProcessPoolExecutor(max_workers=len(WORKFLOW_IDS)) as executor:
        futures = {
            executor.submit(_lane_loop_worker, job): job["workflow_id"] for job in jobs
        }
        # Parent reporting loop — decoupled from lane cadence. Neither lane blocks
        # the other; the parent just publishes progress while both run and steps
        # aside the moment termination is requested (each lane polls the same flag
        # and drains itself).
        while not all(future.done() for future in futures):
            if termination_requested(db):
                break
            _report_shortlist(db, export)
            waited = 0.0
            while (
                waited < report_interval
                and not all(future.done() for future in futures)
                and not termination_requested(db)
            ):
                step = min(3.0, report_interval - waited)
                time.sleep(step)
                waited += step
        # Surface lane crashes; a clean lane exit returns its completed-unit count.
        for future in as_completed(futures):
            workflow_id = futures[future]
            try:
                future.result()
            except Exception as exc:  # noqa: BLE001
                print(
                    f"[workflow {workflow_id}] lane loop crashed; the other lane is "
                    f"unaffected: {exc!r}"
                )
                finish_workflow(workflow_id, status="failed", detail=repr(exc))

    set_runtime_stage("export", detail="recording SQLite and results.xlsx output")
    _report_shortlist(db, export, final=True)
