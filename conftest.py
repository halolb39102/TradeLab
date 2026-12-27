"""Put the repo root on sys.path so `import data`, `import sandbox`, ... resolve."""
import os
import sys
import tempfile

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


@pytest.fixture(autouse=True)
def _isolate_sandbox_cmd(monkeypatch):
    """Neutralize the operator's SANDBOX_CMD for every test.

    `import llm` calls `load_dotenv()` at module load, so importing any module
    that pulls in `llm` leaks the real `.env` `SANDBOX_CMD` (e.g. `docker`) into
    `os.environ` for the rest of the pytest session. The in-process sandbox
    tests then route through a container whose macOS temp-dir bind mount is
    empty, so they fail -- but only when run in a batch after that import, which
    is exactly the confusing "passes alone, fails in the suite" symptom.

    Tests that specifically exercise a hard-isolation profile set SANDBOX_CMD
    themselves via monkeypatch, so clearing it here by default is safe.

    Also disable the cross-run lessons digest by default so prompt-building tests
    stay hermetic instead of reading the operator's live results.db; the lessons
    module has its own dedicated test that opts back in against a temp DB.

    Also default the search-first article frontier (article_search.py) off.
    Its producers make real HTTP calls (GitHub repo search) and Gemini calls
    (grounded search) when left on, so orchestrator tests that pass
    sources=None would otherwise try real network the moment they exercise
    _scan_new_source_docs/_fill_workflow_cache. tests/test_article_search.py
    opts back in per-test via monkeypatch.setenv.

    Also point TELEMETRY_DB at a throwaway path so llm._log_telemetry (invoked by
    the _attempt_model error/ladder tests) never writes junk rows into the
    operator's live results.db -- those rows would otherwise surface on the live
    telemetry dashboard as e.g. a bogus "strong-x" current model.
    """
    monkeypatch.delenv("SANDBOX_CMD", raising=False)
    monkeypatch.setenv("LESSONS_DISABLED", "1")
    monkeypatch.setenv("SEARCH_FRONTIER", "0")
    # Keyless web discovery (web_discovery.py) reaches real search engines and
    # feeds, so it is off for tests exactly like the frontier above;
    # tests/test_web_discovery.py opts back in with injected sessions. Pacing is
    # zeroed and the learned prefilter model is pointed at a throwaway path so a
    # test run never sleeps between provider calls nor mutates the operator's
    # research_corpus/prefilter_model.json.
    monkeypatch.setenv("WEB_DISCOVERY", "0")
    monkeypatch.setenv("WEB_SEARCH_MIN_INTERVAL", "0")
    # A starved lane backs off before its next research attempt; lane-loop
    # tests drive many instant units and must never actually sleep. Tests of
    # the backoff itself set it explicitly.
    monkeypatch.setenv("LANE_IDLE_BACKOFF_SECONDS", "0")
    # Production runs Tavily as the only active web search method. The legacy
    # backends are kept (inactive) and their tests keep exercising them, so the
    # suite defaults TAVILY_ONLY off; tests/test_tavily.py opts back in. The key
    # is stripped so no test can ever spend a billed Tavily credit.
    monkeypatch.setenv("TAVILY_ONLY", "0")
    monkeypatch.delenv("TAVILY_API_KEY", raising=False)
    # Sitemap harvesting fetches sitemap XML through source_scanner's own
    # requests session, which no test can inject, so it is off by default too;
    # its tests opt back in and pass a fake harvester.
    monkeypatch.setenv("SITEMAP_DISCOVERY", "0")
    # The background frontier top-up outlives the call that starts it, so it
    # always searches with the real requests session and cannot honour a test's
    # injected one. Off by default; its own tests opt back in with a fake
    # produce_web.
    monkeypatch.setenv("FRONTIER_BACKGROUND_SUPPLY", "0")
    monkeypatch.setenv(
        "PREFILTER_MODEL_PATH",
        os.path.join(tempfile.gettempdir(), "tradingbot_test_prefilter_model.json"),
    )
    # The arXiv subject-class check in source_scanner queries export.arxiv.org,
    # so leaving it on would make every article-gate test network-bound (and
    # arXiv paces clients at ~3s/request). Tests that exercise the check opt back
    # in and prime _ARXIV_CATEGORY_CACHE instead of making a real call.
    monkeypatch.setenv("ARXIV_CATEGORY_CHECK", "0")
    monkeypatch.setenv(
        "TELEMETRY_DB",
        os.path.join(tempfile.gettempdir(), "tradingbot_test_telemetry.db"),
    )


@pytest.fixture(autouse=True)
def _drain_background_frontier_supply():
    """Never let one test's background frontier top-up run into the next.

    ``article_search.start_background_supply`` keeps a module-global thread and
    refuses to start a second one while the first is alive, so a leaked thread
    silently turns the next test's supply into a no-op -- and it would still be
    writing to a tmp_path DB that pytest is about to delete.
    """
    yield
    import article_search

    thread = article_search._supply_thread
    if thread is not None:
        thread.join(timeout=30)
    article_search._supply_thread = None
