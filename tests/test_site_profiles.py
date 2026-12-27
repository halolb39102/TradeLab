"""Per-website reading profiles: hints, focused excerpts, and URL rejects."""
import site_profiles
import source_scanner
import research_agent
from research_agent import _batch_source_prompt, _source_prompt
from site_profiles import (
    focused_excerpt,
    include_tables,
    is_rejected_article_url,
    profile_for,
    reading_hint,
)


def test_profile_lookup_matches_host_suffix():
    assert profile_for("https://www.quantpedia.com/some-post/").hint
    assert profile_for("https://quantpedia.com/some-post/").hint
    assert profile_for("https://blog.quantinsti.com/post/").hint
    assert profile_for("https://unknown-quant-site.example.com/post/") is site_profiles.DEFAULT_PROFILE


def test_reading_hint_empty_for_unknown_site():
    assert reading_hint("https://unknown-quant-site.example.com/post/") == ""
    assert "Trading Rules" in reading_hint("https://www.quantifiedstrategies.com/rsi-strategy/")


def test_academic_and_institutional_profiles_require_source_defined_rules():
    assert "inferred" in reading_hint("https://arxiv.org/abs/2601.12345")
    assert "inferred hypothesis" in reading_hint(
        "https://papers.ssrn.com/sol3/papers.cfm?abstract_id=123"
    )
    assert "portfolio sorts" in reading_hint("https://www.aqr.com/Insights/Research/example")


def test_research_prompt_allows_theory_but_requires_inference_labels():
    prompt = _source_prompt("stochastic control", {
        "title": "Optimal stopping in financial markets",
        "url": "https://arxiv.org/abs/2601.12345",
        "text": "We derive a stochastic optimal stopping model for asset prices. " * 20,
    })
    assert "Pure theory is also allowed" in research_agent.SYSTEM_PROMPT
    assert "asset_scope=`any`" in prompt
    assert "trading hypothesis is derived" not in prompt  # batch-only wording
    assert "summarize the theoretical mechanism" in prompt


def test_include_tables_default_true():
    assert include_tables("https://www.quantifiedstrategies.com/rsi-strategy/")
    assert include_tables("https://unknown-quant-site.example.com/post/")


def test_rejected_urls_per_site():
    assert is_rejected_article_url(
        "https://alphaarchitect.com/women-finance-know-stuff-conversation-lauren-simmons/"
    )
    assert is_rejected_article_url("https://alphaarchitect.com/some-podcast-recap/")
    assert is_rejected_article_url("https://logical-invest.com/app/etf/acwv/ishares-min-vol/")
    assert is_rejected_article_url(
        "https://www.priceactionlab.com/Blog/2026/04/weekly-market-report-the-buffett-put/"
    )
    assert not is_rejected_article_url(
        "https://quantpedia.com/avoid-equity-bear-markets-with-a-market-timing-strategy/"
    )
    assert not is_rejected_article_url("https://unknown-quant-site.example.com/post/")


def test_scanner_specific_article_url_applies_site_rejects():
    assert not source_scanner._specific_article_url(
        "https://logical-invest.com/app/etf/acwv/ishares-min-vol-global-etf"
    )
    assert not source_scanner._specific_article_url(
        "https://alphaarchitect.com/a-conversation-about-momentum-strategy-research/"
    )


def test_focused_excerpt_short_text_unchanged():
    assert focused_excerpt("short strategy text", 4500) == "short strategy text"


def test_focused_excerpt_plain_truncation_without_late_rules():
    text = "intro " * 2000  # no rule markers anywhere
    out = focused_excerpt(text, 1000)
    assert out == text[:1000]


def test_focused_excerpt_reaches_late_rule_section():
    filler = "This paragraph discusses market background and history. " * 300
    rules = (
        "Trading Rules: buy when the 5-day RSI closes below 20 and price is "
        "above the 200-day SMA; exit when RSI closes above 60 or the 2 ATR "
        "stop loss is hit."
    )
    text = filler + rules + " Further performance commentary follows. " * 50
    assert len(filler) > 9000  # rules start far beyond any head truncation
    out = focused_excerpt(text, 4500, url="https://www.quantifiedstrategies.com/rsi/")
    assert "Trading Rules: buy when the 5-day RSI" in out
    assert "stop loss" in out
    assert len(out) <= 4500 + 200  # small slack for the […] separators
    assert out.startswith(filler[:100])  # lead is preserved for context


def test_focused_excerpt_merges_adjacent_rule_windows():
    filler = "background prose. " * 600
    text = filler + "Entry rule: buy the breakout. Exit rule: sell the close. " + filler
    out = focused_excerpt(text, 3000)
    assert "Entry rule: buy the breakout" in out
    assert out.count("Entry rule") == 1


def test_batch_prompt_carries_hint_and_late_rules():
    filler = "Long unrelated introduction about markets. " * 300
    doc = {
        "title": "Percentile Channels",
        "url": "https://allocatesmartly.com/david-varadis-percentile-channels/",
        "text": filler + "Strategy rules tested: at the close on the last trading "
        "day of the month, buy assets above their 75th percentile channel.",
    }
    prompt = _batch_source_prompt([doc], count=1)
    assert "Reading guide for this site:" in prompt
    assert "Strategy rules tested" in prompt


def test_single_source_prompt_carries_hint_and_late_rules():
    filler = "Long unrelated introduction about markets. " * 500
    doc = {
        "title": "Timing",
        "url": "https://quantpedia.com/avoid-equity-bear-markets/",
        "text": filler + "The simple trading strategy invests in SPY when the "
        "10-month moving average is rising and moves to cash otherwise.",
    }
    prompt = _source_prompt("theme", doc)
    assert "Reading guide for this site:" in prompt
    assert "simple trading strategy invests in SPY" in prompt
