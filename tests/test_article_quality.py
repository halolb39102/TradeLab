"""Quality scoring: canonicalization, the pre-fetch gate, the content gate,
the learned model and near-duplicate detection.

The content-gate tests are the vlog/low-quality filter's specification: each one
is a page shape the old keyword gate admitted and that must not reach a research
call.
"""
from __future__ import annotations

import pytest

import article_quality
import source_scanner


@pytest.fixture(autouse=True)
def _fresh_model(tmp_path):
    article_quality.reset_model(tmp_path / "prefilter_model.json")
    yield
    article_quality.reset_model(tmp_path / "prefilter_model.json")


@pytest.fixture(autouse=True)
def _no_dns(monkeypatch):
    """`is_safe_source_url` resolves the host (SSRF guard), which would make
    every scoring test network-bound; example.com subdomains do not resolve.
    Keep its non-DNS semantics, drop the lookup."""
    monkeypatch.setattr(
        source_scanner, "is_safe_source_url",
        lambda url: str(url).startswith(("http://", "https://")),
    )


# --- 1. canonicalization ---------------------------------------------------------

def test_canonical_url_strips_tracking_and_amp_but_keeps_real_query():
    assert article_quality.canonical_url(
        "https://Blog.example.com/momentum-rules/amp/?utm_source=x&fbclid=y&page=2#top"
    ) == "https://blog.example.com/momentum-rules?page=2"


def test_canonical_url_rewrites_arxiv_pdfs_to_the_readable_abstract_page():
    assert article_quality.canonical_url("https://arxiv.org/pdf/2109.10662.pdf") == (
        "https://arxiv.org/abs/2109.10662"
    )


# --- 2. pre-fetch gate -----------------------------------------------------------

GOOD_CANDIDATE = (
    "https://blog.example.com/a-mean-reversion-strategy-with-rules",
    "A mean reversion strategy with entry and exit rules",
    "Backtest results 2005-2024: Sharpe 1.2, max drawdown 14%, RSI(2) entry below 10.",
)


def test_prefilter_accepts_a_specific_on_topic_candidate():
    verdict = article_quality.prefilter(*GOOD_CANDIDATE)

    assert verdict.ok
    assert verdict.score >= article_quality.prefilter_threshold()


@pytest.mark.parametrize(
    "url, title, reason",
    [
        ("https://www.youtube.com/watch?v=abc", "Momentum strategy explained", "media host"),
        ("https://www.linkedin.com/posts/momentum-strategy", "Momentum rules", "junk host"),
        ("https://blog.example.com/", "Home", "not an article url"),
        ("https://blog.example.com/paper.pdf", "A momentum paper", "pdf"),
        ("https://blog.example.com/my-trading-vlog-episode-12",
         "Trading vlog episode 12: live trading", "vlog/course/webinar"),
        ("https://blog.example.com/join-my-momentum-masterclass",
         "Join my momentum masterclass", "vlog/course/webinar"),
        # Course/bootcamp URL shapes never even reach the vlog check: the
        # existing URL gate already rejects them.
        ("https://blog.example.com/momentum-course-bootcamp",
         "Momentum bootcamp", "not an article url"),
    ],
)
def test_prefilter_hard_rejects(url, title, reason):
    verdict = article_quality.prefilter(url, title, "trading strategy backtest")

    assert not verdict.ok
    assert verdict.reject == reason


def test_prefilter_rejects_muted_domains():
    reputation = {"bad.example.com": {"muted_until": "2999-01-01T00:00:00+00:00"}}

    verdict = article_quality.prefilter(
        "https://bad.example.com/a-momentum-strategy-writeup", "Momentum strategy",
        "entry exit backtest sharpe", reputation=reputation,
    )

    assert verdict.reject == "domain muted"


def test_prefilter_prefers_the_domain_that_has_actually_produced_strategies():
    proven = {"proven.example.com": {
        "gate_pass": 12, "gate_reject": 2, "strategies": 6, "alpha_passes": 3,
        "avg_quality": 0.7,
    }}
    unproven = {"proven.example.com": {
        "gate_pass": 0, "gate_reject": 20, "strategies": 4, "alpha_passes": 0,
        "avg_quality": 0.0,
    }}
    url, title, snippet = (
        "https://proven.example.com/a-mean-reversion-strategy-with-rules",
        GOOD_CANDIDATE[1], GOOD_CANDIDATE[2],
    )

    good = article_quality.prefilter(url, title, snippet, reputation=proven)
    bad = article_quality.prefilter(url, title, snippet, reputation=unproven)

    assert good.score > bad.score


def test_prefilter_uses_provider_authority():
    plain = article_quality.prefilter(*GOOD_CANDIDATE, authority=0.0)
    cited = article_quality.prefilter(*GOOD_CANDIDATE, authority=1.0)

    assert cited.score > plain.score


def test_prefilter_does_not_starve_urls_that_arrive_without_any_text():
    """A link-graph URL has no title/snippet; absence of evidence must not read
    as evidence of absence or the frontier would never drain those rows."""
    verdict = article_quality.prefilter(
        "https://blog.example.com/a-quantitative-momentum-study", "", ""
    )

    assert verdict.ok
    assert verdict.score >= article_quality.prefilter_threshold()


# --- 3. content gate: the low-quality filter -------------------------------------

# A realistic write-up: states both sides of the trade, gives numeric
# parameters, reports measured results, and names its data. Deliberately NOT a
# repeated block -- verbatim repetition is itself a rejected shape (see the
# spun-content test), so a repeated fixture would test the wrong thing.
RULES_TEXT = (
    "This mean reversion strategy trades SPY on daily bars from 2005 to 2024. "
    "Entry: buy when the 2-period RSI closes below 10 while price holds above "
    "its 200-day moving average. Exit: sell when RSI closes above 65, with a "
    "protective stop loss at 2 ATR beneath the entry fill. Position sizing "
    "risks 1% of equity per trade, and open exposure is rebalanced weekly "
    "against realized volatility. Backtest results: Sharpe 1.24, CAGR 11.3%, "
    "maximum drawdown 14.2%, win rate 68%, profit factor 1.9, with the "
    "out-of-sample window beginning in 2019. Transaction costs of 5 basis "
    "points per side plus half the quoted bid-ask spread are charged on every "
    "fill, and the equity curve below is net of them. Sensitivity analysis "
    "varies the oscillator threshold between 5 and 15 and the trend filter "
    "between 100 and 250 sessions; profitability persists throughout, though "
    "shorter filters concentrate losses during the 2018 and 2020 corrections. "
    "Skipping trades whose signal fires within three sessions of an earnings "
    "announcement removes roughly a fifth of activity and improves expectancy. "
)
GOOD_ARTICLE_HTML = f"<html><body><article><p>{RULES_TEXT}</p><table><tr><td>1</td></tr></table></article></body></html>"


def test_content_report_accepts_a_real_rules_and_evidence_article():
    verdict = article_quality.content_report(
        "https://blog.example.com/mean-reversion-rules",
        html=GOOD_ARTICLE_HTML, text=RULES_TEXT, title="A mean reversion strategy",
    )

    assert verdict.ok
    assert verdict.score >= article_quality.content_threshold()


def test_content_report_rejects_a_video_page_with_a_thin_description():
    text = (
        "In this video I walk through my mean reversion trading strategy with "
        "entry and exit rules and a full backtest. Timestamps: 0:00 intro. "
        "Link in the description for the code. Subscribe to my channel for more."
    ) * 3
    html = '<iframe src="https://www.youtube.com/embed/abc"></iframe>' + text

    verdict = article_quality.content_report(
        "https://blog.example.com/mean-reversion-video", html=html, text=text,
        title="Mean reversion strategy walkthrough",
    )

    assert verdict.reject == "video-centric page"


def test_content_report_rejects_an_embed_with_almost_no_prose():
    text = ("A mean reversion strategy with entry and exit rules. " * 12)
    html = '<iframe src="https://player.vimeo.com/video/1"></iframe>' + text

    verdict = article_quality.content_report(
        "https://blog.example.com/watch", html=html, text=text, title="Strategy walkthrough",
    )

    assert verdict.reject == "video-centric page"


def test_content_report_tolerates_one_embed_inside_a_long_written_article():
    text = RULES_TEXT + " ".join(
        f"Robustness{n} shows variant{n} surviving regime{n} across sample{n} "
        f"with turnover{n} and slippage{n} accounted for."
        for n in range(40)
    )
    html = f'<article>{text}<iframe src="https://www.youtube.com/embed/x"></iframe></article>'

    verdict = article_quality.content_report(
        "https://blog.example.com/mean-reversion-rules", html=html, text=text,
        title="A mean reversion strategy",
    )

    assert verdict.ok


def test_content_report_rejects_paywall_stubs():
    text = RULES_TEXT[:900] + " Subscribe to continue reading this article."

    verdict = article_quality.content_report(
        "https://news.example.com/momentum", html=f"<p>{text}</p>", text=text, title="Momentum",
    )

    assert verdict.reject == "paywalled"


def test_content_report_rejects_affiliate_funnels():
    text = (
        RULES_TEXT[:1500]
        + " Our top pick is this broker. Open an account with our promo code and "
        "sign up today; use my link below."
    )
    html = "".join(
        f'<a href="https://broker.example.com/go/?ref=me{n}">best broker</a>' for n in range(8)
    ) + text

    verdict = article_quality.content_report(
        "https://blog.example.com/best-broker-momentum", html=html, text=text,
        title="Momentum strategy",
    )

    assert verdict.reject == "promotional/affiliate page"


def test_content_report_rejects_spun_repetitive_content():
    text = "momentum trading strategy entry exit backtest sharpe " * 120

    verdict = article_quality.content_report(
        "https://farm.example.com/momentum-trading-strategy", html=f"<p>{text}</p>",
        text=text, title="Momentum trading strategy",
    )

    assert verdict.reject == "repetitive/spun content"


def test_content_report_rejects_thin_pages():
    verdict = article_quality.content_report(
        "https://blog.example.com/short", html="<p>Momentum works.</p>",
        text="Momentum works.", title="Momentum",
    )

    assert verdict.reject == "too thin"


def test_content_report_credits_recognized_research_hosts():
    """Academic abstracts state rules in prose and score low on blog-shaped
    mechanics vocabulary; they have already cleared source_scanner's research
    gate by this point, so the host itself is a quality signal."""
    abstract = (
        "We document a cross-sectional momentum premium in equity index futures "
        "from 1990 to 2023. Sorting on twelve-month returns and holding for one "
        "month yields an annualized Sharpe ratio of 0.8 after transaction costs, "
        "and the premium survives out-of-sample in the 2010-2023 subsample. "
    ) * 3

    on_arxiv = article_quality.content_report(
        "https://arxiv.org/abs/2109.10662", html=f"<p>{abstract}</p>", text=abstract,
        title="Cross-sectional momentum in futures",
    )
    on_blog = article_quality.content_report(
        "https://blog.example.com/momentum", html=f"<p>{abstract}</p>", text=abstract,
        title="Cross-sectional momentum in futures",
    )

    assert on_arxiv.score > on_blog.score
    assert on_arxiv.ok


def test_content_report_penalises_hype_headlines_without_rejecting_them():
    """Seen live: "Opening Range Breakout Strategy up 400% This Year". The rules
    underneath may be real, so it stays admissible -- but it ranks below the
    same article with a sober title."""
    sober = article_quality.content_report(
        "https://blog.example.com/orb", html=GOOD_ARTICLE_HTML, text=RULES_TEXT,
        title="An opening range breakout strategy",
    )
    hyped = article_quality.content_report(
        "https://blog.example.com/orb", html=GOOD_ARTICLE_HTML, text=RULES_TEXT,
        title="Opening range breakout strategy up 400% this year",
    )

    assert hyped.ok
    assert hyped.score < sober.score


def test_content_report_ranks_a_specific_article_above_a_vague_one():
    vague = (
        "Momentum trading is a popular approach. Traders buy strength and sell "
        "weakness. Many people find it useful and it is widely discussed among "
        "market participants who follow trends over time in various markets. "
    ) * 6

    specific = article_quality.content_report(
        "https://blog.example.com/a", html=GOOD_ARTICLE_HTML, text=RULES_TEXT, title="Rules",
    )
    fuzzy = article_quality.content_report(
        "https://blog.example.com/b", html=f"<p>{vague}</p>", text=vague, title="Momentum",
    )

    assert specific.score > fuzzy.score


# --- 4. learned pre-fetch model --------------------------------------------------

def test_model_learns_to_separate_domains_that_waste_fetches(tmp_path):
    model = article_quality.reset_model(tmp_path / "m.json")
    for index in range(40):
        model.observe(
            f"https://good.example.com/strategy-{index}", "A backtested momentum rule",
            "entry exit sharpe", True,
        )
        model.observe(
            f"https://farm.example.com/best-{index}", "Best trading apps ranked",
            "download now", False,
        )

    assert model.ready()
    good = model.predict(
        "https://good.example.com/strategy-99", "A backtested momentum rule", "entry exit sharpe"
    )
    bad = model.predict(
        "https://farm.example.com/best-99", "Best trading apps ranked", "download now"
    )
    assert good > 0.6 > bad


def test_model_has_no_opinion_until_it_has_seen_both_classes(tmp_path):
    model = article_quality.reset_model(tmp_path / "m.json")
    model.observe("https://x.example.com/a", "t", "s", True)

    assert not model.ready()
    assert model.predict("https://x.example.com/a", "t", "s") == 0.5


def test_model_round_trips_through_disk(tmp_path):
    path = tmp_path / "m.json"
    model = article_quality.reset_model(path)
    for index in range(30):
        model.observe(f"https://good.example.com/s{index}", "momentum rules", "sharpe", True)
        model.observe(f"https://farm.example.com/b{index}", "best apps", "download", False)
    model.save()

    reloaded = article_quality.PrefilterModel(path)

    assert reloaded.ready()
    assert reloaded.predict(
        "https://good.example.com/s99", "momentum rules", "sharpe"
    ) == pytest.approx(
        model.predict("https://good.example.com/s99", "momentum rules", "sharpe")
    )


def test_model_survives_a_corrupt_file(tmp_path):
    path = tmp_path / "m.json"
    path.write_text("{not json")

    model = article_quality.PrefilterModel(path)

    assert not model.ready() and model.predict("https://x.example.com/a", "", "") == 0.5


# --- 5. near-duplicate memory ----------------------------------------------------

def test_simhash_matches_a_lightly_edited_republication():
    original = RULES_TEXT
    republished = RULES_TEXT.replace("This mean reversion strategy", "The mean-reversion system")

    known = [("https://original.example.com/a", article_quality.simhash(original))]

    assert article_quality.near_duplicate(article_quality.simhash(republished), known)


def test_simhash_does_not_match_unrelated_articles():
    other = (
        "Pairs trading selects two cointegrated stocks and trades the spread "
        "when the z-score exceeds two standard deviations. " * 8
    )
    known = [("https://original.example.com/a", article_quality.simhash(RULES_TEXT))]

    assert article_quality.near_duplicate(article_quality.simhash(other), known) == ""


def test_simhash_of_trivial_text_is_zero_and_never_matches():
    assert article_quality.simhash("too short") == 0
    assert article_quality.near_duplicate(0, [("x", 12345)]) == ""
