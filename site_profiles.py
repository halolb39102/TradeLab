"""Per-website reading profiles for the Research Agent.

Each research source structures strategy articles differently: Quantpedia
summarizes academic papers with the mechanics stated late in the post,
Build Alpha lists bar-indexed rules like ``High[4] <= Close[6]``, Allocate
Smartly puts the exact mechanics in a "Strategy rules tested" bullet list,
and so on. A generic head-of-article excerpt therefore often hands Gemini
the intro and cuts off the rules.

This module keeps the fix deterministic and cheap (no extra LLM calls):

- ``reading_hint(url)`` — a one-line, site-specific instruction injected into
  the research prompt telling the model how that site describes strategies.
- ``focused_excerpt(text, budget, url)`` — builds the excerpt from the
  article lead PLUS windows around the site's rule-section markers, so the
  mechanical entry/exit rules always reach the model within the same budget.
- ``is_rejected_article_url(url)`` — site-specific URL shapes that are never
  strategy articles (podcasts/interviews, ETF fact sheets, market reports),
  rejected before they can waste a scan slot or a Gemini call.
- ``include_tables(url)`` — whether table text should be kept at extraction
  time (rules and parameters frequently live in tables).
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from urllib.parse import urlparse

# Rule-section markers that generalize across quant blogs. Site profiles add
# to these; they never replace them.
_GENERIC_RULE_PATTERNS = [
    re.compile(p, re.I)
    for p in (
        r"trading rules?",
        r"strategy rules",
        r"\bthe rules\b",
        r"entry (?:rule|signal|criteri|condition)",
        r"exit (?:rule|signal|criteri|condition)",
        r"buy (?:when|if|signal|rule)",
        r"sell (?:when|if|signal|rule)",
        r"go (?:long|short) (?:when|if)",
        r"stop[- ]loss",
        r"profit target",
        r"position siz",
        r"rebalanc",
        r"we (?:buy|sell|enter|exit)",
        r"backtest (?:rules|setup|results?)",
    )
]


@dataclass(frozen=True)
class SiteProfile:
    """How one research website structures its strategy articles."""

    hint: str = ""
    extra_rule_patterns: tuple[str, ...] = ()
    reject_url_patterns: tuple[str, ...] = ()
    include_tables: bool = True

    def rule_patterns(self) -> list[re.Pattern[str]]:
        return _GENERIC_RULE_PATTERNS + [
            re.compile(p, re.I) for p in self.extra_rule_patterns
        ]

    def rejects(self, path: str) -> bool:
        return any(re.search(p, path, re.I) for p in self.reject_url_patterns)


DEFAULT_PROFILE = SiteProfile()

# Keyed by registrable domain suffix (matched against the URL host, so
# "quantpedia.com" also covers "www.quantpedia.com"). Hints are written for
# the research model: one line on where the mechanics live and what to ignore.
PROFILES: dict[str, SiteProfile] = {
    "quantifiedstrategies.com": SiteProfile(
        hint=(
            "Articles state exact mechanical rules in a numbered 'Trading Rules' "
            "section mid-article with backtest stats in tables; extract those "
            "exact entry/exit rules — the intro is background only."
        ),
        extra_rule_patterns=(r"trading rules", r"strategy \(rules", r"backtest"),
    ),
    "quantpedia.com": SiteProfile(
        hint=(
            "Posts summarize academic papers; the mechanical description usually "
            "appears late under a 'simple trading strategy' or strategy paragraph "
            "stating market, ranking/threshold rule, and rebalance frequency. "
            "Ignore Quantpedia product/subscription mentions."
        ),
        extra_rule_patterns=(r"simple trading strategy", r"investment universe"),
        reject_url_patterns=(
            r"conference", r"quantpedia-pro", r"quantpedia-in-", r"newsletter",
            r"youtube-channel", r"-award",
        ),
    ),
    "alphaarchitect.com": SiteProfile(
        hint=(
            "Academic factor-research summaries; only ranking/rebalance rules "
            "explicitly stated in the post are real mechanics. Interviews and "
            "podcast recaps contain no strategy."
        ),
        reject_url_patterns=(
            r"podcast", r"conversation", r"interview", r"webinar", r"announc",
        ),
    ),
    "allocatesmartly.com": SiteProfile(
        hint=(
            "Tactical asset allocation tests: the exact mechanics are the bullet "
            "list under 'Strategy rules tested', usually monthly-rebalanced "
            "asset-class ETFs; the performance discussion is not the rules."
        ),
        extra_rule_patterns=(r"strategy rules tested", r"at the close on"),
    ),
    "buildalpha.com": SiteProfile(
        hint=(
            "'Free Friday' posts list rules like 'High[4] <= Close[6]' where [n] "
            "means n bars ago, with ATR-multiple profit targets and stops as "
            "exits; translate those bar-indexed conditions literally."
        ),
        extra_rule_patterns=(r"\[\d\]\s*(?:>|<|>=|<=)", r"rules? to determine"),
        reject_url_patterns=(r"software", r"features", r"vs-", r"review"),
    ),
    "financial-hacker.com": SiteProfile(
        hint=(
            "Strategies appear as Zorro/C code fragments with surrounding prose; "
            "extract the logic (indicators, periods, thresholds) from the prose "
            "and comments, not the code syntax."
        ),
    ),
    "epchan.blogspot.com": SiteProfile(
        hint=(
            "Prose descriptions of mean-reversion/stat-arb ideas, often on "
            "leveraged ETFs or futures; parameters appear inline in sentences."
        ),
    ),
    "quantstart.com": SiteProfile(
        hint=(
            "Educational articles; the tradable rules and parameters appear "
            "mid-article near the Python snippets."
        ),
    ),
    "robotwealth.com": SiteProfile(
        hint=(
            "Prose plus R/Python research notes; the edge and entry/exit logic "
            "are described mid-article, often without a formal rules section."
        ),
    ),
    "priceactionlab.com": SiteProfile(
        hint=(
            "Mostly market commentary; extract a strategy only when a specific "
            "pattern with entry, exit, and stop is stated. Do not turn market "
            "opinions into rules."
        ),
        reject_url_patterns=(
            r"market-report", r"weekly-market", r"market-analysis", r"premium-",
            r"dlpal-", r"book-",
        ),
    ),
    "pyquantnews.com": SiteProfile(
        hint=(
            "Python tutorial newsletters; the strategy logic is embedded in the "
            "code-walkthrough steps rather than a rules section."
        ),
    ),
    "qoppac.blogspot.com": SiteProfile(
        hint=(
            "Systematic futures posts (Rob Carver); rules are stated as EWMA/"
            "breakout forecasts and volatility-scaled position sizing in prose."
        ),
    ),
    "quant-investing.com": SiteProfile(
        hint=(
            "Stock-screener articles; the mechanics are ranking rules such as "
            "'buy the top decile by factor, hold N months' — extract the factor, "
            "the cutoff, and the holding period."
        ),
    ),
    "turtletrader.com": SiteProfile(
        hint=(
            "Trend-following lore and interviews; almost never mechanical. "
            "Extract only explicitly stated breakout/exit rules, never the "
            "philosophy."
        ),
    ),
    "quantivity.wordpress.com": SiteProfile(
        hint=(
            "Theory-heavy essays; usually no tradable rules. Extract only when "
            "explicit signals with thresholds are stated."
        ),
    ),
    "logical-invest.com": SiteProfile(
        hint=(
            "Strategy pages state allocation rules and rebalance frequency; "
            "instrument fact-sheet pages contain no strategy."
        ),
        reject_url_patterns=(r"/app/",),
    ),
    "alpaca.markets": SiteProfile(
        hint=(
            "Platform tutorials with explicit rules and code; extract the "
            "strategy logic, not the API usage."
        ),
    ),
    "quantconnect.com": SiteProfile(
        hint=(
            "Strategy-library docs with explicit rules and code; the rules are "
            "stated stepwise near the top of each entry."
        ),
    ),
    "quantinsti.com": SiteProfile(
        hint=(
            "Tutorials; the tradable rules and parameters appear mid-article "
            "near the code blocks."
        ),
    ),
    "turingtrader.com": SiteProfile(
        hint=(
            "Strategy posts state the rules and rebalancing schedule explicitly; "
            "extract them from the rules paragraph, not the performance review."
        ),
        # Monthly newsletters are portfolio-performance recaps, not strategy
        # write-ups; they passed the content gate on backtest vocabulary alone.
        reject_url_patterns=(r"newsletter",),
    ),
    "mebfaber.com": SiteProfile(
        hint=(
            "Research summaries; rules like the 10-month SMA timing model are "
            "stated concisely in prose."
        ),
    ),
    "arxiv.org": SiteProfile(
        hint=(
            "Use a stated empirical rule when available. Pure financial or transferable "
            "time-series theory may instead motivate a falsifiable strategy hypothesis; "
            "map it conservatively and label every derived mechanic as inferred."
        ),
    ),
    "ssrn.com": SiteProfile(
        hint=(
            "Working-paper landing pages expose title, abstract, keywords, JEL codes, "
            "and sometimes empirical results. Prefer stated testable rules; financially "
            "relevant theory may motivate a clearly inferred hypothesis. Affiliation and "
            "download statistics are not strategy evidence."
        ),
        extra_rule_patterns=(r"portfolio formation", r"trading signal", r"out-of-sample"),
    ),
    "repec.org": SiteProfile(
        hint=(
            "Economics working-paper records often provide only an abstract. Keep "
            "empirical predictors and financially applicable econometric/time-series "
            "theory; label any derived trading rule as inferred and reject general economics."
        ),
        extra_rule_patterns=(r"forecast", r"predictor", r"empirical results"),
    ),
    "man.com": SiteProfile(
        hint=(
            "Institutional research spans market commentary and systematic research. "
            "Use only articles that state a replicable trend, carry, factor, allocation, "
            "execution, or risk rule with evidence; ignore product and outlook pages."
        ),
        reject_url_patterns=(r"/products?", r"/funds?", r"market-outlook"),
    ),
    "aqr.com": SiteProfile(
        hint=(
            "Research commonly describes factor definitions and portfolio sorts. "
            "Extract the stated ranking signal, long/short or long-only construction, "
            "rebalance horizon, and costs; ignore fund marketing and performance pages."
        ),
        extra_rule_patterns=(r"portfolio sort", r"factor definition", r"long.short"),
        reject_url_patterns=(r"/funds?", r"/strategies/", r"/products?/"),
    ),
    "robeco.com": SiteProfile(
        hint=(
            "Quant research includes factor, low-volatility, fixed-income, and machine-"
            "learning studies. Extract only source-defined signals and portfolio rules "
            "with empirical support; exclude product, sustainability, and outlook prose."
        ),
        extra_rule_patterns=(r"factor investing", r"portfolio construction", r"out-of-sample"),
        reject_url_patterns=(r"/products?", r"/funds?", r"/sustainability"),
    ),
    "etftrends.com": SiteProfile(
        hint=(
            "ETF news coverage; rarely mechanical. Extract only when the article "
            "itself states entry/exit mechanics."
        ),
    ),
}


def profile_for(url: str) -> SiteProfile:
    """Return the site profile for ``url``'s host (suffix match), or defaults."""
    host = (urlparse(url or "").hostname or "").lower()
    for domain, profile in PROFILES.items():
        if host == domain or host.endswith("." + domain):
            return profile
    return DEFAULT_PROFILE


def reading_hint(url: str) -> str:
    return profile_for(url).hint


def include_tables(url: str) -> bool:
    return profile_for(url).include_tables


def is_rejected_article_url(url: str) -> bool:
    """True when a site profile marks this URL shape as never-a-strategy."""
    try:
        parsed = urlparse(url or "")
    except Exception:  # noqa: BLE001 - malformed URL is simply not rejected here
        return False
    return profile_for(url).rejects(parsed.path.lower())


def focused_excerpt(text: str, budget: int, url: str = "") -> str:
    """Fit ``text`` into ``budget`` chars without losing the rule sections.

    Head-only truncation loses mechanics that quant blogs state mid- or
    late-article. Instead: keep the article lead (title context, market,
    setup), then append windows around the earliest rule-section markers found
    beyond the lead, in document order, separated by ``[…]``. With no markers
    past the lead this degrades to plain head truncation, so behaviour for
    short or rule-less documents is unchanged.
    """
    text = text or ""
    if len(text) <= budget:
        return text
    head = int(budget * 0.4)
    anchors = sorted(
        {
            m.start()
            for pattern in profile_for(url).rule_patterns()
            for m in pattern.finditer(text)
            if m.start() >= head
        }
    )
    if not anchors:
        return text[:budget]
    remaining = budget - head
    taken = anchors[:3]
    window = max(600, remaining // len(taken))
    spans: list[list[int]] = []
    for anchor in taken:
        start = max(head, anchor - 120)
        end = min(len(text), start + window)
        if spans and start <= spans[-1][1]:
            spans[-1][1] = max(spans[-1][1], end)
        else:
            spans.append([start, end])
    parts = [text[:head]]
    used = head
    for start, end in spans:
        if used >= budget:
            break
        chunk = text[start : min(end, start + (budget - used))]
        parts.append(chunk)
        used += len(chunk)
    return " […] ".join(parts)
