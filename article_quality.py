"""Keyless quality scoring for discovered article candidates.

Two gates, deliberately asymmetric in cost:

``prefilter(hit)``      PRE-fetch. URL shape + title + search snippet + domain
                        reputation + a learned token model. Costs nothing, so it
                        runs on every candidate and decides which ones deserve a
                        fetch at all. Cutting a bad fetch is the single biggest
                        performance lever in the pipeline.
``content_report(...)`` POST-fetch. The full page: video/paywall/affiliate
                        detection, rule specificity, empirical evidence, code,
                        boilerplate ratio, keyword stuffing, near-duplicate
                        memory. Produces a 0..1 score plus hard reject reasons.

Both are pure functions of their inputs (plus an optional DB for reputation and
duplicate memory) and never raise: a scorer that crashes must not be able to
stall discovery.

This module deliberately does NOT replace ``source_scanner._looks_like_strategy_article``
-- that gate stays the contract for "is this a strategy article at all". This one
answers the harder question the old pipeline never asked: *how good is it, and is
it worth spending a summarizer call on?*
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import tempfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

import source_scanner

# --------------------------------------------------------------------------- #
# URL canonicalization                                                         #
# --------------------------------------------------------------------------- #
# Tracking parameters carry no content, but they do split one article into many
# frontier rows -- the same post arriving from three providers with three
# campaign tags would be fetched three times and summarized three times.
_TRACKING_PARAMS = re.compile(
    r"^(utm_|ic[id]$|gclid$|fbclid$|mc_[ce]id$|ref$|referrer$|source$|amp$|"
    r"__s$|_hs\w*$|igshid$|spm$|yclid$|msclkid$|campaign|share)",
    re.I,
)
_AMP_SUFFIX = re.compile(r"/amp/?$|\.amp$|/amp\.html$", re.I)


def canonical_url(url: str) -> str:
    """Strip tracking noise, AMP wrappers and default ports; keep everything
    that can change what the page renders (real query parameters, path)."""
    raw = str(url or "").strip()
    if not raw:
        return ""
    try:
        parsed = urlparse(raw)
    except Exception:  # noqa: BLE001 - unparseable input is returned as-is
        return raw
    if parsed.scheme not in {"http", "https"}:
        return raw
    host = (parsed.netloc or "").lower()
    if host.endswith(":80") or host.endswith(":443"):
        host = host.rsplit(":", 1)[0]
    path = _AMP_SUFFIX.sub("", parsed.path or "")
    query = urlencode([
        (key, value) for key, value in parse_qsl(parsed.query, keep_blank_values=False)
        if not _TRACKING_PARAMS.match(key)
    ])
    # arXiv PDFs cannot be text-extracted by the HTML parser; the abstract page
    # carries the same metadata and IS parseable, so rewrite rather than reject.
    if host.endswith("arxiv.org") and "/pdf/" in path:
        path = path.replace("/pdf/", "/abs/", 1)
        path = re.sub(r"\.pdf$", "", path)
    return urlunparse((parsed.scheme, host, path, "", query, ""))


def domain_of(url: str) -> str:
    try:
        host = (urlparse(str(url or "")).hostname or "").lower()
    except Exception:  # noqa: BLE001
        return ""
    return host[4:] if host.startswith("www.") else host


# --------------------------------------------------------------------------- #
# Vocabulary                                                                   #
# --------------------------------------------------------------------------- #
# Hosts that serve video/audio, not readable strategy prose. source_scanner's
# junk list already covers the social platforms; these are the media-first ones
# the scraper now meets because open web search reaches further than a fixed
# site list did.
_MEDIA_HOSTS = (
    "youtube.com", "youtu.be", "vimeo.com", "rumble.com", "dailymotion.com",
    "twitch.tv", "tiktok.com", "spotify.com", "soundcloud.com", "podbean.com",
    "buzzsprout.com", "anchor.fm", "libsyn.com", "megaphone.fm", "apple.co",
    "podcasts.apple.com", "music.apple.com", "bitchute.com", "odysee.com",
)
# Title/URL shapes that mark a video, stream, podcast or webinar even when they
# live on an ordinary blog domain.
_VLOG_MARKERS = re.compile(
    r"\b(vlog|v?log\s*#\d|episode\s*\d|ep\.?\s*\d+\b|podcast|webinar|livestream|"
    r"live\s+stream|live\s+trading|watch\s+me|my\s+trading\s+journey|"
    r"youtube|screen\s*recording|masterclass|bootcamp|course|workshop|"
    r"trading\s+room|copy\s+my|signals?\s+service|telegram\s+group|discord\s+group)\b",
    re.I,
)
# In-body phrasing of a video page or a lightly-edited transcript.
_VIDEO_BODY_PHRASES = (
    "in this video", "watch the video", "video above", "video below",
    "link in the description", "link in description", "subscribe to my channel",
    "subscribe to our channel", "hit the like button", "smash that like",
    "timestamps:", "0:00", "welcome back to the channel", "in today's video",
    "full video", "watch now", "join my discord", "join our telegram",
)
_PAYWALL_PHRASES = (
    "subscribe to continue reading", "this content is for members",
    "members only", "sign in to read", "start your free trial to read",
    "to continue reading this article", "you've reached your article limit",
    "become a member to read", "unlock this article", "log in to continue",
    "create a free account to read",
)
_PROMO_PHRASES = (
    "risk-free trial", "sign up today", "open an account", "best broker",
    "our top pick", "affiliate", "sponsored by", "use my link", "promo code",
    "discount code", "limited seats", "book a call", "enroll now",
    "download our ebook", "join the waitlist", "no financial advice, but",
)
# Headline return claims ("up 400% this year", "$50k in 3 months"). Not a
# reject -- a serious write-up sometimes quotes a big number -- but a reliable
# marker of hype-first content, so it costs rank.
_HYPE_TITLE = re.compile(
    r"\b(?:up|gained?|made|returns?\s+of)\s+\d{2,}%|\b\d{3,}%|\$\s?\d+[km]\b|"
    r"\b(?:secret|holy grail|never lose|guaranteed|insane|crazy)\b",
    re.I,
)
_AFFILIATE_HREF = re.compile(
    r"(/go/|/out/|/recommends/|[?&](?:ref|aff|affiliate|partner|tag)=|"
    r"amzn\.to|shareasale|clickbank|impactradius|awin1\.com|bit\.ly)",
    re.I,
)
# Positive vocabulary. Split by what each term proves: naming a family says the
# article is on-topic; a rule term says it states mechanics; an evidence term
# says it was measured.
_FAMILY_TERMS = (
    "mean reversion", "momentum", "trend following", "trend-following", "breakout",
    "pairs trading", "statistical arbitrage", "carry", "volatility premium",
    "seasonality", "overnight", "opening range", "gap", "factor", "value",
    "cross-sectional", "time-series momentum", "risk parity", "rotation",
)
_RULE_TERMS = (
    "entry", "exit", "buy when", "sell when", "go long", "go short",
    "stop loss", "stop-loss", "take profit", "position siz", "rebalance",
    "signal is", "rule", "threshold", "lookback", "holding period", "trigger",
)
_EVIDENCE_TERMS = (
    "sharpe", "sortino", "cagr", "annualized return", "max drawdown",
    "maximum drawdown", "profit factor", "win rate", "equity curve",
    "out-of-sample", "walk-forward", "backtest", "t-statistic", "t-stat",
    "hit rate", "expectancy", "monte carlo", "transaction cost", "slippage",
)
_DATA_SPECIFICITY = re.compile(
    r"\b(19|20)\d{2}\s*(?:-|–|to|through)\s*(?:19|20)?\d{2}\b|"
    r"\b(?:daily|weekly|monthly|intraday|hourly|minute)\s+(?:bars?|data|returns?)\b|"
    r"\b(?:spy|qqq|s&p\s*500|nasdaq|russell|es futures|btc|eth|eurusd)\b",
    re.I,
)
_CODE_MARKERS = re.compile(
    r"(<pre[\s>]|<code[\s>]|```|import pandas|import numpy|def \w+\(|"
    r"df\[|\.rolling\(|talib|backtrader|vectorbt|zipline|pine\s*script|"
    r"study\(|strategy\()",
    re.I,
)
_NUMERIC_RULE = re.compile(
    r"\b\d{1,3}\s*[-–]?\s*(?:day|week|month|bar|period|minute|hour)s?\b|"
    r"\b(?:rsi|sma|ema|atr|macd|adx|cci|z-?score|lookback|donchian|bollinger)\W{0,3}\d|"
    r"\b\d+(?:\.\d+)?\s*%",
    re.I,
)
_RESEARCH_HOSTS = (
    "arxiv.org", "ssrn.com", "repec.org", "nber.org", "bis.org", "ecb.europa.eu",
    "federalreserve.gov", "newyorkfed.org", "imf.org", "cfainstitute.org",
    "papers.ssrn.com", "jstor.org", "sciencedirect.com", "tandfonline.com",
    "aeaweb.org", "econstor.eu", "bankofengland.co.uk",
)


def _count(material: str, terms: Iterable[str]) -> int:
    return sum(1 for term in terms if term in material)


def _is_media_host(url: str) -> bool:
    host = domain_of(url)
    return any(host == media or host.endswith("." + media) for media in _MEDIA_HOSTS)


# --------------------------------------------------------------------------- #
# Learned pre-fetch model (online naive Bayes over cheap tokens)               #
# --------------------------------------------------------------------------- #
_TOKEN_RE = re.compile(r"[a-z][a-z0-9\-]{2,24}")
_MODEL_PATH = Path("research_corpus") / "prefilter_model.json"
_MAX_VOCAB = 20_000


def _tokens(url: str, title: str, snippet: str) -> list[str]:
    """Cheap bag of features available BEFORE a fetch: path words, title words,
    snippet words, plus the domain itself as a single token."""
    path = urlparse(url or "").path.replace("-", " ").replace("/", " ")
    material = f"{title} {snippet} {path}".lower()
    tokens = _TOKEN_RE.findall(material)[:120]
    domain = domain_of(url)
    if domain:
        tokens.append(f"dom:{domain}")
    return tokens


class PrefilterModel:
    """Online naive Bayes that predicts "will this URL clear the content gate?"

    Labels are free and honest: every fetched candidate ends up either passing
    or failing the existing ``source_scanner`` gate, and that outcome is fed
    back here. After a few hundred fetches the model has learned which domains,
    slug words and snippet phrases waste a fetch -- knowledge the fixed keyword
    lists cannot express and that no LLM call is needed to acquire.
    """

    def __init__(self, path: Path | str = _MODEL_PATH) -> None:
        self.path = Path(path)
        self.pos: dict[str, float] = {}
        self.neg: dict[str, float] = {}
        self.n_pos = 0.0
        self.n_neg = 0.0
        self._dirty = False
        self._load()

    def _load(self) -> None:
        try:
            payload = json.loads(self.path.read_text(encoding="utf-8"))
        except Exception:  # noqa: BLE001 - missing/corrupt model just starts empty
            return
        if not isinstance(payload, dict):
            return
        self.pos = {str(k): float(v) for k, v in (payload.get("pos") or {}).items()}
        self.neg = {str(k): float(v) for k, v in (payload.get("neg") or {}).items()}
        self.n_pos = float(payload.get("n_pos") or 0.0)
        self.n_neg = float(payload.get("n_neg") or 0.0)

    def save(self) -> None:
        if not self._dirty:
            return
        self._prune()
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            # Atomic replace: two workflow processes write this file, and a torn
            # JSON would silently reset the model on the next load.
            with tempfile.NamedTemporaryFile(
                "w", encoding="utf-8", dir=self.path.parent, delete=False, suffix=".tmp"
            ) as handle:
                json.dump(
                    {"pos": self.pos, "neg": self.neg, "n_pos": self.n_pos, "n_neg": self.n_neg},
                    handle,
                )
                tmp = handle.name
            os.replace(tmp, self.path)
            self._dirty = False
        except Exception as exc:  # noqa: BLE001 - persistence is a bonus, not required
            print(f"[quality] could not save prefilter model: {exc!r}")

    def _prune(self) -> None:
        if len(self.pos) + len(self.neg) <= _MAX_VOCAB:
            return
        keep = sorted(
            set(self.pos) | set(self.neg),
            key=lambda token: self.pos.get(token, 0.0) + self.neg.get(token, 0.0),
            reverse=True,
        )[: _MAX_VOCAB // 2]
        kept = set(keep)
        self.pos = {k: v for k, v in self.pos.items() if k in kept}
        self.neg = {k: v for k, v in self.neg.items() if k in kept}

    def observe(self, url: str, title: str, snippet: str, passed: bool) -> None:
        target = self.pos if passed else self.neg
        for token in set(_tokens(url, title, snippet)):
            target[token] = target.get(token, 0.0) + 1.0
        if passed:
            self.n_pos += 1
        else:
            self.n_neg += 1
        self._dirty = True

    def ready(self) -> bool:
        """Enough labelled examples on both sides to be worth listening to."""
        return self.n_pos >= 25 and self.n_neg >= 25

    def predict(self, url: str, title: str, snippet: str) -> float:
        """P(passes gate) in 0..1; 0.5 (no opinion) until the model is ready."""
        if not self.ready():
            return 0.5
        log_odds = math.log((self.n_pos + 1.0) / (self.n_neg + 1.0))
        for token in set(_tokens(url, title, snippet)):
            pos = self.pos.get(token, 0.0)
            neg = self.neg.get(token, 0.0)
            if pos + neg < 2:
                continue  # too rare to carry evidence
            log_odds += math.log(((pos + 0.5) / (self.n_pos + 1.0)) /
                                 ((neg + 0.5) / (self.n_neg + 1.0)))
        # Squash: naive Bayes log-odds are badly over-confident because tokens
        # are far from independent, so damp before turning into a probability.
        return 1.0 / (1.0 + math.exp(-max(-8.0, min(8.0, log_odds / 4.0))))


_MODEL: PrefilterModel | None = None


def model() -> PrefilterModel:
    global _MODEL
    if _MODEL is None:
        _MODEL = PrefilterModel(os.environ.get("PREFILTER_MODEL_PATH") or _MODEL_PATH)
    return _MODEL


def reset_model(path: Path | str | None = None) -> PrefilterModel:
    """Point the learned model at a fresh path (tests, and model resets)."""
    global _MODEL
    _MODEL = PrefilterModel(path or _MODEL_PATH)
    return _MODEL


# --------------------------------------------------------------------------- #
# Pre-fetch scoring                                                            #
# --------------------------------------------------------------------------- #
@dataclass
class Verdict:
    score: float = 0.0
    reject: str = ""
    signals: dict[str, float] = field(default_factory=dict)

    @property
    def ok(self) -> bool:
        return not self.reject


def prefilter_threshold() -> float:
    try:
        return float(os.environ.get("PREFILTER_MIN_SCORE", "0.30"))
    except ValueError:
        return 0.30


def prefilter(
    url: str,
    title: str = "",
    snippet: str = "",
    *,
    authority: float = 0.0,
    reputation: dict[str, dict[str, Any]] | None = None,
) -> Verdict:
    """Rank a candidate BEFORE paying for its page.

    Hard rejects come first (they are free); the score is then a weighted blend
    of topical evidence in the title/snippet, provider authority, learned token
    odds, and how the domain has performed historically.
    """
    url = canonical_url(url)
    if not url:
        return Verdict(reject="empty url")
    if _is_media_host(url):
        return Verdict(reject="media host")
    # Cheap, offline checks first and the SSRF/DNS check last: is_safe_source_url
    # resolves the host, and most candidates die on shape alone -- there is no
    # reason to pay a DNS lookup for a YouTube link or a category page.
    try:
        if source_scanner.is_junk_source_url(url):
            return Verdict(reject="junk host")
        if not source_scanner._specific_article_url(url, title):
            return Verdict(reject="not an article url")
    except Exception as exc:  # noqa: BLE001 - a gate crash must not admit junk
        return Verdict(reject=f"gate error: {exc!r}")
    path = urlparse(url).path.lower()
    if path.endswith(".pdf"):
        # No HTML to parse and no PDF extractor in the stack; the abstract page
        # (already rewritten in canonical_url for arXiv) is the usable form.
        return Verdict(reject="pdf")
    label = f"{title} {snippet}"
    if _VLOG_MARKERS.search(f"{label} {path}"):
        return Verdict(reject="vlog/course/webinar")

    domain = domain_of(url)
    rep = (reputation or {}).get(domain, {})
    if rep.get("muted_until", "") > _now_iso():
        return Verdict(reject="domain muted")
    try:
        if not source_scanner.is_safe_source_url(url):
            return Verdict(reject="unsafe url")
    except Exception as exc:  # noqa: BLE001
        return Verdict(reject=f"gate error: {exc!r}")

    material = label.lower()
    families = _count(material, _FAMILY_TERMS)
    rules = _count(material, _RULE_TERMS)
    evidence = _count(material, _EVIDENCE_TERMS)
    research_host = any(domain == host or domain.endswith("." + host) for host in _RESEARCH_HOSTS)
    slug_words = len([part for part in re.split(r"[-_/]", path) if len(part) > 2])

    signals = {
        "family": min(1.0, families / 2.0),
        "rules": min(1.0, rules / 3.0),
        "evidence": min(1.0, evidence / 2.0),
        "numbers": 1.0 if _NUMERIC_RULE.search(material) else 0.0,
        "research_host": 1.0 if research_host else 0.0,
        "authority": max(0.0, min(1.0, float(authority))),
        "slug": min(1.0, slug_words / 6.0),
        "model": model().predict(url, title, snippet),
        "reputation": _reputation_prior(rep),
    }
    # Weights: topical evidence dominates, then learned/earned priors. The model
    # and reputation terms are centred at 0.5/0.5 so an unknown domain with no
    # model opinion scores on content alone.
    score = (
        0.20 * signals["family"]
        + 0.16 * signals["rules"]
        + 0.16 * signals["evidence"]
        + 0.06 * signals["numbers"]
        + 0.08 * signals["research_host"]
        + 0.10 * signals["authority"]
        + 0.04 * signals["slug"]
        + 0.12 * signals["model"]
        + 0.08 * signals["reputation"]
    )
    if not snippet and not title:
        # No pre-fetch text at all (bare link-graph URL): don't let the absence
        # of evidence read as evidence of absence -- float it to the threshold.
        score = max(score, prefilter_threshold())
    return Verdict(score=round(min(1.0, score), 4), signals=signals)


def _reputation_prior(rep: dict[str, Any]) -> float:
    """0..1 prior from what a domain has actually produced.

    Blends gate pass-rate (fast signal, available after a handful of fetches)
    with alpha-gate pass-rate of the strategies written from it (slow signal,
    but the one that matters). Unknown domains get 0.5 so discovery keeps
    exploring instead of locking onto the incumbents.
    """
    if not rep:
        return 0.5
    fetched = rep.get("gate_pass", 0) + rep.get("gate_reject", 0)
    gate_rate = (rep.get("gate_pass", 0) + 1.5) / (fetched + 3.0) if fetched else 0.5
    strategies = rep.get("strategies", 0)
    alpha_rate = (
        (rep.get("alpha_passes", 0) + 0.5) / (strategies + 2.0) if strategies else 0.5
    )
    quality = rep.get("avg_quality", 0.0) or 0.5
    return max(0.0, min(1.0, 0.45 * gate_rate + 0.35 * alpha_rate + 0.20 * quality))


def _now_iso() -> str:
    import datetime as _dt

    return _dt.datetime.now(_dt.timezone.utc).isoformat()


# --------------------------------------------------------------------------- #
# Post-fetch scoring                                                           #
# --------------------------------------------------------------------------- #
def content_threshold() -> float:
    try:
        return float(os.environ.get("ARTICLE_QUALITY_MIN", "0.34"))
    except ValueError:
        return 0.34


def content_gate_enabled() -> bool:
    """Rollback flag, same style as ``source_scanner.strict_article_gate``."""
    return os.environ.get("ARTICLE_QUALITY_GATE", "1").strip().lower() not in {
        "0", "false", "no", "off",
    }


def content_report(
    url: str,
    html: str = "",
    text: str = "",
    title: str = "",
    *,
    reputation: dict[str, dict[str, Any]] | None = None,
) -> Verdict:
    """Score a fetched page. ``reject`` set means "never send this to research".

    The rejects are the vlog/low-quality filter proper: a page whose substance
    lives in an embedded video, a paywall stub, an affiliate funnel, or a thin
    SEO rewrite cannot state a mechanical rule, no matter how many trading words
    it contains.
    """
    text = text or ""
    html = html or ""
    material = f"{title} {text}".lower()
    stripped = text.strip()

    if len(stripped) < 600:
        return Verdict(reject="too thin")
    video = _video_dominance(html, text)
    if video >= 1.0:
        return Verdict(reject="video-centric page", signals={"video": video})
    if _count(material, _PAYWALL_PHRASES) >= 1:
        return Verdict(reject="paywalled")
    if _count(material, source_scanner._COMMERCE_TERMS) >= 1:
        return Verdict(reject="commerce page")
    promo = _count(material, _PROMO_PHRASES)
    affiliate = len(_AFFILIATE_HREF.findall(html))
    if promo >= 3 or affiliate >= 6:
        return Verdict(reject="promotional/affiliate page",
                       signals={"promo": float(promo), "affiliate": float(affiliate)})
    if _VLOG_MARKERS.search(title or ""):
        return Verdict(reject="vlog/course/webinar")

    words = re.findall(r"[a-z']+", material)
    distinct_ratio = len(set(words)) / max(1, len(words))
    # Measured separation: a keyword-stuffed farm page sits near 0.01-0.06
    # distinct-token ratio, ordinary prose (even repetitive prose with a
    # boilerplate footer) stays above 0.15, so 0.12 rejects spun copy with
    # room to spare.
    if len(words) > 400 and distinct_ratio < 0.12:
        return Verdict(reject="repetitive/spun content",
                       signals={"distinct_ratio": distinct_ratio})

    rules = _count(material, _RULE_TERMS)
    evidence = _count(material, _EVIDENCE_TERMS)
    families = _count(material, _FAMILY_TERMS)
    numbers = len(_NUMERIC_RULE.findall(material))
    code = 1.0 if _CODE_MARKERS.search(html or text) else 0.0
    data_spec = 1.0 if _DATA_SPECIFICITY.search(material) else 0.0
    tables = min(1.0, html.lower().count("<table") / 2.0)
    # Text-per-byte: a page that is mostly markup, nav and widgets is a
    # aggregator/landing page even when the prose it does have is on topic.
    density = len(stripped) / max(1.0, float(len(html))) if html else 0.35
    length_fit = min(1.0, len(stripped) / 4000.0)
    domain = domain_of(url)
    rep = (reputation or {}).get(domain, {})
    # Academic abstracts are short and state rules in prose ("we sort on..."),
    # so they score low on the mechanics vocabulary a blog post trips easily.
    # They have already cleared source_scanner's research gate (including
    # arXiv's own subject classification) by the time they get here, so a
    # recognized research host is treated as a quality signal in its own right.
    research_host = any(
        domain == host or domain.endswith("." + host) for host in _RESEARCH_HOSTS
    )

    signals = {
        "research_host": 1.0 if research_host else 0.0,
        "rules": min(1.0, rules / 5.0),
        "evidence": min(1.0, evidence / 4.0),
        "family": min(1.0, families / 3.0),
        "numbers": min(1.0, numbers / 6.0),
        "code": code,
        "data_spec": data_spec,
        "tables": tables,
        "density": min(1.0, density / 0.25),
        "length": length_fit,
        "distinct_ratio": min(1.0, distinct_ratio / 0.35),
        "video": video,
        "promo": float(promo),
        "reputation": _reputation_prior(rep),
    }
    score = (
        0.18 * signals["rules"]
        + 0.16 * signals["evidence"]
        + 0.09 * signals["family"]
        + 0.09 * signals["numbers"]
        + 0.07 * signals["code"]
        + 0.06 * signals["data_spec"]
        + 0.03 * signals["tables"]
        + 0.06 * signals["density"]
        + 0.05 * signals["length"]
        + 0.04 * signals["distinct_ratio"]
        + 0.05 * signals["reputation"]
        + 0.12 * signals["research_host"]
    )
    # Soft penalties rather than rejects: a couple of promo lines, a hype
    # headline, or one embedded video at the bottom of a real write-up should
    # cost rank, not admission.
    hype = 1.0 if _HYPE_TITLE.search(title or "") else 0.0
    signals["hype"] = hype
    score -= 0.06 * min(2, promo) + 0.10 * video + 0.02 * min(5, affiliate) + 0.08 * hype
    return Verdict(score=round(max(0.0, min(1.0, score)), 4), signals=signals)


_VIDEO_EMBED_RE = re.compile(
    r"<(?:iframe|embed|video)[^>]+(?:youtube|youtu\.be|vimeo|wistia|rumble|"
    r"dailymotion|brightcove|jwplayer|spotify|soundcloud)[^>]*>",
    re.I,
)


def _video_dominance(html: str, text: str) -> float:
    """0..1: how much this page is a video rather than an article.

    1.0 means "reject": either the body reads like a video description /
    transcript intro, or there is an embed and almost no prose around it. A
    single embed inside a long written post scores low and only costs rank.
    """
    embeds = len(_VIDEO_EMBED_RE.findall(html or ""))
    lowered = (text or "").lower()
    phrases = _count(lowered, _VIDEO_BODY_PHRASES)
    body_len = len((text or "").strip())
    if phrases >= 2:
        return 1.0
    if embeds and body_len < 1500:
        return 1.0
    if embeds >= 3 and body_len < 4000:
        return 1.0
    if phrases == 1 and body_len < 2500:
        return 1.0
    score = min(1.0, 0.25 * embeds + 0.35 * phrases)
    return round(score, 4)


# --------------------------------------------------------------------------- #
# Near-duplicate detection (simhash)                                           #
# --------------------------------------------------------------------------- #
_SHINGLE_RE = re.compile(r"[a-z0-9]+")


def simhash(text: str, bits: int = 64) -> int:
    """64-bit simhash over 3-word shingles.

    Content farms re-publish the same strategy write-up under new titles and
    URLs; exact content hashing (what ``store`` already does) misses those, and
    each near-copy otherwise costs a full research call to discover it says
    nothing new.
    """
    words = _SHINGLE_RE.findall((text or "").lower())
    if len(words) < 6:
        return 0
    vector = [0] * bits
    for index in range(len(words) - 2):
        shingle = " ".join(words[index:index + 3])
        digest = int.from_bytes(
            hashlib.blake2b(shingle.encode("utf-8"), digest_size=8).digest(), "big"
        )
        for bit in range(bits):
            vector[bit] += 1 if digest >> bit & 1 else -1
    value = 0
    for bit in range(bits):
        if vector[bit] > 0:
            value |= 1 << bit
    return value


def hamming(left: int, right: int) -> int:
    return bin(int(left) ^ int(right)).count("1")


def near_duplicate(value: int, known: Iterable[tuple[str, int]], max_distance: int = 6) -> str:
    """The url_key of a known near-duplicate, or "" when the text is new.

    Distance 6 of 64 bits: a republished article with an edited lede measures
    ~4 bits away, while unrelated strategy articles -- which share plenty of
    trading vocabulary -- measure ~32, so the threshold sits in a wide gap.
    """
    if not value:
        return ""
    for url_key, other in known:
        if other and hamming(value, other) <= max_distance:
            return url_key
    return ""


__all__ = [
    "Verdict", "prefilter", "content_report", "canonical_url", "domain_of",
    "simhash", "hamming", "near_duplicate", "model", "reset_model",
    "content_gate_enabled", "content_threshold", "prefilter_threshold",
    "PrefilterModel",
]
