"""A homepage/repository index must never void a paid research batch.

Observed twice on 2026-07-26: a GitHub repo root (`https://github.com/HKUDS/
Vibe-Trading`, whose url equals its source) was claimed as an article, and
`propose_strategy_batch` raised on it AFTER the Gemini summarization call had
completed -- discarding all four specs and the call that produced them.
"""
from __future__ import annotations

from dataclasses import dataclass

import research_agent
from research_agent import is_index_doc


@dataclass
class _Doc:
    url: str
    source: str
    title: str = "Some article"


def test_repo_root_is_an_index():
    """The exact production doc."""
    repo = "https://github.com/HKUDS/Vibe-Trading"
    assert is_index_doc(_Doc(url=repo, source=repo))
    assert is_index_doc(_Doc(url=repo + "/", source=repo))  # trailing slash only


def test_article_from_the_same_source_is_not_an_index():
    """The sibling doc harvested from that same repo must still be usable."""
    assert not is_index_doc(
        _Doc(
            url="https://vibetrading.wiki/research-lab/posts/alpha-191-in-2026.html",
            source="https://github.com/HKUDS/Vibe-Trading",
        )
    )
    assert not is_index_doc(
        _Doc(url="https://arxiv.org/abs/2112.05302v1", source="https://arxiv.org")
    )


def test_a_doc_missing_either_field_is_not_treated_as_an_index():
    """Absent metadata must not silently retire a real article."""
    assert not is_index_doc(_Doc(url="", source=""))
    assert not is_index_doc(_Doc(url="https://example.com/post", source=""))


def test_index_doc_supports_dict_shaped_docs():
    """Docs cross module boundaries as dicts (`_claimed_doc`) as well as objects."""
    repo = "https://github.com/HKUDS/Vibe-Trading"
    assert is_index_doc({"url": repo, "source": repo})
    assert not is_index_doc({"url": repo + "/readme", "source": repo})


def test_stray_index_doc_no_longer_voids_the_whole_batch(monkeypatch):
    """Defense in depth: if one still reaches the model call, the other specs
    survive on the curated fallback instead of the batch aborting."""
    repo = "https://github.com/HKUDS/Vibe-Trading"
    docs = [
        _Doc(url="https://example.com/momentum-article", source="https://example.com"),
        _Doc(url=repo, source=repo),
    ]
    payload = [
        {
            "name": "Momentum Breakout",
            "asset_class": "etf",
            "universe": ["SPY"],
            "timeframe": "1d",
            "template": "sma_cross",
            "params": {},
            "source_evidence": "The article describes a 50/200 SMA crossover with a volume filter.",
        },
        {
            "name": "Repo Index Strategy",
            "asset_class": "etf",
            "universe": ["SPY"],
            "timeframe": "1d",
            "template": "sma_cross",
            "params": {},
            "source_evidence": "This evidence is long enough to pass the length check.",
        },
    ]

    import llm

    monkeypatch.setattr(llm, "generate", lambda *a, **k: __import__("json").dumps(payload))
    specs = research_agent.propose_strategy_batch(docs, count=2, workflow_id="A")

    # Both slots filled -- no exception, nothing discarded.
    assert len(specs) == 2
    # The real article kept the model's spec; source_url is pinned to the claimed doc.
    assert specs[0]["source_url"] == "https://example.com/momentum-article"
    # The index slot was substituted rather than trusted.
    assert "Curated fallback" in specs[1]["source_evidence"]
