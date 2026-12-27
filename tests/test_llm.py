"""Gemini baton agent key routing."""

import llm


def test_agent_key_names_are_specific():
    assert llm.agent_key_name("research", workflow_id="A") == "GEMINI_RESEARCH_AGENT_API_KEYA"
    assert llm.agent_key_name("architect", workflow_id="A") == "GEMINI_BUILDER_AGENT_API_KEY1A"
    assert llm.agent_key_name("debugger", workflow_id="A") == "GEMINI_BUILDER_AGENT_API_KEY2A"
    assert llm.agent_key_name("tuner", workflow_id="B") == "GEMINI_BUILDER_AGENT_API_KEY3B"
    assert llm.agent_key_name("optimizer", workflow_id="B") == "GEMINI_BUILDER_AGENT_API_KEY4B"
    assert llm.agent_key_name("builder", workflow_id="A") == "GEMINI_BUILDER_AGENT_API_KEY1A"


def test_configured_agents_report_present_roles(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *_args, **_kwargs: None)
    for name in [
        "GEMINI_RESEARCH_AGENT_API_KEYA",
        "GEMINI_BUILDER_AGENT_API_KEY1A",
        "GEMINI_BUILDER_AGENT_API_KEY2A",
        "GEMINI_BUILDER_AGENT_API_KEY3A",
        "GEMINI_BUILDER_AGENT_API_KEY4A",
    ]:
        monkeypatch.delenv(name, raising=False)

    monkeypatch.setenv("GEMINI_RESEARCH_AGENT_API_KEYA", "research")
    assert llm.configured_agents(workflow_id="A") == ["research"]

    monkeypatch.setenv("GEMINI_BUILDER_AGENT_API_KEY1A", "architect")
    assert llm.configured_agents(workflow_id="A") == ["research", "architect"]


def test_legacy_key_names_remain_fallbacks(monkeypatch):
    monkeypatch.setattr(llm, "load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.delenv("GEMINI_BUILDER_AGENT_API_KEY1A", raising=False)
    monkeypatch.setenv("BUILDER_ARCHITECT_KEY", "legacy")

    assert llm.agent_key_name("architect", workflow_id="A") == "BUILDER_ARCHITECT_KEY"
    assert llm.api_key(workflow_id="A", agent_role="architect") == "legacy"


def test_same_physical_key_and_model_share_one_bucket_but_models_split(monkeypatch):
    # Google meters the free tier PER MODEL, so one physical key gets an
    # independent daily budget per model. The bucket keys on (key_hash, model):
    # same key + same model (even across roles/workflows) shares a bucket, but the
    # same key on two DIFFERENT models has two buckets so a spent 3.5-flash-lite
    # budget can ladder to a still-fresh 3.1-flash-lite budget.
    monkeypatch.setattr(llm, "load_dotenv", lambda *_args, **_kwargs: None)
    monkeypatch.setenv("GEMINI_RESEARCH_AGENT_API_KEYA", "same-key")
    monkeypatch.setenv("GEMINI_BUILDER_AGENT_API_KEY1B", "same-key")

    same_model_research = llm._rate_bucket("A", "research", "gemini-model-one")
    same_model_builder = llm._rate_bucket("B", "architect", "gemini-model-one")
    other_model_builder = llm._rate_bucket("B", "architect", "gemini-model-two")

    # Same key + same model shares a bucket regardless of role/workflow alias.
    assert same_model_research == same_model_builder
    # Same key, different model -> a separate per-model budget.
    assert same_model_builder != other_model_builder
    assert "same-key" not in same_model_research


def test_post_call_cooldown_is_strict_sixty_seconds(monkeypatch):
    sleeps = []
    monkeypatch.setattr(llm, "_POST_CALL_COOLDOWN_SECONDS", 60.0)
    monkeypatch.setattr(llm.time, "sleep", lambda seconds: sleeps.append(seconds))

    llm._post_call_cooldown("A", "Research Agent")

    assert sleeps == [60.0]


# --- role-aware primary model -------------------------------------------------

def test_builder_roles_get_builder_model_research_gets_light(monkeypatch):
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "builder-x")
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    for role in ("GEMINI_MODEL_ARCHITECT", "GEMINI_MODEL_DEBUGGER",
                 "GEMINI_MODEL_TUNER", "GEMINI_MODEL_OPTIMIZER",
                 "GEMINI_MODEL_RESEARCH"):
        monkeypatch.delenv(role, raising=False)

    # All four builders (1-4) burn the builder model first.
    assert llm._primary_for_role("architect") == "builder-x"
    assert llm._primary_for_role("debugger") == "builder-x"
    # builder is an alias for architect.
    assert llm._primary_for_role("builder") == "builder-x"
    assert llm._primary_for_role("tuner") == "builder-x"
    assert llm._primary_for_role("optimizer") == "builder-x"
    # Research (and any non-builder role) stays on the light model.
    assert llm._primary_for_role("research") == "light-y"


def test_per_role_model_override_wins(monkeypatch):
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "builder-x")
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setenv("GEMINI_MODEL_TUNER", "custom-tuner")

    assert llm._primary_for_role("tuner") == "custom-tuner"
    # Other roles keep their tier default.
    assert llm._primary_for_role("architect") == "builder-x"


# --- shallow fallback ladder --------------------------------------------------

def test_model_chain_is_primary_plus_fallbacks_deduped(monkeypatch):
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "strong-x")
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro", "light-y"])
    monkeypatch.setattr(llm, "_unavailable_models", {})

    chain = llm._model_chain(llm._primary_for_role("architect"), "A")
    # role primary, then the fallback rung, then the terminal light model;
    # the duplicate "light-y" appears once.
    assert chain == ["strong-x", "mid-pro", "light-y"]


def test_research_stage_model_ladders_are_ordered_and_share_research_key():
    assert llm.research_url_models() == [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
    ]
    assert llm.research_summary_models() == [
        "gemini-3.8-flash",
        "gemini-3.7-flash",
        "gemini-3.6-flash",
        "gemini-3.5-flash",
        "gemini-3.5-flash-lite",
        "gemini-3-flash-preview",
        "gemini-3.1-flash-lite",
    ]
    assert llm.agent_key_name("research", workflow_id="A") == "GEMINI_RESEARCH_AGENT_API_KEYA"


def test_explicit_stage_chain_skips_spent_model_without_generic_fallback(monkeypatch):
    monkeypatch.setattr(llm, "_unavailable_models", {})
    llm._mark_unavailable("A", "url-primary")
    assert llm._explicit_model_chain(
        ["url-primary", "url-fallback"], "A"
    ) == ["url-fallback"]


def test_explicit_non_default_model_is_a_hard_pin(monkeypatch):
    monkeypatch.setattr(llm, "_DEF_MODEL", "strong-x")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro"])
    monkeypatch.setattr(llm, "_unavailable_models", {})

    # A model that differs from GEMINI_MODEL is honored verbatim, no ladder.
    assert llm._resolve_chain("pinned-model", "architect", "A") == ["pinned-model"]


def test_threaded_default_model_uses_role_aware_head_and_still_ladders(monkeypatch):
    # The loop threads --model gemini-3.8-flash (== GEMINI_MODEL) through to
    # every caller. That "standard mode" must NOT pin the threaded value: it uses
    # the ROLE-AWARE primary as the head (so builders still burn 3.5 first) while
    # keeping the fallback ladder.
    monkeypatch.setattr(llm, "_DEF_MODEL", "def-x")
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "builder-x")
    monkeypatch.setattr(llm, "_BUILDER_GEMINI_FALLBACKS", [])
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro"])
    monkeypatch.setattr(llm, "_unavailable_models", {})

    # A builder threaded with GEMINI_MODEL still leads with the builder model;
    # its Gemini segment is that one rung (Gemini 3.8), not the generic ladder.
    assert llm._resolve_chain("def-x", "architect", "A") == ["builder-x"]
    # Research leads with the light model.
    assert llm._resolve_chain("def-x", "research", "A") == ["light-y", "mid-pro"]


def test_resolve_chain_role_default_when_model_omitted(monkeypatch):
    monkeypatch.setattr(llm, "_DEF_MODEL", "def-x")
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "builder-x")
    monkeypatch.setattr(llm, "_BUILDER_GEMINI_FALLBACKS", ["extra-z"])
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro"])
    monkeypatch.setattr(llm, "_unavailable_models", {})

    # No model -> role-aware head: builders (1-4) get the builder model, others light.
    assert llm._resolve_chain(None, "architect", "A") == ["builder-x", "extra-z"]
    assert llm._resolve_chain(None, "tuner", "A") == ["builder-x", "extra-z"]
    assert llm._resolve_chain(None, "research", "A") == ["light-y", "mid-pro"]


def test_unavailable_model_is_skipped_but_terminal_retained(monkeypatch):
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "strong-x")
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro"])
    monkeypatch.setattr(llm, "_unavailable_models", {})
    primary = llm._primary_for_role("architect")

    llm._mark_unavailable("A", "strong-x")
    assert llm._model_chain(primary, "A") == ["mid-pro", "light-y"]

    # Everything down -> still return the terminal rung so a call is attempted.
    llm._mark_unavailable("A", "mid-pro")
    llm._mark_unavailable("A", "light-y")
    assert llm._model_chain(primary, "A") == ["light-y"]

    # Per-workflow isolation: workflow B is unaffected.
    assert llm._model_chain(primary, "B") == ["strong-x", "mid-pro", "light-y"]


def test_reset_model_fallback_clears_unavailable(monkeypatch):
    monkeypatch.setattr(llm, "_BUILDER_MODEL", "strong-x")
    monkeypatch.setattr(llm, "_LIGHT_MODEL", "light-y")
    monkeypatch.setattr(llm, "_FALLBACK_MODELS", ["mid-pro"])
    monkeypatch.setattr(llm, "_unavailable_models", {})
    primary = llm._primary_for_role("architect")

    llm._mark_unavailable("A", "strong-x")
    llm._mark_unavailable("B", "strong-x")

    llm.reset_model_fallback("A")
    assert llm._model_chain(primary, "A")[0] == "strong-x"
    # B untouched by a targeted reset.
    assert llm._model_chain(primary, "B")[0] == "mid-pro"

    llm.reset_model_fallback()  # clear all
    assert llm._model_chain(primary, "B")[0] == "strong-x"


# --- error classification: ladder fast, retry only true blips -----------------

def test_error_classification_helpers():
    # A 503 demand spike is transient "overloaded", not a hard outage: it gets
    # bounded same-model retries instead of an immediate ladder.
    assert llm._is_model_overloaded("503 unavailable")
    assert llm._is_model_overloaded("model overloaded, high demand")
    assert not llm._is_model_unavailable("503 unavailable")
    assert llm._is_model_unavailable("429 quota exceeded")
    assert llm._is_model_unavailable("404 model not found")
    assert not llm._is_model_unavailable("request timeout")

    assert llm._is_transient_network("request timeout")
    assert llm._is_transient_network("connection reset by peer")
    assert llm._is_transient_network("getaddrinfo failed")
    assert not llm._is_transient_network("403 forbidden")


def _fake_ratelimit(monkeypatch):
    import ratelimit
    monkeypatch.setattr(ratelimit, "wait_for_token_budget", lambda **_kw: None)
    monkeypatch.setattr(ratelimit, "acquire", lambda **_kw: None)
    monkeypatch.setattr(ratelimit, "record_token_usage", lambda **_kw: None)


def _client_raising(message, calls):
    class _Models:
        def generate_content(self, **_kw):
            calls.append(1)
            raise RuntimeError(message)

    class _Client:
        models = _Models()

    return _Client()


def test_model_level_outage_does_not_retry_same_model(monkeypatch):
    _fake_ratelimit(monkeypatch)
    monkeypatch.setattr(llm, "_MAX_RETRIES", 3)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    calls = []
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising("429 RESOURCE_EXHAUSTED", calls))

    import pytest
    with pytest.raises(llm._ModelUnavailable):
        llm._attempt_model("strong-x", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    # No wasted same-model retries: exactly one request burned.
    assert len(calls) == 1


def test_overloaded_503_retries_same_model_then_ladders(monkeypatch):
    _fake_ratelimit(monkeypatch)
    monkeypatch.setattr(llm, "_MAX_RETRIES", 3)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    calls = []
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising("503 UNAVAILABLE", calls))

    import pytest
    with pytest.raises(llm._ModelUnavailable):
        llm._attempt_model("strong-x", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    # A capacity spike is ridden out on the same model before laddering.
    assert len(calls) == 3


def test_transient_blip_retries_same_model(monkeypatch):
    _fake_ratelimit(monkeypatch)
    monkeypatch.setattr(llm, "_MAX_RETRIES", 3)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    calls = []
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising("request timeout", calls))

    import pytest
    with pytest.raises(RuntimeError) as excinfo:
        llm._attempt_model("strong-x", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    assert not isinstance(excinfo.value, llm._ModelUnavailable)
    # Retried up to _MAX_RETRIES against the same model before giving up.
    assert len(calls) == 3


# --- generate_grounded ---------------------------------------------------------

def test_generate_grounded_transport_seam_returns_list_unchanged():
    captured = {}

    def fake_transport(model, system, prompt):
        captured["model"] = model
        captured["system"] = system
        captured["prompt"] = prompt
        return [{"uri": "https://example.com/a", "title": "A"}]

    result = llm.generate_grounded("find strategies", transport=fake_transport)

    assert result == [{"uri": "https://example.com/a", "title": "A"}]
    assert captured["model"] == "gemini-3.8-flash"
    assert captured["system"] is None
    assert captured["prompt"] == "find strategies"


def test_generate_grounded_caps_url_batch_at_four():
    chunks = [
        {"uri": f"https://example.com/{idx}", "title": str(idx)}
        for idx in range(6)
    ]

    result = llm.generate_grounded(
        "find four strategies",
        transport=lambda *_args: chunks,
    )

    assert result == chunks[:4]


class _FakeWeb:
    def __init__(self, uri, title):
        self.uri = uri
        self.title = title


class _FakeChunk:
    def __init__(self, web=None):
        self.web = web


class _FakeGroundingMetadata:
    def __init__(self, chunks):
        self.grounding_chunks = chunks


class _FakeCandidate:
    def __init__(self, chunks):
        self.grounding_metadata = _FakeGroundingMetadata(chunks)


class _FakeGroundedResp:
    def __init__(self, chunks):
        self.candidates = [_FakeCandidate(chunks)]


def test_generate_grounded_extracts_chunks_and_ladders_research_chain(monkeypatch):
    monkeypatch.setattr(llm, "available", lambda **_kw: True)
    monkeypatch.setattr(llm, "_unavailable_models", {})
    calls = []

    def fake_attempt_model(model, cfg, **_kwargs):
        calls.append(model)
        if model == "gemini-3.8-flash":
            # A genuine per-model fault (404): laddering to the next rung is the
            # right response. Quota (429) is NOT -- see the grounding test below.
            raise llm._ModelUnavailable("404 model not found")
        chunks = [
            _FakeChunk(_FakeWeb("https://example.com/article", "Example")),
            _FakeChunk(web=None),  # entries without a .web are dropped
        ]
        return _FakeGroundedResp(chunks)

    monkeypatch.setattr(llm, "_attempt_model", fake_attempt_model)

    result = llm.generate_grounded("find strategies", workflow_id="A", agent_role="tuner")

    assert result == [{"uri": "https://example.com/article", "title": "Example"}]
    assert calls == ["gemini-3.8-flash", "gemini-3.7-flash"]


def test_grounding_quota_429_does_not_ladder_or_poison_the_text_ladder(monkeypatch):
    """Grounding with Google Search is metered project-wide, not per model.

    A 429 there must stop the URL ladder at the first rung (no other model can
    serve it today) and must NOT mark the model unavailable -- the same model
    still serves plain-text summarization on the same key.
    """
    monkeypatch.setattr(llm, "available", lambda **_kw: True)
    monkeypatch.setattr(llm, "_unavailable_models", {})
    calls = []

    def fake_attempt_model(model, cfg, **_kwargs):
        calls.append(model)
        raise llm._ModelUnavailable("429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(llm, "_attempt_model", fake_attempt_model)

    import pytest
    with pytest.raises(llm._ModelUnavailable):
        llm.generate_grounded("find strategies", workflow_id="A", agent_role="research")

    # Exactly ONE request burned, not one per rung.
    assert calls == ["gemini-3.8-flash"]
    # The shared sticky-unavailable set is untouched, so the summary ladder
    # still leads with its best model.
    assert llm._unavailable_models.get("A", set()) == set()
    assert llm._explicit_model_chain(llm.research_summary_models(), "A")[0] == "gemini-3.8-flash"


def test_builder_chain_ladders_the_full_gemini_chain(monkeypatch):
    monkeypatch.setattr(llm, "_unavailable_models", {})
    chain = [
        "gemini-3.8-flash", "gemini-3.7-flash", "gemini-3.6-flash", "gemini-3.5-flash",
        "gemini-3.5-flash-lite", "gemini-3-flash-preview", "gemini-3.1-flash-lite",
    ]
    for role in ("architect", "debugger", "tuner", "optimizer"):
        assert llm._resolve_chain(None, role, "A") == chain
    # Same ladder as the Research Agent.
    assert llm.research_summary_models() == chain
    # A spent rung is skipped for the rest of the strategy.
    llm._mark_unavailable("A", "gemini-3.8-flash")
    assert llm._resolve_chain(None, "tuner", "A")[0] == "gemini-3.7-flash"


# --- quota and overload verdicts outlive one strategy ------------------------------

import pytest  # noqa: E402


@pytest.fixture(autouse=True)
def _clear_model_parks():
    yield
    llm._overloaded_until.clear()
    llm._unavailable_models.clear()


def _isolated_ratelimit_state(monkeypatch, tmp_path):
    import ratelimit

    monkeypatch.setattr(ratelimit, "_STATE_PATH", str(tmp_path / "rl.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "rl.json.lock"))
    monkeypatch.setattr(ratelimit, "_TOKEN_STATE_PATH", str(tmp_path / "rl_tokens.json"))
    return ratelimit


_PER_DAY_429 = (
    "429 RESOURCE_EXHAUSTED. {'quotaId': 'GenerateRequestsPerDayPerProjectPerModel-FreeTier', "
    "'quotaValue': '20'}"
)


def test_daily_quota_429_parks_the_bucket_until_the_pacific_reset(monkeypatch, tmp_path):
    ratelimit = _isolated_ratelimit_state(monkeypatch, tmp_path)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(llm, "_MIN_INTERVAL", 0.0)
    calls: list = []
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising(_PER_DAY_429, calls))

    with pytest.raises(llm._ModelUnavailable):
        llm._attempt_model("gemini-3.6-flash", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    assert len(calls) == 1
    bucket = llm._rate_bucket("A", "architect", "gemini-3.6-flash")
    # The shared limiter now refuses the bucket outright: no further request is
    # spent rediscovering the 429 until the counter resets at midnight Pacific.
    with pytest.raises(RuntimeError, match="daily request budget"):
        ratelimit.acquire(bucket=bucket, max_per_minute=5, max_per_day=20)


def test_per_minute_429_does_not_park_the_bucket_for_the_day(monkeypatch, tmp_path):
    ratelimit = _isolated_ratelimit_state(monkeypatch, tmp_path)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(llm, "_MIN_INTERVAL", 0.0)
    per_minute = _PER_DAY_429.replace("PerDay", "PerMinute")
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising(per_minute, []))
    with pytest.raises(llm._ModelUnavailable):
        llm._attempt_model("gemini-3.6-flash", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    bucket = llm._rate_bucket("A", "architect", "gemini-3.6-flash")
    ratelimit.acquire(bucket=bucket, max_per_minute=5, max_per_day=20)  # still allowed


def test_overloaded_model_stays_parked_across_strategy_boundaries(monkeypatch):
    _fake_ratelimit(monkeypatch)
    monkeypatch.setattr(llm, "_MAX_RETRIES", 2)
    monkeypatch.setattr(llm.time, "sleep", lambda *_a: None)
    monkeypatch.setattr(llm, "_get_client", lambda *_a: _client_raising("503 UNAVAILABLE", []))
    with pytest.raises(llm._ModelUnavailable):
        llm._attempt_model("gemini-3.8-flash", None, workflow_id="A", key_workflow_id="A",
                           agent_role="architect", prompt="p", estimated_tokens=1)
    llm.reset_model_fallback("A")  # a new strategy starts
    assert "gemini-3.8-flash" not in llm._builder_gemini_chain("gemini-3.8-flash", "A")
    # The other workflow's keys are unaffected.
    assert llm._builder_gemini_chain("gemini-3.8-flash", "B")[0] == "gemini-3.8-flash"
    # Once the park expires the model is offered again.
    now = llm.time.monotonic()
    monkeypatch.setattr(llm.time, "monotonic", lambda: now + llm._overload_park_seconds() + 1)
    assert llm._builder_gemini_chain("gemini-3.8-flash", "A")[0] == "gemini-3.8-flash"
