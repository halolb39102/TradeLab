"""Gemini client routing for two five-key builder workflows."""
from __future__ import annotations

import os
import random
import hashlib
import re
import time
from typing import Callable


def load_dotenv(path: str | None = None) -> None:
    """Minimal .env loader: KEY=VALUE lines into os.environ (no overwrite)."""
    path = path or os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env")
    if not os.path.exists(path):
        return
    try:
        with open(path, encoding="utf-8-sig") as fh:
            for raw in fh:
                line = raw.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                k, v = line.split("=", 1)
                os.environ.setdefault(k.strip(), v.strip())
    except OSError:
        pass


# Load .env BEFORE reading the module-level tuning constants below; otherwise
# those values are bound at import time from a not-yet-populated environment and
# every .env Gemini knob (timeout, retries, rate limits, model) is silently
# ignored unless the operator also exported it. setdefault keeps real exported
# environment variables winning over .env.
load_dotenv()

_DEF_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.8-flash")
# Generic non-builder calls retain the light-tier default. Research URL discovery
# and source summarization have explicit stage ladders below; both ladders use the
# SAME workflow research API key, with quota metered independently per model.
_LIGHT_MODEL = os.environ.get("GEMINI_MODEL_LIGHT", _DEF_MODEL).strip()
# The one Gemini fallback chain, shared by the Research Agent and Builders 1-4
# (each on its own key, each (key, model) its own quota bucket):
#   3.8 Flash -> 3.7 Flash -> 3.6 Flash -> 3.5 Flash -> 3.5 Flash-Lite
#   -> 3 Flash -> 3.1 Flash-Lite (terminal)
# Flash rungs are 5 RPM / 20 RPD, Flash-Lite 15 RPM / 500 RPD, all 250k TPM
# (ratelimit.model_limits). Gemini 3 Flash remains a preview model; use its
# official API model id.
_GEMINI_CHAIN = (
    "gemini-3.8-flash,gemini-3.7-flash,gemini-3.6-flash,gemini-3.5-flash,"
    "gemini-3.5-flash-lite,gemini-3-flash-preview,gemini-3.1-flash-lite"
)
# Builders lead with GEMINI_BUILDER_MODEL (default Gemini 3.8) and ladder down
# GEMINI_BUILDER_FALLBACK_MODELS (default: the rest of the shared chain).
_BUILDER_MODEL = os.environ.get("GEMINI_BUILDER_MODEL", "gemini-3.8-flash").strip()
_BUILDER_GEMINI_FALLBACKS = [
    m.strip()
    for m in os.environ.get(
        "GEMINI_BUILDER_FALLBACK_MODELS", _GEMINI_CHAIN.split(",", 1)[1]
    ).split(",")
    if m.strip()
]
# Roles that burn the builder model first. Everything else gets _LIGHT_MODEL.
_BUILDER_ROLES = {"architect", "debugger", "tuner", "optimizer"}

# Per-strategy fallback ladder. When a role's primary model is unavailable for a
# workflow mid-strategy (e.g. a sustained 503 UNAVAILABLE), the workflow degrades
# to the next rung for the REST of the current strategy and only retries the
# better model when the next strategy starts (see reset_model_fallback()). The
# ladder should stay SHALLOW: each speculative rung that 503s still burns a daily
# request and a pacing wait. Builders do NOT use this generic ladder (see
# _builder_gemini_chain) and research supplies its own explicit model_chain=, so
# it only serves the remaining non-builder roles. GEMINI_FALLBACK_MODELS is
# comma-separated; the legacy singular GEMINI_FALLBACK_MODEL is still honored.
def _parse_model_list(raw: str | None) -> list[str]:
    return [m.strip() for m in (raw or "").split(",") if m.strip()]


# Research-stage ladders are intentionally independent of the generic
# GEMINI_FALLBACK_MODELS setting so a builder override cannot reorder research.
# Research uses the shared chain (above) for both stages on its research key.
_RESEARCH_URL_MODELS = _parse_model_list(
    os.environ.get("GEMINI_RESEARCH_URL_MODELS", _GEMINI_CHAIN)
)
_RESEARCH_SUMMARY_MODELS = _parse_model_list(
    os.environ.get("GEMINI_RESEARCH_SUMMARY_MODELS", _GEMINI_CHAIN)
)


def research_url_models() -> list[str]:
    """Ordered URL-finding ladder on the workflow's one research API key."""
    return list(_RESEARCH_URL_MODELS)


def research_summary_models() -> list[str]:
    """Ordered article-to-builder-summary ladder on the same research key."""
    return list(_RESEARCH_SUMMARY_MODELS)


# Non-builder, non-research-ladder roles fall back through the rest of the shared
# chain too, so they keep 3.1 Flash-Lite as their terminal rung. An empty value
# (as in .env.example) means "use the default", not "no fallbacks".
_FALLBACK_MODELS = _parse_model_list(
    os.environ.get("GEMINI_FALLBACK_MODELS") or _GEMINI_CHAIN.split(",", 1)[1]
)
_LEGACY_FALLBACK = os.environ.get("GEMINI_FALLBACK_MODEL", "").strip()
if _LEGACY_FALLBACK and _LEGACY_FALLBACK not in _FALLBACK_MODELS:
    _FALLBACK_MODELS.append(_LEGACY_FALLBACK)
# Per-key pacing. The post-call cooldown is the dominant throttle; it is set from
# GEMINI_POST_CALL_COOLDOWN_SECONDS (default 60). The floor is only 1s (not 60s)
# so the operator can trade throughput against the per-model free-tier caps
# (Flash-Lite 15 RPM / 500 RPD; Flash 5 RPM / 20 RPD; all 250k TPM; see
# ratelimit.model_limits). ratelimit.acquire
# (min_interval) + the RPM budget still backstop
# the per-key rate, so lowering the cooldown cannot exceed the configured limits.
_MIN_INTERVAL = float(os.environ.get("GEMINI_MIN_INTERVAL", "60"))
_POST_CALL_COOLDOWN_SECONDS = max(
    1.0,
    float(os.environ.get("GEMINI_POST_CALL_COOLDOWN_SECONDS", "60")),
)
_MAX_RETRIES = int(os.environ.get("GEMINI_MAX_RETRIES", "2"))
_SDK_RETRY_ATTEMPTS = int(os.environ.get("GEMINI_SDK_RETRY_ATTEMPTS", "0"))
_MAX_TPM = int(os.environ.get("GEMINI_MAX_TOKENS_PER_MINUTE", "250000"))
_REQUEST_TIMEOUT_SECONDS = float(os.environ.get("GEMINI_REQUEST_TIMEOUT_SECONDS", "60"))
_PROGRESS = os.environ.get("GEMINI_PROGRESS", "1").lower() not in {"0", "false", "no"}

WORKFLOW_AGENT_KEY_ENV = {
    "A": {
        "research": "GEMINI_RESEARCH_AGENT_API_KEYA",
        "architect": "GEMINI_BUILDER_AGENT_API_KEY1A",
        "debugger": "GEMINI_BUILDER_AGENT_API_KEY2A",
        "tuner": "GEMINI_BUILDER_AGENT_API_KEY3A",
        "optimizer": "GEMINI_BUILDER_AGENT_API_KEY4A",
    },
    "B": {
        "research": "GEMINI_RESEARCH_AGENT_API_KEYB",
        "architect": "GEMINI_BUILDER_AGENT_API_KEY1B",
        "debugger": "GEMINI_BUILDER_AGENT_API_KEY2B",
        "tuner": "GEMINI_BUILDER_AGENT_API_KEY3B",
        "optimizer": "GEMINI_BUILDER_AGENT_API_KEY4B",
    },
}
LEGACY_AGENT_KEY_ENV = {
    "research": "RESEARCH_AGENT_KEY",
    "architect": "BUILDER_ARCHITECT_KEY",
    "debugger": "BUILDER_DEBUGGER_KEY",
    "tuner": "BUILDER_TUNER_KEY",
    "optimizer": "BUILDER_OPTIMIZER_KEY",
}
AGENT_ALIASES = {
    "builder": "architect",
    "builder_architect": "architect",
    "builder_debugger": "debugger",
    "builder_tuner": "tuner",
    "builder_optimizer": "optimizer",
}
BUILDER_DISPLAY = {
    "architect": "Builder 1 (architect)",
    "debugger": "Builder 2 (debugger)",
    "tuner": "Builder 3 (tuner)",
    "optimizer": "Builder 4 (optimizer)",
}
TELEMETRY_ROLE = {
    "architect": "builder_1",
    "debugger": "builder_2",
    "tuner": "builder_3",
    "optimizer": "builder_4",
}
_clients: dict[tuple[str, str, str], object] = {}
# Per-workflow ("A"/"B") set of model ids found unavailable for the strategy
# currently under test. The discovery cost (a failed request) is paid ONCE: after
# a model is recorded here, every later call that strategy skips it and goes
# straight to the next working rung. Cleared per strategy by reset_model_fallback()
# so each new strategy retries the better models again.
_unavailable_models: dict[str, set[str]] = {}
# Per-workflow model -> monotonic deadline for a model whose 503 "high demand"
# outlasted its same-model retries. Unlike _unavailable_models this survives
# reset_model_fallback(): over one live day the top two rungs answered 503 on
# every one of ~120 calls, and forgetting that at each strategy boundary re-paid
# two slow failures (often near the 60s timeout) per strategy, per workflow.
_overloaded_until: dict[str, dict[str, float]] = {}


def _overload_park_seconds() -> float:
    try:
        return max(0.0, float(os.environ.get("GEMINI_OVERLOAD_PARK_SECONDS", "1800")))
    except ValueError:
        return 1800.0


def _park_overloaded(key_workflow_id: str, model: str) -> None:
    seconds = _overload_park_seconds()
    if seconds > 0:
        _overloaded_until.setdefault(key_workflow_id, {})[model] = time.monotonic() + seconds


def _parked_models(key_workflow_id: str) -> set[str]:
    parked = _overloaded_until.get(key_workflow_id, {})
    now = time.monotonic()
    for model in [m for m, until in parked.items() if until <= now]:
        parked.pop(model, None)
    return set(parked)


def _skipped_models(key_workflow_id: str) -> set[str]:
    """Models this call should skip: unavailable this strategy, or still parked."""
    return _unavailable_models.get(key_workflow_id, set()) | _parked_models(key_workflow_id)


def normalize_agent_role(agent_role: str) -> str:
    role = (agent_role or "architect").lower()
    return AGENT_ALIASES.get(role, role)


def normalize_workflow_id(workflow_id: str | None = None) -> str:
    wf = (workflow_id or "A").upper()
    if wf in {"BATON", "DEFAULT"}:
        return "A"
    if wf.startswith("WORKFLOW_"):
        wf = wf.rsplit("_", 1)[-1]
    return "B" if wf == "B" else "A"


def _key_candidates(agent_role: str, workflow_id: str | None = None) -> list[str]:
    role = normalize_agent_role(agent_role)
    if role not in LEGACY_AGENT_KEY_ENV:
        raise ValueError(f"Unknown Gemini agent role: {agent_role!r}")
    wf = normalize_workflow_id(workflow_id)
    return [WORKFLOW_AGENT_KEY_ENV[wf][role], LEGACY_AGENT_KEY_ENV[role]]


def agent_key_name(agent_role: str, workflow_id: str | None = None) -> str:
    load_dotenv()
    candidates = _key_candidates(agent_role, workflow_id)
    for name in candidates:
        if os.environ.get(name):
            return name
    return candidates[0]


def display_role(agent_role: str) -> str:
    role = normalize_agent_role(agent_role)
    return BUILDER_DISPLAY.get(role, role)


def telemetry_role(agent_role: str) -> str:
    role = normalize_agent_role(agent_role)
    return TELEMETRY_ROLE.get(role, role)


def reset_model_fallback(workflow_id: str | None = None) -> None:
    """Forget any sticky model-unavailable discoveries.

    Called at the start of each new strategy so the workflow retries the better
    models again; if one is still unavailable the per-strategy skip re-engages for
    the rest of that strategy (see _unavailable_models / _mark_unavailable).
    """
    if workflow_id is None:
        _unavailable_models.clear()
    else:
        _unavailable_models.pop(normalize_workflow_id(workflow_id), None)


def _mark_unavailable(key_workflow_id: str, model: str) -> None:
    """Record that `model` failed for this workflow's current strategy so later
    calls skip straight past it (pay the discovery cost once)."""
    _unavailable_models.setdefault(key_workflow_id, set()).add(model)


def _primary_for_role(agent_role: str) -> str:
    """Role-aware primary model.

    Resolution order: explicit GEMINI_MODEL_<ROLE> -> the role's tier default
    (_BUILDER_MODEL for the four builder roles, _LIGHT_MODEL otherwise).
    """
    role = normalize_agent_role(agent_role)
    override = os.environ.get(f"GEMINI_MODEL_{role.upper()}", "").strip()
    if override:
        return override
    return _BUILDER_MODEL if role in _BUILDER_ROLES else _LIGHT_MODEL


def _role_terminal(agent_role: str) -> str:
    """The terminal (last-resort) rung of a non-builder role's ladder."""
    return _LIGHT_MODEL


def _builder_gemini_chain(head: str, key_workflow_id: str) -> list[str]:
    """Builders' ladder: the head, then GEMINI_BUILDER_FALLBACK_MODELS (by default
    the rest of the shared Gemini chain). Pruned like _model_chain, keeping the
    last rung."""
    ladder: list[str] = []
    for model in [head, *_BUILDER_GEMINI_FALLBACKS]:
        if model and model not in ladder:
            ladder.append(model)
    skip = _skipped_models(key_workflow_id)
    return [m for m in ladder if m not in skip] or [ladder[-1]]


def _model_chain(head: str, key_workflow_id: str, terminal: str | None = None) -> list[str]:
    """Shallow, order-preserving ladder of models to try for this call.

    The ladder is `head` followed by the configured fallback rungs, with the
    `terminal` model (default _LIGHT_MODEL) as the terminal safety net. Models already found unavailable this
    strategy are filtered out, but the LAST rung is always retained so there is
    always something to try.
    """
    ladder: list[str] = []
    for model in [head, *_FALLBACK_MODELS, terminal or _LIGHT_MODEL]:
        if model and model not in ladder:
            ladder.append(model)

    skip = _skipped_models(key_workflow_id)
    pruned = [m for m in ladder if m not in skip]
    if not pruned:
        # Everything is marked unavailable; fall back to the terminal rung so a
        # call is still attempted rather than failing without trying anything.
        pruned = [ladder[-1]]
    return pruned


def _explicit_model_chain(models: list[str] | tuple[str, ...], key_workflow_id: str) -> list[str]:
    """Deduplicate and prune a caller-owned stage ladder.

    Unlike ``_model_chain``, this never injects generic fallbacks. The last
    configured rung is retained if every model was marked unavailable so the
    caller still makes one final attempt instead of silently doing nothing.
    """
    ladder: list[str] = []
    for model in models:
        model = str(model or "").strip()
        if model and model not in ladder:
            ladder.append(model)
    if not ladder:
        raise ValueError("model_chain must contain at least one model")
    skip = _skipped_models(key_workflow_id)
    pruned = [model for model in ladder if model not in skip]
    return pruned or [ladder[-1]]


def _resolve_chain(model: str | None, agent_role: str, key_workflow_id: str) -> list[str]:
    """Decide the model ladder for a call.

    - model is None  -> role-aware default (builder model for builders, light
      otherwise) as the ladder head, with fallbacks.
    - model == GEMINI_MODEL -> "standard mode": the ROLE-AWARE primary is the
      ladder head and still falls back. This is what the loop's
      `--model gemini-3.8-flash` flag is, so builder callers that thread that
      flag through still burn their 3.5-flash-lite budget first (then ladder to
      3.1-flash-lite) rather than being pinned to the threaded value, and
      research/codegen callers still get a fallback instead of dying on one outage.
    - model is some OTHER explicit value -> a hard pin: honored verbatim, no
      laddering (the caller deliberately wants exactly that model).
    """
    if model and model != _DEF_MODEL:
        return [model]
    head = _primary_for_role(agent_role)
    if normalize_agent_role(agent_role) in _BUILDER_ROLES:
        return _builder_gemini_chain(head, key_workflow_id)
    return _model_chain(head, key_workflow_id, terminal=_role_terminal(agent_role))


def api_key(workflow_id: str | None = None, agent_role: str = "architect") -> str | None:
    load_dotenv()
    for name in _key_candidates(agent_role, workflow_id):
        value = os.environ.get(name)
        if value:
            return value
    return None


def configured_agents(workflow_id: str | None = None) -> list[str]:
    load_dotenv()
    return [role for role in LEGACY_AGENT_KEY_ENV if api_key(workflow_id=workflow_id, agent_role=role)]


def missing_agent_keys(workflow_id: str | None = None) -> list[str]:
    load_dotenv()
    return [
        agent_key_name(role, workflow_id=workflow_id)
        for role in LEGACY_AGENT_KEY_ENV
        if not api_key(workflow_id=workflow_id, agent_role=role)
    ]


def available(workflow_id: str | None = None, agent_role: str = "architect") -> bool:
    """True if a real Gemini call could be made (key + package present)."""
    if not api_key(workflow_id=workflow_id, agent_role=agent_role):
        return False
    try:
        import google.genai  # noqa: F401
        return True
    except ImportError:
        return False


def _get_client(workflow_id: str | None, agent_role: str):
    role = normalize_agent_role(agent_role)
    wf = normalize_workflow_id(workflow_id)
    key_name = agent_key_name(role, workflow_id=wf)
    client_key = (wf, role, key_name)
    if client_key not in _clients:
        from google import genai  # lazy
        _clients[client_key] = genai.Client(api_key=api_key(workflow_id=wf, agent_role=role))
    return _clients[client_key]


def _supports_thinking_level(model: str) -> bool:
    """`thinking_level` (LOW/HIGH) is a Gemini-3+ feature. Gemini 2.5/2.0 reject
    it with 400 'Thinking level is not supported for this model' (they use a
    numeric `thinking_budget` instead), so the fallback model must NOT receive
    it. Gate on the major version parsed from the model id."""
    m = re.search(r"gemini-(\d+)", (model or "").lower())
    return bool(m) and int(m.group(1)) >= 3


def _resolve_thinking_level(thinking_level: str | None) -> str | None:
    """A non-empty GEMINI_THINKING_LEVEL env var is a GLOBAL override that wins
    over the per-call-site (per-role) value, so the whole loop can be pinned to
    one level (e.g. HIGH) without editing every call site. Unset/empty keeps the
    per-role default the caller passed."""
    override = os.environ.get("GEMINI_THINKING_LEVEL", "").strip()
    return override or thinking_level


def _thinking_config(types, thinking_level: str | None, model: str | None = None):
    thinking_level = _resolve_thinking_level(thinking_level)
    if not thinking_level or not _supports_thinking_level(model or ""):
        return None
    level = getattr(getattr(types, "ThinkingLevel", object), thinking_level.upper(), None)
    cfg_type = getattr(types, "ThinkingConfig", None)
    if level is None or cfg_type is None:
        return None
    try:
        return cfg_type(thinking_level=level)
    except Exception:  # noqa: BLE001 - SDK compatibility guard
        return None


def _http_options(types):
    retry_type = getattr(types, "HttpRetryOptions", None)
    options_type = getattr(types, "HttpOptions", None)
    if options_type is None:
        return None
    kwargs = {}
    if retry_type is not None:
        kwargs["retry_options"] = retry_type(attempts=max(0, _SDK_RETRY_ATTEMPTS))
    if _REQUEST_TIMEOUT_SECONDS > 0:
        # google-genai/httpx expects milliseconds here.
        kwargs["timeout"] = int(_REQUEST_TIMEOUT_SECONDS * 1000)
    try:
        return options_type(**kwargs)
    except Exception:  # noqa: BLE001 - SDK compatibility guard
        return None


def _usage_counts(resp) -> tuple[int, int]:
    usage = getattr(resp, "usage_metadata", None)
    prompt = int(getattr(usage, "prompt_token_count", 0) or 0)
    candidates = int(getattr(usage, "candidates_token_count", 0) or 0)
    return prompt, candidates


def _estimate_tokens(*parts: str | None) -> int:
    chars = sum(len(part or "") for part in parts)
    # Conservative-ish text estimate; actual usage is logged after the call.
    return max(1, chars // 3 + 256)


def _telemetry_db() -> str:
    return os.environ.get("TELEMETRY_DB", "results.db")


def _rate_bucket(workflow_id: str, agent_role: str, model: str) -> str:
    """
    Bucket limits by (key value, model) without exposing the key.

    Google meters the free tier PER MODEL per project, so one physical key used
    with multiple models (including the Research key's URL and summary ladders)
    legitimately has independent daily budgets. The bucket therefore keys on
    (key_hash, model)
    so each model's RPM/RPD/TPM is tracked separately and a spent 3.5 budget can
    ladder to a still-fresh 3.1 budget. The env ALIAS, role, and workflow are
    still omitted: the same physical key pasted into two variables (or shared by
    two roles) must NOT gain extra quota for the same model.
    """
    key_value = api_key(workflow_id=workflow_id, agent_role=agent_role) or ""
    key_hash = hashlib.sha256(key_value.encode("utf-8")).hexdigest()[:12] if key_value else "missing"
    return f"gemini:{key_hash}:{model or 'unknown'}"


def _progress(message: str) -> None:
    if _PROGRESS:
        print(message, flush=True)


def _post_call_cooldown(workflow_id: str, role_label: str) -> None:
    """Mandatory cooldown immediately after each executed remote request."""
    seconds = max(0.0, _POST_CALL_COOLDOWN_SECONDS)
    if seconds <= 0:
        return
    _progress(
        f"[workflow {workflow_id}] {role_label} post-call cooldown "
        f"{seconds:.0f}s"
    )
    time.sleep(seconds)


def _log_telemetry(
    workflow_id: str,
    agent_role: str,
    model: str,
    prompt_tokens: int = 0,
    candidate_tokens: int = 0,
    duration_ms: float = 0.0,
    status: str = "ok",
    error: str = "",
) -> None:
    try:
        from store import log_runtime_observation, log_system_telemetry
        metric_role = telemetry_role(agent_role)

        log_system_telemetry(
            _telemetry_db(),
            workflow_id=workflow_id,
            agent_role=metric_role,
            model=model,
            prompt_tokens=prompt_tokens,
            candidate_tokens=candidate_tokens,
            duration_ms=duration_ms,
            status=status,
            error=error,
        )
        if duration_ms > 0:
            log_runtime_observation(
                _telemetry_db(),
                stage=f"{metric_role}_generation",
                seconds=duration_ms / 1000.0,
                workflow_id=workflow_id,
            )
    except Exception:
        return


class _ModelUnavailable(RuntimeError):
    """Raised when a model is unavailable at the model level (503/UNAVAILABLE,
    429/quota, 404 not-found). Signals generate() to mark the model unavailable
    for the rest of the strategy and ladder to the next rung WITHOUT wasting
    same-model retries (each retry burns a daily request + a pacing wait)."""


def _is_model_overloaded(msg: str) -> bool:
    """A transient server-side capacity spike (503 UNAVAILABLE / 'overloaded' /
    'high demand'). Google's own message says "Spikes in demand are usually
    temporary. Please try again later.", so this is worth a bounded same-model
    backoff -- unlike an over-quota/not-found outage. This matters most on a
    single-model deployment (empty GEMINI_FALLBACK_MODELS): there is no rung to
    ladder to, so treating a one-off 503 as fatal kills the whole strategy
    (FAILED TO CONVERGE) when a short retry would have carried it through."""
    return any(s in msg for s in ("503", "unavailable", "overloaded", "high demand"))


def _is_model_unavailable(msg: str) -> bool:
    """A hard model-level outage -- over quota (429/RESOURCE_EXHAUSTED) or a
    wrong/absent model (404). Retrying the SAME model is pointless (an over-quota
    key stays over quota and each retry burns another daily request), so ladder
    immediately and mark the model sticky-unavailable for the rest of the
    strategy. A transient 503 is handled by _is_model_overloaded, not here."""
    return any(s in msg for s in (
        "429", "rate", "quota", "resource_exhausted", "404", "not found",
    ))


def _is_daily_quota_exhausted(msg: str) -> bool:
    """A 429 whose quota violation names the per-DAY limit.

    Gemini returns ``quotaId: GenerateRequestsPerDayPerProjectPerModel-FreeTier``
    (with a ``retryDelay`` running to midnight Pacific) for a spent daily quota,
    and a ``...PerMinute...`` id for the rolling-minute limit, which clears on
    its own and must not park the model for the day.
    """
    return any(s in msg for s in ("429", "resource_exhausted")) and "perday" in msg


def _is_grounding_quota_exhausted(msg: str) -> bool:
    """A 429/RESOURCE_EXHAUSTED raised by a GROUNDED (google_search) call.

    Grounding with Google Search is metered as its own project-level daily
    resource, NOT per model: every rung of the URL ladder draws on the same
    bucket. Verified live -- a plain-text call on gemini-3.6-flash succeeds while
    a grounded call on the SAME key and model 429s in ~140ms. Two consequences,
    both handled in generate_grounded():
      * laddering to another model cannot help (each rung just burns a request
        and a pacing wait to rediscover the same exhausted quota), and
      * the model must NOT be marked sticky-unavailable -- it is still perfectly
        usable for plain-text work, and _unavailable_models is SHARED with the
        text path (_explicit_model_chain), so marking it here would blacklist
        the Research Agent's summarization ladder too.
    """
    return any(s in msg for s in ("429", "quota", "resource_exhausted"))


def _is_transient_network(msg: str) -> bool:
    """A brief host/network blip (DNS hiccup, dropped/reset connection, 5xx other
    than 503, request timeout): worth a same-model backoff retry, and NOT sticky
    so a one-off blip does not blacklist an otherwise-good model for the strategy."""
    return any(s in msg for s in (
        "500", "502", "504", "timeout", "connect", "connection",
        "nodename", "getaddrinfo", "name resolution", "reset", "temporarily",
    ))


def _attempt_model(model: str, cfg, *, workflow_id: str, key_workflow_id: str,
                   agent_role: str, prompt: str, estimated_tokens: int,
                   grounded: bool = False):
    """Rate-limited retry loop against a SINGLE model. Raises _ModelUnavailable on
    a model-level outage (caller should ladder + mark sticky) or RuntimeError on
    other failures so the caller can decide whether to try a fallback model.

    Returns the raw SDK response object (not just its text) so callers that need
    more than the text -- e.g. generate_grounded()'s grounding_metadata -- can
    read it without a second call. cfg is caller-built and opaque here, so a cfg
    with `tools=[...]` (grounded search) flows through unchanged."""
    import ratelimit  # lazy: process-shared one-call-per-key/minute budget
    delay = _MIN_INTERVAL
    last_exc: Exception | None = None
    bucket = _rate_bucket(key_workflow_id, agent_role, model)
    # Per-model free-tier caps (Flash-Lite 15/500; Flash 5/20). Each
    # (key, model) bucket is held to its own model's budget
    # so a spent model can ladder to a fresher one on the same key.
    max_rpm, max_rpd, max_tpm = ratelimit.model_limits(model, grounded=grounded)
    role_label = display_role(agent_role) if agent_role != "research" else "Research Agent"
    for attempt in range(_MAX_RETRIES):
        _progress(
            f"[workflow {key_workflow_id}] {role_label} Gemini call "
            f"{attempt + 1}/{_MAX_RETRIES} on {model} waiting for quota "
            f"(est {estimated_tokens} tokens)"
        )
        ratelimit.wait_for_token_budget(
            bucket=bucket,
            estimated_tokens=estimated_tokens,
            max_tokens_per_minute=min(_MAX_TPM, max_tpm),
        )
        # Atomic cross-process reservation. Waiting without reserving would let
        # Workflow A and B start simultaneously when the same physical key was
        # accidentally configured under two aliases. acquire() raises RuntimeError
        # once this model's daily budget (max_rpd) is spent; convert that to
        # _ModelUnavailable so generate() ladders to the next model on the key
        # (e.g. a Builder's exhausted 3.5-flash-lite -> 3.1-flash-lite) instead of
        # aborting the strategy. A fresh Pacific day resets the budget.
        try:
            ratelimit.acquire(
                bucket=bucket,
                max_per_minute=max_rpm,
                max_per_day=max_rpd,
                min_interval=_MIN_INTERVAL,
            )
        except RuntimeError as exc:
            if "daily request budget" in str(exc).lower():
                raise _ModelUnavailable(
                    f"Gemini model {model} daily budget reached: {exc!r}") from exc
            raise
        start = time.monotonic()
        try:
            _progress(
                f"[workflow {key_workflow_id}] {role_label} Gemini request started "
                f"on {model} (timeout {_REQUEST_TIMEOUT_SECONDS:.0f}s)"
            )
            resp = _get_client(key_workflow_id, agent_role).models.generate_content(
                model=model, contents=prompt, config=cfg)
            duration_ms = (time.monotonic() - start) * 1000.0
            prompt_tokens, candidate_tokens = _usage_counts(resp)
            ratelimit.record_token_usage(
                bucket=bucket,
                total_tokens=prompt_tokens + candidate_tokens or estimated_tokens,
            )
            _log_telemetry(
                workflow_id,
                agent_role,
                model,
                prompt_tokens=prompt_tokens,
                candidate_tokens=candidate_tokens,
                duration_ms=duration_ms,
                status="ok",
            )
            _progress(
                f"[workflow {key_workflow_id}] {role_label} Gemini request done "
                f"in {duration_ms / 1000.0:.1f}s"
            )
            _post_call_cooldown(key_workflow_id, role_label)
            return resp
        except Exception as exc:  # noqa: BLE001 - retry transient 429/5xx
            duration_ms = (time.monotonic() - start) * 1000.0
            ratelimit.record_token_usage(bucket=bucket, total_tokens=estimated_tokens)
            last_exc = exc
            _log_telemetry(
                workflow_id,
                agent_role,
                model,
                duration_ms=duration_ms,
                status="error",
                error=repr(exc),
            )
            msg = str(exc).lower()
            _progress(
                f"[workflow {key_workflow_id}] {role_label} Gemini request error "
                f"after {duration_ms / 1000.0:.1f}s: {type(exc).__name__}"
            )
            # Skip the post-call cooldown on the error path: we did not get a
            # response that needs pacing, and the next step (a same-model backoff
            # OR the next rung's acquire(min_interval)) already paces the key.
            # Paying the 60s cooldown here too would just double the wasted wait.
            if _is_model_unavailable(msg):
                # The model itself is over quota / not found. Retrying it just
                # burns another daily request; ladder immediately and remember it.
                if not grounded and _is_daily_quota_exhausted(msg):
                    # Google says the DAY is spent (quota is per project, so the
                    # local count can trail it). Record that in the shared limiter
                    # so no process or later strategy asks again before midnight
                    # Pacific. Grounded 429s are the separate search budget and
                    # must not block this model's text calls.
                    ratelimit.mark_daily_exhausted(bucket, max_rpd)
                raise _ModelUnavailable(
                    f"Gemini model {model} unavailable: {exc!r}") from exc
            overloaded = _is_model_overloaded(msg)
            if overloaded or _is_transient_network(msg):
                if attempt < _MAX_RETRIES - 1:
                    # A 503 demand spike or a network blip is worth riding out on
                    # the SAME model before giving up. Exponential backoff with
                    # jitter so concurrent workers that all hit it do not retry in
                    # lockstep.
                    time.sleep(delay + random.uniform(0.0, delay * 0.5))
                    delay = min(delay * 2, 120)
                    continue
                # Retries exhausted. A capacity spike is still a model-level
                # outage: raise _ModelUnavailable so any configured fallback
                # ladders (and the model is remembered), and park the model for a
                # while so the next strategies do not rediscover it. A plain
                # network blip is not sticky -- fall through to the generic
                # RuntimeError below.
                if overloaded:
                    _park_overloaded(key_workflow_id, model)
                    raise _ModelUnavailable(
                        f"Gemini model {model} unavailable: {exc!r}") from exc
            break
    raise RuntimeError(f"Gemini call failed after retries: {last_exc!r}")


def generate(prompt: str, system: str | None = None, model: str | None = None,
             temperature: float | None = None, transport: Callable | None = None,
             workflow_id: str = "BATON", agent_role: str = "architect",
             thinking_level: str | None = None,
             model_chain: list[str] | tuple[str, ...] | None = None) -> str:
    """
    Return raw text from Gemini for (system, prompt). Honors rate-limit +
    exponential backoff. If `transport` is given it is used instead of the
    network -- the seam for offline/testing.

    The model defaults to the role-aware primary (strong model for code-writing
    roles, lighter model otherwise). Passing GEMINI_MODEL explicitly (as the
    loop's --model flag does) keeps that fallback behavior; only a DIFFERENT
    explicit model is a hard pin. When the primary is unavailable for this
    workflow, the call ladders down GEMINI_FALLBACK_MODELS; the failed model is
    remembered so the rest of the strategy skips straight past it, and the better
    model is retried at the next strategy boundary (reset_model_fallback()).
    """
    agent_role = normalize_agent_role(agent_role)
    if transport is not None:
        selected = (
            _explicit_model_chain(model_chain, normalize_workflow_id(workflow_id))[0]
            if model_chain is not None
            else model or _primary_for_role(agent_role)
        )
        return transport(selected, system, prompt)
    workflow_id = (workflow_id or "BATON").upper()
    key_workflow_id = normalize_workflow_id(workflow_id)
    if not available(workflow_id=key_workflow_id, agent_role=agent_role):
        key_name = agent_key_name(agent_role, workflow_id=key_workflow_id)
        role_label = display_role(agent_role)
        raise RuntimeError(
            f"Gemini unavailable for workflow {key_workflow_id} {role_label}: "
            f"set {key_name} and install google-genai "
            "(pip install google-genai), or pass a transport= for offline use.")

    from google.genai import types  # lazy
    estimated_tokens = _estimate_tokens(system, prompt)
    last_exc: Exception | None = None
    chain = (
        _explicit_model_chain(model_chain, key_workflow_id)
        if model_chain is not None
        else _resolve_chain(model, agent_role, key_workflow_id)
    )
    for idx, candidate in enumerate(chain):
        is_last = idx == len(chain) - 1
        # Build the request config PER model: thinking_level is Gemini-3-only, so
        # the same cfg cannot be reused across primary and a 2.5 fallback (it would
        # 400). Construct it fresh for each candidate.
        cfg_kwargs = {
            "system_instruction": system or None,
            "thinking_config": _thinking_config(types, thinking_level, candidate),
            "http_options": _http_options(types),
        }
        if temperature is not None:
            cfg_kwargs["temperature"] = temperature
        cfg = types.GenerateContentConfig(**cfg_kwargs)
        try:
            resp = _attempt_model(
                candidate,
                cfg,
                workflow_id=workflow_id,
                key_workflow_id=key_workflow_id,
                agent_role=agent_role,
                prompt=prompt,
                estimated_tokens=estimated_tokens,
            )
            return resp.text or ""
        except RuntimeError as exc:
            last_exc = exc
            role_label = (display_role(agent_role)
                          if agent_role != "research" else "Research Agent")
            # Only model-level outages are sticky: remember the dead model so the
            # rest of the strategy skips it (discovery paid once). A transient
            # network blip is NOT remembered -- it should not blacklist an
            # otherwise-good model for the whole strategy.
            if isinstance(exc, _ModelUnavailable) and not is_last:
                _mark_unavailable(key_workflow_id, candidate)
                next_model = chain[idx + 1]
                _progress(
                    f"[workflow {key_workflow_id}] {role_label} model "
                    f"{candidate} unavailable; laddering to {next_model} "
                    f"for the rest of this strategy"
                )
            # Fall through to the next rung (if any); on the last rung the loop
            # ends and we re-raise below.
    raise last_exc if last_exc is not None else RuntimeError("Gemini call failed")


def generate_grounded(prompt: str, *, workflow_id: str = "A", agent_role: str = "research",
                      model: str | None = None,
                      transport: Callable | None = None,
                      model_chain: list[str] | tuple[str, ...] | None = None,
                      max_results: int = 4) -> list[dict]:
    """Google-Search-grounded URL discovery with a stage-specific model ladder.

    By default URL finding tries 3.5 Flash-Lite, then 3.1 Flash-Lite, then falls
    through to the 3.6/3.5/3-preview Flash tier (each its own separate free-tier
    bucket) before giving up, on the same workflow research API key. At most
    ``max_results`` grounding URLs are returned so one four-document research
    batch receives one bounded URL set.
    """
    agent_role = normalize_agent_role(agent_role)
    configured_chain = (
        list(model_chain)
        if model_chain is not None
        else ([model] if model else research_url_models())
    )
    if not configured_chain:
        raise ValueError("URL discovery needs at least one Gemini model")
    if transport is not None:
        result = transport(configured_chain[0], None, prompt)
        return list(result or [])[:max(0, int(max_results))]
    workflow_id = (workflow_id or "BATON").upper()
    key_workflow_id = normalize_workflow_id(workflow_id)
    if not available(workflow_id=key_workflow_id, agent_role=agent_role):
        key_name = agent_key_name(agent_role, workflow_id=key_workflow_id)
        role_label = display_role(agent_role)
        raise RuntimeError(
            f"Gemini unavailable for workflow {key_workflow_id} {role_label}: "
            f"set {key_name} and install google-genai "
            "(pip install google-genai), or pass a transport= for offline use.")

    from google.genai import types  # lazy
    estimated_tokens = _estimate_tokens(None, prompt)
    chain = _explicit_model_chain(configured_chain, key_workflow_id)
    resp = None
    last_exc: Exception | None = None
    for idx, candidate in enumerate(chain):
        cfg = types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            http_options=_http_options(types),
            thinking_config=_thinking_config(types, "medium", candidate),
        )
        try:
            resp = _attempt_model(
                candidate,
                cfg,
                workflow_id=workflow_id,
                key_workflow_id=key_workflow_id,
                agent_role=agent_role,
                prompt=prompt,
                estimated_tokens=estimated_tokens,
                grounded=True,
            )
            break
        except RuntimeError as exc:
            last_exc = exc
            if isinstance(exc, _ModelUnavailable) and _is_grounding_quota_exhausted(str(exc).lower()):
                # Search-grounding quota, not a model outage. Every remaining
                # rung shares that one project-level bucket, so stop laddering
                # immediately and do NOT mark the model unavailable (it still
                # serves plain-text summarization on this very key). The caller
                # (article_search.produce_grounded) parks grounded discovery
                # until midnight Pacific after this single wasted request.
                _progress(
                    f"[workflow {key_workflow_id}] Research Agent grounded search "
                    f"quota exhausted on {candidate}; the Google-Search grounding "
                    "budget is project-wide, so no other model can serve it today"
                )
                break
            if isinstance(exc, _ModelUnavailable) and idx < len(chain) - 1:
                _mark_unavailable(key_workflow_id, candidate)
                _progress(
                    f"[workflow {key_workflow_id}] Research Agent URL model "
                    f"{candidate} unavailable; laddering to {chain[idx + 1]}"
                )
    if resp is None:
        raise last_exc if last_exc is not None else RuntimeError("Gemini URL discovery failed")
    candidates = getattr(resp, "candidates", None) or []
    grounding_metadata = getattr(candidates[0], "grounding_metadata", None) if candidates else None
    chunks = getattr(grounding_metadata, "grounding_chunks", None) or []
    out: list[dict] = []
    for chunk in chunks:
        web = getattr(chunk, "web", None)
        if web is None:
            continue
        out.append({"uri": getattr(web, "uri", "") or "", "title": getattr(web, "title", "") or ""})
    return out[:max(0, int(max_results))]
