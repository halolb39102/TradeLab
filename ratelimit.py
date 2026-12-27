"""Process-shared Gemini request limiter, bucketed per workflow/project key."""
from __future__ import annotations

import json
import os
import tempfile
import threading
import time
from contextlib import contextmanager
from datetime import datetime, timezone
from zoneinfo import ZoneInfo

# Free-tier caps are metered PER MODEL per project by Google, and the daily
# counter resets at midnight Pacific Time. Because a single physical key can be
# used with more than one model in a day (a Builder burns its 3.5-flash-lite RPD
# then falls back to 3.1-flash-lite; the Research key uses a five-model summary
# ladder plus a two-model Flash-Lite URL ladder), each (key, model) pair gets its
# OWN bucket -- see llm._rate_bucket -- and its limits come from model_limits().
# The DEFAULT_* values are the flash-lite tier and act as the fallback for an
# unrecognised model id.
DEFAULT_MAX_PER_MINUTE = int(os.environ.get("GEMINI_MAX_PER_MINUTE", "15"))
DEFAULT_MAX_PER_DAY = int(os.environ.get("GEMINI_MAX_PER_DAY", "500"))
DEFAULT_MAX_TOKENS_PER_MINUTE = int(os.environ.get("GEMINI_MAX_TOKENS_PER_MINUTE", "250000"))

# Per-model free-tier request caps supplied for this runtime. TPM is 250k for
# every rung:
#   * Flash-Lite models: 15 RPM, 500 RPD
#   * Flash models:       5 RPM,  20 RPD
FLASH_LITE_RPM = int(os.environ.get("GEMINI_FLASH_LITE_RPM", "15"))
FLASH_LITE_RPD = int(os.environ.get("GEMINI_FLASH_LITE_RPD", "500"))
FLASH_RPM = int(os.environ.get("GEMINI_FLASH_RPM", os.environ.get("GEMINI_FLASH_25_RPM", "5")))
FLASH_RPD = int(os.environ.get("GEMINI_FLASH_RPD", os.environ.get("GEMINI_FLASH_25_RPD", "20")))
WINDOW_SECONDS = 60.0
PACIFIC = ZoneInfo("America/Los_Angeles")


def model_limits(model: str, grounded: bool = False) -> tuple[int, int, int]:
    """(max_per_minute, max_per_day, max_tokens_per_minute) for a Gemini model.

    Google meters the free tier PER MODEL, so each (key, model) bucket is held to
    that model's caps. Flash-Lite gets 15/500; every non-Lite Flash generation
    (3, 3.5, 3.6, or a legacy 2.5 rung) gets 5/20. The Flash-Lite check runs
    first so a Lite id is not mistaken for plain Flash. ``grounded`` is retained
    for API compatibility; this deployment uses the same caps for text/search.
    """
    low = (model or "").lower()
    if "flash-lite" in low or "flash_lite" in low:
        return FLASH_LITE_RPM, FLASH_LITE_RPD, DEFAULT_MAX_TOKENS_PER_MINUTE
    if "flash" in low:
        return FLASH_RPM, FLASH_RPD, DEFAULT_MAX_TOKENS_PER_MINUTE
    return DEFAULT_MAX_PER_MINUTE, DEFAULT_MAX_PER_DAY, DEFAULT_MAX_TOKENS_PER_MINUTE

# bot.py pins this dir before it redirects TMPDIR for the sandbox, so the parent and
# its worker processes always share one set of budget files.
_STATE_DIR = os.environ.get("GEMINI_RATELIMIT_DIR") or tempfile.gettempdir()
_STATE_PATH = os.path.join(_STATE_DIR, "tradingbot_gemini_ratelimit.json")
_TOKEN_STATE_PATH = os.path.join(_STATE_DIR, "tradingbot_gemini_token_ratelimit.json")
_LOCK_PATH = _STATE_PATH + ".lock"
_local_lock = threading.Lock()  # guards threads within one process

try:
    import fcntl  # POSIX (macOS/Linux)
except ImportError:  # Windows
    fcntl = None
try:
    import msvcrt  # Windows
except ImportError:  # POSIX
    msvcrt = None


@contextmanager
def _budget_lock():
    """Hold the thread lock plus an exclusive cross-process file lock.

    Workflow A and B run in separate processes and share the budget files, so a
    thread lock alone would let them overspend a key. POSIX uses ``flock``;
    Windows locks the first byte of the same file.
    """
    with _local_lock:
        with open(_LOCK_PATH, "a+") as handle:
            if fcntl is not None:
                fcntl.flock(handle, fcntl.LOCK_EX)
                try:
                    yield
                finally:
                    fcntl.flock(handle, fcntl.LOCK_UN)
            elif msvcrt is not None:
                while True:
                    try:
                        handle.seek(0)
                        msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
                        break
                    except OSError:  # held by another process
                        time.sleep(0.02)
                try:
                    yield
                finally:
                    handle.seek(0)
                    msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
            else:
                yield


def _read_state(path: str) -> dict[str, list[float]]:
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except Exception:  # noqa: BLE001 - missing/corrupt -> treat as empty
        return {}
    if isinstance(raw, dict) and "buckets" in raw and isinstance(raw["buckets"], dict):
        return {
            str(bucket): [float(t) for t in calls]
            for bucket, calls in raw["buckets"].items()
            if isinstance(calls, list)
        }
    # Backward compatible with the old single-bucket state shape.
    if isinstance(raw, dict) and isinstance(raw.get("calls"), list):
        return {"default": [float(t) for t in raw.get("calls", [])]}
    return {}


def _write_state(path: str, state: dict[str, list[float]]) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump({"buckets": state}, fh)
        os.replace(tmp, path)  # atomic
    except Exception:  # noqa: BLE001 - never fail a real call over bookkeeping
        pass


def _pacific_midnight_epoch(now: float) -> float:
    pacific_now = datetime.fromtimestamp(now, timezone.utc).astimezone(PACIFIC)
    midnight = pacific_now.replace(hour=0, minute=0, second=0, microsecond=0)
    return midnight.astimezone(timezone.utc).timestamp()


def _prune_calls(calls: list[float], now: float, window: float) -> list[float]:
    day_start = _pacific_midnight_epoch(now)
    oldest_relevant = min(day_start, now - window)
    return [t for t in calls if t >= oldest_relevant]


def _day_calls(calls: list[float], now: float) -> list[float]:
    day_start = _pacific_midnight_epoch(now)
    return [t for t in calls if t >= day_start]


def _reserve_locked(
    max_per_minute: int,
    max_per_day: int,
    window: float,
    bucket: str,
    min_interval: float,
) -> float:
    """Record a call if within budget (return 0), else seconds until a slot frees."""
    now = time.time()
    state = _read_state(_STATE_PATH)
    calls = _prune_calls(state.get(bucket, []), now, window)
    day_count = len(_day_calls(calls, now))
    if max_per_day > 0 and day_count >= max_per_day:
        raise RuntimeError(
            f"Gemini daily request budget reached for {bucket} ({day_count}/{max_per_day}); "
            "the free-tier counter resets at midnight Pacific Time."
        )
    if min_interval > 0 and calls:
        since_last = now - max(calls)
        if since_last < min_interval:
            return min_interval - since_last + 0.01
    minute_calls = [t for t in calls if now - t < window]
    if len(minute_calls) < max_per_minute:
        calls.append(now)
        state[bucket] = calls
        _write_state(_STATE_PATH, state)
        return 0.0
    return window - (now - min(minute_calls)) + 0.01


def _available_locked(
    max_per_minute: int,
    max_per_day: int,
    window: float,
    bucket: str,
    min_interval: float,
) -> float:
    """Return wait seconds until a call can start; does not record the call."""
    now = time.time()
    state = _read_state(_STATE_PATH)
    calls = _prune_calls(state.get(bucket, []), now, window)
    day_count = len(_day_calls(calls, now))
    if max_per_day > 0 and day_count >= max_per_day:
        raise RuntimeError(
            f"Gemini daily request budget reached for {bucket} ({day_count}/{max_per_day}); "
            "the free-tier counter resets at midnight Pacific Time."
        )
    if min_interval > 0 and calls:
        since_last = now - max(calls)
        if since_last < min_interval:
            return min_interval - since_last + 0.01
    minute_calls = [t for t in calls if now - t < window]
    if len(minute_calls) < max_per_minute:
        if state.get(bucket) != calls:
            state[bucket] = calls
            _write_state(_STATE_PATH, state)
        return 0.0
    return window - (now - min(minute_calls)) + 0.01


def _record_locked(bucket: str, window: float = WINDOW_SECONDS) -> None:
    now = time.time()
    state = _read_state(_STATE_PATH)
    calls = _prune_calls(state.get(bucket, []), now, window)
    calls.append(now)
    state[bucket] = calls
    _write_state(_STATE_PATH, state)


def _try_reserve(
    max_per_minute: int,
    max_per_day: int,
    window: float,
    bucket: str,
    min_interval: float,
) -> float:
    with _budget_lock():
        return _reserve_locked(max_per_minute, max_per_day, window, bucket, min_interval)


def _try_available(
    max_per_minute: int,
    max_per_day: int,
    window: float,
    bucket: str,
    min_interval: float,
) -> float:
    with _budget_lock():
        return _available_locked(max_per_minute, max_per_day, window, bucket, min_interval)


def _try_record(bucket: str, window: float = WINDOW_SECONDS) -> None:
    with _budget_lock():
        _record_locked(bucket, window=window)


def acquire(max_per_minute: int = DEFAULT_MAX_PER_MINUTE,
            max_per_day: int = DEFAULT_MAX_PER_DAY,
            window: float = WINDOW_SECONDS,
            bucket: str = "default",
            min_interval: float = 0.0) -> None:
    """Block until issuing one Gemini call stays within `max_per_minute`/`window`."""
    if max_per_minute <= 0:
        return
    guard = 0
    while True:
        wait = _try_reserve(max_per_minute, max_per_day, window, bucket, min_interval)
        if wait <= 0:
            return
        time.sleep(min(wait, window))
        guard += 1
        if guard > 10_000:  # pathological clock/state issue -> don't spin forever
            return


def wait_until_available(max_per_minute: int = DEFAULT_MAX_PER_MINUTE,
                         max_per_day: int = DEFAULT_MAX_PER_DAY,
                         window: float = WINDOW_SECONDS,
                         bucket: str = "default",
                         min_interval: float = 0.0) -> None:
    """
    Block until a Gemini call can start. The call is not counted until
    ``record_call`` is invoked, so per-key cooldown begins after completion.
    """
    if max_per_minute <= 0:
        return
    guard = 0
    while True:
        wait = _try_available(max_per_minute, max_per_day, window, bucket, min_interval)
        if wait <= 0:
            return
        time.sleep(min(wait, window))
        guard += 1
        if guard > 10_000:
            return


def record_call(bucket: str = "default", window: float = WINDOW_SECONDS) -> None:
    """Record one completed outer Gemini SDK call for cooldown/RPM/RPD gauges."""
    _try_record(bucket, window=window)


def _mark_exhausted_locked(bucket: str, max_per_day: int, window: float) -> None:
    now = time.time()
    state = _read_state(_STATE_PATH)
    calls = _prune_calls(state.get(bucket, []), now, window)
    missing = max(0, int(max_per_day) - len(_day_calls(calls, now)))
    if not missing:
        return
    state[bucket] = calls + [now] * missing
    _write_state(_STATE_PATH, state)


def mark_daily_exhausted(bucket: str, max_per_day: int, window: float = WINDOW_SECONDS) -> None:
    """Record that the provider reported this bucket's DAILY quota as spent.

    Google meters the free tier per project, so a key's local count can sit well
    below the cap while the project is already out (seen: a 429 after five calls
    against a 20 RPD cap). Filling today's log to the cap makes ``acquire()``
    refuse the bucket until the next midnight-Pacific reset in every process,
    instead of each new strategy re-spending a request to rediscover the 429.
    """
    if max_per_day <= 0:
        return
    with _budget_lock():
        _mark_exhausted_locked(bucket, max_per_day, window)


def _read_token_state(path: str) -> dict[str, list[list[float]]]:
    try:
        with open(path) as fh:
            raw = json.load(fh)
    except Exception:  # noqa: BLE001
        return {}
    if not isinstance(raw, dict):
        return {}
    out: dict[str, list[list[float]]] = {}
    for bucket, rows in raw.get("buckets", raw).items():
        if not isinstance(rows, list):
            continue
        cleaned = [
            [float(row[0]), float(row[1])]
            for row in rows
            if isinstance(row, list) and len(row) == 2
        ]
        out[str(bucket)] = cleaned
    return out


def _write_token_state(path: str, state: dict[str, list[list[float]]]) -> None:
    tmp = f"{path}.{os.getpid()}.tmp"
    try:
        with open(tmp, "w") as fh:
            json.dump({"buckets": state}, fh)
        os.replace(tmp, path)
    except Exception:  # noqa: BLE001
        pass


def _token_wait_locked(bucket: str, estimated_tokens: int, max_tokens_per_minute: int, window: float) -> float:
    if max_tokens_per_minute <= 0:
        return 0.0
    now = time.time()
    state = _read_token_state(_TOKEN_STATE_PATH)
    rows = [row for row in state.get(bucket, []) if now - row[0] < window]
    used = sum(row[1] for row in rows)
    # A single call larger than the entire per-minute budget can never fit
    # alongside anything; clamping the requirement to the cap lets it through
    # once the window is otherwise clear instead of busy-waiting forever (the
    # estimate is conservative, so the real call usually lands under the cap).
    need = min(max(0, estimated_tokens), max_tokens_per_minute)
    if used + need <= max_tokens_per_minute:
        if state.get(bucket) != rows:
            state[bucket] = rows
            _write_token_state(_TOKEN_STATE_PATH, state)
        return 0.0
    if not rows:
        return window
    return window - (now - min(row[0] for row in rows)) + 0.01


def _record_tokens_locked(bucket: str, total_tokens: int, window: float) -> None:
    now = time.time()
    state = _read_token_state(_TOKEN_STATE_PATH)
    rows = [row for row in state.get(bucket, []) if now - row[0] < window]
    rows.append([now, float(max(0, total_tokens))])
    state[bucket] = rows
    _write_token_state(_TOKEN_STATE_PATH, state)


def wait_for_token_budget(bucket: str = "default",
                          estimated_tokens: int = 0,
                          max_tokens_per_minute: int = DEFAULT_MAX_TOKENS_PER_MINUTE,
                          window: float = WINDOW_SECONDS) -> None:
    """Block until the estimated prompt fits inside this key's rolling TPM budget."""
    if max_tokens_per_minute <= 0:
        return
    guard = 0
    while True:
        with _budget_lock():
            wait = _token_wait_locked(bucket, estimated_tokens, max_tokens_per_minute, window)
        if wait <= 0:
            return
        time.sleep(min(wait, window))
        guard += 1
        if guard > 10_000:
            return


def record_token_usage(bucket: str = "default", total_tokens: int = 0,
                       window: float = WINDOW_SECONDS) -> None:
    """Record completed-call token usage for the rolling TPM gauge."""
    with _budget_lock():
        _record_tokens_locked(bucket, total_tokens, window)
