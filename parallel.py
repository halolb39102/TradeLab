"""
parallel.py
===========
Environment detection plus the single fallback wrapper used by every parallel
block in the system.

Parallel processing here is strictly an OPTIMIZATION. If anything about the
environment is unfavourable -- one core, low memory, an exception inside a
worker -- we silently fall back to the *identical* sequential computation. A
failure in the parallel layer must never crash the strategy-research loop.

Three bottlenecks are parallelised independently, each with its own pool size:
  * article fetching  (I/O-bound)  -> asyncio/aiohttp, see source_scanner.fetch_all
  * universe backtests (CPU-bound) -> multiprocessing.Pool, see harness.evaluate_universe
  * strategy improvement loops (CPU+I/O) -> ProcessPoolExecutor, see
    builder_agent.improve_strategies
"""
from __future__ import annotations

import multiprocessing
import os
from typing import Callable, Sequence, TypeVar

T = TypeVar("T")
R = TypeVar("R")

# Detected once, at import. `multiprocessing.cpu_count()` is what the brief
# expects callers to branch on (4 on the target 5510; 8 here).
CPU_CORES = multiprocessing.cpu_count()
PARALLEL_OK = CPU_CORES >= 2

# Each backtesting.py worker loads a full parquet slice; below this much free
# RAM we refuse to fan out and drop to a single process (sequential).
MIN_FREE_BYTES = 2 * 1024 ** 3

_BANNER_SHOWN = False


# --------------------------------------------------------------------------- #
# Pool sizing -- each bottleneck has a different safe degree of parallelism.   #
# --------------------------------------------------------------------------- #
def fetch_concurrency() -> int:
    """I/O-bound article fetches: up to CPU*4, capped at 24.

    Article fetches are pure network wait, not compute, so CPU count is a weak
    ceiling for them -- the old cap of 8 was throttling the validation stage
    well below what the machine could carry. Politeness is enforced separately
    and per-domain (``source_scanner._fetch_all_async`` spaces requests to one
    per second per host), so raising the GLOBAL width spreads work across more
    hosts at once rather than hitting any single host harder. ``FETCH_CONCURRENCY``
    overrides it.
    """
    override = os.environ.get("FETCH_CONCURRENCY")
    if override:
        try:
            return max(1, int(override))
        except ValueError:
            pass
    return max(1, min(CPU_CORES * 4, 24))


def backtest_pool_size() -> int:
    """CPU-bound universe backtests: leave one core for the orchestrator/Gemini."""
    return max(1, CPU_CORES - 1)


def improve_pool_size() -> int:
    """Whole-strategy improvement loops (CPU + I/O): half the cores."""
    return max(1, CPU_CORES // 2)


def workflow_pool_size() -> int:
    """Two isolated Gemini source workflows: Workflow A and Workflow B."""
    try:
        requested = int(os.environ.get("WORKFLOW_POOL_SIZE", "2"))
    except ValueError:
        requested = 2
    return max(1, min(requested, 2))


def codegen_pool_size() -> int:
    """
    LLM-codegen strategy builds are Gemini-bound. Default to a single worker so
    one strategy/asset build owns the shared Gemini budget; advanced users can
    opt into small parallelism with CODEGEN_POOL_SIZE, still protected by the
    process-shared limiter in ratelimit.py.
    """
    try:
        requested = int(os.environ.get("CODEGEN_POOL_SIZE", "1"))
    except ValueError:
        requested = 1
    return max(1, min(requested, improve_pool_size()))


# --------------------------------------------------------------------------- #
# Memory guard                                                                 #
# --------------------------------------------------------------------------- #
def available_memory_bytes() -> int | None:
    """Available RAM in bytes, or None when psutil is not installed."""
    try:
        import psutil
    except Exception:  # noqa: BLE001 - psutil is optional
        return None
    try:
        return int(psutil.virtual_memory().available)
    except Exception:  # noqa: BLE001
        return None


def memory_ok(min_free: int = MIN_FREE_BYTES) -> bool:
    """True if we have headroom to fan out (or if psutil is unavailable)."""
    avail = available_memory_bytes()
    return True if avail is None else avail >= min_free


def effective_pool_size(requested: int) -> int:
    """
    Clamp a requested pool size to what the machine can actually sustain:
    1 when parallelism is disabled, and 1 when free memory is below the floor
    (logged), otherwise the request bounded by the core count.
    """
    if not PARALLEL_OK:
        return 1
    size = max(1, min(requested, CPU_CORES))
    if size > 1 and not memory_ok():
        free = available_memory_bytes() or 0
        print(
            f"[parallel] low memory ({free / 1024 ** 3:.1f} GiB free < "
            f"{MIN_FREE_BYTES / 1024 ** 3:.0f} GiB) -> sequential fallback"
        )
        return 1
    return size


# --------------------------------------------------------------------------- #
# Startup banner                                                               #
# --------------------------------------------------------------------------- #
def log_startup(force: bool = False) -> None:
    """Print (once) how many cores were detected and whether parallel mode is on."""
    global _BANNER_SHOWN
    if _BANNER_SHOWN and not force:
        return
    _BANNER_SHOWN = True
    mode = "PARALLEL" if PARALLEL_OK else "SEQUENTIAL"
    free = available_memory_bytes()
    mem = f", {free / 1024 ** 3:.1f} GiB RAM free" if free is not None else ""
    print(
        f"[parallel] {CPU_CORES} CPU core(s) detected{mem}; mode={mode} "
        f"(fetch<={fetch_concurrency()}, backtest pool={backtest_pool_size()}, "
        f"workflow pool={workflow_pool_size()}, improve pool={improve_pool_size()}, "
        f"codegen pool={codegen_pool_size()})"
    )


# --------------------------------------------------------------------------- #
# The universal wrapper -- wrap every parallel block in this.                  #
# --------------------------------------------------------------------------- #
def run_parallel_or_sequential(
    fn: Callable[[T], R],
    items: Sequence[T],
    pool_size: int,
) -> list[R]:
    """
    Map `fn` over `items`. Uses a multiprocessing.Pool when parallelism is
    viable, otherwise -- or on ANY failure -- runs the identical computation
    sequentially. `fn` must be a top-level (picklable) callable and each item
    must be picklable.
    """
    items = list(items)
    size = effective_pool_size(pool_size)
    if size <= 1 or len(items) <= 1:
        return [fn(item) for item in items]
    try:
        with multiprocessing.Pool(processes=size) as pool:
            return pool.map(fn, items)
    except Exception as exc:  # noqa: BLE001 - optimization only; never fatal
        print(f"[parallel] pool failed ({exc!r}); falling back to sequential")
        return [fn(item) for item in items]
