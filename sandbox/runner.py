"""
sandbox/runner.py  (SAFETY-CRITICAL)
====================================
LLM-written strategy code can do anything, so it NEVER runs in the orchestrator
process. `run_strategy()` writes the candidate to a temp file and executes a
fixed runner as a child `subprocess` that:

  * sets CPU (and, on Linux, address-space) + file-size rlimits,
  * blocks file writes (RLIMIT_FSIZE = 0),
  * installs an IMPORT DENYLIST so capability modules (`os`, `socket`,
    `subprocess`, `sys`, `ctypes`, ...) cannot be imported by the strategy,
    while the trusted scientific stack's many lazy stdlib imports keep working,
  * NEUTRALIZES the syscall gateways an in-process escape needs -- process
    creation (`os.system`/`fork`/`exec*`/`posix_spawn`, `_posixsubprocess`,
    `_winapi`) and the high-level network constructors -- because a denylist on
    `__import__` alone does NOT stop object-graph traversal (a strategy can
    reach the already-loaded `subprocess.Popen` via
    `(1).__class__.__base__.__subclasses__()` and reach the live `os` module via
    any os-defined function's `__globals__`),
  * removes dangerous builtins (open/exec/eval/compile/input) from the
    strategy's namespace,
  * runs the backtest and prints standardized metrics as JSON to stdout.

HONEST THREAT MODEL: the in-process guards above are the FLOOR, not the ceiling.
CPython cannot fully sandbox arbitrary code in-process -- in particular, file
*reads* (e.g. via `_io.FileIO` reached through the object graph) and raw
`_socket` C-type sockets cannot be reliably blocked without OS-level help. They
DO reliably stop: blocked imports, file *writes* (RLIMIT_FSIZE=0, inherited by
children), runaway CPU/time, and -- after this module's lockdown -- arbitrary
process spawning and the easy `subprocess`-based network-exfil path.

For HARD isolation (the only way to stop file reads + raw sockets) set the env
var `SANDBOX_CMD`, e.g.

    export SANDBOX_CMD="firejail --net=none --private --quiet"
    export SANDBOX_CMD="docker run --rm --network none --read-only -i sandbox-img"

and the child process is launched under it. The brief recommends this for
model-written code; running codegen without it logs a one-time warning.

Strategy contract: the code must define a class named `Strategy_impl`
subclassing `backtesting.Strategy`.
"""
from __future__ import annotations

import inspect
import json
import math
import os
import shlex
import shutil
import subprocess
import sys
import tempfile
import textwrap
import re

import pandas as pd

# The brief's allowlist: what an untrusted strategy may meaningfully USE.
ALLOWED = {"backtesting", "pandas", "numpy", "pandas_ta", "math"}

# Capability-free stdlib that the TRUSTED libraries (pandas/backtesting) import
# lazily at runtime. These can compute/format but cannot touch the OS, files,
# the network, or eval code -- so allowing them does not weaken the boundary.
SAFE_STDLIB = {
    "re", "warnings", "datetime", "numbers", "functools", "itertools",
    "collections", "typing", "bisect", "operator", "decimal", "fractions",
    "copy", "contextlib", "dataclasses", "enum", "abc", "json", "random",
    "statistics", "heapq", "array", "weakref", "string", "textwrap", "time",
    "_strptime", "_thread", "threading", "queue", "gc", "traceback", "types",
    "keyword", "unicodedata", "zoneinfo", "calendar", "locale",
}

# Always-blocked roots -- the real security boundary. Checked FIRST, so even a
# module that also appears elsewhere can never slip through.
DENIED = {
    "os", "sys", "subprocess", "socket", "shutil", "pathlib", "importlib",
    "ctypes", "cffi", "multiprocessing", "asyncio", "signal",
    "requests", "urllib", "http", "ftplib", "smtplib", "telnetlib",
    "pickle", "marshal", "shelve", "dbm", "tempfile", "glob",
    "resource", "pty", "fcntl", "mmap", "code", "codeop", "builtins",
    "ssl", "select", "selectors", "webbrowser", "platform",
    # Low-level C gateways behind os/subprocess/socket/ctypes. They are already
    # loaded by the trusted stack, so denying *fresh* imports here is belt-and-
    # suspenders on top of the runtime lockdown (the lockdown neuters the cached
    # instances; this stops a strategy from `import posix` to get a clean name).
    "posix", "nt", "_posixsubprocess", "_socket", "_winapi", "_ctypes",
}

# Set once we've emitted the "no hard isolation" warning, so a long research run
# (thousands of sandbox calls) logs it a single time instead of per-evaluation.
_WARNED_NO_SANDBOX_CMD = False

_CPU_SECONDS = 30
# RLIMIT_AS caps VIRTUAL address space, not resident memory. numpy>=2 / pandas>=2
# / backtesting>=0.6 reserve a large virtual arena up front (and pthread stacks
# are mmap'd from it), so the brief's original 2 GiB cap makes the modern stack
# fail to even start a thread -> the child dies with SIGKILL on valid strategies.
# 4 GiB of *virtual* space is plenty for the scientific stack while still capping
# a runaway allocation; it costs no real RAM until actually touched (overcommit).
_MEM_BYTES = 4 * 1024 ** 3


def _builtin_bwrap_command(
    *,
    work_dir: str,
    runner_path: str,
    strategy_path: str,
    data_path: str,
    cash: float,
    commission: float,
    mode: str,
    params_json: str,
) -> list[str]:
    """Build the vetted minimal-filesystem Bubblewrap command.

    The generic prefix form cannot safely use Bubblewrap because it does not
    know which temporary runner and data file to mount. ``SANDBOX_CMD=bwrap``
    selects this first-class profile: no host home/repository/tmp, no sibling
    data slices, no network, and a read-only view of only the runtime pieces.
    """
    executable = shutil.which("bwrap")
    if not executable:
        raise RuntimeError("SANDBOX_CMD=bwrap but Bubblewrap is not installed")
    prefix = os.path.realpath(sys.prefix)
    data_source = os.path.realpath(data_path)
    suffix = os.path.splitext(data_source)[1]
    data_target = f"/data/input{suffix}"
    cmd = [
        executable,
        "--unshare-all",
        "--die-with-parent",
        "--new-session",
        "--cap-drop", "ALL",
        "--tmpfs", "/",
        "--proc", "/proc",
        "--dev", "/dev",
        "--tmpfs", "/tmp",
    ]
    for system_path in ("/usr", "/lib", "/lib64"):
        if os.path.exists(system_path):
            cmd.extend(("--ro-bind", system_path, system_path))
    # Dynamic-linker config. On multiarch Debian/Ubuntu the C library lives in
    # /usr/lib/<triplet>/ and is resolved ONLY via /etc/ld.so.cache, so without
    # these the sandboxed interpreter fails to find libc.so.6 at startup. Bind
    # them read-only (they exist on every glibc Linux; absent on musl/macOS,
    # hence the existence guard) so the profile is portable across cloud images.
    for linker_path in ("/etc/ld.so.cache", "/etc/ld.so.conf"):
        if os.path.exists(linker_path):
            cmd.extend(("--ro-bind", linker_path, linker_path))
    if os.path.isdir("/etc/ld.so.conf.d"):
        cmd.extend(("--ro-bind", "/etc/ld.so.conf.d", "/etc/ld.so.conf.d"))
    cmd.extend((
        "--ro-bind", prefix, "/venv",
        "--ro-bind", os.path.realpath(work_dir), "/work",
        "--dir", "/data",
        "--ro-bind", data_source, data_target,
        "--chdir", "/work",
        "/venv/bin/python",
        f"/work/{os.path.basename(runner_path)}",
        f"/work/{os.path.basename(strategy_path)}",
        data_target,
        str(cash),
        str(commission),
        mode,
        params_json,
    ))
    return cmd


def _builtin_docker_command(
    *,
    work_dir: str,
    runner_path: str,
    strategy_path: str,
    data_path: str,
    cash: float,
    commission: float,
    mode: str,
    params_json: str,
    cpu_seconds: int,
    mem_bytes: int,
) -> list[str]:
    """Build the vetted container command for ``SANDBOX_CMD=docker`` (any OS).

    Bubblewrap is Linux-only, so on macOS and Windows the hard-isolation backend is
    a container. Like the bwrap profile this is selected by name (not a generic
    prefix) because Docker needs the runner/strategy/data mounted explicitly and
    must use the *container's* interpreter, never the host one. The container:

      * has no network (``--network none``),
      * has a read-only root filesystem with only a small writable ``/tmp`` tmpfs,
      * mounts only the runner+strategy dir and the single current data slice,
        both read-only -- never the repo, ``.env``, home, or sibling splits,
      * drops all capabilities, blocks privilege escalation, and caps memory,
        CPUs, and PIDs so a runaway strategy cannot exhaust the host.

    The image (default ``tradingbot-sandbox:latest``, override with
    ``SANDBOX_DOCKER_IMAGE``) ships only Python plus the strategy stack; build it
    once with ``python deploy/build_sandbox_image.py``.
    """
    executable = shutil.which("docker")
    if not executable:
        raise RuntimeError(
            "SANDBOX_CMD=docker but the docker CLI is not installed/on PATH "
            "(install Docker Desktop, or Docker Engine on Linux)"
        )
    image = os.environ.get("SANDBOX_DOCKER_IMAGE", "tradingbot-sandbox:latest").strip()
    work_source = os.path.realpath(work_dir)
    data_source = os.path.realpath(data_path)
    suffix = os.path.splitext(data_source)[1]
    data_target = f"/data/input{suffix}"
    # docker accepts a raw byte count for --memory; pin swap to the same value so
    # the limit cannot be sidestepped by swapping.
    mem = str(int(mem_bytes))
    # With native Linux Docker, bind mounts keep host ownership, and the temp dirs
    # are private to the host user, so the image's own user could not read them.
    # Run as the host user there. Never as root: open the runner dir up instead.
    # Docker VMs (macOS, Windows) translate ownership themselves.
    user: list[str] = []
    if sys.platform.startswith("linux"):
        if os.getuid() != 0:
            user = ["--user", f"{os.getuid()}:{os.getgid()}"]
        else:
            os.chmod(work_source, 0o755)
    cmd = [
        executable, "run", "--rm",
        *user,
        "--network", "none",
        "--read-only",
        "--tmpfs", "/tmp:rw,nosuid,nodev,size=512m",
        "--memory", mem, "--memory-swap", mem,
        "--cpus", os.environ.get("SANDBOX_DOCKER_CPUS", "2"),
        "--pids-limit", "256",
        "--cap-drop", "ALL",
        "--security-opt", "no-new-privileges",
        # Trusted I/O (matplotlib/backtesting home + cache) resolves into the
        # writable tmpfs, never the operator's real home.
        "-e", "TQDM_DISABLE=1",
        "-e", "HOME=/tmp",
        "-e", "XDG_CONFIG_HOME=/tmp/.config",
        "-e", "XDG_CACHE_HOME=/tmp/.cache",
        "-e", "MPLCONFIGDIR=/tmp/.mpl",
        "-v", f"{work_source}:/work:ro",
        "-v", f"{data_source}:{data_target}:ro",
        "--workdir", "/work",
        image,
        "python", f"/work/{os.path.basename(runner_path)}",
        f"/work/{os.path.basename(strategy_path)}",
        data_target,
        str(cash),
        str(commission),
        mode,
        params_json,
    ]
    return cmd


_DOCKER_HOST_RESOLVED = False
_DOCKER_HOST_CACHE: str | None = None


def _resolve_docker_host() -> str | None:
    """Best-effort DOCKER_HOST for the per-strategy sandbox subprocess.

    That child runs with ``HOME=/tmp`` (plotting libs resolve a home on import),
    which hides ``~/.docker/config.json`` and its active ``currentContext``. The
    docker CLI then falls back to ``unix:///var/run/docker.sock`` and fails on
    hosts whose daemon lives elsewhere (colima, Docker Desktop). Resolve the
    operator's active endpoint here in the PARENT (real HOME) and pin it via
    DOCKER_HOST in the child so context resolution is bypassed entirely. Cached
    because it shells out to the docker CLI.
    """
    global _DOCKER_HOST_RESOLVED, _DOCKER_HOST_CACHE
    if _DOCKER_HOST_RESOLVED:
        return _DOCKER_HOST_CACHE
    _DOCKER_HOST_RESOLVED = True
    explicit = os.environ.get("DOCKER_HOST")
    if explicit:
        _DOCKER_HOST_CACHE = explicit
        return _DOCKER_HOST_CACHE
    docker = shutil.which("docker")
    if not docker:
        return None
    try:
        ctx = subprocess.run([docker, "context", "show"],
                             capture_output=True, text=True, timeout=10)
        name = (ctx.stdout or "").strip() or "default"
        ins = subprocess.run(
            [docker, "context", "inspect", name, "--format",
             "{{range .Endpoints}}{{.Host}}{{end}}"],
            capture_output=True, text=True, timeout=10)
        host = (ins.stdout or "").strip()
        if host:
            _DOCKER_HOST_CACHE = host
    except Exception:  # noqa: BLE001 - fall back to docker's own default
        _DOCKER_HOST_CACHE = None
    return _DOCKER_HOST_CACHE


def docker_selftest(timeout: float = 30.0) -> tuple[bool, str]:
    """Probe whether the built-in ``docker`` profile can actually run here.

    Returns ``(ok, message)``. Catches the common macOS setup gaps before a run
    starts spawning per-strategy sandboxes: the docker CLI missing, the daemon
    (Docker Desktop) not running, or the sandbox image not built yet.
    """
    executable = shutil.which("docker")
    if not executable:
        return False, "docker CLI not installed; install Docker Desktop (Windows/macOS/Linux) or Docker Engine (Linux)"
    try:
        info = subprocess.run([executable, "info"], capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"docker daemon probe failed to launch: {exc!r}"
    if info.returncode != 0:
        return False, (
            "docker daemon is not reachable -- start Docker Desktop (or your docker service). "
            f"docker said: {(info.stderr or '').strip()[:200]}"
        )
    image = os.environ.get("SANDBOX_DOCKER_IMAGE", "tradingbot-sandbox:latest").strip()
    inspect = subprocess.run(
        [executable, "image", "inspect", image], capture_output=True, text=True, timeout=timeout
    )
    if inspect.returncode != 0:
        return False, (
            f"sandbox image {image!r} not found -- build it once with "
            "`python deploy/build_sandbox_image.py` (or set SANDBOX_DOCKER_IMAGE)."
        )
    return True, "ok"


def bwrap_selftest(timeout: float = 15.0) -> tuple[bool, str]:
    """Probe whether the built-in ``bwrap`` profile can actually run here.

    Returns ``(ok, message)``. This catches the two common Linux failure modes
    before a research run starts spawning per-strategy sandboxes:

      * ``bubblewrap`` not installed, and
      * the kernel refusing an unprivileged user namespace -- the default on
        Ubuntu 23.10+/24.04 (``kernel.apparmor_restrict_unprivileged_userns=1``)
        and on hardened/container hosts -- which makes ``--unshare-all`` fail.
    """
    executable = shutil.which("bwrap")
    if not executable:
        return False, "bubblewrap (bwrap) is not installed; run deploy/setup-ubuntu.sh"
    cmd = [
        executable,
        "--unshare-all",
        "--die-with-parent",
        "--proc", "/proc",
        "--dev", "/dev",
    ]
    for system_path in ("/usr", "/lib", "/lib64"):
        if os.path.exists(system_path):
            cmd.extend(("--ro-bind", system_path, system_path))
    cmd.append("/usr/bin/true")
    try:
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except Exception as exc:  # noqa: BLE001
        return False, f"bwrap probe failed to launch: {exc!r}"
    if result.returncode == 0:
        return True, "ok"
    err = (result.stderr or "").strip()
    lowered = err.lower()
    if any(token in lowered for token in ("namespace", "permission", "userns", "operation not permitted", "clone")):
        return False, (
            "bwrap cannot create an unprivileged user namespace. On Ubuntu "
            "23.10+/24.04 this is blocked by default "
            "(kernel.apparmor_restrict_unprivileged_userns=1). Fix it with "
            "deploy/setup-ubuntu.sh, or run: "
            "sudo sysctl -w kernel.apparmor_restrict_unprivileged_userns=0. "
            f"bwrap said: {err[:200]}"
        )
    return False, f"bwrap probe failed (exit {result.returncode}): {err[:300]}"


def compute_trade_digest(trades_df, worst_n: int = 3) -> dict | None:
    """Summarize a backtesting.py `_trades` DataFrame into a small, JSON-safe
    digest for the reflection loop (Builders 2/4), which otherwise see only
    aggregate IS/OOS metrics and have to guess why a strategy lost trades.

    Per-trade exit reason is inferred from the exit price relative to the
    trade's own SL/TP (direction-aware: a short's stop is ABOVE entry, a
    long's is BELOW): at/beyond SL -> "stop", at/beyond TP -> "tp", otherwise
    -> "signal" (a rule-based exit, or SL/TP simply unset). Missing SL/TP/
    other columns and NaN values degrade gracefully to "signal" rather than
    raising.

    Returns None (never raises) if there are no trades or the frame is
    unusable -- the caller must treat this as best-effort and never let it
    break a real backtest result.

    NOTE: this function is copied verbatim (via `inspect.getsource`) into the
    sandboxed child runner script by `_build_runner` so it can run in the same
    trusted scope as the `bt.run()` call, right after `pandas`/`math` are
    imported there. Keep it self-contained (only `pd`/`math`, both already
    bound in that scope) so the copy stays byte-identical to this source.
    """
    try:
        if trades_df is None or not hasattr(trades_df, "__len__"):
            return None
        n = len(trades_df)
        if n == 0:
            return None
        columns = getattr(trades_df, "columns", [])

        def _col(name, default=float("nan")):
            if name in columns:
                return pd.to_numeric(trades_df[name], errors="coerce")
            return pd.Series([default] * n, index=trades_df.index)

        pnl_pct = _col("ReturnPct", 0.0)
        entry_bar = _col("EntryBar", 0.0)
        exit_bar = _col("ExitBar", 0.0)
        exit_price = _col("ExitPrice")
        size = _col("Size", 1.0)
        sl = _col("SL")
        tp = _col("TP")

        bars_held = exit_bar - entry_bar
        is_long = size.fillna(1.0) >= 0
        has_exit = exit_price.notna()

        is_stop = has_exit & sl.notna() & (
            (is_long & (exit_price <= sl)) | (~is_long & (exit_price >= sl))
        )
        is_tp = ~is_stop & has_exit & tp.notna() & (
            (is_long & (exit_price >= tp)) | (~is_long & (exit_price <= tp))
        )
        is_signal = ~(is_stop | is_tp)

        exit_reasons = {
            "stop": int(is_stop.sum()),
            "tp": int(is_tp.sum()),
            "signal": int(is_signal.sum()),
        }

        def _mean_or_zero(series) -> float:
            try:
                value = float(series.mean())
            except Exception:
                return 0.0
            return value if math.isfinite(value) else 0.0

        wins = pnl_pct[pnl_pct > 0]
        losses = pnl_pct[pnl_pct < 0]

        worst_trades: list[dict] = []
        try:
            ranked = pnl_pct.dropna().sort_values()
            for idx in ranked.index[:max(0, worst_n)]:
                bh = bars_held.get(idx, float("nan"))
                bh_val = int(bh) if bh == bh and math.isfinite(bh) else 0
                worst_trades.append({
                    "return_pct": round(float(pnl_pct.loc[idx]) * 100.0, 4),
                    "bars_held": bh_val,
                })
        except Exception:
            worst_trades = []

        return {
            "exit_reasons": exit_reasons,
            "avg_bars_held": round(_mean_or_zero(bars_held), 2),
            "avg_win_pct": round(_mean_or_zero(wins) * 100.0, 4),
            "avg_loss_pct": round(_mean_or_zero(losses) * 100.0, 4),
            "win_count": int((pnl_pct > 0).sum()),
            "loss_count": int((pnl_pct < 0).sum()),
            "worst_trades": worst_trades,
        }
    except Exception:
        return None


# The runner-script template below re-executes `compute_trade_digest` in the
# sandboxed child, verbatim, so the two stay in perfect sync -- see the
# function's own docstring.
_DIGEST_FN_SRC = inspect.getsource(compute_trade_digest)


def _build_runner(cpu: int, mem: int) -> str:
    return textwrap.dedent('''\
        import sys, json as _json, builtins as _b

        # 1) Resource limits (best-effort; platform dependent) ----------------
        try:
            import resource
            try:
                resource.setrlimit(resource.RLIMIT_CPU, ({cpu}, {cpu}))
            except (ValueError, OSError):
                pass
            # RLIMIT_AS reliably works on Linux; on macOS it makes CPython die
            # at startup, so only set it off-Darwin.
            if not sys.platform.startswith("darwin"):
                try:
                    resource.setrlimit(resource.RLIMIT_AS, ({mem}, {mem}))
                except (ValueError, OSError):
                    pass
        except ImportError:
            resource = None  # Windows: rely on the parent-side timeout

        # 2) Pre-import the TRUSTED heavy stack before locking imports down ---
        import math
        import itertools
        import numpy as np
        import pandas as pd
        try:
            import pandas_ta  # optional indicators
        except Exception:
            # The original `pandas_ta` was removed from PyPI; its maintained
            # numpy>=2 drop-in is `pandas_ta_classic`. Alias it onto the
            # `pandas_ta` name (in sys.modules too) so strategies that
            # `import pandas_ta` keep working through the import guard below.
            try:
                import pandas_ta_classic as pandas_ta
                sys.modules["pandas_ta"] = pandas_ta
            except Exception:
                pandas_ta = None
        from backtesting import Backtest, Strategy
        import backtesting.backtesting as _btcore

        # Our conservative OHLC contract: when a trade's SL and TP are both
        # reachable in one candle, process the protective stop first. Current
        # backtesting.py versions already insert SL orders first; this explicit
        # trusted wrapper makes the behavior independent of library queue order.
        _original_process_orders = _btcore._Broker._process_orders
        def _pessimistic_process_orders(self):
            self.orders.sort(key=lambda order: 0 if order.is_contingent and order.stop else 1)
            return _original_process_orders(self)
        _btcore._Broker._process_orders = _pessimistic_process_orders

        # 2b) Trade-level digest helper (verbatim copy -- see its docstring in
        # sandbox/runner.py for why this is duplicated here instead of
        # imported: the child never imports the trusted parent module).
        {digest_fn}

        # 3) Read data BEFORE the guard (parquet needs to import pyarrow) -----
        data_path = sys.argv[2]
        if data_path.endswith(".parquet"):
            df = pd.read_parquet(data_path)
        else:
            df = pd.read_csv(data_path, index_col=0, parse_dates=True)
        if "MarketMood" not in df.columns or "MarketMA200" not in df.columns:
            _close = pd.to_numeric(df["Close"], errors="coerce")
            _ma200 = _close.rolling(200, min_periods=200).mean().shift(1)
            if isinstance(df.index, pd.DatetimeIndex) and len(df.index) > 1:
                _deltas = df.index.to_series().sort_values().diff().dropna()
                if not _deltas.empty and _deltas.median() < pd.Timedelta(23, unit="h"):
                    _daily_close = _close.resample("1D").last().dropna()
                    _daily_ma = _daily_close.rolling(200, min_periods=200).mean().shift(1)
                    _ma200 = pd.Series(
                        _daily_ma.reindex(df.index.normalize()).to_numpy(), index=df.index
                    )
            df["MarketMA200"] = _ma200
            df["MarketMood"] = np.where(
                _ma200.isna(), "Unknown",
                np.where(_close >= _ma200, "Bull", "Bear")
            )
        cash = float(sys.argv[3]); commission = float(sys.argv[4])

        # Block any file writes now that trusted I/O is done.
        if resource is not None:
            try:
                resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
            except (ValueError, OSError):
                pass

        # 3b) DATA-LEAK GUARD: disable ALL file reads for the UNTRUSTED strategy.
        # The ONE slice the strategy is allowed to see was already loaded into
        # `df` above. An honest backtesting.py strategy never reads a file in
        # init()/next(); blocking the pandas/numpy reader entry points means a
        # model-written strategy cannot "cheat" by reading the OTHER IS/OOS/
        # holdout slices (future data) even if it could guess a path. Imports of
        # alternative readers (pyarrow, h5py, csv, sqlite3, ...) are already
        # rejected at authoring time and by the denylist below; `open` is removed
        # from builtins; this closes the remaining pd/np convenience readers.
        def _blocked_read(*_a, **_k):
            raise PermissionError("sandbox: file reads are disabled (data-leak guard)")
        def _blocked_write(*_a, **_k):
            raise PermissionError("sandbox: file writes are disabled")
        for _rn in [n for n in dir(pd) if n.startswith("read_")]:
            try:
                setattr(pd, _rn, _blocked_read)
            except Exception:
                pass
        for _rn in ("HDFStore", "ExcelFile"):
            if hasattr(pd, _rn):
                try:
                    setattr(pd, _rn, _blocked_read)
                except Exception:
                    pass
        try:
            import pandas.io.parquet as _pqio
            _pqio.read_parquet = _blocked_read
        except Exception:
            pass
        for _rn in ("load", "fromfile", "genfromtxt", "loadtxt", "memmap",
                    "fromregex", "DataSource"):
            if hasattr(np, _rn):
                try:
                    setattr(np, _rn, _blocked_read)
                except Exception:
                    pass
        for _cls_name in ("DataFrame", "Series"):
            _cls = getattr(pd, _cls_name, None)
            if _cls is None:
                continue
            for _wn in ("to_csv", "to_excel", "to_json", "to_pickle",
                        "to_parquet", "to_feather", "to_hdf", "to_sql",
                        "to_stata", "to_latex", "to_markdown"):
                if hasattr(_cls, _wn):
                    try:
                        setattr(_cls, _wn, _blocked_write)
                    except Exception:
                        pass
        for _wn in ("save", "savez", "savez_compressed", "savetxt"):
            if hasattr(np, _wn):
                try:
                    setattr(np, _wn, _blocked_write)
                except Exception:
                    pass

        # 3c) PROCESS + NETWORK LOCKDOWN (defense-in-depth) -------------------
        # The import guard (step 4) stops `import os/subprocess/socket`, but a
        # strategy can still reach already-loaded modules by walking the object
        # graph: e.g. (1).__class__.__base__.__subclasses__() yields the live
        # subprocess.Popen class, and any os-defined function's __globals__ IS
        # the live os module dict. CPython makes this impossible to fully block
        # in-process, so we neutralize the specific syscall gateways an escape
        # needs -- process creation and the high-level socket constructors. An
        # honest backtesting.py `.run()` never spawns a process or opens a
        # socket, so blanking these is invisible to legitimate strategies while
        # closing the two highest-impact escape vectors (arbitrary shell exec
        # and subprocess-based network exfiltration). NOTE: os.system IS
        # posix.system (os re-exports from posix/nt), so we must patch the
        # underlying C modules too -- patching only `os` would leave the real
        # function reachable via the `posix` module.
        def _blocked_proc(*_a, **_k):
            raise PermissionError("sandbox: process creation is disabled")
        def _blocked_net(*_a, **_k):
            raise PermissionError("sandbox: network access is disabled")

        # Dangerous process/exec entry points to blank wherever they live.
        _PROC_FNS = (
            "system", "popen", "fork", "forkpty", "posix_spawn", "posix_spawnp",
            "execv", "execve", "execvp", "execvpe", "execl", "execle", "execlp",
            "execlpe", "spawnv", "spawnve", "spawnvp", "spawnvpe", "spawnl",
            "spawnle", "spawnlp", "spawnlpe", "startfile", "abort",
        )
        # os AND the underlying posix/nt (os re-exports them, same callables).
        for _mname in ("os", "posix", "nt"):
            _m = sys.modules.get(_mname)
            if _m is None:
                continue
            for _fn in _PROC_FNS:
                if hasattr(_m, _fn):
                    try:
                        setattr(_m, _fn, _blocked_proc)
                    except Exception:
                        pass
        # _posixsubprocess.fork_exec is the C gateway subprocess.Popen uses on
        # POSIX; neutering it stops Popen even when the class is reached via
        # __subclasses__() rather than by importing subprocess. _winapi is the
        # Windows equivalent.
        _pxs = sys.modules.get("_posixsubprocess")
        if _pxs is not None and hasattr(_pxs, "fork_exec"):
            try:
                _pxs.fork_exec = _blocked_proc
            except Exception:
                pass
        # CPython 3.14's subprocess binds the C gateway at module load as
        # `subprocess._fork_exec` (via `from _posixsubprocess import fork_exec`),
        # so patching `_posixsubprocess.fork_exec` above no longer reaches the
        # name Popen actually calls. Blank the bound reference too -- Popen is
        # reachable through the object graph without importing subprocess, so its
        # already-loaded module (present whenever the Popen class exists) must be
        # neutered directly. The os.posix_spawn fast path is closed by _PROC_FNS.
        _subp = sys.modules.get("subprocess")
        if _subp is not None:
            for _fn in ("_fork_exec", "_posix_spawn"):
                if hasattr(_subp, _fn):
                    try:
                        setattr(_subp, _fn, _blocked_proc)
                    except Exception:
                        pass
        _wap = sys.modules.get("_winapi")
        if _wap is not None:
            for _fn in ("CreateProcess", "CreateProcessW"):
                if hasattr(_wap, _fn):
                    try:
                        setattr(_wap, _fn, _blocked_proc)
                    except Exception:
                        pass
        # High-level network constructors. Raw _socket C-type sockets cannot be
        # patched in-process (built-in types reject setattr); they are only
        # reachable if `socket` was already imported, and the import guard blocks
        # any fresh import. SANDBOX_CMD --net=none is the real network boundary.
        _sk = sys.modules.get("socket")
        if _sk is not None:
            for _fn in ("socket", "create_connection", "create_server",
                        "socketpair", "fromfd"):
                if hasattr(_sk, _fn):
                    try:
                        setattr(_sk, _fn, _blocked_net)
                    except Exception:
                        pass

        # 4) Install the import denylist for the UNTRUSTED strategy ----------
        # Runtime boundary = DENYLIST of capability modules (OS/file/net/eval).
        # The strategy SOURCE was already restricted to the ALLOWED set at
        # authoring time (builder/codegen.validate_contract). Denylist-at-runtime
        # is what keeps the trusted scientific stack's many lazy stdlib imports
        # working without poking holes for os/sys/subprocess/socket/...
        DENIED = {denied!r}
        _real_import = _b.__import__
        def _guard(name, *a, **k):
            root = name.split(".")[0]
            if root in DENIED:
                raise ImportError("blocked import: " + name)
            return _real_import(name, *a, **k)
        _b.__import__ = _guard

        # Restrict the strategy namespace's builtins (no open/exec/eval/...).
        _safe = dict(vars(_b))
        for _bad in ("open", "exec", "eval", "compile", "input",
                     "breakpoint", "help", "memoryview"):
            _safe.pop(_bad, None)
        _safe["__import__"] = _guard

        ns = {{"__builtins__": _safe, "Strategy": Strategy,
               "pd": pd, "np": np, "math": math}}
        if pandas_ta is not None:
            ns["pandas_ta"] = pandas_ta

        # 5) Exec strategy, backtest, emit standardized metrics --------------
        with open(sys.argv[1], encoding="utf-8") as _f:
            _code = _f.read()
        exec(compile(_code, "<strategy>", "exec"), ns)
        Strat = ns.get("Strategy_impl")
        if Strat is None:
            raise SystemExit("contract error: class Strategy_impl not defined")

        mode = sys.argv[5] if len(sys.argv) > 5 else "metrics"
        try:
            supplied_params = _json.loads(sys.argv[6]) if len(sys.argv) > 6 else {{}}
        except Exception:
            supplied_params = {{}}
        supplied_params = supplied_params if isinstance(supplied_params, dict) else {{}}

        _execution_delay = max(0, int(supplied_params.pop("__execution_delay_bars", 0) or 0))
        _spread_bps = max(0.0, float(supplied_params.pop("__spread_bps", 0.0) or 0.0))
        # Confirmation windows (holdout / global lockbox) are backtested on a slice
        # that PREPENDS warmup bars so indicators are warm at the true window start.
        # Everything before this bar index is warmup only and is excluded from the
        # reported metrics (see the window-scoping step after the run).
        _eval_start_bar = max(0, int(supplied_params.pop("__eval_start_bar__", 0) or 0))
        if _execution_delay:
            _BaseStrat = Strat
            class _DelayedPositionProxy:
                """Queue position.close through the exact same delayed broker path."""
                def __init__(self, actual, owner):
                    self._actual = actual
                    self._owner = owner
                def __bool__(self):
                    return bool(self._actual)
                def __getattr__(self, name):
                    return getattr(self._actual, name)
                def __repr__(self):
                    return repr(self._actual)
                def close(self, portion=1.0):
                    self._owner._delayed_orders.append(
                        (len(self._owner.data) + _execution_delay, "close", (portion,), {{}})
                    )
                    return None
            class _DelayedStrategy(_BaseStrat):
                def init(self):
                    self._delayed_orders = []
                    self._releasing_order = False
                    return super().init()
                def buy(self, *args, **kwargs):
                    if self._releasing_order:
                        return super().buy(*args, **kwargs)
                    self._delayed_orders.append((len(self.data) + _execution_delay, "buy", args, kwargs))
                    return None
                def sell(self, *args, **kwargs):
                    if self._releasing_order:
                        return super().sell(*args, **kwargs)
                    self._delayed_orders.append((len(self.data) + _execution_delay, "sell", args, kwargs))
                    return None
                @property
                def position(self):
                    return _DelayedPositionProxy(Strategy.position.fget(self), self)
                def next(self):
                    due = [row for row in self._delayed_orders if row[0] <= len(self.data)]
                    self._delayed_orders = [row for row in self._delayed_orders if row[0] > len(self.data)]
                    self._releasing_order = True
                    try:
                        for _, side, args, kwargs in due:
                            if side == "close":
                                Strategy.position.fget(self).close(*args, **kwargs)
                            else:
                                getattr(super(), side)(*args, **kwargs)
                    finally:
                        self._releasing_order = False
                    return super().next()
            Strat = _DelayedStrategy

        bt = Backtest(df, Strat, cash=cash, commission=commission, spread=_spread_bps / 10000.0)
        optimized_params = {{}}
        if mode == "optimize":
            raw_ranges = getattr(Strat, "param_ranges", {{}})
            ranges = {{}}
            combinations = 1
            if isinstance(raw_ranges, dict):
                for key, raw_values in raw_ranges.items():
                    if not isinstance(key, str) or not hasattr(Strat, key):
                        continue
                    if not isinstance(raw_values, (list, tuple)):
                        continue
                    values = []
                    for value in raw_values:
                        if isinstance(value, bool) or not isinstance(value, (int, float)):
                            continue
                        if value not in values:
                            values.append(value)
                    if not values:
                        continue
                    # Deterministic full grid, bounded to 48 combinations. We
                    # trim later dimensions rather than sample randomly.
                    allowance = max(1, 48 // combinations)
                    values = values[:min(4, allowance)]
                    ranges[key] = values
                    combinations *= len(values)

            def _objective(series):
                def _metric(name, default=0.0):
                    try:
                        value = float(series[name])
                        return value if np.isfinite(value) else default
                    except Exception:
                        return default
                # Trade-floor alignment (mirrors builder_agent.trade_floor_penalty
                # on the IS side): a param set that trades too rarely fails the
                # viability (IS >= 10) and OOS (~30) trade gates no matter how good
                # its IS Sharpe looks, so push those DOWN instead of rewarding the
                # churn-minimizing overfit the old ">40 trades" penalty selected.
                # IS floor ~20 keeps the OOS ~30 target reachable; only pathological
                # churn far above the gate is discouraged.
                n_trades = _metric("# Trades")
                is_floor = 20.0
                if n_trades >= is_floor:
                    trade_pen = max(0.0, n_trades - 80.0) * 0.002
                else:
                    trade_pen = 2.0 * (is_floor - n_trades) / is_floor
                return (
                    _metric("Sharpe Ratio")
                    + _metric("Return [%]") * 0.01
                    + (_metric("Win Rate [%]") - 50.0) * 0.006
                    - abs(min(0.0, _metric("Max. Drawdown [%]"))) * 0.015
                    - trade_pen
                )

            if ranges:
                keys = list(ranges)
                best_score = float("-inf")
                stats = None
                for values in itertools.product(*(ranges[key] for key in keys)):
                    candidate_params = dict(zip(keys, values))
                    candidate_stats = bt.run(**candidate_params)
                    candidate_score = _objective(candidate_stats)
                    if stats is None or candidate_score > best_score:
                        stats = candidate_stats
                        best_score = candidate_score
                        optimized_params = candidate_params
            else:
                stats = bt.run(**supplied_params)
        else:
            stats = bt.run(**supplied_params)

        # Window-scope the metrics to the post-warmup confirmation window. The
        # strategy ran across [warmup prefix | true window] so its indicators are
        # warm at the window start; recompute every reported statistic over ONLY
        # the window via backtesting's own compute_stats so trade counts, returns
        # and drawdown reflect the untouched-once window, never the (already-seen)
        # warmup prefix. strategy=None keeps compute_stats from indexing indicator
        # arrays that are sized to the full slice, not the window. Any failure here
        # raises out to the child's error handler, which fails the confirmation
        # closed (a discarded finalist) rather than reporting contaminated metrics.
        if _eval_start_bar > 0 and _eval_start_bar < len(df):
            from backtesting._stats import compute_stats as _compute_window_stats
            _win_df = df.iloc[_eval_start_bar:]
            _full_eq = stats.get("_equity_curve")
            _full_tr = stats.get("_trades")
            _win_eq = pd.to_numeric(_full_eq["Equity"], errors="coerce").to_numpy()[_eval_start_bar:]
            _win_tr = _full_tr[_full_tr["EntryBar"] >= _eval_start_bar].copy()
            _win_tr["EntryBar"] = _win_tr["EntryBar"] - _eval_start_bar
            _win_tr["ExitBar"] = _win_tr["ExitBar"] - _eval_start_bar
            stats = _compute_window_stats(_win_tr, _win_eq, _win_df, None, 0.0)
            df = _win_df

        def _g(k, d=0.0):
            try:
                return float(stats[k])
            except Exception:
                return float(d)
        out = {{
            "return_pct": _g("Return [%]"),
            "cagr_pct": _g("CAGR [%]"),
            "sharpe": _g("Sharpe Ratio"),
            "sortino": _g("Sortino Ratio"),
            "calmar": _g("Calmar Ratio"),
            "max_dd_pct": _g("Max. Drawdown [%]"),
            "avg_drawdown_pct": _g("Avg. Drawdown [%]"),
            "max_drawdown_duration": str(stats.get("Max. Drawdown Duration", "")),
            "avg_drawdown_duration": str(stats.get("Avg. Drawdown Duration", "")),
            "win_rate_pct": _g("Win Rate [%]"),
            "num_trades": int(_g("# Trades")),
            "profit_factor": _g("Profit Factor"),
            "best_trade_pct": _g("Best Trade [%]"),
            "worst_trade_pct": _g("Worst Trade [%]"),
            "avg_trade_duration": str(stats.get("Avg. Trade Duration", "")),
            "exposure_pct": _g("Exposure Time [%]"),
            "expectancy_pct": _g("Expectancy [%]"),
            "optimized_params": optimized_params,
        }}
        # Trusted, bounded evidence for finalist robustness. Strategy code never
        # receives these objects and gains no new capability.
        try:
            _curve = stats.get("_equity_curve")
            if _curve is not None and len(_curve):
                _eq = pd.to_numeric(_curve.get("Equity"), errors="coerce").dropna()
                _ret = _eq.pct_change(fill_method=None).replace([np.inf, -np.inf], np.nan).fillna(0.0)
                out["equity_returns"] = [float(x) for x in _ret.iloc[-10000:].to_numpy()]
                _step = max(1, int(math.ceil(len(_eq) / 1500)))
                out["equity_points"] = [
                    {{"ts": str(i), "equity": float(v)}} for i, v in _eq.iloc[:: _step].items()
                ]
        except Exception:
            pass
        try:
            _trades = stats.get("_trades")
            if _trades is not None and len(_trades):
                _rows = []
                for _n, (_, _t) in enumerate(_trades.iloc[:20000].iterrows(), 1):
                    _exit_bar = int(_t.get("ExitBar", 0))
                    _exit_price = float(_t.get("ExitPrice", 0.0))
                    if 0 <= _exit_bar < len(df):
                        _line = float(df["MarketMA200"].iloc[_exit_bar])
                        _mood = "Unknown" if not math.isfinite(_line) else ("Bull" if _exit_price >= _line else "Bear")
                    else:
                        _mood = "Unknown"
                    _rows.append({{
                        "trade_number": _n,
                        "entry_ts": str(_t.get("EntryTime", "")),
                        "exit_ts": str(_t.get("ExitTime", "")),
                        "return_pct": float(_t.get("ReturnPct", 0.0)) * 100.0,
                        "pnl": float(_t.get("PnL", 0.0)),
                        "qty": float(_t.get("Size", 0.0)),
                        "entry_price": float(_t.get("EntryPrice", 0.0)),
                        "bars_held": int(_t.get("ExitBar", 0) - _t.get("EntryBar", 0)),
                        "market_mood": _mood if _mood in ("Bull", "Bear") else "Unknown",
                        "gap_through_stop": bool(
                            pd.notna(_t.get("SL")) and (
                                (float(_t.get("Size", 0.0)) >= 0 and _exit_price < float(_t.get("SL")))
                                or (float(_t.get("Size", 0.0)) < 0 and _exit_price > float(_t.get("SL")))
                            )
                        ),
                    }})
                out["trades"] = _rows
                _bull = [_row for _row in _rows if _row["market_mood"] == "Bull"]
                _bear = [_row for _row in _rows if _row["market_mood"] == "Bear"]
                out["bull_trades"] = len(_bull)
                out["bear_trades"] = len(_bear)
                out["unknown_mood_trades"] = len(_rows) - len(_bull) - len(_bear)
                out["bull_pnl"] = float(sum(_row["pnl"] for _row in _bull))
                out["bear_pnl"] = float(sum(_row["pnl"] for _row in _bear))
                out["bull_return_pct"] = float(sum(_row["return_pct"] for _row in _bull))
                out["bear_return_pct"] = float(sum(_row["return_pct"] for _row in _bear))
                out["bull_bear_profitable"] = bool(_bull and _bear and out["bull_pnl"] > 0 and out["bear_pnl"] > 0)
        except Exception:
            pass
        try:
            _digest = compute_trade_digest(stats.get("_trades"))
            if _digest is not None:
                out["trade_digest"] = _digest
        except Exception:
            pass
        print(_json.dumps(out))
    ''').format(cpu=cpu, mem=mem, denied=DENIED, digest_fn=_DIGEST_FN_SRC)


def _run_child(code_str: str, data_path: str, cash: float, commission: float,
               timeout: int, cpu_seconds: int, mem_bytes: int,
               mode: str, sandbox_id: str = "", params: dict | None = None) -> dict:
    """
    Execute `code_str` against the OHLCV at `data_path` in an isolated child.
    Returns the standardized metric dict, or {"error": "..."} on any failure
    (blocked import, timeout, contract violation, crash). NEVER raises for
    strategy-side problems -- the loop must keep going.
    """
    runner_src = _build_runner(cpu_seconds, mem_bytes)
    # A timed-out container can briefly keep the bind mount open on Windows, where
    # that blocks deletion; a leftover temp dir must not fail the evaluation.
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as d:
        label = re.sub(r"[^A-Za-z0-9_.-]+", "_", sandbox_id or f"pid_{os.getpid()}")[:80]
        sp = os.path.join(d, f"strategy_{label}.py")
        rp = os.path.join(d, f"runner_{label}.py")
        with open(sp, "w", encoding="utf-8") as f:
            f.write(code_str)
        with open(rp, "w", encoding="utf-8") as f:
            f.write(runner_src)

        params_json = json.dumps(params or {}, sort_keys=True)
        cmd = [
            sys.executable, rp, sp, data_path, str(cash), str(commission), mode,
            params_json,
        ]
        wrap = os.environ.get("SANDBOX_CMD", "").strip()
        if wrap.lower() in {"bwrap", "builtin:bwrap"}:
            try:
                cmd = _builtin_bwrap_command(
                    work_dir=d,
                    runner_path=rp,
                    strategy_path=sp,
                    data_path=data_path,
                    cash=cash,
                    commission=commission,
                    mode=mode,
                    params_json=params_json,
                )
            except Exception as exc:  # noqa: BLE001
                return {"error": f"sandbox configuration failed: {exc}"}
        elif wrap.lower() in {"docker", "builtin:docker"}:
            try:
                cmd = _builtin_docker_command(
                    work_dir=d,
                    runner_path=rp,
                    strategy_path=sp,
                    data_path=data_path,
                    cash=cash,
                    commission=commission,
                    mode=mode,
                    params_json=params_json,
                    cpu_seconds=cpu_seconds,
                    mem_bytes=mem_bytes,
                )
            except Exception as exc:  # noqa: BLE001
                return {"error": f"sandbox configuration failed: {exc}"}
        elif wrap:  # externally managed hard isolation (firejail/container/nsjail)
            cmd = shlex.split(wrap) + cmd
        else:
            # No OS-level isolation configured. The in-process guards still block
            # imports, file writes, process spawning and the easy network path,
            # but file reads + raw sockets remain possible (see module docstring).
            # Warn ONCE so an operator running real codegen can opt into
            # SANDBOX_CMD, without spamming the logs on every evaluation.
            global _WARNED_NO_SANDBOX_CMD
            if not _WARNED_NO_SANDBOX_CMD:
                _WARNED_NO_SANDBOX_CMD = True
                print(
                    "[sandbox] WARNING: SANDBOX_CMD is unset -- running LLM code "
                    "with in-process guards only. For hard isolation set e.g. "
                    "SANDBOX_CMD='firejail --net=none --private --quiet'.",
                    file=sys.stderr,
                )

        # TQDM_DISABLE=1 silences backtesting.py's tqdm progress bar so it can't
        # spawn a monitor thread (noisy on stderr, and the thread allocation can
        # trip the address-space rlimit) -- the child only needs to print metrics.
        env = {
            "PATH": os.environ.get("PATH", ""),
            "TQDM_DISABLE": "1",
            # Scientific plotting dependencies resolve a home directory during
            # import. In the built-in bwrap profile this is the isolated tmpfs,
            # never the operator's real home.
            "HOME": "/tmp",
            "XDG_CONFIG_HOME": "/tmp/.config",
            "XDG_CACHE_HOME": "/tmp/.cache",
        }
        if os.name == "nt":
            # Windows cannot start Python (or the docker CLI) without these. The
            # home/cache dirs point into this run's own throwaway directory.
            for name in ("SYSTEMROOT", "SYSTEMDRIVE", "WINDIR", "COMSPEC", "PATHEXT",
                         "PROGRAMDATA", "PROGRAMFILES", "NUMBER_OF_PROCESSORS"):
                if os.environ.get(name):
                    env[name] = os.environ[name]
            env.update({name: d for name in (
                "HOME", "USERPROFILE", "APPDATA", "LOCALAPPDATA", "TEMP", "TMP",
                "XDG_CONFIG_HOME", "XDG_CACHE_HOME")})
        # Preserve the interpreter's import paths so the child finds the libs.
        if os.environ.get("PYTHONPATH"):
            env["PYTHONPATH"] = os.environ["PYTHONPATH"]
        if os.environ.get("VIRTUAL_ENV"):
            env["VIRTUAL_ENV"] = os.environ["VIRTUAL_ENV"]
        # The docker CLI launches the container as the OS-isolation wrapper; with
        # HOME=/tmp above it cannot read the active docker context, so pin the
        # daemon endpoint explicitly (colima/Docker-Desktop sockets, not the
        # empty /var/run/docker.sock). Only the launcher sees this -- the strategy
        # itself runs inside the container, so daemon reachability here does not
        # widen its isolation.
        if wrap.lower() in {"docker", "builtin:docker"}:
            docker_host = _resolve_docker_host()
            if docker_host:
                env["DOCKER_HOST"] = docker_host

        try:
            # Run from the sandbox's own dir (only strategy.py + runner.py live
            # here -- never a data slice), so any relative-path read attempt by
            # the strategy resolves to a data-free directory.
            out = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=timeout, env=env, cwd=d)
        except subprocess.TimeoutExpired:
            return {"error": "timeout"}
        except Exception as exc:  # noqa: BLE001
            return {"error": f"launch failed: {exc!r}"}

        if out.returncode != 0:
            return {"error": (out.stderr or "nonzero exit").strip()[-2000:]}
        line = (out.stdout or "").strip().splitlines()
        if not line:
            return {"error": "no output from sandbox"}
        try:
            return json.loads(line[-1])
        except json.JSONDecodeError:
            return {"error": f"bad sandbox output: {line[-1][:500]}"}


# Real daily-bar strategies live within single-digit annualized Sharpe; values
# beyond this come from a degenerate equity curve (near-zero return variance),
# not from edge. Unclamped they dominate batch means (crypto batches averaged
# IS Sharpe -257), corrupt best/worst-attempt rankings, and feed the builder
# LLMs nonsense feedback.
RATIO_CAP = 10.0


def sanitize_metrics(sb: dict) -> dict:
    """Normalize a sandbox metric dict in place (and return it).

    - Non-finite values become 0.0 (a NaN Sharpe would bind as NULL in SQLite).
    - Sharpe/Sortino are clamped to +/-RATIO_CAP.
    - With zero closed trades there is no evidence of an edge: the risk/trade
      statistics (sharpe, sortino, win rate, expectancy) are zeroed so an
      open-position drift curve cannot rank as a champion. return/drawdown stay:
      they are real facts about the equity curve.
    """
    if not isinstance(sb, dict) or sb.get("error"):
        return sb
    for key in ("return_pct", "sharpe", "sortino", "max_dd_pct",
                "win_rate_pct", "expectancy_pct"):
        try:
            value = float(sb.get(key, 0.0))
        except (TypeError, ValueError):
            value = 0.0
        sb[key] = value if math.isfinite(value) else 0.0
    sb["sharpe"] = max(-RATIO_CAP, min(RATIO_CAP, sb["sharpe"]))
    sb["sortino"] = max(-RATIO_CAP, min(RATIO_CAP, sb["sortino"]))
    try:
        trades = int(sb.get("num_trades", 0))
    except (TypeError, ValueError):
        trades = 0
    sb["num_trades"] = max(0, trades)
    if sb["num_trades"] == 0:
        sb["sharpe"] = sb["sortino"] = 0.0
        sb["win_rate_pct"] = sb["expectancy_pct"] = 0.0
    return sb


def run_strategy(code_str: str, data_path: str, cash: float = 100_000,
                 commission: float = 0.001, timeout: int = 60,
                 cpu_seconds: int = _CPU_SECONDS,
                 mem_bytes: int = _MEM_BYTES,
                 sandbox_id: str = "", optimize: bool = False,
                 params: dict | None = None, eval_start: int = 0) -> dict:
    """
    Execute `code_str` against the OHLCV at `data_path` in an isolated child.
    Returns the standardized metric dict, or {"error": "..."} on any failure
    (blocked import, timeout, contract violation, crash). NEVER raises for
    strategy-side problems -- the loop must keep going.

    ``eval_start`` > 0 marks a confirmation-window run whose data slice PREPENDS
    ``eval_start`` warmup bars; the reported metrics are recomputed over only the
    bars at/after that index so the warmup prefix never leaks into the result.
    Threaded to the child through the same params channel used by the other
    reserved ``__key__`` execution parameters.
    """
    merged = dict(params or {})
    if int(eval_start or 0) > 0:
        merged["__eval_start_bar__"] = int(eval_start)
    return sanitize_metrics(
        _run_child(code_str, data_path, cash, commission, timeout,
                   cpu_seconds, mem_bytes,
                   mode="optimize" if optimize else "metrics",
                   sandbox_id=sandbox_id, params=merged))
