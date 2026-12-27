#!/usr/bin/env python3
"""Start the always-on codegen research loop on Windows, macOS or Linux.

    python start_loop.py                 # production settings
    python start_loop.py --cycles 1      # extra flags are passed to `bot.py loop`

It checks the sandbox before the loop starts: with SANDBOX_CMD=docker (the
default here) it finds a running Docker daemon and builds the sandbox image if it
is missing. With SANDBOX_CMD=bwrap (Linux) Docker is not needed.
"""
from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
LOOP_ARGS = [
    "--model", "gemini-3.8-flash",
    "--max-pages-per-source", "2",
    "--max-sources-per-cycle", "1",
    "--max-docs", "8",
    "--max-trials", "12",
    "--assets-per-strategy", "0",
    "--minutes", "1",
]


def log(message: str) -> None:
    print(f"[start-loop] {message}", flush=True)


def project_python() -> str:
    """The project's .venv interpreter when it exists, else the current one."""
    override = os.environ.get("PYTHON")
    if override:
        return override
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    candidate = ROOT / ".venv" / relative
    return str(candidate) if candidate.exists() else sys.executable


def add_homebrew_to_path() -> None:
    """Services started outside a login shell do not have Homebrew on PATH."""
    if sys.platform != "darwin" or shutil.which("docker"):
        return
    extra = [p for p in ("/opt/homebrew/bin", "/usr/local/bin") if os.path.isdir(p)]
    os.environ["PATH"] = os.pathsep.join([*extra, os.environ.get("PATH", "")])


def docker_ready() -> bool:
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=60).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


def prepare_docker() -> None:
    add_homebrew_to_path()
    if not shutil.which("docker"):
        raise SystemExit(
            "[start-loop] Docker is not installed. Get Docker Desktop from "
            "https://docs.docker.com/get-docker/ (or, on Linux, use SANDBOX_CMD=bwrap)."
        )
    if not docker_ready():
        if not shutil.which("colima"):
            raise SystemExit("[start-loop] Docker is not running. Start Docker, then try again.")
        log("Docker is not running; starting colima")
        subprocess.run(["colima", "start"], check=True)

    from deploy.build_sandbox_image import build, image_exists

    if not image_exists():
        log("sandbox image is missing; building it (first run only)")
        build()


def main() -> int:
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    # Same rules as llm.load_dotenv (exported variables win), but dependency-free:
    # this launcher may run on a system Python before .venv takes over.
    env_file = ROOT / ".env"
    if env_file.exists():
        for raw in env_file.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = raw.strip().partition("=")
            if separator and not key.startswith("#"):
                os.environ.setdefault(key.strip(), value.strip())
    if not os.environ.get("SANDBOX_CMD", "").strip():
        os.environ["SANDBOX_CMD"] = "docker"
    if os.environ["SANDBOX_CMD"].strip().lower() in {"docker", "builtin:docker"}:
        prepare_docker()

    os.environ.setdefault("PYTHONUTF8", "1")
    os.environ["GEMINI_THINKING_LEVEL"] = os.environ.get("GEMINI_THINKING_LEVEL") or "high"
    command = [project_python(), "-u", "bot.py", "loop", "--use-codegen", *LOOP_ARGS, *sys.argv[1:]]
    log("starting the research loop (Ctrl-C to stop)")
    if os.name != "nt":
        # Replace this process, so signals from a service manager reach the loop.
        os.execvp(command[0], command)
    try:
        return subprocess.call(command)
    except KeyboardInterrupt:
        return 130


if __name__ == "__main__":
    raise SystemExit(main())
