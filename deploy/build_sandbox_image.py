#!/usr/bin/env python3
"""Build the container image used by SANDBOX_CMD=docker, on any OS.

    python deploy/build_sandbox_image.py

Run it once, and again after changing sandbox.Dockerfile. SANDBOX_DOCKER_IMAGE
overrides the tag and must match the value the research loop sees.
"""
from __future__ import annotations

import os
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent


def image_name() -> str:
    return os.environ.get("SANDBOX_DOCKER_IMAGE", "").strip() or "tradingbot-sandbox:latest"


def image_exists() -> bool:
    return subprocess.run(
        ["docker", "image", "inspect", image_name()], capture_output=True
    ).returncode == 0


def build() -> None:
    if not shutil.which("docker"):
        raise SystemExit("Docker is not installed: https://docs.docker.com/get-docker/")
    if subprocess.run(["docker", "info"], capture_output=True).returncode != 0:
        raise SystemExit("Docker is not running. Start it, then run this again.")
    print(f"[sandbox-image] building {image_name()}", flush=True)
    subprocess.run(
        ["docker", "build", "-f", str(HERE / "sandbox.Dockerfile"), "-t", image_name(), str(HERE)],
        check=True,
    )
    print("[sandbox-image] done; enable it with SANDBOX_CMD=docker in .env")


if __name__ == "__main__":
    build()
