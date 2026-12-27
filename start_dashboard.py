#!/usr/bin/env python3
"""Start the dashboard on Windows, macOS or Linux.

    python start_dashboard.py           # open it on this computer
    python start_dashboard.py --share   # also create a temporary public link

Needs only Python and Node.js: the first run installs the dashboard's packages and
builds it, and later runs start straight away. It is served to this computer only.
--share adds a password-protected link through a Cloudflare quick tunnel, which
works while this command is running.
"""
from __future__ import annotations

import argparse
import os
import re
import secrets
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
import webbrowser
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DASHBOARD = ROOT / "dashboard"
MIN_NODE = 20
CLOUDFLARED_HELP = (
    "https://developers.cloudflare.com/cloudflare-one/connections/connect-networks/downloads/"
)
USER_VAR, PASS_VAR = "DASHBOARD_BASIC_AUTH_USER", "DASHBOARD_BASIC_AUTH_PASS"


def log(message: str) -> None:
    print(f"[dashboard] {message}", flush=True)


def find_node() -> str:
    node = shutil.which("node")
    if not node or not shutil.which("npm"):
        raise SystemExit("[dashboard] Node.js is not installed. Get it from https://nodejs.org/")
    version = subprocess.run([node, "--version"], capture_output=True, text=True).stdout.strip()
    match = re.match(r"v(\d+)", version)
    if not match or int(match[1]) < MIN_NODE:
        raise SystemExit(
            f"[dashboard] Node.js {MIN_NODE} or newer is needed (found {version or 'unknown'}). "
            "Update it from https://nodejs.org/"
        )
    return node


def npm(*args: str) -> None:
    # which() finds npm.cmd on Windows, where a bare "npm" cannot be launched.
    result = subprocess.run([shutil.which("npm"), *args], cwd=DASHBOARD)
    if result.returncode != 0:
        raise SystemExit(f"[dashboard] `npm {' '.join(args)}` failed; see the messages above.")


def newer_than(marker: Path, sources: list[Path]) -> bool:
    """True when the marker is missing or any source file changed after it."""
    if not marker.exists():
        return True
    built = marker.stat().st_mtime
    return any(source.stat().st_mtime > built for source in sources if source.is_file())


def build_sources() -> list[Path]:
    files = [p for p in DASHBOARD.iterdir() if p.suffix in {".json", ".mjs", ".ts"}]
    files = [p for p in files if p.name != "next-env.d.ts"]
    files += DASHBOARD.glob(".env*")
    for folder in ("app", "components", "lib", "public"):
        files += (DASHBOARD / folder).rglob("*")
    return files


def prepare(rebuild: bool) -> None:
    if newer_than(DASHBOARD / "node_modules" / ".package-lock.json", [DASHBOARD / "package-lock.json"]):
        log("installing packages (first run only)")
        npm("ci")
    if rebuild or newer_than(DASHBOARD / ".next" / "BUILD_ID", build_sources()):
        log("building")
        npm("run", "build")


def port_is_free(port: int) -> bool:
    for family, host in ((socket.AF_INET, "127.0.0.1"), (socket.AF_INET6, "::1")):
        try:
            with socket.socket(family, socket.SOCK_STREAM) as probe:
                probe.settimeout(0.5)
                if probe.connect_ex((host, port)) == 0:
                    return False
        except OSError:  # this address family is not available
            continue
    return True


def choose_port(wanted: int) -> int:
    for port in range(wanted, wanted + 20):
        if port_is_free(port):
            if port != wanted:
                log(f"port {wanted} is in use, using {port}")
            return port
    raise SystemExit(f"[dashboard] ports {wanted}-{wanted + 19} are all in use; pass --port")


def wait_until_ready(url: str, server: subprocess.Popen, timeout: float = 60) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        if server.poll() is not None:
            raise SystemExit("[dashboard] the server stopped; see the messages above.")
        try:
            urllib.request.urlopen(url, timeout=5).close()
            return
        except urllib.error.HTTPError as error:
            if error.code == 401:  # password protection is on, so it is up
                return
            time.sleep(0.5)
        except OSError:
            time.sleep(0.5)
    raise SystemExit("[dashboard] the server did not start in time.")


def ensure_password(env: dict[str, str]) -> None:
    """Never publish without a password: use the configured one or make one up."""
    local = DASHBOARD / ".env.local"
    configured = dict(os.environ)
    if local.exists():
        for line in local.read_text(encoding="utf-8-sig").splitlines():
            key, separator, value = line.strip().partition("=")
            if separator:
                configured.setdefault(key.strip(), value.strip().strip("\"'"))
    if configured.get(USER_VAR) and configured.get(PASS_VAR):
        log(f"the public link uses your {USER_VAR} and {PASS_VAR}")
        return
    env[USER_VAR], env[PASS_VAR] = "tradelab", secrets.token_urlsafe(12)
    log(f"sign in with user {env[USER_VAR]} and password {env[PASS_VAR]}")


def start_tunnel(port: int) -> subprocess.Popen:
    tunnel = subprocess.Popen(
        # An empty config keeps an existing ~/.cloudflared/config.yml out of it.
        [shutil.which("cloudflared"), "tunnel", "--config", os.devnull,
         "--url", f"http://127.0.0.1:{port}"],
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True, encoding="utf-8", errors="replace",
    )

    def announce() -> None:
        shown = False
        for line in tunnel.stdout:  # keep reading, or a full pipe would stall it
            found = re.search(r"https://(?!api\.)[a-z0-9-]+\.trycloudflare\.com", line)
            if found and not shown:
                shown = True
                log(f"public link: {found[0]} (can take a minute to work)")
        if not shown:
            log("cloudflared stopped without creating a public link")

    threading.Thread(target=announce, daemon=True).start()
    return tunnel


def main() -> int:
    parser = argparse.ArgumentParser(description="Start the TradeLab dashboard.")
    parser.add_argument("--port", type=int, default=3000)
    parser.add_argument("--db", type=Path, help="results database (default: results.db in this folder)")
    parser.add_argument("--share", action="store_true",
                        help="also create a temporary, password-protected public link")
    parser.add_argument("--no-browser", action="store_true", help="do not open a browser")
    parser.add_argument("--rebuild", action="store_true", help="build again even if nothing changed")
    args = parser.parse_args()

    node = find_node()
    if args.share and not shutil.which("cloudflared"):
        raise SystemExit(f"[dashboard] --share needs cloudflared: {CLOUDFLARED_HELP}")
    env = dict(os.environ)
    if args.db:
        if not args.db.is_file():
            raise SystemExit(f"[dashboard] no database at {args.db}")
        env["DASHBOARD_DB"] = str(args.db.resolve())
    prepare(args.rebuild)
    if not env.get("DASHBOARD_DB") and not (ROOT / "results.db").exists():
        log("no results yet; run `python bot.py cycle --offline` to create some")
    if args.share:
        ensure_password(env)

    port = choose_port(args.port)
    url = f"http://localhost:{port}"
    # A service manager's stop signal must take the server and tunnel down too.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(0))
    children: list[subprocess.Popen] = []
    try:
        server = subprocess.Popen(
            [node, str(DASHBOARD / "node_modules" / "next" / "dist" / "bin" / "next"),
             "start", "-H", "127.0.0.1", "-p", str(port)],
            cwd=DASHBOARD, env=env,
        )
        children.append(server)
        wait_until_ready(f"http://127.0.0.1:{port}/", server)
        log(f"ready at {url} (Ctrl-C to stop)")
        if args.share:
            children.append(start_tunnel(port))
        if not args.no_browser:
            webbrowser.open(url)
        return server.wait()
    except KeyboardInterrupt:
        return 0
    finally:
        for child in children:
            if child.poll() is None:
                child.terminate()
        for child in children:
            try:
                child.wait(timeout=10)
            except subprocess.TimeoutExpired:
                child.kill()


if __name__ == "__main__":
    raise SystemExit(main())
