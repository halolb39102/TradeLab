"""End-to-end check of start_dashboard.py, with and without a results database.

    python -m tests.dashboard_smoke [results.db]

Uses only the standard library, so it runs before requirements.txt is installed.
"""
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PORT = 3917


def check(*extra: str) -> dict:
    process = subprocess.Popen(
        [sys.executable, "start_dashboard.py", "--no-browser", "--port", str(PORT), *extra], cwd=ROOT
    )
    try:
        deadline = time.time() + 300  # the first run installs and builds
        while True:
            assert process.poll() is None, "the launcher exited early"
            assert time.time() < deadline, "the dashboard did not start"
            try:
                with urllib.request.urlopen(f"http://localhost:{PORT}/api/overview", timeout=10) as reply:
                    overview = json.load(reply)
                break
            except OSError:
                time.sleep(1)
        for page in ("", "pipeline", "strategies", "rejected", "telemetry"):
            with urllib.request.urlopen(f"http://localhost:{PORT}/{page}", timeout=30) as reply:
                assert reply.status == 200
        return overview
    finally:
        if os.name == "nt":  # terminate() would leave the Node child running
            subprocess.run(["taskkill", "/F", "/T", "/PID", str(process.pid)], capture_output=True)
        else:
            process.terminate()
        process.wait(timeout=30)


if __name__ == "__main__":
    print("overview:", json.dumps(check(*(["--db", sys.argv[1]] if len(sys.argv) > 1 else [])))[:300])
    time.sleep(1)
    try:
        urllib.request.urlopen(f"http://localhost:{PORT}", timeout=2)
    except OSError:
        print("dashboard smoke ok: started, served pages, stopped cleanly")
    else:
        raise SystemExit("the server is still running after the launcher stopped")
