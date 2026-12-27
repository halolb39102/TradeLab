"""Behaviour that differs between Windows, macOS and Linux."""
import os
import subprocess
import sys

import pytest

import bot
import start_loop
import store


def test_pid_probe_reports_liveness_without_killing_the_process():
    # os.kill(pid, 0) terminates the target on Windows, so the probe must not use it.
    child = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"])
    try:
        assert store._pid_alive(child.pid)
        with pytest.raises(subprocess.TimeoutExpired):
            child.wait(timeout=0.5)
    finally:
        child.kill()
        child.wait()
    assert not store._pid_alive(child.pid)


def test_cli_prints_unicode_to_a_legacy_code_page():
    env = {**os.environ, "PYTHONIOENCODING": "cp1252", "PYTHONUTF8": "0"}
    script = "import bot; bot._use_utf8_output(); print('Sharpe \u2265 0.5 \u2192 ok')"
    done = subprocess.run([sys.executable, "-c", script], capture_output=True, env=env,
                          cwd=os.path.dirname(bot.__file__), timeout=60)
    assert done.returncode == 0, done.stderr
    assert "\u2265 0.5 \u2192" in done.stdout.decode("utf-8")


def test_launcher_uses_the_platform_venv_layout(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHON", raising=False)
    monkeypatch.setattr(start_loop, "ROOT", tmp_path)
    assert start_loop.project_python() == sys.executable
    relative = "Scripts/python.exe" if os.name == "nt" else "bin/python"
    interpreter = tmp_path / ".venv" / relative
    interpreter.parent.mkdir(parents=True)
    interpreter.touch()
    assert start_loop.project_python() == str(interpreter)
