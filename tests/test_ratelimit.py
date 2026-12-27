"""Shared Gemini request limiter."""
import pytest

import ratelimit


def test_model_limits_are_per_model_and_grounding_aware():
    # Flash-Lite: 15 RPM, 500 RPD, 250k TPM.
    assert ratelimit.model_limits("gemini-3.5-flash-lite") == (15, 500, 250_000)
    assert ratelimit.model_limits("gemini-3.1-flash-lite") == (15, 500, 250_000)
    assert ratelimit.model_limits("gemini-2.5-flash-lite") == (15, 500, 250_000)
    # Every plain Flash rung: 5 RPM, 20 RPD, 250k TPM.
    assert ratelimit.model_limits("gemini-3.6-flash") == (5, 20, 250_000)
    assert ratelimit.model_limits("gemini-3.5-flash") == (5, 20, 250_000)
    assert ratelimit.model_limits("gemini-3-flash-preview") == (5, 20, 250_000)
    assert ratelimit.model_limits("gemini-2.5-flash") == (5, 20, 250_000)
    assert ratelimit.model_limits("gemini-2.5-flash", grounded=True) == (5, 20, 250_000)
    # Unknown ids fall back to the operator-configurable DEFAULT_* (flash-lite tier).
    assert ratelimit.model_limits("gemini-4.0-something") == (
        ratelimit.DEFAULT_MAX_PER_MINUTE,
        ratelimit.DEFAULT_MAX_PER_DAY,
        ratelimit.DEFAULT_MAX_TOKENS_PER_MINUTE,
    )


def test_daily_budget_raises_after_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "_STATE_PATH", str(tmp_path / "gemini_state.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "gemini_state.lock"))

    ratelimit.acquire(max_per_minute=100, max_per_day=2)
    ratelimit.acquire(max_per_minute=100, max_per_day=2)
    with pytest.raises(RuntimeError, match="daily request budget"):
        ratelimit.acquire(max_per_minute=100, max_per_day=2)


def test_buckets_have_independent_daily_budgets(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "_STATE_PATH", str(tmp_path / "gemini_state.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "gemini_state.lock"))

    ratelimit.acquire(max_per_minute=100, max_per_day=1, bucket="A:research")
    ratelimit.acquire(max_per_minute=100, max_per_day=1, bucket="B:research")
    with pytest.raises(RuntimeError, match="A:research"):
        ratelimit.acquire(max_per_minute=100, max_per_day=1, bucket="A:research")


def test_min_interval_is_bucket_specific(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "_STATE_PATH", str(tmp_path / "gemini_state.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "gemini_state.lock"))

    sleeps = []
    now = {"t": 1000.0}
    monkeypatch.setattr(ratelimit.time, "time", lambda: now["t"])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now["t"] += seconds

    monkeypatch.setattr(ratelimit.time, "sleep", fake_sleep)

    ratelimit.acquire(max_per_minute=100, max_per_day=10, bucket="architect", min_interval=60)
    ratelimit.acquire(max_per_minute=100, max_per_day=10, bucket="debugger", min_interval=60)
    ratelimit.acquire(max_per_minute=100, max_per_day=10, bucket="architect", min_interval=60)

    assert sleeps


def test_completion_based_cooldown_is_bucket_specific(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "_STATE_PATH", str(tmp_path / "gemini_state.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "gemini_state.lock"))

    sleeps = []
    now = {"t": 1000.0}
    monkeypatch.setattr(ratelimit.time, "time", lambda: now["t"])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now["t"] += seconds

    monkeypatch.setattr(ratelimit.time, "sleep", fake_sleep)

    ratelimit.wait_until_available(max_per_minute=100, max_per_day=10, bucket="architect", min_interval=60)
    now["t"] += 20
    ratelimit.record_call(bucket="architect")
    now["t"] += 10
    ratelimit.wait_until_available(max_per_minute=100, max_per_day=10, bucket="debugger", min_interval=60)
    ratelimit.wait_until_available(max_per_minute=100, max_per_day=10, bucket="architect", min_interval=60)

    assert sleeps == pytest.approx([50.01])


def test_token_budget_waits_per_bucket(tmp_path, monkeypatch):
    monkeypatch.setattr(ratelimit, "_TOKEN_STATE_PATH", str(tmp_path / "gemini_token_state.json"))
    monkeypatch.setattr(ratelimit, "_LOCK_PATH", str(tmp_path / "gemini_state.lock"))

    sleeps = []
    now = {"t": 1000.0}
    monkeypatch.setattr(ratelimit.time, "time", lambda: now["t"])

    def fake_sleep(seconds):
        sleeps.append(seconds)
        now["t"] += seconds

    monkeypatch.setattr(ratelimit.time, "sleep", fake_sleep)

    ratelimit.record_token_usage(bucket="builder1A", total_tokens=90, window=60)
    ratelimit.wait_for_token_budget(bucket="builder1B", estimated_tokens=90, max_tokens_per_minute=100, window=60)
    ratelimit.wait_for_token_budget(bucket="builder1A", estimated_tokens=20, max_tokens_per_minute=100, window=60)

    assert sleeps == pytest.approx([60])


def test_research_chain_top_rungs_get_flash_limits():
    assert ratelimit.model_limits("gemini-3.8-flash") == (5, 20, 250_000)
    assert ratelimit.model_limits("gemini-3.7-flash") == (5, 20, 250_000)


def test_budget_lock_excludes_other_processes(tmp_path, monkeypatch):
    """Two processes sharing one key must never both count the same free slot."""
    import subprocess
    import sys
    from pathlib import Path

    counter = tmp_path / "counter"
    counter.write_text("0", encoding="utf-8")
    script = (
        "import sys, ratelimit\n"
        "from pathlib import Path\n"
        "ratelimit._LOCK_PATH = sys.argv[1]\n"
        "counter = Path(sys.argv[2])\n"
        "for _ in range(200):\n"
        "    with ratelimit._budget_lock():\n"
        "        counter.write_text(str(int(counter.read_text()) + 1))\n"
    )
    workers = [
        subprocess.Popen([sys.executable, "-c", script, str(tmp_path / "lock"), str(counter)],
                         cwd=Path(ratelimit.__file__).parent)
        for _ in range(4)
    ]
    assert [worker.wait(timeout=60) for worker in workers] == [0] * 4
    assert counter.read_text(encoding="utf-8") == "800"
