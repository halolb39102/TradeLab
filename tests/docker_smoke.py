"""End-to-end check of SANDBOX_CMD=docker. Needs Docker and the built image.

    python -m tests.docker_smoke
"""
import os
import tempfile

from sandbox.runner import docker_selftest, run_strategy
from tests._strategies import MALICIOUS_OBJGRAPH_POPEN, VALID_SMA, write_ohlcv


def main() -> None:
    os.environ["SANDBOX_CMD"] = "docker"
    ok, message = docker_selftest()
    assert ok, message
    # A home-based dir is visible to Docker setups that run inside a VM.
    with tempfile.TemporaryDirectory(dir=os.path.expanduser("~")) as folder:
        tempfile.tempdir = folder  # the runner's work dir must be visible too
        data_path = write_ohlcv(folder)
        valid = run_strategy(VALID_SMA, data_path, timeout=120)
        assert "error" not in valid, valid
        sentinel = os.path.join(folder, "PWNED")
        run_strategy(MALICIOUS_OBJGRAPH_POPEN.format(sentinel=sentinel), data_path, timeout=120)
        assert not os.path.exists(sentinel), "SANDBOX ESCAPE: host file was created"
    print(f"docker sandbox ok: {valid['num_trades']} trades, escape blocked")


if __name__ == "__main__":
    main()
