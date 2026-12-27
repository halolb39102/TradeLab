"""
DATA-LEAK / look-ahead isolation tests for the sandbox.

The LLM-written strategy must only ever see the ONE slice it is handed. It must
NOT be able to "cheat" by reading a different on-disk slice (the OOS or holdout
file = future data). These tests prove the sandbox's data-leak guard:

  * a strategy that calls pd.read_parquet / np.load on another file is blocked,
  * a relative-path read cannot reach a data directory (cwd is data-free),
  * an honest strategy on its own slice still runs fine.
"""
import os

from sandbox.runner import run_strategy
from tests._strategies import VALID_SMA, write_ohlcv

# A strategy that tries to read a *different* slice (stand-in for the holdout /
# future data) straight off disk during init().
LEAKY_PARQUET = '''
from backtesting import Strategy
import pandas as pd
class Strategy_impl(Strategy):
    def init(self):
        self._stolen = pd.read_parquet(r"{future}")
    def next(self):
        pass
'''

LEAKY_NUMPY = '''
from backtesting import Strategy
import numpy as np
class Strategy_impl(Strategy):
    def init(self):
        self._stolen = np.load(r"{future}", allow_pickle=True)
    def next(self):
        pass
'''

LEAKY_RELATIVE = '''
from backtesting import Strategy
import pandas as pd
class Strategy_impl(Strategy):
    def init(self):
        # Guess a sibling slice by relative path; cwd must be data-free.
        self._stolen = pd.read_parquet("holdout.parquet")
    def next(self):
        pass
'''


def _slices(tmp_path):
    """Write a 'current' slice (allowed) and a 'future' slice (must stay hidden)."""
    cur_dir = tmp_path / "cur"
    fut_dir = tmp_path / "fut"
    cur_dir.mkdir()
    fut_dir.mkdir()
    cur = write_ohlcv(str(cur_dir), n=400)
    fut = write_ohlcv(str(fut_dir), n=400)
    return cur, fut


def test_strategy_cannot_read_future_parquet(tmp_path):
    cur, fut = _slices(tmp_path)
    assert os.path.exists(fut)
    m = run_strategy(LEAKY_PARQUET.format(future=fut), cur, timeout=60)
    assert "error" in m, "reading a future parquet slice must fail"
    assert "disabled" in m["error"], f"blocked by the data-leak guard, got: {m['error']}"


def test_strategy_cannot_read_future_npy(tmp_path):
    cur, fut = _slices(tmp_path)
    m = run_strategy(LEAKY_NUMPY.format(future=fut), cur, timeout=60)
    assert "error" in m, "reading a future .npy must fail"
    assert "disabled" in m["error"], f"blocked by the data-leak guard, got: {m['error']}"


def test_relative_path_read_cannot_reach_data(tmp_path):
    cur, _ = _slices(tmp_path)
    m = run_strategy(LEAKY_RELATIVE, cur, timeout=60)
    assert "error" in m, "relative-path slice read must fail"


def test_honest_strategy_on_its_own_slice_still_runs(tmp_path):
    cur, _ = _slices(tmp_path)
    m = run_strategy(VALID_SMA, cur, timeout=90)
    assert "error" not in m, m
    assert isinstance(m["num_trades"], int)
