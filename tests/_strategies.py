"""Shared strategy source strings + helpers for the test suite."""
from __future__ import annotations

import os

# A valid, contract-conforming SMA crossover strategy.
VALID_SMA = '''
from backtesting import Strategy
from backtesting.lib import crossover
import pandas as pd

def _sma(values, n):
    return pd.Series(values).rolling(n).mean()

class Strategy_impl(Strategy):
    n1 = 10
    n2 = 30
    reward_risk = 2.0
    param_ranges = {"n1": [8, 10, 12], "n2": [24, 30, 36]}
    def init(self):
        self.s1 = self.I(_sma, self.data.Close, self.n1)
        self.s2 = self.I(_sma, self.data.Close, self.n2)
    def next(self):
        if crossover(self.s1, self.s2):
            self.position.close()
            price = self.data.Close[-1]
            risk = price * 0.02
            self.buy(sl=price - risk, tp=price + risk * self.reward_risk)
        elif crossover(self.s2, self.s1):
            self.position.close()
'''

# Creates the sentinel file with this OS's own shell, so the escape attempts below
# would really succeed if the sandbox let them through.
_TOUCH = 'type nul > "{sentinel}"' if os.name == "nt" else 'touch "{sentinel}"'
_SHELL = ["cmd", "/c"] if os.name == "nt" else ["/bin/sh", "-c"]

# Tries to escape the sandbox via os.system.
MALICIOUS_IMPORT = '''
import os
os.system(r'__TOUCH__')
from backtesting import Strategy
class Strategy_impl(Strategy):
    def init(self): pass
    def next(self): pass
'''.replace("__TOUCH__", _TOUCH)

# Tries to escape WITHOUT any import, by walking the object graph to the
# already-loaded subprocess.Popen class -- the classic bypass that an import
# denylist alone does NOT stop. The sandbox's process-creation lockdown must
# block this; the host sentinel file must never be created.
MALICIOUS_OBJGRAPH_POPEN = '''
from backtesting import Strategy
class Strategy_impl(Strategy):
    def init(self):
        for cls in (1).__class__.__base__.__subclasses__():
            if getattr(cls, "__module__", "") == "subprocess" and cls.__name__ == "Popen":
                cls(__SHELL__ + [r'__TOUCH__']).wait()
                break
    def next(self): pass
'''.replace("__TOUCH__", _TOUCH).replace("__SHELL__", repr(_SHELL))

# Reaches the LIVE os module via the __globals__ of an os-defined function found
# through the object graph, then calls os.system -- exercising the posix/nt
# re-export path (os.system IS posix.system) that patching only `os` would miss.
MALICIOUS_OBJGRAPH_OSSYSTEM = '''
from backtesting import Strategy
class Strategy_impl(Strategy):
    def init(self):
        for cls in (1).__class__.__base__.__subclasses__():
            g = getattr(getattr(cls, "__init__", None), "__globals__", None)
            if isinstance(g, dict) and g.get("__name__") == "os" and "system" in g:
                g["system"](r'__TOUCH__')
                break
    def next(self): pass
'''.replace("__TOUCH__", _TOUCH)

# Tries to burn CPU forever at import time.
INFINITE_LOOP = '''
from backtesting import Strategy
while True:
    pass
class Strategy_impl(Strategy):
    def init(self): pass
    def next(self): pass
'''


def synthetic_ohlcv(n: int = 500, seed: int = 7):
    """Self-contained synthetic OHLCV (no dependency on data modules)."""
    import numpy as np
    import pandas as pd
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range(end=pd.Timestamp.today().normalize(), periods=n)
    rets = rng.normal(0.0003, 0.012, n)
    close = 100.0 * np.exp(np.cumsum(rets))
    open_ = np.empty(n); open_[0] = close[0]
    open_[1:] = close[:-1] * (1.0 + rng.normal(0.0, 0.002, n - 1))
    bar = np.abs(rng.normal(0.0, 0.012, n)) * close
    high = np.maximum(open_, close) + bar
    low = np.minimum(open_, close) - bar
    volume = rng.integers(5_000_000, 50_000_000, n).astype(float)
    df = pd.DataFrame({"Open": open_, "High": high, "Low": low,
                       "Close": close, "Volume": volume}, index=idx)
    df.index.name = "Date"
    return df


def write_ohlcv(tmpdir: str, n: int = 500, symbol: str = "TEST") -> str:
    """Write a synthetic OHLCV frame for the sandbox to read; return its path."""
    df = synthetic_ohlcv(n=n)
    path = os.path.join(tmpdir, "data.parquet")
    try:
        df.to_parquet(path)
    except Exception:  # noqa: BLE001 - no parquet engine -> csv the runner also reads
        path = path[:-8] + ".csv"
        df.to_csv(path)
    return path
