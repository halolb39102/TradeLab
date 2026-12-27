# Minimal container image for the codegen LLM-strategy sandbox (SANDBOX_CMD=docker).
#
# It ships ONLY Python plus the strategy stack the in-sandbox runner imports --
# never the research system, its keys, or cloud SDKs. The runner, strategy code,
# and the single current data slice are bind-mounted read-only at run time; this
# image is immutable and the container runs with no network, a read-only root
# filesystem, dropped capabilities, and memory/CPU/PID caps (see
# sandbox/runner.py::_builtin_docker_command).
#
# Build once:  python deploy/build_sandbox_image.py
FROM python:3.11-slim

# Pinned to the same numpy>=2 / pandas>=2 stack as requirements.txt. pandas-ta
# was pulled from PyPI; pandas-ta-classic is its numpy>=2 drop-in and the runner
# aliases it onto the `pandas_ta` import name. pyarrow lets the runner read the
# parquet data slices; scipy backs several indicators.
RUN pip install --no-cache-dir \
        "numpy>=2" \
        "pandas>=2" \
        "scipy>=1.11" \
        "backtesting>=0.6" \
        "pandas-ta-classic>=0.4" \
        "pyarrow>=15"

# Defense in depth: never run strategy code as root inside the container.
RUN useradd --create-home --uid 10001 sandbox
USER sandbox

# No ENTRYPOINT/CMD: the runner invokes `python /work/runner_*.py ...` explicitly.
