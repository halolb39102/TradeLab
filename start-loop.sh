#!/usr/bin/env bash
# Shortcut for macOS/Linux. The launcher itself is start_loop.py, which works on
# every OS; extra arguments are passed through to `bot.py loop`.
set -euo pipefail
cd "$(dirname "$0")"
PY="${PYTHON:-.venv/bin/python}"
command -v "$PY" >/dev/null 2>&1 || PY="python3"
exec "$PY" start_loop.py "$@"
