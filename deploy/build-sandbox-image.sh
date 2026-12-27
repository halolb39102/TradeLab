#!/usr/bin/env bash
# Shortcut for macOS/Linux; see build_sandbox_image.py, which works on every OS.
exec python3 "$(dirname "$0")/build_sandbox_image.py"
