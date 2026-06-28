#!/usr/bin/env bash
set -euo pipefail

if command -v python.exe >/dev/null 2>&1; then
  PYTHON_BIN="python.exe"
else
  PYTHON_BIN="${PYTHON:-python}"
fi

PYTHONPATH=. "$PYTHON_BIN" -m pytest -q
