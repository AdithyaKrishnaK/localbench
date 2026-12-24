#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
command -v srt >/dev/null || { echo 'SRT required; no host fallback' >&2; exit 1; }
python="${PYTHON:-python3.12}"
[ ! -x .venv/bin/python ] || python="${PYTHON:-.venv/bin/python}"
exec "$python" scripts/cpu.py scripts.check-fixtures
