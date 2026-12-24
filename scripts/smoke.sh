#!/usr/bin/env bash
# Real CLI -> SRT -> canned JSONL worker, in a source-only clean copy.
# No model setup/download and no use of legacy experiment files.
set -euo pipefail
cd "$(dirname "$0")/.."
if [ -n "${PYTHON:-}" ];then python="$PYTHON";elif [ -x .venv/bin/python ];then python="$PWD/.venv/bin/python";else python=python3.12;fi
python=$("$python" -c 'import sys; print(sys.executable)')
command -v srt >/dev/null || { echo 'SRT required; no host grading fallback' >&2; exit 1; }
fresh=$(mktemp -d "${TMPDIR:-/tmp}/localbench-smoke.XXXXXX")
trap 'rm -rf "$fresh"' EXIT
for entry in src tests scripts configs pyproject.toml;do cp -R "$entry" "$fresh/";done
cd "$fresh"
export PYTHONPATH="$fresh/src"
"$python" - <<'PY'
import json, pathlib, sys
pathlib.Path('mock.json').write_text(json.dumps({
    'backend': 'jsonl',
    'command': [sys.executable, str(pathlib.Path('tests/fake_worker.py').resolve())],
}))
PY
"$python" -m localbench doctor >doctor.json
"$python" -m localbench eval --config mock.json --level level01 --passes 1 --output runs/a >a-summary.json
"$python" -m localbench eval --config mock.json --level level01 --passes 1 --output runs/b >b-summary.json
"$python" -m localbench compare runs/a runs/b >comparison.json
"$python" -m localbench report runs/a >report.json
# Current safety gate requires observed swap, provided by the macOS sampler.
if [ "$(uname -s)" = Darwin ];then
 "$python" -m localbench profile --config mock.json --concurrency 1 --output runs/profile >profile.json
fi
echo 'Clean-source CLI/SRT smoke passed; synthetic outputs discarded, not benchmark results.'
