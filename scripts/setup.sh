#!/usr/bin/env bash
# Only makes fresh local environments. Never mutates an existing vendor backend.
set -euo pipefail
cd "$(dirname "$0")/.."
command -v srt >/dev/null || { echo 'Install @anthropic-ai/sandbox-runtime first; no unsandboxed fallback.' >&2; exit 1; }
python="${PYTHON:-python3.12}"
"$python" -c 'import sys; assert sys.version_info[:2] == (3,12), "setup requires Python 3.12"'
if [ ! -d .venv ]; then "$python" -m venv .venv; fi
.venv/bin/python -m pip install -e .
if [ "${1:-}" = '--muse' ]; then
  [ ! -e .venv-muse ] || { echo '.venv-muse already exists; refusing to mutate installed backend' >&2; exit 1; }
  "$python" -m venv .venv-muse
  .venv-muse/bin/python -m pip install 'muse-inference==0.1.0rc7'
fi
echo 'Package ready. No model files installed. For Glimmer: set LOCALBENCH_DATA then scripts/download.sh. Inkling requires an external supported vendor environment, not pip auto-install.'
