#!/usr/bin/env bash
# Pinned immutable Muse export. Resumes only a private .part file; never alters a valid final file.
set -euo pipefail
url='https://huggingface.co/meta-models/Muse-Glimmer-1.5-30B-ExecuTorch/resolve/e290bb1556dce9ffc4d90b19ee819ea3b5ad89f9/metal-int4-text/model.pte'
sha='43fa4068d0709a7c430ebed4ed8ee642a3778fc69f6767c6a038d0581ac37a6c'
size=16239454976
data="${LOCALBENCH_DATA:-${XDG_DATA_HOME:-$HOME/.local/share}/localbench}"
mkdir -p "$data"
[ ! -L "$data/glimmer.pte" ] && [ ! -L "$data/glimmer.part" ] || { echo 'Refusing symlink targets' >&2; exit 1; }
mkdir "$data/.glimmer-download.lock" || { echo 'Download already locked; inspect stale lock manually.' >&2; exit 1; }
trap 'rmdir "$data/.glimmer-download.lock"' EXIT
verify() {
  [ "$(wc -c < "$1" | tr -d ' ')" = "$size" ] || return 1
  if command -v sha256sum >/dev/null; then echo "$sha  $1" | sha256sum -c -; else echo "$sha  $1" | shasum -a 256 -c -; fi
}
if [ -f "$data/glimmer.pte" ]; then verify "$data/glimmer.pte"; exit; fi
if [ ! -f "$data/glimmer.part" ] || [ "$(wc -c < "$data/glimmer.part" | tr -d ' ')" -lt "$size" ]; then
  curl --fail --location --proto '=https' --proto-redir '=https' --retry 2 --continue-at - --output "$data/glimmer.part" "$url"
fi
verify "$data/glimmer.part" || { echo 'Hash/size mismatch; preserving .part for inspection, not installing it.' >&2; exit 1; }
mv "$data/glimmer.part" "$data/glimmer.pte"
echo "Verified $data/glimmer.pte; export LOCALBENCH_DATA=$data"
