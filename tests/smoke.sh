#!/usr/bin/env bash
# Run the whole pipeline on made-up data in a throwaway folder.
set -euo pipefail
cd "$(dirname "$0")/.."
PY=$PWD/.venv/bin/python; T=$(mktemp -d); trap 'rm -rf "$T"' EXIT
mkdir -p "$T"/data/{archive,raw}; cp -r src "$T/"
"$PY" tests/make_fake_archive.py "$T/data/archive/a.zip"
"$PY" "$T/src/prepare.py"
"$PY" "$T/src/validate.py" flags
"$PY" "$T/src/embed.py" vit_small_patch14_dinov2.lvd142m dinov2s
"$PY" "$T/src/validate.py" dinov2s
