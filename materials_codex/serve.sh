#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="$PWD:$PWD/src"
exec ../.venvs/mattergen/bin/python -B -m materials_codex.server "$@"
