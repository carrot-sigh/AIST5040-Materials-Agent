#!/usr/bin/env bash
set -eu
# Only these top-level actions consume a key exported by the invoking terminal.
case "${1:-}" in
  auth-status|smoke|start|resume) ;;
  *) unset LLM_AGENT_API_KEY ;;
esac
unset OPENAI_API_KEY CODEX_API_KEY OPENAI_BASE_URL OPENAI_API_BASE MIXROUTE_API_KEY LLM_AGENT_BASE_URL LLM_AGENT_MODEL LLM_AGENT_ACTOR_AUTHORIZATION MADE_REACT_OPENAI_API_KEY
case "$0" in
  */*) mod="$(cd -P -- "${0%/*}" && pwd -P)" ;;
  *) mod="$PWD" ;;
esac
repo="$(cd -- "$mod/../.." && pwd -P)"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 WANDB_MODE=disabled LITELLM_LOCAL_MODEL_COST_MAP=True
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
if [[ "${1:-}" = dry-run ]]; then
  export CUDA_VISIBLE_DEVICES=""
  scratch="$(mktemp -d)"
  trap 'rm -rf -- "$scratch"' EXIT
  export TMPDIR="$scratch" MPLCONFIGDIR="$scratch" DSPY_CACHEDIR="$scratch/dspy" XDG_CACHE_HOME="$scratch"
  "$repo/../.venvs/mattergen/bin/python" -B "$mod/entry.py" "$@"
else
  exec "$repo/../.venvs/mattergen/bin/python" -B "$mod/entry.py" "$@"
fi
