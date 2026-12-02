#!/bin/sh
set -eu
base=$(CDPATH= cd -- "$(dirname -- "$0")" && pwd)
project=$(dirname "$(dirname "$base")")
frozen="$project/results/workflow_bench_step2_candidate_Wy0R7VS9/candidate"
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES="" PYTHONPATH="$frozen:$project/src:$project"
export MPLCONFIGDIR="$base/local-mpl"
program=$1
shift
exec "$project/../.venvs/mattergen/bin/python" -B "$base/$program.py" "$@"
