#!/usr/bin/env bash
set -euo pipefail

root=$(cd "$(dirname "$0")" && pwd)
run_dir=${1:?Expected run directory containing samples.extxyz}
gpu=${2:?Expected CUDA GPU index}
python=$root/envs/mattergen/bin/python
sample=$run_dir/samples.extxyz
relax_dir=$run_dir
score_dir=$run_dir/evaluation
step_limit=()
if [[ -n ${MATTERSIM_MAX_RELAX_STEPS:-} ]]; then
    limit=$MATTERSIM_MAX_RELAX_STEPS
    if [[ ! $limit =~ ^[1-9][0-9]*$ ]]; then
        printf 'MATTERSIM_MAX_RELAX_STEPS must be a positive integer\n' >&2
        exit 2
    fi
    relax_dir=$run_dir/relaxation-$limit
    score_dir=$run_dir/evaluation-$limit
    step_limit=(--max-relax-steps "$limit")
    mkdir -p "$relax_dir"
fi

export HF_HOME=$root/cache/huggingface
export HF_HUB_OFFLINE=1
export XDG_CACHE_HOME=$root/cache
export CUDA_VISIBLE_DEVICES=$gpu

counts=$("$python" -c 'import json,sys; info=json.load(open(sys.argv[1])); assert info["requested"] == info["written"] + info["invalid"]; print(info["requested"], info["written"])' "$sample.json")
read -r attempted exported <<< "$counts"

relax() {
    local output=$1
    shift
    if [[ ! -f "$output" || ! -f "$output.json" || "$sample" -nt "$output.json" ]]; then
        "$python" -u "$root/evaluate.py" --threads 2 relax \
            --input "$sample" --output "$output" --potential "$root/weights/mattersim-v1.0.0-1M.pth" \
            "${step_limit[@]}" "$@"
    fi
}

shards=("$relax_dir/relaxed.extxyz")
if [[ $exported -le 256 || -f "${shards[0]}.json" ]]; then
    relax "${shards[0]}"
else
    shards=()
    pids=()
    # Schedule independent 128-frame MatterSim batches without changing batch boundaries.
    group_size=$(( (exported + 511) / 512 * 128 ))
    for ((start = 0; start < exported; start += group_size)); do
        stop=$((start + group_size))
        if [[ $stop -gt $exported ]]; then stop=$exported; fi
        shard=$relax_dir/relaxed-$start.extxyz
        shards+=("$shard")
        printf 'Relaxation frames %s–%s, log %s\n' "$start" "$((stop - 1))" "$shard.log"
        relax "$shard" --start "$start" --stop "$stop" > "$shard.log" 2>&1 &
        pids+=("$!")
    done
    status=0
    for pid in "${pids[@]}"; do wait "$pid" || status=1; done
    if [[ $status != 0 ]]; then exit "$status"; fi
fi
printf 'Scoring %s attempted structures with the shared MP2020 reference\n' "$attempted"
"$python" -u "$root/evaluate.py" --threads 2 score \
    --original "$sample" --relaxed "${shards[@]}" --attempted "$attempted" \
    --reference "$root/weights/reference_MP2020correction.gz" --output "$score_dir"
