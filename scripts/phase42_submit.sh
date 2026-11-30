#!/usr/bin/env bash
# The prior Seed102 systemd/cgroup/watchdog boundary, applied only to a new dev run.
set -euo pipefail
cd "$(dirname "$0")/.."
out="$(realpath -m "${1:?choose a fresh results/phase42_dev_seed94201_NAME}")"
[[ "$(dirname "$out")" == "$PWD/results" && "$(basename "$out")" == phase42_dev_seed94201_* ]]
mkdir "$out"
py="$(realpath -s ../.venvs/mattergen/bin/python)"
systemd-run --user --no-block --unit="$(basename "$out" | tr _ -)" \
  --working-directory="$PWD" --property=Type=notify --property=NotifyAccess=main \
  --property=WatchdogSec=30s --property=WatchdogSignal=SIGKILL \
  --property=KillMode=control-group --property=TimeoutStopSec=10s \
  --property=TimeoutStartSec=120s --property=RuntimeMaxSec=2400s \
  --property=MemoryMax=16000000000 --property=OOMPolicy=stop --property=Restart=no \
  --property="StandardOutput=append:$out/service-console.log" \
  --property="StandardError=append:$out/service-console.log" \
  --property="ExecStopPost=$py $PWD/scripts/phase42_execute.py stop-post $out" \
  --setenv=PYTHONPATH=src --setenv=CUDA_VISIBLE_DEVICES=0 \
  "$py" "$PWD/scripts/phase42_execute.py" supervise "$out"
