# Codex-MADE+ V2

The scientific tool implementation is shared by all five methods. `acquisition.py` provides the original SPE ranking, signed-hull-first ranking and Pareto ranking over pre-purchase information. `session.py` extends the existing persistent buffer and implements exact-identity raw-physics reuse. `planner.py` supplies the deterministic broad/targeted reference policy. `service.py` exposes the same six MCP tools to both native model methods. `audit.py` is an offline archive reader; live policies do not import its historical labels.

The frozen run is `results/codex_made_plus_v2/run_5voKGNpX/`. Its `design.json` predates label extraction. `protocol_frozen.json` lists the actual execution sources, task, seeds, thresholds and method permissions. Runtime assets for both crystal generators are referenced from the existing pilot. Whole-session cache reuse keys include original input hash, stage, backend and weights, local references, scientific protocol and physical settings. Discovery credit and ordering are assigned in the current trajectory.

From the repository root, check status without executing scientific work:

```bash
R="$PWD/results/codex_made_plus_v2/run_5voKGNpX"
tail -n 4 "$R/scheduler.jsonl"
cat "$R/delivery.json"
```

Use the current host science Python for a read-only export of completed episodes after the single writer has stopped:

```bash
export PYTHONPATH="$PWD:$PWD/src"
export MPLCONFIGDIR="$R/tmp" TMPDIR="$R/tmp" PYTHONDONTWRITEBYTECODE=1
../.venvs/mattergen/bin/python -B -c 'from pathlib import Path; import sys; from materials_codex.made_plus_v2.results import export; export(Path(sys.argv[1]))' "$R"
../.venvs/mattergen/bin/python -B "$R/finish.py"
```

The live command is `CUDA_VISIBLE_DEVICES=0 ../.venvs/mattergen/bin/python -B "$R/scheduler.py"` with the same environment and existing authorized host access. It takes a single-writer lock and admits only the frozen labels. An existing launch without an exit receipt requires process reconciliation before resumption. Preserve the first attempt, the ledger, and all raw outputs.

`method_results.csv` records terminal measurements only when a real sealed trajectory has complete purchased outcomes. A missing primary outcome is empty in CSV. `discovery_curves.csv` contains @2/@4/@8/@16 points of that same trajectory. Each nAUC uses the original cumulative operational discovery curve at a denominator of 136 for the 16-slot budget. `decision_traces.json` preserves choice ranks, prior-batch reuse, possible broad-to-targeted lineage, received CHGNet evidence and later native calls. A matching parent formula and a subsequent tool call establish availability and order. Causal use requires additional evidence.

