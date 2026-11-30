# Reproducible commands — NOT authorization to run

Working directory: `/home/user/gxq/5040/AIST5040-Materials-Agent`.
Use the existing pinned interpreter; do not install or upgrade dependencies.
`PYTHONPATH=src` is explicit so commands work without relying on editable install.
Execute each command from this directory.

## Offline validation (safe during preparation)

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py validate
```

Validation strictly parses every frozen JSON, checks all 30 manifests and their
budgets/paired grouping, hashes the checkpoint/reference/source artifacts, and
checks pinned package versions/external model sources. No client or calculator
is constructed and no network or physical calculation is dispatched.

## Authorization prerequisite

Only AFTER explicit owner authorization, copy `authorization-template.json`
OUTSIDE the freeze, e.g. to `results/phase4-authorization-seed101.json`, and record
the owner's approval/name, approved seeds/stages, exact benchmark hash, and
approved API ceilings. The supplied template has `approved:false` and is rejected.
For seeds102–105 use a separately approved file listing those seeds.
These commands are provided for later use, not executed during preparation.

Suggested cap per seed: paired API USD1.30 plus One-Shot USD0.10. This is an
uncached, byte-bounded reservation ceiling, not expected expenditure or invoice.
Normal decisions: 7 paired + 1 One-Shot; max dispatches: 14 paired + 1 One-Shot.
No paid reliability retest is required; reuse the existing 20/20 gate.

## Seed101 formal search block (six methods, five execution containers)

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py search --seeds 101 --authorization-json results/phase4-authorization-seed101.json
```

Order: Random, LinUCB, One-Shot, shared-container Scalar/Diagnostic, Direct.
No MatterSim candidate computation occurs in `search`.
Outputs are under `results/formal_phase4_v1/seed101/`.

## Seeds102–105 formal search blocks

Use the SAME frozen protocol regardless of seed101 performance:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py search --seeds 102 103 104 105 --authorization-json results/phase4-authorization-seeds102-105.json
```

Each seed is its own planned block; no substitute seeds or selective restarts.
Existing completed stages are verified/reused; incomplete/interrupted stages
refuse restart. A seed-block lock prevents simultaneous search/evaluation.

## Independent MatterSim evaluation

Only sealed complete groups are admitted. BOTH paired trajectories must seal.

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py mattersim --seeds 101 --authorization-json results/phase4-authorization-seed101.json
```

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py mattersim --seeds 102 103 104 105 --authorization-json results/phase4-authorization-seeds102-105.json
```

Groups lacking seals fail closed. Failures are preserved and remain in overall
accounting; remaining preplanned groups are not replacement experiments.
Do not feed MatterSim results into any policy, prompt changes, or pool selection.

## Final statistical analysis (offline)

After all planned attempts are accounted for, including incomplete runs:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_analyze.py --output results/formal_phase4_v1/analysis-final.json
```

This emits all 30 statuses, incomplete/missing pairs, slot-indexed outcomes,
candidate-level transfer intersections, component/duplicate rates, group-level
actual costs (paired shared computation counted once), and the predeclared exact
paired contrast. Incomplete @16/AUC and undefined rates stay null. Existing
analysis outputs are never overwritten; use an explicit new output filename.
Unsupported factual claim rate remains null pending the protocol's manual
two-assessor claim audit; annotate the final report from that auditable record.

## Integrity and version changes

See `seal.json`, `artifact-index.json`, and `source-manifest.json`. Do not rerun
the evidence/build scripts or edit the freeze after sealing. If a real bug is
found, preserve this version, document affected runs, and prepare a new protocol
version before additional scientific execution. Do not use the old smoke CLIs
for formal work: several hard-code 2×(8→2), seed45, or a development API wrapper.
