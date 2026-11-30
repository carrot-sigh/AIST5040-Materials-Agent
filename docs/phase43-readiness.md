# Phase 4.3 — formal launch readiness

**Seed103 is ready for explicit execution approval. Nothing formal has been launched.**

## Frozen release and prospective cohort

Use [`benchmark/phase4-v2/frozen/`](../benchmark/phase4-v2/frozen/), not the original Phase 4.2 proposal in the parent directory. The formal release contains the seal, artifact index, configuration, source and dependency manifests, validator and prompt manifests, model and reference manifests, resource limits, and 30 method/seed manifests. The seal’s SHA-256 is `9a6bf702ab7afbeb869e4609d4e2faa14e9c4d7b715906081749b22c2c9c74d2`. The seal explicitly does not authorize execution.

The prospective cohort is **103, 104, 105, 106, 107**, in that order. Each seed has Random, LinUCB, GPT One-Shot, Scalar, Diagnostic, and MatterGen Direct; the latter remains an external comparison. Five blocks retain the predeclared exploratory design at a feasible 30 trajectories. The seed, not the candidate or round, is the paired replicate. Even with five complete pairs, the lowest possible two-sided exact sign-flip p-value is 0.0625. This is not a powered superiority study and there is no replacement of failed blocks. The primary contrast remains Diagnostic minus Scalar in MatterSim Operational S.U.N.P.@16.

The v1/v1.1 validators and the original v2 preparation proposal still verify. Rechecked 1,208 indexed Seed101 files, all 52 archived Seed102 attempt01 files, and 1,500 indexed Seed102 attempt02 files with no mismatches. Those attempts and the Seed94201 development run are separate from the formal cohort. Action pool, elemental policy, physical settings, checkpoints, reference hulls, reward, thresholds, slots, and discovery endpoints are unchanged.

## Launch, isolation, and resources

[`scripts/phase43_execute.py`](../scripts/phase43_execute.py) uses the unchanged Phase 4.2 `SeedRunner`, `MethodRunner`, `CheckedPhysics`, `SharedPlanner`, `CorrectedPlanner`, and `DurableDispatch`. It does not call the v1/v1.1 legacy execution groups or planners. A submitted block runs under one persistent user systemd service with watchdog, cgroup cleanup, no automatic restart, and a stop record. Only the active child of that supervisor may enter the formal worker. Searches and subsequent MatterSim evaluations use separate method directories and ledger reservations. MatterSim is admitted only after all searches are terminal and the target’s own seal is verified. A method-local failure does not prevent an unrelated eligible trajectory from being evaluated. A global stop prevents subsequent blocks; affected records are available for descriptive audit but excluded from admitted formal endpoints.

| Per seed | Estimate or ceiling |
|---|---:|
| Generation slots | 384 |
| CHGNet / MatterSim evaluation slots | 96 / up to 96 |
| API dispatches | At most 40: shared 5, One-Shot 5, Scalar 15, Diagnostic 15 |
| Estimated API usage | ~$0.03–$0.80; $4 committed-cost ceiling |
| Sequential GPU wall allocation | ~53–83 min indicative; 120 min ceiling |
| Memory / disk growth | 16 GB worker RSS and cgroup memory limit / 10 GB filesystem-use delta |

Five-block ceilings are 10 allocated GPU-hours, $20 committed API cost, and 50 GB added filesystem use. Estimates extrapolate the prior development timings and are not guarantees. Approval-time prerequisites: usable user systemd/cgroup, the frozen runtime, idle allocated GPU 0 (at least 24,000 MiB), at least 18 GB host-available RAM and 15 GB free disk, plus access to the authenticated pinned model. Host and model availability are rechecked inside the supervised launch. The offline dry run uses no API, scheduler submission, or GPU computation.

## Historical semantic audit and remaining limits

- The archived replay again matched all 45 compatible log entries (43 unique IDs); two One-Shot sequences passed structural replay. Fifty older/incomplete entries were inventoried, not scored.
- Seven exact historical clause-level false-positive flags were reproduced and the regression tests confirm the negated-confirmation clauses are **not** treated as affirmative stability claims. In the formal wire schema, absence of confirmation is represented as a limitation rather than free prose. This does not make the complete legacy replies valid.
- The audit retained the five independently identified unsupported claims in previously accepted decisions, including out-of-scope material values and unsupported across-system comparisons. Tests still detect unknown IDs, wrong systems/candidates, wrong values, wrong evidence kinds, ambiguous or mixed prose, and invalid stability criteria. The new wire schema prevents the model from retyping an evidence ID’s value or scope.
- Citation validity establishes fidelity to the cited CHGNet record, not scientific truth, causal explanation, representative evidence selection, or experimental confirmation. The controlled vocabulary cannot express arbitrary scientific rationale. The separate historical prose triage can abstain or miss untested phrasings; the targeted audit estimates neither corpus-wide false-positive nor false-negative rates. Report a formal unsupported-claim rate only after the planned blinded manual audit.

## Verification and analysis

- **325 CPU tests passed** (30 existing environment warnings). The formal integration tests used the real wire controller, durable API dispatch and runner against mocked provider/physics. Covered five-attempt exhaustion, shared initial decision identity, independent physical seals, candidate tamper detection, MatterSim admission after a method-local failure, exact reservation and uncertain cost accounting, and supervisor-loss status reconciliation. The inherited systemd teardown was previously exercised in Phase 4.2; the formal service was not started in Phase 4.3.
- [`scripts/phase43_analyze.py`](../scripts/phase43_analyze.py) verifies checksums and reads the isolated artifacts. It reports both backends’ counts and fixed-slot curves/nAUC, conservative bounds, the paired complete-case contrast with all missing pairs listed, candidate-hash cross-oracle transfer, completion and validation rates with denominators, and API/physical costs. Shared initial costs are counted once per seed. Pending costs stay separately reserved; unknown billed/GPU-kernel time stays null. A partial completed round with unused slots differs from an unobserved round.
- Existing Seed94201 replay reproduced Scalar’s one MatterSim operational hit at eight slots (`nAUC 0.05556`) and Diagnostic’s null endpoint. The synthetic multi-seed fixtures recover a paired difference, retain an incomplete pair, and detect a changed MatterSim receipt. The empty formal report has 30 planned runs, all primary endpoints null, and all five pairs missing.
- Logs and reports: `results/phase43_readiness/{cpu.log,cpu.xml,seed103-dry-run.json,development-analysis.json,formal-empty-analysis.json}`. Phase 4.3 made **zero paid requests** and did not repeat the development experiment.

## Reproduce and approve

From the repository root:

```bash
export PYTHONPATH=src:scripts
export PYTHONDONTWRITEBYTECODE=1
py=../.venvs/mattergen/bin/python
"$py" scripts/phase43_protocol.py
"$py" scripts/phase43_execute.py dry-run --seed 103 > /tmp/opencode/seed103-plan.json
"$py" scripts/phase43_analyze.py --development --output /tmp/opencode/phase43-dev-fresh.json
"$py" scripts/phase43_analyze.py --output /tmp/opencode/phase43-formal-fresh.json
PYTHONPATH=src:scripts:tests:results/formal_phase4_v11/seed102-attempt02 \
  "$py" -m pytest -q tests -p phase41_isolation -p attempt02_test_isolation -p no:cacheprovider
```

**Approval step, not yet performed:** extract `.approval_template` from the dry-run JSON to a separate owner-controlled file. It is unapproved by default. The owner must explicitly set `approved` to `true` and identify themselves in `approved_by` only after checking Seed103, the release hash, the limits hash, both stages, and all six methods. Keep the frozen template unchanged. Once approved, submit **only Seed103**:

```bash
"$py" scripts/phase43_execute.py submit --seed 103 --authorization /path/to/owner-approved-seed103.json
journalctl --user -u phase4-v2-formal.service --no-pager
```

Review `results/formal_phase4_v2/seed103/{execution-status.json,systemd-exit.json}` and the method logs before considering any separate approval for Seed104. There is no multi-seed submit command.
