# Phase 3.1R — EXP-006 connection recovery

This recovery continues the existing seed44 EXP-006. No planner, runtime,
scientific module, action pool, model configuration or benchmark threshold is
changed. The pre-existing working-tree modifications remain untouched.

## Connectivity and interrupted request audit

The existing loopback proxy is listening on127.0.0.1:17897. An unauthenticated
HTTP/1.1 HEAD request to `https://api.openai.com/v1/models` returned401, and an
authenticated read-only GET returned200 in1.645s with the configured model
`gpt-4.1-mini` present. No generation call was used for connectivity. API key
presence was checked without printing it. `.env` supplies the explicit loopback
proxy; shell HTTP_PROXY/HTTPS_PROXY point to the institutional proxy, but the
existing client explicitly constructs `httpx.Client(http2=False,proxy=...)`.
No credential or proxy settings were changed.

Round3 attempt1 has a durable APITimeoutError record, no response/request ID and
no returned usage. The interrupted attempt2 has no result record. Its preserved
trace shows a wait inside HTTP/1.1 `_receive_response_headers`; this establishes
that the request entered the transport but does **not** prove OpenAI received or
completed it. Dispatch/completion remain indeterminate. No durable response, ID,
provider request ID, idempotency key or provider-side log access is available.
The documented Responses retrieval interface requires an existing response ID:
https://developers.openai.com/api/reference/resources/responses/methods/retrieve
No speculative retrieval identifier or new generation request was used.

## Recovery decision under the original policy

`prepared.json` already pinned the planner source SHA256
`6486e80a61c5db1c90abe3e5fb5ac45058edac8d6dfb5d0591ebf7c9c49758d9`.
The current file matches exactly. Its original final three statements implement
a deterministic least-visited-system fallback after bounded failures. The
predeclared protocol and CPU tests also explicitly establish that fallback.
Phase3.1R TaskC authorizes using an existing fallback when retry allowance is
exhausted. This resolves the earlier interruption without a retrospective policy
change or an unauthorized third attempt.

The reconciliation script executes those exact three AST statements from the
hash-matching source, without invoking a client. On the saved round3 input,
B-C-Ti and B-C-V each have one prior visit; B-N-Ti and B-N-V have none. The existing
lexicographic tie break chooses **B-N-Ti**. The persisted action is marked
`decision_source=deterministic_fallback`, with no model-supported advantage.
It is not a successful GPT decision. The original intent and API records are
unchanged. A new checksummed result and decision file resolve only this pending
operation; no budget is charged during reconciliation. Unknown dispatch/usage
and invoice costs remain unknown.

Before reconciliation, all existing EXP-006 file hashes were saved and prior
reports/API logs copied into an immutable recovery snapshot. The single-writer
journal lock protects the reconciliation. The one-time script refuses to execute
again if its reconciliation marker already exists.

Artifacts: `results/exp006_20261128/recovery_31r/` contains the pre-recovery hashes,
prior-report snapshot, connectivity result, reconciliation record/script, CPU
test log and resumed execution log. Original interruption evidence remains in
`execution.log` and `reports/network_blocker.json`; those are historical records,
not the current recovery status.

## Execution and verification

The full CPU suite passed159 tests before resume. The original `--stage all`
command resumes from Scalar round3 and must finish/seal both trajectories before
MatterSim. Rounds1–2, their decisions,32 generated structures and8 CHGNet/EOS
records are reused unchanged. Independent method histories/registries and logical
64/16 limits remain enforced. Final measured results and preservation checks follow. No method-superiority claim is supported.


## Connection failed again; existing fallback completed the run

Scalar round4 completed one real GPT call in11.08s. Diagnostic round2 attempt1
then raised APIConnectionError after346.96s. Its permitted retry and both permitted
attempts for rounds3 and4 raised the same error immediately. A subsequent TCP-only
check found **no listener on127.0.0.1:17897** (ConnectionRefusedError), recorded in
`connectivity_after_diagnostic_errors.json`. No connectivity generation calls,
manual third attempts or counter resets were made. This recovery did not restart
the external SSH tunnel or change its configuration.

The original least-visited fallback selected Diagnostic B-C-V, B-N-Ti and B-N-V.
The first two reused Scalar's identical system/seed/configuration computations.
These are fallback decisions, not GPT reasoning or evidence of diagnostic benefit.
Both search trajectories are physically complete and sealed, but the intended
paired GPT feedback experiment remains scientifically blocked by connectivity.

## Actual trajectories and outcomes

Seeds are44,45,46,47 for both methods. G means accepted GPT; F means the original
fallback. The shared first decision is one successful API call used by both.

| Method | Round1 | Round2 | Round3 | Round4 |
|---|---|---|---|---|
| Scalar | B-C-Ti (G) | B-C-V (G) | B-N-Ti (F) | B-C-V (G) |
| Diagnostic | B-C-Ti (shared G) | B-C-V (F) | B-N-Ti (F) | B-N-V (F) |

| Method / oracle | Operational S.U.N.P.@16 | Conservative confirmed | Unresolved potential | Conservative total / bounds | Operational nAUC |
|---|---:|---:|---:|---|---:|
| Scalar / CHGNet | 4 | 0 | 4 | null / [0,4] | 0.213235 |
| Scalar / MatterSim | 2 | 0 | 2 | null / [0,2] | 0.110294 |
| Diagnostic / CHGNet | 6 | 0 | 6 | null / [0,6] | 0.235294 |
| Diagnostic / MatterSim | 3 | 0 | 3 | null / [0,3] | 0.139706 |

These Operational counts refer to the fixed approximate hulls; they are not proof
of complete-reference thermodynamic stability. The Conservative non-hit candidate
counts are respectively12,14,10,13. Cross-oracle transfer is2/4=50% for Scalar
and3/6=50% for Diagnostic. nAUC uses the frozen fixed-slot definition
sum(cumulative unique discoveries)/(16*17/2). Full16-slot curves and exact
candidate-level hull distances, competing phases, K values and identities are in
`reports/discovery_curves.csv` and `reports/candidate_results.csv`.

All four policy/oracle registries contain16 structural clusters; there are no
within-policy duplicates among evaluated structures in this realization. Each
policy has14 reference-novel candidates per oracle. CHGNet high-K counts are8/16
for each policy; MatterSim counts are9/16 each. Operational near-hull pass counts
are10/16 and7/16 for Scalar CHGNet/MatterSim,12/16 and8/16 for Diagnostic. These
are components, not discovery totals. Independent oracles reuse original CIFs,
not CHGNet classification decisions.

Round mean CHGNet reward: Scalar [0.734898,0.817670,0.767622,0.732584], Diagnostic
[0.734898,0.817670,0.767622,0.855209]. First-three-round physical data are identical;
they are not independent replicates. Scalar visited3 systems and exploited B-C-V
in round4. Diagnostic visited all4 through deterministic fallback, so exploration
differences cannot be credited to GPT diagnostic reasoning.

## Budget, reuse and measured computation

Each policy has64 requested/actual generated slots and16 selected candidate
attempts; zero unused evaluation slots, zero replacements and zero extra charges.
Invalid/rejected generated structures still consumed their slots. Shared identical
rounds1–3 reused48 generation and12 high-cost slots per oracle physically, while
both policies retained full logical charges and independent registries.

Across the run there are5 unique physical rounds,80 generated structures,74
successful SPE operations,20 CHGNet and20 MatterSim equilibrium relaxations,
and20 EOS calculations per model. All40 equilibrium relaxations and40 EOS fits
succeeded, including280 fixed-volume ionic optimizations. Operation energy-cache
hits are0; reuse of12 logical candidates per oracle occurred via the durable
operation journal instead. No reference calculations were added; the fixed
reference manifests and existing model checkpoints were unchanged.

| Recorded stage | Wall seconds |
|---|---:|
| Unique MatterGen generation | 473.910623 |
| CHGNet SPE | 3.749491 |
| CHGNet candidate equilibrium | 16.121411 |
| CHGNet EOS | 44.217673 |
| MatterSim candidate equilibrium | 11.794239 |
| MatterSim EOS | 20.488113 |
| Completed API attempt records, including timeout/errors | 982.867629 |
| Actual recovery `all` invocation | 720.047510 |

These are wall times, not GPU kernel time; they must not be summed as if they
cover all imports, initialization, waiting, prior invocations or downtime. GPU
compute seconds remain null. The recovery added48 new structures,45 SPE,12
CHGNet equilibrium/EOS pairs and20 MatterSim equilibrium/EOS pairs. The earlier
32 structures and8 CHGNet pairs remained unchanged.

## API accounting and grounding audit

The frozen settings remain `gpt-4.1-mini`, returned model
`gpt-4.1-mini-2025-04-14`, temperature0, max_output_tokens2600, max_attempts2,
prompt `chemical-system-v3.1-evidence-1`. The external API has no determinism
guarantee. There are3 successful unique planning calls,7 completed error records
and1 separately documented interrupted retry:11 client attempts in total.
This is not proof of11 server-dispatched HTTP requests; immediate connection
errors may never reach the server. Four logical rounds used fallback.

Known returned usage:6939 input tokens,2476 output tokens,0 cached input tokens.
Frozen input/output prices$0.4/$1.6 per million yield a known-usage estimate of
**$0.0067372**. Total API cost and actual invoice cost remain **null**, because
timeout/interrupted/error attempts returned no usage. This estimate is not an
invoice. `api_requests.jsonl` has10 completed records; the separate interrupted
retry is counted in `recovery_31r/final_audit.json`.

Manual reasoning findings are saved in `reasoning_audit.json`:

- Initial shared decision extrapolated reliability from reference counts; that is
  an unverified hypothesis, not established model accuracy or reference completeness.
- Scalar round2 attributed first-round B-C-Ti K≈196.48GPa and reward≈0.73 to
  unvisited B-C-V. Exact evidence ID/value validation did not catch prose
  misattribution; the allowed action remained valid.
- Scalar round4 correctly referenced B-C-V round2 Kmax272.522GPa and mean250.333GPa.
  Its exploitation rationale is consistent with supplied feedback; its predicted
  advantage remains unverified.
- Diagnostic rounds2–4 have no successful GPT outputs or diagnostic evidence
  citations. This run provides no valid measurement of diagnostic feedback benefit.

## Final verification and artifacts

- Full CPU regression: **159 passed,0 failures,0 skips**,30 dependency warnings.
- Completed `search` and `final` stages replayed successfully in2.460s/2.052s.
  All587 protected files stayed byte-identical; zero new API calls, physics
  operations or logical budget charges.
- All385 historical/frozen hashes passed, plus172 pre-recovery protected EXP-006
  files. All9 pinned search source files remained unchanged during recovery.
- Both search seals verified; latest seal1795847049.902650 precedes first
  MatterSim operation1795847049.921597. No pending journal operations remain.
- No thresholds, selection/scientific code, reference sets or model settings were
  modified. No commit, push, new seed or new feature was introduced.

Primary outputs remain `results/exp006_20261128/summary.json`,
`reports/candidate_results.csv`, `reports/comparison.csv`, `reports/rounds.csv`,
`reports/discovery_curves.csv`, exact `inputs/`, `decisions/`, `trajectories/`,
`final/`, and `seals/`. The recovery directory adds reconciliation/snapshot
provenance, connectivity checks, final audit, explicit experiment outcome, physical accounting, manual reasoning
audit, completed-resume verification and CPU logs. Old interruption reports and
logs remain intact and should be read as historical, superseded by this report.

## Reproduction and remaining blocker

From the repository root, using the existing environment:

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
../.venvs/mattergen/bin/python -m pytest -q tests
../.venvs/mattergen/bin/python -m materials_agent.search.experiment \
  --stage report --output-dir results/exp006_20261128
../.venvs/mattergen/bin/python results/exp006_20261128/recovery_31r/final_audit.py
../.venvs/mattergen/bin/python results/exp006_20261128/recovery_31r/verify_completed_resume.py
```

The completed-resume verifier replays only this completed run; it must not be
used to launch a different output directory. Do **not** rerun `reconcile.py`: it
is a one-time forensic reconciliation and refuses a second execution.

Phase3.1R safely completed physical execution and retained all scientific
uncertainty. The intended autonomous paired GPT comparison has **not** been
validated because of fallback contamination. Stabilize the SSH proxy outside the
experiment, then obtain approval for a fresh paired development run with a new
seed and unchanged protocol. Do not retroactively retry these completed fallback
decisions or relabel them as GPT decisions. No further experiment is launched here.
