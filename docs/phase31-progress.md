# Phase 3.1 — implementation and EXP-006 progress

Status after Phase 3.1R: both four-round trajectories and independent MatterSim
evaluation completed, using predeclared fallback decisions after network failures.
This is a connectivity-degraded development run, not a valid GPT Scalar versus
GPT Diagnostic feedback comparison. See [Phase 3.1R recovery report](phase31-recovery.md).
Earlier interruption findings below are retained as historical records.

## Repository audit and preserved interfaces

The Phase2.2/3.0 report and protocol, original summaries/CSV, chemical-system
planner and frozen reference manifests were inspected first. The prior
`discovery_pilot.evaluate_stage` executes CHGNet then MatterSim inside a single
round, so it cannot directly enforce the requested end-of-search oracle gate.
An isolated adapter imports its prescreen, CHGNet selection and hull classification
functions; existing EOS, raw-energy cache, novelty corpus, model factories and
hull functions remain unchanged. The original working tree already contained
uncommitted/untracked work; it is preserved. No branch change, commit or push.

## New files

- `src/materials_agent/search/journal.py`: atomic/fsynced operations and input/result
  checksums, single-writer lock, fail-closed ambiguous-operation handling.
- `registry.py`: persistent reduced-composition cluster matching, ordered first
  sighting versus first qualifying endpoint credit and model/policy separation.
- `grounded_planner.py`: versioned shared Responses prompt/schema, exact evidence
  ID/value checks, bounded retries/fallback, retained raw response/error records.
- `policies.py`: compatible RandomSystem, LinUCB, GPTOneShot and fixed/direct
  interfaces; Scalar/Diagnostic use the same grounded policy and differ only in
  designated diagnostic input fields. No formal baseline experiments.
- `physics.py`: controlled MatterGen, prescreen/SPE, independent equilibrium/EOS,
  frozen model-specific hull and full-corpus novelty adapters; resumable operation
  journal and shared identical-round computation.
- `runtime.py`: separate logical policy histories/budgets, shared initial decision,
  fixed slots, registry/reward/feedback updates, trajectory sealing and final oracle
  gate, operational/conservative metrics and discovery curves.
- `experiment.py`: dotenv entry point, pinned configuration/environment/provenance,
  prepare/search/final/report stages and preservation hashes.
- `report.py`: candidate/round/curve/comparison CSVs and measured costs/audit exports.
- `configs/exp006-multiround.json`: fixed four-system, four-round seed44 development
  pilot and existing V3.1 physical settings.
- `tests/test_multiround_search.py`: CPU-only mocked/synthetic regressions.
- `docs/phase31-multiround-protocol.md`: predeclared endpoints, budgets, duplicate
  credit, nAUC, grounding and recovery semantics.

## Persistent state and lifecycle

`prepared.json` pins model/prompt/physics/action pool; `run_identity.json` rejects
configuration changes on resume. `decisions/` and exact `inputs/` persist policy
requests. `reservations/<policy>/round-N.json` reserves16/4 exactly once per round.
`operations/<keyhash>/intent.json` precedes any external operation, and durable
`result.json` is its completion proof. `physical/<roundhash>/` retains all raw
structures, screening and per-model results. `registries/` are independent for
policy/oracle. `trajectories/<policy>/round-N.json` commits observation/feedback
and reward history. `seals/` checksums search decisions and trajectories before
`final/` can contain independent MatterSim results. `reports/` never feeds a policy.

Resume reuses completed decisions, generation, SPE, relaxation, EOS, analyses and
committed rounds without repeated logical charges or API calls. An unresolved
in-flight external side effect cannot safely be assumed not to have happened;
the journal stops for explicit reconciliation rather than duplicating work.
This is a documented recovery limitation, not a promise of exactly-once remote
execution across arbitrary process/network failure.

## Reproduction

From the repository root, using the existing environment and `.env`:

```bash
export PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
../.venvs/mattergen/bin/python -m pytest -q tests
../.venvs/mattergen/bin/python -m materials_agent.search.experiment \
  --stage prepare --output-dir results/exp006_20261128
../.venvs/mattergen/bin/python -m materials_agent.search.experiment \
  --stage all --output-dir results/exp006_20261128
```

The same `all` command resumes a completed/interrupted run with durable operation
results. Use `--stage search` and later `--stage final` for an explicit oracle gate.
`--stage report` is CPU-only and makes no API calls. A new directory means a new
experiment and can incur real API/GPU expenditure; do not change the existing
output path casually. Actual API invoice cost and GPU kernel time remain null.

Initial full regression:155 passed,0 failures/skips,30 dependency warnings. Four
additional recovery/registry tests subsequently passed (19 new tests total).
Final full-suite counts and actual scientific results are pending below.

## Actual execution outcome and blocker

**EXP-006 is incomplete. Phase 3.1 has not met its scientific definition of done.**
The existing SSH proxy on127.0.0.1:17897 stopped returning upstream OpenAI
responses after two successful real decisions. Multiple unauthenticated HEAD
connectivity checks timed out despite the local listening port. Scalar round3
attempt1 failed with `APITimeoutError` after600.699s. Its one permitted retry
remained waiting for HTTP/1.1 response headers and was interrupted after the
network blocker was established. Neither response identity nor usage was
received for these requests. The retry's server-side execution and cost remain
unknown, not zero. The interruption and exact unresolved operation are retained
in `reports/network_blocker.json` and the operation intent.

Two GPT decisions succeeded (`gpt-4.1-mini-2025-04-14`, configured alias
`gpt-4.1-mini`, temperature0,max output2600,prompt
`chemical-system-v3.1-evidence-1`). Two Scalar physical rounds completed:

| Round | System / seed | CHGNet operational new hits | Conservative confirmed / unresolved | Mean reward / allocated slot |
|---|---|---:|---:|---:|
|1 (shared initial decision)|B-C-Ti /44|0|0 /0|.734898|
|2 Scalar|B-C-V /45|2|0 /2|.817670|

The Diagnostic trajectory has not executed. Shared first-round physical artifacts
are available for eventual logical reuse, but a committed Diagnostic round is
not fabricated. Neither trajectory is complete or sealed. **MatterSim was not
run**, in accordance with the joint seal gate. No S.U.N.P.@16 comparison, transfer
rate or final nAUC is claimed. `reports/incomplete_execution.json` contains only
explicitly incomplete observations and planned fixed-slot curves, not final
scientific results.

Actual selected candidate values (CHGNet only):

| Formula | Signed hull-distance lower bound eV/atom | K GPa | Novel | Operational / Conservative |
|---|---:|---:|---|---|
|Ti2BC|.000687|196.482|false|non-hit / non-hit|
|Ti2BC2|.046835|194.512|true|non-hit / non-hit|
|Ti7BC4|.107882|143.433|true|non-hit / non-hit|
|Ti7B2C|.137889|135.689|true|non-hit / non-hit|
|V2BC|-.005974|248.583|true|hit / unresolved|
|V6BC3|.019886|259.028|false|non-hit / non-hit|
|V5(BC)3|.094069|272.522|true|hit / unresolved|
|V2B2C|.107389|221.198|true|non-hit / non-hit|

All eight selected structures are first-seen within this incomplete Scalar run.
V2BC is below the *frozen approximate* reference hull, not proven stable against
all reference phases. Conservative confirmed hits=0; unresolved potential hits=2,
so its currently observed conservative total is null with bounds[0,2]. These
partial values are not a substitute for the requested completed four-round result.
Full candidate IDs, original CIFs, hull decomposition/coverage, EOS samples and
records are saved in trajectories, physical artifacts and
`reports/partial_candidate_results.csv`.

Actual expenditure:32 generated structures,29 SPE calls,8 equilibrium attempts
(8 successes,0 energy-cache hits),8 valid EOS fits and56 fixed-volume optimizations.
No new reference computations and no MatterSim candidate calculations occurred.
Generation wall194.199s,SPE1.644s,equilibrium6.480s,EOS22.176s. The initial `all`
invocation lasted900.301s, dominated late by network waiting; stage times do not
sum exactly to wall time because imports, API, initialization and CPU processing
are separate. GPU kernel time remains null. Known returned usage totals2617 input
and1908 output tokens; published-rate estimate$0.0040996 for those known usage
records. Total API expenditure and invoiced charge are null because the timed-out/
interrupted requests have unknown usage. Four HTTP requests were started:two
accepted,one returned timeout error,one interrupted without a response.

## Grounding, recovery and final checks

The exact evidence-ID/value checks worked on the two accepted responses. Scalar's
second decision cited first-round aggregate CHGNet evidence and switched away
from the observed low-K system. This is observed behavior, not causal proof of
policy effectiveness. The first response still inferred model reliability from
reference coverage counts. That inference is scientifically unsupported, though
its structured observed-evidence list correctly remained empty. The claim is
preserved and reviewed in `reports/interim_grounding_review.json`; hypotheses are
not upgraded to facts. The new validator does not solve general semantic truth
checking, and the complete Diagnostic evidence-use analysis is unavailable.

A real `--stage search` recovery invocation was tested after interruption. It
made **zero new API/physics calls**, reused the existing two round checkpoints,
and raised `AmbiguousOperation: decision:scalar_3` rather than repeating an
unknown paid operation. The resume check itself took.442s after initialization.
Mocked tests separately verify completed-stage replay, complete four-round flow,
seven decisions, shared rounds/equal logical budgets, seal gating, repeated
structures/supercells/translations, first qualifying discovery, corruption,
missing evidence and numerical contradictions, retry/fallback and compatible
baseline interfaces. Final full CPU suite:**159 passed,0 failed,0 skipped**,30
existing dependency warnings. No GPU/API calls occur in tests. `git diff --check`
passes. **385** historical/frozen/preexisting-source files have unchanged hashes,
including the148 previously tracked preservation entries. No commits/pushes.

## Minimum recovery and next steps

1. Restore the SSH-tunnel upstream/local proxy and verify an unauthenticated
   `curl -I --max-time 10 --proxy http://127.0.0.1:17897
   https://api.openai.com/v1/models` returns an HTTP response (an authentication
   error is sufficient to establish transport; never put the API key in a command).
2. Reconcile `decision:scalar_3` against provider/request logs. Its two-attempt
   allowance is consumed. Do not delete its intent or silently submit a third
   request. If an original valid response can be recovered, validate/persist it
   with provenance before resuming. If not, owner approval of an explicit
   protocol deviation or a separately labeled replacement run is necessary.
3. Preserve the32 generated structures and8 evaluated candidates. Reuse completed
   valid computations when configuration/seed identities match. Do not present
   this incomplete run as a completed GPT pilot or restart it under the same ID.
4. Finish/seal both search trajectories before MatterSim. Then produce independent
   metrics and the planned paired scientific analysis. `--stage report` now also
   supports incomplete runs without invoking API/physics.
5. Only after a complete pilot and semantic-grounding review should baseline
   integration progress to independent matched-seed experiments. Formal benchmark
   freezing still requires owner approval of elemental policy, operational versus
   conservative endpoints and incomplete-reference treatment. No formal baseline
   or further action pool/reference expansion was launched.

The execution stops at this concrete network/provenance blocker. No positive
material finding, Diagnostic advantage, or completed EXP-006 is asserted.


## Phase 3.1R — completed recovery, with scientific limitations

The original Scalar round3 retry had indeterminate dispatch and no response ID.
No third request was made. The exact hash-pinned original least-visited fallback
resolved its checkpoint. Scalar round4 returned a valid GPT response. Later the
proxy listener disappeared; all six permitted Diagnostic round2–4 client attempts
failed, and the same existing fallback completed those rounds. No retry counters
were reset and no selection/runtime/physics code was changed in this recovery.

| Method label | GPT / fallback rounds | Operational CHGNet / MatterSim @16 | Conservative confirmed CHGNet / MatterSim | Unresolved CHGNet / MatterSim | nAUC CHGNet / MatterSim |
|---|---:|---:|---:|---:|---:|
| Scalar | 3 / 1 | 4 / 2 | 0 / 0 | 4 / 2 | 0.213235 / 0.110294 |
| Diagnostic | 1 / 3 | 6 / 3 | 0 / 0 | 6 / 3 | 0.235294 / 0.139706 |

The shared initial GPT call counts as a GPT round for each policy but is billed
once. Conservative totals remain null. Each policy consumed64 generation and16
evaluation slots with no unused slots. Five unique physical rounds generated80
structures;74 SPE,40 equilibrium and40 EOS operations succeeded. Independent
MatterSim began only after both search seals. Cross-oracle transfer was2/4 and3/6.

There were3 successful unique GPT calls,10 completed client-attempt records plus
one previously interrupted retry. Known returned usage totals6939 input and2476
output tokens, estimated$0.0067372 using the frozen pricing configuration. Total
API cost and invoice cost remain null. Diagnostic produced no successful
feedback-informed GPT decision, so its numerical advantage cannot be attributed
to diagnostic feedback. Scalar round2 also misattributed B-C-Ti measurements to
unvisited B-C-V; the semantic limitation of identifier/value validation remains.

CPU regression:159 passed,0 failed,0 skipped,30 warnings. Both completed search
and final stages were replayed:587 protected files unchanged, zero new API calls,
physics operations or logical charges. All385 historical/frozen hashes and172
pre-recovery protected EXP-006 file hashes passed. Full records and reproduction
commands are in `docs/phase31-recovery.md` and
`results/exp006_20261128/recovery_31r/`. Do not rerun reconciliation.
