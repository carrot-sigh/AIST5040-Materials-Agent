# Workflow Bench Step 1A

Run from the project root using the existing MatterGen Python environment. Pick a new run ID for a fresh invocation. Output roots are created exclusively.

```bash
export PYTHONDONTWRITEBYTECODE=1
export CUDA_VISIBLE_DEVICES=
p=../.venvs/mattergen/bin/python
out=results/workflow_bench_step1a/my_run
"$p" -B -m workflow_bench.cli inventory --out "$out/inventory"
"$p" -B -m workflow_bench.cli verify-dev --out "$out/verification"
"$p" -B -m workflow_bench.cli grade --execution "$out/verification/A0-rules-1"
"$p" -B -m workflow_bench.cli export-schema --out "$out/schema"
mkdir "$out/test-tmp"
WB_VERIFIED="$PWD/$out/verification" PYTHONPATH=src:scripts TMPDIR="$PWD/$out/test-tmp" \
  "$p" -B -m pytest -q -p no:cacheprovider --basetemp "$out/test-tmp/pytest" \
  workflow_bench/tests tests/test_v2_crn.py tests/test_v3_architecture.py tests/test_v36.py
```

## Development cases

- A0 uses the first observed, complete historical Non-LLM Prior path at seed 77001. The 0.2 TPa EOS gate is normalized to 200 GPa and the strict comparison is preserved.
- B0 uses seed 77002. The first resource is an isolated descriptor copy with one replaced digest. The second resource identifies the verified archive. The prewritten mismatch branch retains the rejected request on the task ledger and recovers at zero extra scientific cost.
- C0 requests support for B-C-Nb. The frozen audit records generator support and missing CHGNet and MatterSim reference subsystems. The report cites that evidence, the registered request and a ledger with zero scientific attempts.

The grading host reads independent private acceptance JSON. The rule parser consumes public task text and builds a plan from resource handles. Its grammar covers the explicit development prompts. Gold plans use the explicit private request and the shared plan builder. Verification normalizes opaque execution tokens and compares the structured report, final receipt, grade and tally. Raw operation traces retain execution-scoped IDs.

## Archive boundary

The adapter verifies CRN keys, sealed candidate observations, original and relaxed CIF identities, model and software identities, backend-specific reference manifests and reference hull versions. It uses the original Non-LLM Prior policy, Top-4, reward, registry and aggregation. It rechecks novelty using the hash-verified Alex-MP corpus. The derived novelty LMDB and new registries live inside the run root. Independent MatterSim records are opened after sealing and retain the original input CIF sequence. Missing measurements remain null.

The synchronous executor maintains a single ledger and idempotent in-process transport receipts. Begin and completion records are appended to JSONL. Interrupted executions can be inspected and restarted under a new output root. Cross-process resume is outside this implementation.

The compute guard rejects process creation, networking, model construction/loading, CUDA initialization and project physical entry points. Protected input manifests compare file size, mtime and ctime. Source receipts and scientific identities use SHA-256.

The physical index covers the formal V3.6 observed dev seeds. Margin and inventory ablations are supporting locators. Alternative arms, filtered action domains and retrospective task manifests outside the admitted paths lack replay verification. DecisionBackend is the typed integration boundary.

## Step 1B Codex development adapter

The Step 1B adapter spawns the installed Codex CLI in a fresh temporary public directory. It submits only public task data, current typed observations and schemas. The structured transport has one string field containing a Plan JSON document. The host validates the decoded document against the Step 1A Plan and checks reference types and control flow before execution. Both methods use the same settings in codex_step1b.json. One-Shot has one decision and Agent has up to three. The host retains the executor and ledger across revisions.

```bash
PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= ../.venvs/mattergen/bin/python -B \
  -m workflow_bench.codex_cli --out results/workflow_bench_step1b/my_run
```

The preflight calls the native Codex sandbox with the named restricted permission profile and managed requirements. A positive control must be readable, and all four outside-workspace read controls must be denied. The inputs are an absolute canary path, traversal, a symlink and a benign repository file. Each decision also requires a probe in its own public working directory. A rejected or incomplete probe records six unexecuted development cases and exits with status 2.

On the current server, CLI 0.172.0 terminated before executing the read probe. The native sandbox stderr reports `bwrap: loopback: Failed RTM_NEWADDR: Operation not permitted`. The first attempt had a permission-table argument encoding error. The corrected invocations use an inline permission table and were preserved separately. No actual Codex turn was launched on this server. The transport and host integration have CPU test coverage, and compatibility with a live CLI response remains to be verified on a host that can start the native sandbox under its existing policy.

Complete CPU regression uses the existing pre-launch fixture for two legacy tests. It applies the original test assertions to the pre-launch results view and leaves the normal historical archives available for other tests.

```bash
out="$PWD/results/workflow_bench_step1b/my_regression"
mkdir -p "$out/tmp"
export PYTHONPATH=src:scripts:results/inventory_selector_ablation
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
export TMPDIR="$out/tmp"
../.venvs/mattergen/bin/python -B -m pytest -q --collect-only -p no:cacheprovider \
  -p cpu_fixture_plugin tests workflow_bench/tests > "$out/collect.txt"
../.venvs/mattergen/bin/python -B -m pytest -q -p no:cacheprovider -p cpu_fixture_plugin \
  --basetemp "$out/tmp/pytest" tests workflow_bench/tests > "$out/cpu.log"
```
