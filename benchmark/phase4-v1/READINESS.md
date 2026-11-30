# Final freeze readiness — phase4-v1

**Scientific benchmark frozen; all 30 manifests prepared; execution NOT authorized.**
No formal result exists. No paid API request, candidate generation, relaxation,
EOS, or new reference calculation was performed during preparation.
The only authenticated provider request was a read-only model-list GET.

## Frozen configuration

- Actions: B-C-Ti, B-C-V, B-N-Ti, B-N-V, permanently restricted benchmark.
- Main controlled: Random System, LinUCB (alpha=1), GPT One-Shot, GPT Scalar,
  GPT Diagnostic. Direct is a separate external baseline.
- Seeds 101–105; four rounds ×16 generation slots ×4 evaluation slots:
  64→16 per method-seed, 1,920→480 logical slots across the study.
- Matched generation seeds `1000*seed + round-1`; seed101 =101000..101003.
- Hull **<.1 eV/atom**, K **>200 GPa**; reward .40/.30/.15/.15, unchanged
  component/missing-value/first-qualifying rules.
- StructureMatcher .2/.3/5; independent policy/backend registries.
- Existing conditional checkpoint target .05, guidance 2, 16-sample batches;
  Direct unchanged bulk-modulus checkpoint target250 GPa, guidance2.
- Existing seven-point EOS .94–1.06, fmax .03, 300 steps, fit RMSE<=.01,
  equilibrium-volume tolerance .04.
- Operational approximate local hulls accepted; Conservative three-state
  uncertainty and missing-reference records retained. No complete-reference
  thermodynamic stability claim.
- Re corrected: **45 allowed /73 forbidden**, all 118 partitioned, other
  reviewed-proposal exclusions preserved. Formal elements only B,C,N,Ti,V.
- GPT pinned to **gpt-4.1-mini-2025-04-14**, temperature0, output2600,
  SDK retries0, timeout120s/connect10s; Grounded max2 attempts, One-Shot1.
  No uncertain-dispatch retry, fallback, replacement seed, or selective restart.
- Primary MatterSim Operational S.U.N.P.@16; fixed-slot nAUC denominator136;
  incomplete/undefined metrics null. All 30 planned statuses and all five pairs
  remain in accounting. Unsupported semantic claim rate requires manual audit.

## Key SHA256 values

| Artifact | SHA256 |
|---|---|
| `benchmark.json` | `1eae667802fddb10e03b8d88bc6836846cd3e0208ac6a6c2da1309b4882bd326` |
| `elements.json` | `dc9b738adcee0df2d1ff9a5c405232a933c6b07e5c5ffccd0245f15eb5259211` |
| `models.json` | `5afc476a083782206ae4b0f287e9cea70e94d98c3c568c8282e760113e16aae0` |
| `references.json` | `af4aa54829c6c634b86ff99549ae5f8484ee4d9059747aaa8e5f7dac3cb8e441` |
| `prompts.json` | `fbbdd95cd8a27b3f0bb80850f0bc53ea73c1f00de07eb9f42a7e7086618f60a7` |
| `dependencies.json` | `6af2351730eb638f13f3149c5cf94f86d1038da7809eb193607d0c3c4af055fc` |
| Original action pool | `4c808c411c6dff958a755fc61387b262b804674b49e47a260d6b9a9b714b3bef` |
| Conditional weights | `50d4a51b109b178db98de82849d0ad14397b663526b2387caee3a643f27e326a` |
| Conditional YAML | `41dd8cdbeed13c13b2dcfa9d6657b79be3bf9c738bad75c57a6b40f9c948e73d` |
| Direct weights | `67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6` |
| Direct YAML | `4313ef58d14b14941434a33e6003e77a3b168e53cececa268384555edeef8e2a` |
| CHGNet 0.3.0 | `d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1` |
| MatterSim v1.0.0-1M | `28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be` |
| TRI2024/Alex-MP archive | `ab1b4426901ff7b0f8af6ee9c3cc0dd2fbe4b65c758ef2a95683071492d1c51d` |
| Grounded prompt UTF-8 | `fae8e981e7d4edce38a7b07156e6ab6fe905fabcb0f87c1b9fdbb4654a7a569c` |
| Grounded schema canonical JSON | `e6a6659a3d2fb87efb08167c39d9638c4a5ad9a03c4595b824aa29f5a6ab3c8f` |
| One-Shot prompt UTF-8 | `829269eaba7f3298762bacaeecc5234ec204f5ddf968aee8adee55421303a598` |

The full per-system reference-manifest/report/energy-set hashes, each experiment
manifest hash, captured documentation, and dependency/source records are in
`references.json` and `artifact-index.json`. The source-manifest and artifact-index
root hashes are recorded in `seal.json`; that avoids a circular self-hash here.

## Validation and preservation

- Existing recorded suite: **186 passed, 30 warnings**. It was not rerun.
- The 30 warnings are fully classified in `warning-audit.json`: 13 plotting
  deprecations, 10 zero-uncertainty fixture metadata, five synthetic CIF
  rationalizations, one synthetic VASP smearing warning, one optional legacy
  RMSD warning. None identified as a blocking formal scientific/numerical or
  installed-dependency issue. No warning-driven refactoring or upgrade.
- **21 new offline/mock tests passed**, with only the same 13 plotting
  deprecation warnings. No API/physical integration experiment was repeated.
- Offline strict JSON/config/manifests validation checks all 30 combinations,
  matched seeds, pairing, budgets, linked artifact hashes, actual model/reference
  bytes, pinned package versions and external model source files.
- All **4,438 pre-existing project files** in the preservation snapshot retain
  their bytes. `.git`, caches, and secret `.env` were excluded from that snapshot;
  they were not reset/edited. Historical experiments, reference artifacts,
  scientific code, and frozen GPT V2 remain unchanged.
- Repository was already dirty. The content-hashed source manifest, not Git HEAD
  alone, identifies this executable protocol. No commit or push.

## Launch blockers and retained scientific limitations

**Blocking now:** no explicit authorization for formal seed101 execution or its
resource/API ceilings. The supplied authorization template is false and refuses
launch. Owner must provide a separate approved file outside the freeze.

**Launch-time prerequisite:** existing local proxy/API credential route must still
work and the exact pinned snapshot must remain listed. Freeze-time check was 200
with alias and snapshot present. Model is deprecated; if unavailable, stop rather
than substitute. No new paid reliability gate is needed.

**Retained, disclosed limitations—not reasons to tune or rerun pilots:**

1. Checkpoint-specific element training counts/presence and arbitrary-ternary
   accuracy remain unverified; input support alone is not training coverage.
2. Incomplete local reference hulls and historical reference-cap differences;
   operational hits are not complete-reference stability confirmations.
3. Direct candidate-level physical evaluation remains unvalidated and chemistry
   attrition may yield no eligible structures. Its external-baseline fairness
   limitation must accompany every comparison.
4. Five paired seeds have low inferential power: minimum two-sided exact
   sign-flip p=.0625. No pilot evidence of diagnostic superiority exists.
5. Original pre-repository elemental proposal is absent; all other available
   reviewed-proposal exclusions are preserved exactly.
6. Manual two-assessor unsupported-claim audit and actual invoices are future
   reporting work, not fabricated freeze-time results.

## Seed101 resources and commands

Conservative logical provisioning: **384 generation /96 evaluation slots**;
at most192 model-specific equilibrium relaxations,192 EOS fits,1,344 volume
optimizations across both oracles. Independent MatterSim portion: at most96
relaxations,96 EOS,672 volume optimizations. Shared initial paired computation
reduces actual work, never logical charges.

Plan **0.75–2 h serial wall time**, reserve **2 GPU-allocation hours** on one
RTX5090 (~32GiB), ~16GB host RAM headroom and **10GB disk headroom**.
Two 32GB RTX5090 devices were visible; no GPU scientific computation was run.
These are provisioning estimates, not kernel timing or guaranteed deadlines.

Eight required GPT decisions (7 paired +1 One-Shot), at most15 dispatches.
Pilot-extrapolated API usage **USD0.03–0.10**, with conservative16-dispatch
byte/token-priced reservation **USD1.3989888** (suggested cap USD1.40 per seed).
Provider invoice remains null; unknown dispatched-request costs retain reservation.
All five seeds: 1,920→480 logical slots, provision10 GPU-allocation hours and
50GB disk headroom, conservative API reservation aboutUSD7.00. No new reference
computation is planned.

See **`COMMANDS.md`** for separate seed101, seeds102–105, independent MatterSim,
and final analysis commands. Safe immediate command:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python scripts/phase4_execute.py validate
```

**Stop at this freeze. Do not execute formal experiments without authorization.**
