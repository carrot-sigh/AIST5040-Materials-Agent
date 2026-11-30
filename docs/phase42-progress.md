# Phase 4.2 — evidence validation and isolated execution

## Evidence validator and correction

- `evidence_v2.py` separates schema checks, evidence/reference/scope checks, and semantic checks. It returns `PASS`, `REVIEW`, or `REJECT` with a code, offending JSON pointer, claimed scope, required evidence IDs, and suggested fix. Only `PASS` can be used for planning.
- The GPT schema no longer admits free-form factual prose. An opaque ID refers to one immutable CHGNet row, including its source metric, acquisition round, chemical system, optional candidate ID, recorded value, and kind. This prevents conflating “selected system” with “system for which the result was acquired.” A canonical expanded claim can also be checked for incorrect scope, value, type, or kind. It distinguishes an observed execution fact from a model prediction, an unverified hypothesis, or a limitation such as absence of confirmed thermodynamic stability. The meaning of the original metric is unchanged. Unknown, duplicate, or fabricated evidence is not accepted. A revisit without scoped evidence is `REVIEW`.
- Scalar and Diagnostic share the same schema and controller, with candidate-level CHGNet records available only to Diagnostic. The catalog exports typed leaves; free-form diagnostic error/reason text and other string leaves (apart from enumerated classifications) are not asserted. Reference coverage remains in the original context; MatterSim is absent. One-Shot applies the same correction rules to its one pre-feedback sequence, not to its later individual actions.
- At most five dispatches per decision. A completed response can trigger correction with diagnostics and relevant **existing** records; the original context does not change. No new physical evidence, action recommendation, external history, or previous rejected prose is added. HTTP, rate-limit and transport failures are not semantic retries; uncertain dispatch retains its cost reservation and is never resent. Exhaustion is `validation_exhausted`, with no fallback.

### Historical replay and audit

`results/phase42_replay/historical-audit.json` inventories 95 historical request-log rows and 15 raw response files. All 45 available evidence-compatible log rows (43 unique response IDs) reproduced their frozen validator issues exactly. Thirteen raw files duplicated logged responses; the two remaining One-Shot sequences passed structural replay. The other 50 rows use incompatible older schemas or lack the complete evidence payload and are listed without fabricated verdicts. Seed102 attempt01 had no completed GPT response.

The clause-level audit confirmed **seven false-positive polarity flags**: two Seed101 clauses denying confirmation, and five Seed102 attempt02 clauses (one at Scalar round 2, three in Diagnostic round 4 response 1, one in response 2). These excerpts are permanent tests. Correcting the polarity does not certify either complete response: for example the second Diagnostic response still conflates the local-hull cutoff with proof of stability.

The audit also found **five historically accepted decisions with unsupported claims** in Seed102 attempt02: equating no missing named subsystems with full reference coverage; describing a later-round maximum as the run-wide maximum; attributing the B-C-Ti value of about 278 GPa to unvisited B-N-Ti; and two comparisons against candidate values for unvisited systems. The invalid Diagnostic round 3 evidence IDs remained invalid. The replay distinguishes ambiguous cases (e.g., “no confirmed failures”) from confirmed errors. These are confirmed minima from targeted clause review, not corpus-wide error rates or a blinded whole-corpus gold standard. Legacy prose is audited read-only, not admissible to the v2 execution schema.

### Fixed-history live API checks

On pinned `gpt-4.1-mini-2025-04-14`, both final-schema probes accepted the second genuine response after the first genuine response had a duplicate citation injected *locally before validation*. The provider's original response was preserved. No physics was run for the probes.

| Probe | Completed paid requests | Token-based estimate (USD) | Result |
|---|---:|---:|---|
| Initial value-copy schema | 4 | 0.0348828 | Both exhausted test cap |
| Enum ID and value-copy schema | 4 | 0.0468504 | Both exhausted test cap |
| Enum ID and derived intent, still value-copy | 6 | 0.0705484 | Both exhausted test cap |
| Final reference-only schema | 4 | 0.0457808 | Scalar and Diagnostic both corrected |
| **Total standalone probes** | **18** | **0.1980624** | No unknown usage |

Actual billed invoice is unavailable (`null`); amounts above use recorded tokens and pinned rates.

## Fault isolation and scientific safeguards

- `(method, seed)` has its own directory, worker logs, ledger, budget reservations, cache, round checkpoints, registry, and seal. Scalar and Diagnostic consume the same checksummed initial decision, then execute independently. A shared-initial failure blocks only those two searches. A pair with either incomplete member is not included as complete; this does not suppress the other member’s result.
- Search, seal, eligibility, independent evaluation, and pair statuses are separate. After the seed’s search barrier, MatterSim independently evaluates each eligible completed, hash-sealed trajectory. The physical file manifest checks the generation manifest, original CIFs, CHGNet relaxed CIFs, and reservations before admission. Incomplete endpoints stay `null`. Completed runs with actual zero hits can report zero.
- Preserved non-convergence and recognized EOS fit failures consume their slots without backfill. Unexpected exceptions remain global; examples include corrupt selections, checkpoint/hash drift, shared API infrastructure, resource ceilings, and supervisor loss. A signaled worker gets at most one recovery under the same live supervisor. Only durable checkpoints are replayed; an unfinished journal operation stays ambiguous and is not repeated. No selective study rerun or replacement seed.
- Reused the persistent systemd notification/watchdog, cgroup and process-group cleanup, runtime/RSS/disk controls, and scheduler results. CPU systemd tests independently triggered RSS limiting, watchdog expiry, and abrupt supervisor loss; no live worker or grandchild remained (`results/phase42_supervision_cpu/summary.json`).
- Full CPU suite: **317 passed**, 30 warnings, no network (prior isolation plugins retained). This includes 15 validator, 16 historical polarity, 10 correction/dispatch, 14 runner, and one benchmark-preparation test. `results/phase42_regression/cpu.log` and `cpu.xml` are the full test evidence.

### Real end-to-end development experiment

**Seed94201 passed the isolation check.** Systemd exited 0 after 292.9 s. Scalar and Diagnostic consumed the same genuine initial GPT decision. Scalar obtained a second genuine decision from its own CHGNet history and completed two rounds, producing 32 MatterGen structures and eight CHGNet candidate evaluations. Diagnostic's first generation was deliberately fault-injected to return empty: its 16 generation / four search-evaluation slots remained reserved, it did not reach MatterSim, and its endpoints are null.

After Diagnostic reached terminal failure, Scalar's physical seal was verified and MatterSim independently evaluated all eight selected originals. The candidate hashes matched across backends. The pair stayed incomplete. Scalar returned one operational hit at eight slots (nAUC `0.05556`); its conservative total remained unresolved (`null`). These are development results, not the formal @16 endpoint.

The integration used two paid dispatches, estimated **$0.0021596**, with no unknown-usage requests. Across all live work, **20 paid requests / $0.2002220 estimated**; billed invoice unavailable. Peak sampled worker-tree RSS was 7.12 GB, and peak sampled filesystem-use delta was 3.91 GB. The evidence is in `results/phase42_dev_seed94201_integration/integration-audit.json`.

## Benchmark proposal and preservation

`benchmark/phase4-v2/` contains the proposed config, prompt and validator manifests, source and artifact indexes, 30 distinct method/seed manifests, and an explicitly unapproved authorization template. The proposed unrun cohort is 103–107; neither 101 nor 102 is reused. Compared with v1.1, action pool, elemental policy, checkpoint bindings, reference hulls, physical protocols, thresholds, EOS/matcher settings, dense reward, round/slot budget, and primary discovery metrics are unchanged. Independent caches replace paired physical computation reuse. The proposal is **not a freeze or launch authorization**; there is no formal execution entry point. Future review should authorize the new cohort, bind supervisor limits and retained source, and complete the formal blinded claim audit before making any study-wide reliability or discovery claims.

The frozen v1/v1.1 validators passed. The existing completion manifests matched all 1,208 Seed101 and 1,500 Seed102 attempt02 indexed files; all 52 archived attempt01 files matched the live originals and the archive checksum passed. No historical outputs were modified or rerun.

## Reproduction

From the repository root, with the existing `../.venvs/mattergen` environment:

```bash
export PYTHONPATH=src:scripts
py=../.venvs/mattergen/bin/python
"$py" -m pytest -q tests/test_phase42_{evidence,correction,historical,runner,benchmark}.py
PYTHONPATH=src:scripts:tests:results/formal_phase4_v11/seed102-attempt02 \
  PYTHONDONTWRITEBYTECODE=1 "$py" -m pytest -q tests \
  -p phase41_isolation -p attempt02_test_isolation -p no:cacheprovider
"$py" scripts/phase42_replay.py results/phase42_replay/historical-audit.json
"$py" scripts/phase42_supervision_test.py results/phase42_supervision_FRESH
"$py" scripts/phase42_prepare.py
```

The real probe is opt-in and paid: `"$py" scripts/phase42_api_dev.py results/phase42_api_dev_FRESH`. The GPU integration command used was `bash scripts/phase42_submit.sh results/phase42_dev_seed94201_integration`; it requires a fresh output directory, starts a user systemd service, and runs only the fixed development seed with a deliberate Diagnostic fault. To verify the completed run offline, use `"$py" scripts/phase42_integration_audit.py results/phase42_dev_seed94201_integration`. Neither command is a formal launch.
