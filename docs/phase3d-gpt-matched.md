# Phase 3D: matched GPT 64 → 8 rerun

New run: `results/gpt_matched__kzgzmon/gpt`; independent benchmark: `results/gpt_matched__kzgzmon/gpt_benchmark`. Old GPT results remain excluded. Existing Baseline results and all earlier artifacts are preserved. No strategy, prompt, runtime, scientific model, reference or matching logic was changed. Only result-local execution/verification scripts and this report were added.

## Frozen configuration and fairness

- Same complete64-candidate manifest as `results/phase3d.nL3104/shared_candidate_manifest.json`, including candidate IDs, original CIF SHA256, geometry-v1 and initial CHGNet maximum forces. Exact manifest equality verified before and after execution.
- seed42; real OpenAIPlanner and real CHGNetEvaluator. GPT model snapshot `gpt-4.1-mini-2025-04-14`; all8 actual responses reported that exact model.
- Temperature0, max_output_tokens500, max_attempts3, reasoning_effort omitted, top_p omitted (provider default), strict JSON schema; no arbitrary tools. Official SDK Responses API via HTTP/1.1 client and proxy127.0.0.1:17897. SDK versions saved in matched_protocol.json. No API seed is sent by the existing planner. seed42 and temperature0 do not guarantee complete external API determinism.
- Prompt version: `sha256:c3a3bb8d6ed2637226d2bbd912c96e5f2f7160daad5a04ffe6c8940e5c8679af`. Exact text saved in scientific_prompt.txt; serializer snapshot saved in prompt_source.py and file SHA256 recorded. No prompt adjustment was made in response to Baseline benchmark labels.
- All64 historical single-point calls reused and logically attributed, recorded helper wall time1.2689249580726027s; zero new single-point calls. This is one shared historical computation, not64newcalls per method.
- CHGNet0.4.2, cuda:0, fmax0.05eV/Å,500steps,relax_cell=True, same adapter/runtime. Success or failure consumes an attempt; invalid actions cannot launch physics; duplicate attempts rejected; stop exits without physics. Actual termination: budget_exhausted,8attempts,8force-converged,0failures,0invalid decisions.
- Same pinned MatterSim checkpoint/reference hashes, TRI110Compatibility2024 corrections,0.1eV/atom stability threshold and exact StructureMatcher settings as all3Baselines. CHGNet-relaxed CIF → additional MatterSim CPU relaxation, no cache reuse. Weights/reference were neither modified nor downloaded.
- Preflight GPU0/1 were idle (15/142MiB used,0%utilization); actual additional workload8CHGNet GPU relaxations,8MatterSim CPU evaluations,8paid API requests.

## Request-level validation

The offline verifier reconstructs every State from the shared visible pool plus earlier observations from this run, then matches its SHA256 to the actual request log. All8fingerprints match. Geometry counts and initial-force coverage are64,63,...,57; history counts0,1,...,7. No internal paths, reference-coverage report or MatterSim labels were sent. Exact reconstructed request states are saved in planner_states.jsonl; per-round API latency, tokens, costs, candidate and rationale are in per_round_api_and_physics.csv. Every action, budget decrement and source/evaluated CIF hash was independently checked. Source code hashes still match the frozen Baseline protocol.

## Four-method results

These are real, seed42, pinned-reference results. S.U.N.@8 is a count of candidates satisfying all3labels.

| Method | Attempts | Force converged | Stable | Stable rate | Unique | Novel | S.U.N.@8 | API estimate USD |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| fixed | 8 | 8 | 6 | 75.0% | 8 | 2 | 0 | 0.000000 |
| random | 8 | 8 | 5 | 62.5% | 8 | 4 | 2 | 0.000000 |
| classical | 8 | 8 | 7 | 87.5% | 8 | 5 | 4 | 0.000000 |
| gpt | 8 | 8 | 6 | 75.0% | 8 | 2 | 0 | 0.041558 |

The old GPT run is not present in this table. Fixed is the historical fixed-force ranking: it did not extract geometry during selection and its immutable ranking ignores geometry; all candidate metadata is shared for audit. Unique is evaluated within each method, not across the union of methods.

## New GPT candidate results

| Attempt | Candidate | Formula | Hull distance eV/atom | Stable | Unique | Novel | S.U.N. | Missing subsystems |
|---:|---|---|---:|---|---|---|---|---|
| 1 | gen_12-569f4de39f2f | BiPdPt2 | 0.020450881 | True | True | False | False | [] |
| 2 | gen_23-b777dac96b3b | SrCdHgPd | 0.157941381 | False | True | True | False | [] |
| 3 | gen_56-8428c1213ba7 | ZrNbOsRu | 0.065724370 | True | True | False | False | [] |
| 4 | gen_13-ecc73f7c086f | TbAs | -0.000440636 | True | True | False | False | [] |
| 5 | gen_29-a5b3033d048e | DyCdHgPd | 0.056732884 | True | True | False | False | [] |
| 6 | gen_37-3721544830e6 | Ho3AgN | 0.096415348 | True | True | False | False | [] |
| 7 | gen_39-1ae3991ace71 | Na2LiSbTe4 | 0.151371768 | False | True | True | False | [] |
| 8 | gen_19-45e4a195cacb | Tl3Ag(MoO4)2 | 0.029445418 | True | True | False | False | ["Ag-Mo", "Mo-Tl", "Ag-Mo-Tl"] |

All8MatterSim evaluations completed; error log empty. Both Novel candidates exceed0.1eV/atom, so GPT S.U.N.@8=0 is a computed zero, not an unavailable metric. Small negative reference-relative TbAs hull distance is preserved from upstream, not clamped.

The GPT-selected Tl3Ag(MoO4)2 has missing Ag-Mo,Mo-Tl,Ag-Mo-Tl reference subsystems; its finite hull and non-Novel label are relative to the supplied corpus and do not prove complete competing-phase coverage. Other selected candidates have no known missing subsystems, which also does not prove completeness. Across all methods, Random Nd2Sm2CN2 contributes one S.U.N. despite missing the full four-element subsystem; that limitation remains explicitly flagged. No candidate was removed or retuned using reference coverage.

## Timing and API accounting

| Item | Measurement |
|---|---:|
| GPT runtime, including API decisions + CHGNet | 26.334259s |
| GPT external process wall | 28.645865s |
| Summed API request latency | 22.951662s |
| CHGNet relaxation helper wall | 2.301317s |
| Geometry extraction wall (outside runtime) | 0.095432s |
| Benchmark runtime (separate) | 17.970098s |
| Benchmark external process wall | 19.385259s |
| Benchmark setup | 10.949720s |
| MatterSim evaluation wall | 4.298255s |
| GPU kernel computation time | null |
| Separate model initialization time | null |
| Input / output tokens | 100171 / 931 |
| Total / cached input tokens | 101102 / 0 |
| API request count / retries | 8 /0 |
| Estimated API cost | $0.041558 |
| Invoice-confirmed actual billing | null |

API estimate uses the previously configured snapshot rates: input$0.4/output$1.6/cachedinput$0.1 per million tokens. These rates were frozen before requests; this is not a current pricing verification or an invoice. Per-response token usage is real. No hardware monetary estimate is invented. Benchmark cost is separate from selection cost. Full four-method time/cost breakdown is in comparison_four_methods.csv/json. The historical Fixed159.959s includes MatterGen generation and cannot be compared directly with fixed-pool selection runtime; its comparable selection runtime remains null.

## Interpretation

The matched GPT run did not outperform these Baselines on this single seed. Seven of its8selected candidates overlap the Fixed selection; its decisions/rationales emphasize low initial forces. All historical observations were available at each round, but availability alone does not demonstrate a causal benefit from feedback. Some rationales loosely connect density or near-equilibrium geometry to stability; those statements are not scientific labels and were not used by the independent benchmark. No prompt or algorithm tuning was performed after seeing outcomes. Multiple prespecified seeds and eventual controlled feedback ablations are needed for a broader claim.

## Reproduction and inspection

Read-only/offline verification (no API or physics):

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python results/gpt_matched__kzgzmon/finalize_matched.py
```

Another real rerun incurs new API and physics costs and always needs a fresh directory. The script preserves the same settings and writes exact subprocess commands and nonsecret environment to *_process.json. It uses the existing ignored.env for credentials; it does not alter.env.

```bash
cd ~/gxq/5040/AIST5040-Materials-Agent
gpt_run_dir=$(mktemp -d results/gpt_matched_reproduction.XXXXXX)
cp results/gpt_matched__kzgzmon/run_matched.py results/gpt_matched__kzgzmon/finalize_matched.py "$gpt_run_dir/"
PYTHONPATH=src ../.venvs/mattergen/bin/python "$gpt_run_dir/run_matched.py" gpt
PYTHONPATH=src ../.venvs/mattergen/bin/python "$gpt_run_dir/run_matched.py" gpt_benchmark
CUDA_VISIBLE_DEVICES='' PYTHONPATH=src ../.venvs/mattergen/bin/python "$gpt_run_dir/finalize_matched.py"
```

No core source changed in this run, so the previously passing81CPUtests were not redundantly rerun. Eight new live request/observation pairs and all8benchmark outcomes passed the targeted offline verifier. No commits or pushes were made.
