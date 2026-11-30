# GPT V2 Development-Pool Diagnostic

The run at `results/gpt_v2_dev.c2jMbr/run` is complete and is **development-only**. It used the original `results/fixed_v0/candidate_pool`, a real OpenAI API planner, and `MockPhysicsEvaluator`; it is not a real CHGNet run and has no MatterSim labels. This pool is treated as development data because GPT V1 and its failures have already been analyzed on it.

## Run integrity and API cost

| Check | Result |
|---|---|
| Candidate pool | 64 candidates, same original pool |
| API calls | 8 accepted decisions in 8 rounds; no retries |
| Physics attempts | 8/8; zero evaluator exceptions; zero invalid actions |
| Mock force convergence | 3 converged, 5 not converged |
| Budget | 8 consumed, 0 remaining |
| Required artifacts | `decisions.jsonl`, `relaxation_results.csv`, `summary.json`, `api_requests.jsonl`, `api_usage.json` all present |
| Synthetic marker | `true`; explicitly disqualifies this run from a scientific CHGNet/MatterSim comparison |
| MatterSim | Not run; Stable/Novel are null/unavailable for this run |

The five `not_converged` observations are completed mock evaluations, not execution failures. All eight attempts consumed budget. GPT chose `gpt-4.1-mini-2025-04-14`, temperature 0, runtime seed 42; an API seed was not sent and a fixed runtime seed does not guarantee identical API responses.

Input tokens: 101,346. Output tokens: 1,580. Total: 102,926, averaging 12,865.75 tokens per decision (12,668.25 input and 197.5 output). Summed API latency was 27.706 s, mean 3.463 s per request. Recorded experiment runtime was 27.742 s. At the configured rates ($0.40/M input, $1.60/M output; cached-input rate $0.10/M, with zero cached tokens), estimated API cost is **$0.0430664**. Actual billed amount is unavailable.

## Selection diagnostics

Initial-force rank is recomputed over the 64 eligible candidates sorted by ascending initial maximum force, with candidate ID as the tie-break. Rank 1 is the Fixed baseline's first choice. Median rank is robust to the one deliberately high-force selection; mean rank is also shown to expose that outlier.

| Diagnostic | GPT V1 | GPT V2 | Fixed |
|---|---:|---:|---:|
| Overlap@8 with Fixed | 87.5% (7/8) | 87.5% (7/8) | 100% |
| Jaccard with Fixed | 77.8% | 77.8% | 100% |
| Selected initial-force ranks, in decision order | 2, 4, 1, 5, 6, 8, 7, 50 | 2, 4, 1, 5, 6, 64, 8, 3 | 1, 2, 3, 4, 5, 6, 7, 8 |
| Median initial-force rank | 5.5 | 4.5 | 4.5 |
| Mean initial-force rank | 10.375 | 11.625 | 4.5 |
| Decision mode | Not recorded | Exploit 5, balanced 2, explore 1 | Not applicable |
| Average tokens per decision | 12,637.75 | 12,865.75 | Not applicable |
| Feedback altered an observed choice? | No explicit feedback fields | One exploratory high-force choice is consistent with feedback, but causation is unproven | Not applicable |

V1 and V2 share 6 candidates (75% overlap@8; Jaccard 60%). V2 shares 7 with Fixed: `gen_12`, `gen_13`, `gen_23`, `gen_29`, `gen_37`, `gen_55`, `gen_56`.

V2 is **not simply a mechanical copy of Fixed**, because in round 6 it deliberately selected `gen_35-9fccf7085c2e` (CaCl6), initial-force rank 64 and max force 0.90668 eV/Å, under mode `explore`. The rationale explicitly cited the preceding four non-converged mock outcomes and proposed exploring a difficult structure. However, the other seven decisions were ranks 1–8; V2's median rank exactly matched Fixed, and overall overlap remained 87.5%, unchanged from V1. Thus the development trajectory contains one clear exploration move but remains strongly low-force/fixed-like. Reduced overlap is not an objective or evidence of improved quality.

Feedback was present in all rounds after the first and the round-6 rationale linked it to the high-force exploration. This establishes that the model consumed and discussed the observed history in this trajectory. It does **not** establish a counterfactual causal effect: a single API trajectory cannot tell us what it would have selected under a different history. The dedicated Mock/Replay test changes prior status and confirms that a history-conditioned response can select differently; that test validates the harness, not real-LLM causal behavior. The physics observations here are synthetic.

## Freeze and independent validation

The default V2 prompt/settings have been frozen as `gpt-v2.0.0` after this development audit. Exact prompt hash, model snapshot, sampling settings, visibility policy, proposed independent MatterGen seed, and formal protocol are in `results/gpt_v2_dev.c2jMbr/frozen_v2_protocol.json`. Current-pool results must not be included in the final performance table.

Use a fresh 64-CIF pool generated from `mattergen_base` with generation seed **5042**. After candidate generation, execute the existing Fixed screening path once on that pool to create the shared initial-force table and Fixed top-8; Random, Classical, GPT V1 and frozen GPT V2 must consume that exact manifest and screening CSV. Keep each method's runtime seed at 42, budget 8, geometry-v1 enabled, initial force visible, and the shared single-point cost attributed once to every method. Use the same CHGNet settings, then the pinned MatterSim/TRI2024 benchmark, 0.1 eV/atom threshold and StructureMatcher configuration. Preserve benchmark labels outside all planner states.

The first independent pool therefore requires one MatterGen generation of 64, 64 shared initial CHGNet single-point evaluations, 40 CHGNet relaxations (five methods × eight), 40 MatterSim evaluations, and 16 paid API decisions for GPT V1/V2. It has not been started: generating MatterGen candidates and running this full GPU/API experiment is a separate workload from the explicitly authorized development run. Do not put the already analyzed development pool into the confirmatory comparison.

## Factorial ablations

V2 has explicit independent `feedback_enabled` and `exploration_enabled` switches. The feedback-off switch hides prior observations from the planner context while preserving available candidates, features, initial forces and remaining budget. The exploration-off switch replaces only the exploration instruction section and narrows the self-reported mode enum to exploit/balanced; the scientific objective, visible descriptors, history, action schema fields, and other prompt sections remain constant.

Run a 2×2 design on the same frozen independent pool:

| Feedback | Exploration | Run |
|---|---|---|
| On | On | Frozen V2 primary |
| Off | On | Feedback ablation |
| On | Off | Exploration ablation |
| Off | Off | Combined ablation |

The feedback effect is the outcome difference between feedback-on and feedback-off averaged over exploration settings; exploration effect is defined analogously. Also report their interaction. These ablations add 24 more CHGNet relaxations, 24 MatterSim evaluations and up to 24 paid API decisions per pool. They should be run only after the primary independent pool is validated, with the same budget and labels kept blinded.

The switch behavior and preservation of other candidate fields are covered by `tests/test_openai_planner_v2.py`. Full CPU suite: 86 passed, 23 existing upstream warnings. No GPU physics or MatterSim was used for the V2 development experiment; the only paid work was its eight API requests.
