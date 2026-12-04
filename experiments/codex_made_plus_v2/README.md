# Codex-MADE+ V2 · Experiment guide

The experiment asks how to spend a fixed crystal-discovery budget. It starts with selection within a single generator, then adds generator routing, domain instructions in a common Codex harness, and a separate ReAct implementation. Archive IDs below join the display names to the per-seed CSVs.

## Formal results

Each cell under Hits is the mean number of independently credited MatterSim structures per scored trajectory. Each budget has its own runs. The five seed IDs are 79601–79605.

| Order | Method | Archive ID | Scored @16 | Hits @16 | nAUC @16 | Scored @50 | Hits @50 | nAUC @50 |
|---:|---|---|---:|---:|---:|---:|---:|---:|
| 1 | MatterGen · random | R-MG | 5/5 | 0.6 | 0.0368 | 5/5 | 2.0 | 0.0478 |
| 2 | MatterGen · rule-ranked | M1 | 5/5 | 2.4 | 0.1662 | 5/5 | 4.4 | 0.1027 |
| 3 | Chemeleon · random | R-CH | 5/5 | 0.0 | 0.0000 | 5/5 | 0.0 | 0.0000 |
| 4 | Chemeleon · rule-ranked | M2 | 5/5 | 0.0 | 0.0000 | 5/5 | 0.0 | 0.0000 |
| 5 | Rule-based dual-generator planner | M3 | 5/5 | 2.6 | 0.1735 | 5/5 | 2.2 | 0.0519 |
| 6 | Codex · no skill | M4 | 5/5 | 2.0 | 0.1750 | 5/5 | 3.2 | 0.1048 |
| 7 | Codex · original skill | M5 | 5/5 | 2.4 | 0.2162 | 5/5 | 3.0 | 0.0893 |
| 8 | **Codex · revised skill** | M8 | 5/5 | 2.2 | 0.2191 | 5/5 | 3.2 | 0.1013 |
| 9 | MADE-inspired ReAct (DSPy) | M7 | 5/5 | 2.0 | 0.1882 | **1/5** | 5.0 | 0.1812 |

**Within-generator selection.** Each random control used the same realized generator draws as its rule-ranked counterpart for that seed and budget. On MatterGen, ranking added 1.8 mean hits at 16 slots and 2.4 at 50 slots. On these Chemeleon draws, both selectors finished with zero credited hits at both budgets.

**Routing and instructions.** The dual-generator rule can route a promising MatterGen composition to Chemeleon using already purchased CHGNet measurements. The Codex configurations can choose a generator, inspect a shared buffer, and request evaluations within one outer turn with multiple tool calls. The revised skill addresses allocation across chemical systems and how to respond to low generator yield. Its independent hit counts by seed were **3, 1, 2, 2, 3** at 16 slots and **1, 3, 3, 3, 6** at 50. These are separate allocations, so the @16 count need not be a prefix of @50.

**M7 @50 including follow-ups (paper Table 4).** Scored seeds **4/5**, mean SUNP **4.75**, mean nAUC **0.1573**. The four scores were 5 (79601), 6 (79603), 5 (79604) and 3 (79605), totaling 19 hits. Seed 79602 has no score after an API tunnel failure. The formal-only row above covers seed 79601 alone.

[Formal @16 CSV](formal_at16.csv) · [Formal @50 CSV](formal_at50.csv) · [Follow-up CSV](react_followups_at50.csv)

## What one hit costs and what it means

| Allocation per trajectory | Generator draws | CHGNet single-point screens | Full CHGNet evaluations | Independent MatterSim evaluations |
|---|---:|---:|---:|---:|
| @16 | 64 | 64 | 16 | 16 |
| @50 | 200 | 200 | 50 | 50 |

These are limits. Each method can use fewer slots. Missing or interrupted trajectories have empty score fields. A completed run with measured zero discoveries has a numeric zero.

- **Select.** MatterGen supports chemical-system exploration. Chemeleon supports composition-targeted generation. Before a full purchase the shared buffer can rank candidates by the original screening score, by signed hull, or by Pareto fronts over signed single-point hull distance, maximum force and packing density. The Pareto selector favors lower hull and force and higher atom density. Within a front it first considers composition and geometry separation from earlier purchases. Density is a structural proxy. [Frozen acquisition code](acquisition.py)
- **Evaluate.** CHGNet relaxation and a Birch–Murnaghan equation-of-state fit return search-time stability and bulk modulus. After sealing, MatterSim independently evaluates the same ordered original input CIFs. Operational discovery credit requires the allowed elements, relaxed signed local hull distance **< 0.10 eV/atom** against the backend's references, EOS bulk modulus **> 200 GPa**, novelty relative to the reference set, and structural uniqueness within the trajectory. Missing EOS values remain unknown.
- **Score.** Let $C_i$ be the cumulative number of MatterSim credits through allocated slot $i$, carrying the count forward across unused slots. For a budget of $K$ slots, nAUC is $\sum_{i=1}^{K} C_i$ divided by $K(K+1)/2$. Earlier discoveries contribute at more slots. [Scoring implementation](../../src/materials_agent/search/runtime.py)

## Inspect the implementation and records

| File | What it contains |
|---|---|
| [Original skill](original_skill.md) and [revised skill](../../.agents/skills/materials-discovery-v2-1/SKILL.md) | The exact domain instructions used in the two skill conditions. All three Codex configurations used `gpt-6.2-sol` with medium reasoning. |
| [Tool catalog](tools.json) | The public input schemas for `capabilities`, `generate`, `buffer`, `screen`, `evaluate` and `seal`. The final call ends selection and triggers independent evaluation. |
| [Example @16](example_at16.json) | Generation requests, allocated and used budget, all 16 selected structures, original CIF identities, both backends' measurements, pass flags and evidence digests for the first scheduled revised-skill seed. |
| [Source identities](sources.json) | Archive-relative source locations and SHA-256 hashes for the formal tables, later attempts, example, skill and ranking implementation. |
| [CPU results viewer](../../scripts/show_course_results.py) | Reads the score CSVs or reconstructs the worked example from per-slot credits with Python's standard library. |

The @16 comparison combines the 25 original trajectories for M1–M5 with 20 additional trajectories. The @50 campaign scheduled all 45 separately. For the later DSPy supplement, seeds 79603 and 79605 completed with 6 and 3 hits. Seed 79604 reached the cumulative token stop and has no score in that attempt. An independent run of 79604 with the cumulative token limit removed completed with 5 hits. All four follow-up rows retain their own run labels and stay outside the formal means.
