# Codex-MADE+ · Budgeted crystal discovery

**AIST5040 course project.** Given two crystal generators and a limited number of expensive evaluations, which structures should a materials agent test next? Our latest system, **Codex · revised skill**, uses MatterGen to explore chemical systems, Chemeleon to target compositions, and CHGNet feedback to choose which candidates to evaluate. Once Codex seals its selections, MatterSim independently scores the original structures in the order chosen.

[Read the revised skill](.agents/skills/materials-discovery-v2-1/SKILL.md) · [Compare all nine methods](experiments/codex_made_plus_v2/README.md) · [Inspect one complete run](experiments/codex_made_plus_v2/example_at16.json)

## What did the revised skill change?

The original and revised skills give the same Codex harness different domain instructions. The revision tells Codex to inspect the candidate buffer before generating more, reconsider the split between Al–B–C and B–N–V after CHGNet feedback, and spend full evaluations in small batches. These were the observed outcomes over seeds 79601–79605. Hits and normalized discovery-curve area (nAUC) are means over five runs per cell.

| Codex configuration | Hits @16 | nAUC @16 | Hits @50 | nAUC @50 |
|---|---:|---:|---:|---:|
| Codex · no skill | 2.0 | 0.1750 | 3.2 | 0.1048 |
| Codex · original skill | 2.4 | 0.2162 | 3.0 | 0.0893 |
| **Codex · revised skill** | **2.2** | **0.2191** | **3.2** | **0.1013** |

At 16 slots, the revised skill had the largest mean discovery-curve area of the three Codex configurations, while the original skill found the most hits. The area rewards both finding more hits and finding them earlier. At 50 slots, the revised and no-skill configurations tied on final count. MatterGen · rule-ranked found 4.4 hits at that budget. Each hit is a MatterSim prediction meeting the study's stability, uniqueness, novelty and bulk-modulus criteria.

## Follow a real search

In the first scheduled 16-slot run, Codex requested 16 MatterGen structures from each chemical system, then eight Chemeleon structures each for V₃BN and V₂BN. Its final request returned to MatterGen for 16 more B–N–V draws. Across those 64 draws it used 49 CHGNet single-point screens and 16 full evaluations. MatterSim credited three of the 16 sealed inputs.

The first credited structure, V₃BN, had a CHGNet relaxed signed local hull distance of +0.00153 eV/atom and an EOS bulk modulus of 249.2 GPa. For the same input CIF, MatterSim returned −0.01742 eV/atom and 273.7 GPa. All 16 slots, including the misses, are available in the example.

From a clone, either command runs with Python 3 and its standard library. The first reads the two formal score tables. The second reconstructs the example's final count and nAUC from its ordered MatterSim credits.

```bash
python3 scripts/show_course_results.py
python3 scripts/show_course_results.py --example
```

## How to read the comparison

| Methods, in comparison order | Question |
|---|---|
| MatterGen · random → MatterGen · rule-ranked | How much does ranking help on the same MatterGen draws? |
| Chemeleon · random → Chemeleon · rule-ranked | Does the same selection comparison hold for Chemeleon? |
| Rule-based dual-generator planner | How far can fixed routing and selection rules go with both generators? |
| Codex · no skill → Codex · original skill → Codex · revised skill | How do domain instructions change discovery timing and final count in one harness? |
| MADE-inspired ReAct (DSPy) | How does another agent orchestration perform under the same physics budgets? |

The [experiment guide](experiments/codex_made_plus_v2/README.md) gives the nine-method scores, completion counts, screening rules, six tool schemas, per-seed data and separate follow-ups. The public release supports offline result inspection. Live generation and relaxation used the project's configured model checkpoints, reference sets and GPU services.

## Related work in this repository

- [GLASS Flow-GRPO 5k](experiments/glass_grpo_5k/README.md) documents the team's separate experiment on training a crystal generator.
- The [early LLM agent prototype](docs/agent-phase1.md) records the project's first search workflow.
- [Fixed screening](docs/fixed-screening.md) and the [GPU environment notes](docs/smoke-test.md) document the original materials pipeline.
