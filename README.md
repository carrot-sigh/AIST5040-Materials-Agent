# Codex-MADE+ and GLASS

**What should a crystal generator propose, and which crystals are worth an expensive evaluation?** Our AIST5040 course project studies both decisions. We post-train **GLASS** to explore more of chemical space. In a separate experiment, **Codex-MADE+** uses CHGNet measurements to choose which MatterGen and Chemeleon candidates to test next. MatterSim evaluates the selections after the search closes.

[**Explore crystals in 3D ↗**](https://hatttoomma.github.io/glass-grpo-crystal-novelty/) · [**GLASS checkpoint**](https://github.com/carrot-sigh/AIST5040-Materials-Agent/releases/tag/glass-grpo-5k-v1) · [**Codex skill**](.agents/skills/materials-discovery-v2-1/SKILL.md) · [**Nine-policy results**](experiments/codex_made_plus_v2/README.md)

| Contribution | What we found |
|---|---|
| [**GLASS · What to generate**](#generator) | Flow-GRPO raised the number of stable, unique and novel crystals from **31 to 277 per 1,024 draws**. Element combinations absent from the MP-20 training split accounted for **216 of the 246 additional hits**. |
| [**Codex-MADE+ · What to evaluate**](#search) | Across five development seeds, Codex with the revised skill averaged **1.60 hits by slot 4**, compared with **0.80** for the rule-based dual-generator planner. By slot 16 the planner led, **2.60 to 2.20**. |

<a name="search"></a>
## Codex-MADE+ · Which candidate should get the next evaluation?

Codex can explore Al–B–C or B–N–V with MatterGen, request an exact composition from Chemeleon, or revisit a crystal from an earlier batch. CHGNet supplies search-time evidence on individual structures. At the end of a run, the tools seal the original crystal files and their order. MatterSim independently evaluates that list.

![Paper Figure 2. The Codex search loop and a recorded decision to request both an exact composition and a broader chemical-system batch.](docs/figures/codex-decision.png)

*One decision from the paper (Fig. 2, original skill, seed 79601).* For Al₂B₃C₃, CHGNet returned a relaxed signed local hull distance of +0.1051 eV/atom and the bulk-modulus fit failed. Codex cited the measurement and requested two batches. The buffer admitted **0/8** from the exact-composition request and **16/16** from the broader Al–B–C request. Admission made a candidate eligible for evaluation.

### Early discoveries and final yield

The same Codex harness ran with three sets of instructions. Each entry is a mean over five development seeds. A hit requires the target chemistry, structural uniqueness, reference-relative novelty, relaxed signed local hull distance **< 0.10 eV/atom** and EOS bulk modulus **> 200 GPa** under independent MatterSim evaluation. nAUC gives earlier hits credit across more evaluation slots.

| Search policy | Hits @16 | nAUC @16 | Hits @50 | nAUC @50 |
|---|---:|---:|---:|---:|
| Rule-based dual-generator planner | 2.60 | 0.1735 | 2.20 | 0.0519 |
| Codex · no skill | 2.00 | 0.1750 | 3.20 | 0.1048 |
| Codex · original skill | 2.40 | 0.2162 | 3.00 | 0.0893 |
| **Codex · revised skill** | **2.20** | **0.2191** | **3.20** | **0.1013** |

The two budgets were run independently. At 50 slots, no-skill and revised-skill Codex tied on final yield, while MatterGen · rule-ranked averaged **4.40**. Stability was a frequent obstacle: among 325 distinct input crystals above 200 GPa, **257 (79.1%)** missed the local hull cutoff. The 68 passing both physical gates received operational credit in at least one trajectory. Incomplete reference calculations left their conservative confirmation unresolved. [Paper Fig. 3 · discovery curves and measured crystals](docs/figures/search-outcomes.png)

<details>
<summary><strong>How the nine policies compare</strong></summary>

| Policies in comparison order | Question |
|---|---|
| MatterGen · random → MatterGen · rule-ranked | How much does ranking help on matched MatterGen draws? |
| Chemeleon · random → Chemeleon · rule-ranked | How much does the same ranking help on Chemeleon draws? |
| Rule-based dual-generator planner | How far can fixed rules go using both generators and CHGNet feedback? |
| Codex · no skill → Codex · original skill → Codex · revised skill | How do domain instructions change discovery timing and count in one harness? |
| MADE-inspired ReAct (DSPy) | How does a different agent implementation perform under the same physics budgets? |

</details>

| Paper Table 4 · M7 @50 | Scored seeds | Mean SUNP | Mean nAUC |
|---|---:|---:|---:|
| MADE-inspired ReAct (DSPy), including follow-ups | **4/5** | **4.75** | 0.1573 |

The mean includes four seeds: 79601 (5 hits), 79603 (6), 79604 (5) and 79605 (3). Seed 79602 has no score. Only seed 79601 completed in the original formal batch. [Formal comparison](experiments/codex_made_plus_v2/README.md) · [Follow-up records](experiments/codex_made_plus_v2/react_followups_at50.csv)

<a name="generator"></a>
## GLASS · What changes when the generator is post-trained?

We froze the GLASS MP-20 1M autoencoder and updated its latent flow with Flow-GRPO for 5,000 updates. The matched checkpoints used the same decoder, 32-step sampler, evaluation seed and 1,024 unconditional draws. **SUN** counts samples that are simultaneously stable under the benchmark, unique within the generated set and novel relative to Alex-MP.

| Matched checkpoint | Stable / attempted | Novel / scored | SUN / attempted |
|---|---:|---:|---:|
| GLASS 1M | 886/1,024 (86.52%) | 43/960 (4.48%) | **31/1,024 (3.03%)** |
| GLASS 1M + Flow-GRPO 5k | 864/1,024 (84.38%) | 342/953 (35.89%) | **277/1,024 (27.05%)** |

![Paper Figure 1. The SUN trajectory during post-training, the source of additional hits, and sensitivity to the stability cutoff and number of elements.](docs/figures/glass-post-training.png)

*Where the gain came from (paper Fig. 1 and Table 2).* A separate comparison against the 27,136 MP-20 training structures found that SUN samples with previously unseen **element sets** rose from **14 to 230**. That accounts for 87.8% of the net SUN gain in this batch.

For a closer look, open **CoNiTe₄** in the crystal viewer. The generated crystal and its training-set counterpart share the formula and space group (P2/m), yet the shortest Te–Te separation is **2.99 Å** in the generated crystal and **3.38 Å** in the reference. [Inspect the crystal pair in 3D](https://hatttoomma.github.io/glass-grpo-crystal-novelty/)

The unconditional SUN benchmark and the stiffness search answer different questions. In a separate single-seed, chemistry-constrained pilot, each GLASS decoder variant earned **1/16** MatterSim hits with the additional stiffness requirement, versus **2/16** for conditioned MatterGen. The nine-policy Codex comparison used MatterGen and Chemeleon as its generators. [GLASS experiments and pilot results](experiments/glass_grpo_5k/README.md) · [Training and evaluation code](experiments/glass_grpo_5k/reproduction/README.md)

## Inspect the records

From a clone, these commands use only Python 3 and its standard library:

```bash
python3 scripts/show_course_results.py            # Nine policies, both formal budgets
python3 scripts/show_course_results.py --example  # Rebuild one revised-skill run from 16 sealed slots
```

The [worked example](experiments/codex_made_plus_v2/example_at16.json) includes every selected structure, its original CIF hash, both backends’ measurements and the three MatterSim credits. The [early LLM agent prototype](docs/agent-phase1.md) documents the project’s first search workflow.
