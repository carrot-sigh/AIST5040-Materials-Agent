# GLASS Flow-GRPO at 5,000 updates

Starting from GLASS MP-20 1M, Flow-GRPO increased MatterSim SUN from **3.03%** to **27.05%** (31 → 277 of 1,024). The 5k checkpoint also scored above the MatterGen MP-20 baseline (**24.12%**) in this unconditional evaluation. On the separate AIST conditional search pilot, it produced **1/16** Operational SUNP hits versus MatterGen's **2/16**.

## Training and learning rate

We froze the autoencoder and updated the latent flow with a Chemeleon2-inspired reward combining creativity and energy at equal weights. Each update used one group of 64 rollouts. The sweep restored AdamW and RNG state after 256 updates.

| Learning rate | Reward at 256 | Reward at 1,000 | SUN at 256 | SUN at 1,000 |
|---|---:|---:|---:|---:|
| `1e-4` | 1.273 | 1.361 | 10.74% | 15.82% |
| `5e-4` | 1.460 | 1.428 | 21.68% | 19.63% |
| `1e-3` | 1.466 | 1.428 | 23.73% | 19.53% |

Reward is the mean over the last 64 updates. The higher rates led early on SUN and had lower MatterSim stability at 1k. We continued `1e-4` alone to 5k, where the mean reward was **1.416**. SUN fluctuated between checkpoints. [Sweep counts](metrics/lr-evaluation.csv) · [SUN by checkpoint](metrics/sun-by-update.csv)

![Total creativity and energy reward over 5,000 Flow-GRPO updates at learning rate 1e-4](figures/reward-5k.png)

## Unconditional SUN

Each model generated 1,024 samples with its own sampler. We used the same MatterGen 1.0.3 evaluator, MatterSim 1M potential, 500-step relaxation cap, and MP2020-corrected Alex-MP reference. S and SUN use all attempts as the denominator. U and N use the structures that received scores.

| Model | S | U | N | **SUN** |
|---|---:|---:|---:|---:|
| FlowMM (ESS-Flow, MP-20) | 38.48% | 99.27% | 62.90% | 12.01% |
| CrystalFlow (DNG, MP-20) | 21.19% | 99.70% | 78.08% | 9.47% |
| Chemeleon2 base (MP-20) | 50.10% | 98.31% | 39.87% | 9.08% |
| MatterGen `mp_20_base` | 44.92% | 99.39% | 74.82% | 24.12% |
| GLASS 50k | 57.71% | 99.43% | 53.61% | 20.90% |
| GLASS 1M | 86.52% | 97.40% | 4.48% | 3.03% |
| **GLASS 1M + Flow-GRPO 5k** | **84.38%** | **96.22%** | **35.89%** | **27.05%** |

[Counts, denominators and sampler steps](metrics/baseline-sun.csv)

## Conditional residuals

We froze the 5k model and trained a small residual network to predict a velocity correction from a chemical-system embedding. The three variants used velocity MSE alone, MSE plus one-step composition supervision, or MSE plus short-rollout composition supervision. Here, P means an exact match to the requested element set.

| Pilot | Result |
|---|---|
| 128 MP-20 test conditions and 160 draws across 10 fixed systems | The one-step composition variant matched 1 target in each pilot. All variants had zero SUNP hits. |
| F–O–V, 106 training structures, 64 draws | P rose from 1 to 15 and SUNP from 0 to 1. [Relaxed hit](metrics/f-o-v-match.extxyz) |
| Co–Fe, 237 cached Alex-MP-20 training structures, 32 draws per checkpoint | Steps 500, 2k and 6k had no exact matches. Step 12k matched once, but the structure failed stability. All checkpoints had zero SUNP. [Counts](metrics/co-fe.csv) |

## AIST5040 workflow

We used Phase 4.3 from commit [`c33eadf`](https://github.com/carrot-sigh/AIST5040-Materials-Agent/commit/c33eadf8210fc92b90ca0e334c8a3e89b86ffd58), with seed 103 and one round each for B–C–Ti, B–C–V, B–N–Ti and B–N–V. Each arm handed 64 candidates to the workflow and used 16 CHGNet and 16 independent MatterSim relaxation and EOS slots. Operational SUNP requires exact chemistry, a local hull distance below 0.1 eV/atom, uniqueness, novelty, and bulk modulus above 200 GPa.

| Generator or decoder | Proposals → admitted | CHGNet SUNP | MatterSim SUNP |
|---|---:|---:|---:|
| MatterGen with native chemistry and energy conditioning | 64 → 64 | 4/16 | **2/16** |
| GLASS with exact element-set projection | 64 → 64 | 3/16 | 1/16 |
| GLASS with fixed occupied slots | 64 → 64 | 3/16 | 1/16 |
| GLASS with fixed slots and latent guidance | 64 → 64 | 1/16 | 1/16 |
| Guided GLASS with geometry shortlist | 4,096 → 64 | 2/16 | 1/16 |
| Guided GLASS with CHGNet single-point shortlist | 4,096 → 64 | 1/16 | 1/16 |

The larger pools took **17.89 s** with geometry screening and **30.27 s** with 1,024 additional CHGNet single-point calls. Both times include generation and shortlisting. MatterGen's fastest round of 16 candidates took 131.12 s. The shortlist arms completed all 16 MatterSim relaxations and EOS fits, but each still had only one near-hull hit. These are single-seed pilot results. [Metrics and timings](metrics/aist-decoder.csv) · [Per-system results](metrics/aist-by-system.json)

[Source snapshots and reproduction notes](reproduction/README.md)
