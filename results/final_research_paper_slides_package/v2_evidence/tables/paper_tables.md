# Manuscript tables

## Scientific task and method configurations

Method configurations. Shared caps are 64 draws, 64 single points, 16 CHGNet full and 16 terminal MatterSim evaluations.

| ID | Method | Generator | Controller / acquisition |
| --- | --- | --- | --- |
| M1 | MatterGen deterministic | MatterGen | Frozen acquisition ranking |
| M2 | Chemeleon deterministic | Chemeleon | Frozen acquisition ranking |
| M3 | Deterministic hierarchy | Both | Rule-based feedback routing and ranking |
| M4 | Codex, no Skill | Both | Native model selects generator and CIF |
| M5 | Codex, original Skill | Both | Native model with original guidance |
| R-MG | MatterGen random | MatterGen replay | Uniform over available eligible CIFs |
| R-CH | Chemeleon random | Chemeleon replay | Uniform over available eligible CIFs |
| M7 | MADE-style ReAct | Both | DSPy ReAct on private Responses API |
| M8 | Codex, Skill v2.1 | Both | Native model with versioned feedback guidance |

## Main materials discovery results

Verified development-seed results at budget 16. Hits are trajectory credits and the unit of replication is the seed.

| Method | Mean S.U.N.P. | Total hits | Mean nAUC | Valid seeds |
| --- | --- | --- | --- | --- |
| M1 | 2.40 | 12 | 0.1662 | 5/5 |
| M2 | 0.00 | 0 | 0.0000 | 5/5 |
| M3 | 2.60 | 13 | 0.1735 | 5/5 |
| M4 | 2.00 | 10 | 0.1750 | 5/5 |
| M5 | 2.40 | 12 | 0.2162 | 5/5 |
| R-MG | 0.60 | 3 | 0.0368 | 5/5 |
| R-CH | 0.00 | 0 | 0.0000 | 5/5 |
| M7 | 2.00 | 10 | 0.1882 | 5/5 |
| M8 | 2.20 | 11 | 0.2191 | 5/5 |

## Paired differences at budget 16

Left-minus-right differences over jointly verified seeds. W/T/L is wins, ties and losses on the stated endpoint.

| Contrast | Pairs | S.U.N.P. diff. | W/T/L | nAUC diff. | W/T/L |
| --- | --- | --- | --- | --- | --- |
| M5 - M4 | 5 | 0.40 | 2/2/1 | 0.0412 | 3/1/1 |
| M8 - M5 | 5 | -0.20 | 2/0/3 | 0.0029 | 3/0/2 |
| M8 - M3 | 5 | -0.40 | 2/0/3 | 0.0456 | 4/0/1 |
| M8 - M7 | 5 | 0.20 | 2/2/1 | 0.0309 | 3/0/2 |
| M1 - R-MG | 5 | 1.80 | 5/0/0 | 0.1294 | 5/0/0 |
| M2 - R-CH | 5 | 0.00 | 0/5/0 | 0.0000 | 0/5/0 |
| M3 - M1 | 5 | 0.20 | 1/3/1 | 0.0074 | 2/1/2 |

## Frozen workflow and controlled feedback

Separate acceptance experiments. Workflow uses scientific acceptance rate. Feedback uses strict success.

| Study | Condition | Accepted / scored |
| --- | --- | --- |
| Workflow | rules | 12/12 |
| Workflow | one-shot | 6/12 |
| Workflow | agent | 6/12 |
| Feedback | F | 3/6 |
| Feedback | B | 3/6 |
| Feedback | R | 6/6 |
| Feedback | Rules | 6/6 |
