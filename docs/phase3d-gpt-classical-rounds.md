# GPT and Classical Selection: Round-by-Round Comparison

Source runs: matched GPT `results/gpt_matched__kzgzmon/gpt` and Classical `results/phase3d.nL3104/classical`. Both used the same 64-candidate pool, seed 42, geometry-v1 descriptors, visible initial CHGNet maximum forces, shared historical 64 single-point calls, real CHGNet settings, and eight-attempt budget. Stable/Novel are post-selection MatterSim/TRI2024 labels; they were not supplied to either planner.

In the compact feature column, `N` is CIF atom count, `ρ` is density in g/cm³, `V` is unit-cell volume in Å³, and `fractions` are element atomic fractions. Full lattice lengths/angles and complete feature objects are in `results/gpt_matched__kzgzmon/gpt_vs_classical_by_round.csv`. History lists observations available *before* the choice, as candidate ID/status/final maximum force. All listed observations converged. Full energy, elapsed time, failure field, rationale, full features, and labels are retained in that CSV. Energies are recorded there for completeness and must not be compared across unrelated compositions as normalized stability.

| Round | GPT: candidate / formula | Initial max force (eV/Å) | Public geometry summary | GPT prior feedback | GPT reason, condensed | Stable / Novel | Classical: candidate / formula | Initial max force (eV/Å) | Public geometry summary | Classical prior feedback | Classical reason | Stable / Novel |
|---:|---|---:|---|---|---|---|---|---:|---|---|---|---|
| 1 | `gen_12-569f4de39f2f` / BiPdPt2 | 0.00439 | N4, 3 species, ρ16.37, V71.58; Bi.25/Pd.25/Pt.50 | None | Lowest force; dense, compact; expected near equilibrium and reliable convergence. Also calls it stable, which the final labels do not support. | Yes / No | `gen_57-d95f0345ccb9` / Ba2Rh | 0.05286 | N6, 2 species, ρ4.78, V262.15; Ba.667/Rh.333 | None | Seeded cold start. | Yes / Yes |
| 2 | `gen_23-b777dac96b3b` / SrCdHgPd | 0.00843 | N4, 4 species, ρ8.58, V98.15; equiatomic | GPT: gen_12 converged, final force 0.0030 | Low force, dense/compact; infers low-force feedback predicts convergence. | No / Yes | `gen_20-71ebf5681a4d` / Sm6PbI11 | 0.19219 | N18, 3 species, ρ5.04, V824.73; I.611/Pb.056/Sm.333 | Classical: gen_57 converged, final force 0.0353 | Distance-kernel proxy plus exploration; score 0.369158. | Yes / Yes |
| 3 | `gen_56-8428c1213ba7` / ZrNbOsRu | 0.00348 | N4, 4 species, ρ11.73, V67.32; equiatomic | GPT: gen_12 0.0030, gen_23 0.0042; both converged | Lowest initial force among available candidates; cites earlier convergence. | Yes / No | `gen_9-e3627512f19e` / Sr2YbSbO6 | 0.28471 | N10, 4 species, ρ6.15, V152.86; O.60/Sb.10/Sr.20/Yb.10 | Classical: gen_57 0.0353, gen_20 0.0331; both converged | Updated proxy plus exploration; score 0.467911. | Yes / No |
| 4 | `gen_13-ecc73f7c086f` / TbAs | 0.00996 | N8, 2 species, ρ7.78, V199.64; As.50/Tb.50 | GPT: prior final forces 0.0030, 0.0042, 0.0027; all converged | Low force and remaining-budget rationale. | Yes / No | `gen_35-9fccf7085c2e` / CaCl6 | 0.90668 | N14, 2 species, ρ1.76, V475.78; Ca.143/Cl.857 | Classical: prior final forces 0.0353, 0.0331, 0.0281; all converged | Updated proxy plus exploration; score 0.528256. | Yes / Yes |
| 5 | `gen_29-a5b3033d048e` / DyCdHgPd | 0.01085 | N4, 4 species, ρ11.41, V84.65; equiatomic | GPT: prior final forces 0.0030, 0.0042, 0.0027, 0.0033; all converged | Low initial force; claims earlier low-force cases correlate with convergence. | Yes / No | `gen_16-2bb38213971f` / Ca2Cd17 | 0.05832 | N19, 2 species, ρ7.20, V459.02; Ca.105/Cd.895 | Classical: prior final forces 0.0353, 0.0331, 0.0281, 0.0379; all converged | Updated proxy plus exploration; score 0.552199. | Yes / No |
| 6 | `gen_37-3721544830e6` / Ho3AgN | 0.02499 | N5, 3 species, ρ9.52, V107.55; Ag.20/Ho.60/N.20 | GPT: prior final forces 0.0030, 0.0042, 0.0027, 0.0033, 0.0040; all converged | Lowest available initial force; says it may yield a stable structure. | Yes / No | `gen_28-5e95a2dc7f86` / BePt3Au | 0.34610 | N10, 3 species, ρ17.54, V149.85; Au.20/Be.20/Pt.60 | Classical: prior final forces 0.0353, 0.0331, 0.0281, 0.0379, 0.0234; all converged | Updated proxy plus exploration; score 0.582088. | No / Yes |
| 7 | `gen_39-1ae3991ace71` / Na2LiSbTe4 | 0.02474 | N8, 4 species, ρ5.19, V219.13; Li.125/Na.25/Sb.125/Te.50 | GPT: prior final forces 0.0030, 0.0042, 0.0027, 0.0033, 0.0040, 0.0250; all converged | Lowest available initial force; aims to maximize chance of successful relaxation. | No / Yes | `gen_54-61dea395829c` / Na3Hg2 | 0.08592 | N20, 2 species, ρ5.82, V536.17; Hg.40/Na.60 | Classical: prior final forces 0.0353, 0.0331, 0.0281, 0.0379, 0.0234, 0.0362; all converged | Updated proxy plus exploration; score 0.586181. | Yes / Yes |
| 8 | `gen_19-45e4a195cacb` / Tl3Ag(MoO4)2 | 0.29514 | N14, 4 species, ρ6.46, V267.57; Ag.071/Mo.143/O.571/Tl.214 | GPT: prior final forces 0.0030, 0.0042, 0.0027, 0.0033, 0.0040, 0.0250, 0.0381; all converged | Selects moderate-force, complex composition, expecting relaxation may improve it. | Yes / No | `gen_11-4415a951b3a2` / Rb3Dy2TmSe6 | 0.15658 | N12, 4 species, ρ5.47, V371.89; Dy.167/Rb.25/Se.50/Tm.083 | Classical: prior final forces 0.0353, 0.0331, 0.0281, 0.0379, 0.0234, 0.0362, 0.0491; all converged | Updated proxy plus exploration; score 0.584216. | Yes / No |

## Selection overlap

For equal-sized selections of eight, `overlap@8 = intersection / 8`. Jaccard is `intersection / union`; both are reported because “overlap rate” is otherwise ambiguous.

| Method pair | Shared candidates | Overlap@8 | Jaccard |
|---|---:|---:|---:|
| GPT – Classical | 0 | 0% | 0% |
| GPT – Fixed | 7 | 87.5% | 77.8% |
| GPT – Random | 1 | 12.5% | 6.7% |
| Classical – Fixed | 0 | 0% | 0% |
| Classical – Random | 1 | 12.5% | 6.7% |
| Fixed – Random | 2 | 25% | 14.3% |

GPT and Fixed share `gen_12`, `gen_13`, `gen_23`, `gen_29`, `gen_37`, `gen_39`, and `gen_56`. GPT and Random share `gen_29`. GPT and Classical share none. The all-method overlap data, including exact IDs for every intersection, are in `results/gpt_matched__kzgzmon/selection_overlap.csv` and `.json`.

GPT's final labels are 6 Stable, 2 Novel, 8 Unique and 0 S.U.N.; Classical's are 7 Stable, 5 Novel, 8 Unique and 4 S.U.N. GPT's eight candidates have no known missing nonempty reference subsystems except `Tl3Ag(MoO4)2`, which is missing Ag-Mo, Mo-Tl and Ag-Mo-Tl phases. A finite hull and Novel label are relative to the pinned corpus; incomplete coverage is not proof of physical novelty or exhaustive stability.

## Reading the feedback comparison

GPT's reconstructed request states contain all previous GPT observations: status, final energy per atom, final maximum force and runtime. At rounds 2–8, each previous selected candidate was observed as converged. GPT rationales mostly use initial force as a proxy for proximity to equilibrium and convergence, and sometimes make stronger stability language that the labels do not validate. Classical's rationale and logged score show its distance-kernel relaxation-success proxy being updated from the observations, with exploration coefficient 0.5; its implementation does not use energy. Its feedback is likewise all converged observations, including final forces. Neither planner received benchmark labels. Selection overlap or final labels alone do not establish that feedback caused a quality improvement.

The round-aligned CSV preserves complete public geometry (including lattice parameters), exact pre-decision histories, full rationale strings, and final labels: `results/gpt_matched__kzgzmon/gpt_vs_classical_by_round.csv`.
