# Paper and slides research package

Start with the [handoff](FINAL_HANDOFF.md), the [main comparison](data/main_comparison.csv) and the [claim registry](audit/claims_and_sources.md). This bundle is the writing kit for an English AI-for-science paper and presentation on a budgeted, evidence-tracked materials agent.

| Need | Asset |
|---|---|
| Find experiments and provenance | [Experiment inventory](experiment_inventory.csv), [protocol matrix](protocol_matrix.csv), [evidence index](audit/evidence_index.csv), [historical evidence notes](audit/historical_evidence_notes.md) |
| Cite published numbers | [Main and paired tables](tables/paper_tables.md), [booktabs LaTeX](tables/paper_tables.tex), [per-seed data](data/results_normalized.csv) |
| Inspect scientific evidence | [Candidate data](data/candidate_evidence_summary.csv), [paired backend analysis](data/cross_backend_agreement.csv), [structural cluster audit](data/credited_structure_clusters.csv) |
| Write the methods | [Architecture](method/architecture_description.md), [scientific objective](method/scientific_objective.md), [algorithms](method/algorithms.md), [actual traces and skills](method/agent_tools_and_skills.md) |
| Draft the paper | [Outline](writing/paper_outline.md), [English section material](writing/paper_section_evidence.md), [research narrative](writing/research_narrative.md), [bibliography](literature/references.bib) |
| Draft the slides | [Nine main slides and three backups](slides/slide_storyboard.md), [speaker notes](slides/speaker_notes.md), [slide asset index](slides/slide_asset_index.md) |
| Check incompleteness | [Missing evidence](audit/missing_evidence.md), [separate scaling snapshot](data/budget50_snapshot_separate.csv), [claims to avoid](audit/claims_to_avoid.md) |

Read the data by experiment and protocol. Raw CIF and receipt locators point to the original repository, while the numerical extracts, captions, plotted data and writing assets are included. Run plotting_scripts/render.py inside figures with Python, Matplotlib, NumPy and SciPy to recreate the visualizations from these packaged data alone.
