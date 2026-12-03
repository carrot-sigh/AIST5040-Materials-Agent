---
name: materials-discovery
description: Generate or replay candidate crystals, screen and evaluate MLIP predictions, diagnose evidence and report materials discovery using the project materials MCP tools. Use for MatterGen, CHGNet and independent MatterSim workflows.
---

Start with `materials.inspect_capabilities`. Record its run ID, mode, supported conditioning, reference coverage, next actions and remaining slots. Use the user's element constraints, property targets and budget. Ask for clarification if scientifically consequential constraints are ambiguous. Choose a covered compatible system yourself. A modulus target is a screening objective. The frozen generator conditions on chemical system and energy above hull.

1. Call `generate_candidates` with the issued generation configuration. Call `screen_candidates` on its pool. Send the returned ordered selected references unchanged to `evaluate_candidates`.
2. Read the returned CHGNet feedback. Inspect released records with `inspect_evidence` if needed. Explain how the observations informed the next arm, continuation or early stop. Recheck next-action coverage when needed. Reserve 16 generation and up to four full slots per round. Failed property attempts consume their slots. Respect a smaller user budget.
3. Use only published scientific tool receipts. An unavailable replay action has no measured result. Keep missing EOS values null and the modulus judgment unknown. Uncovered references cannot establish stability. Distinguish single-point ranking from relaxed hull and EOS. Each backend needs its own frozen reference.
4. Once ready, call `seal_and_validate` to seal the assessed candidates and release independent MatterSim results. Search ends here. Never access hidden archives, future pools or terminal measurements through shell, file tools or other channels.
5. Report mode, logical slots, credited counts by backend, at least one original CIF SHA-256, paired values with units, missingness, evidence refs and limitations. Apply the strict relaxed local hull <0.10 eV/atom and Birch–Murnaghan EOS modulus >200 GPa predicates. Describe reference-relative novelty and trajectory-specific unique/credit. Both backends provide MLIP predictions. DFT and experimental validation require separate evidence.

The six tools under MCP server `materials` are the scientific interface. Use replay by default. Only a human operator may open a separately authorized live allocation.
