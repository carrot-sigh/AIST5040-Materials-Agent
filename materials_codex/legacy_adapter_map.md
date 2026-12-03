# Legacy adapter map

| Tool | Repository entry | Inputs and evidence | New physics |
|---|---|---|---|
| inspect_capabilities | workflow_bench.archive.Archive, frozen benchmark and effective preset | Ten frozen actions, per-backend references, generator identity. Search archive coverage further limits replay. | No |
| generate_candidates | Archive.search_record and Archive.verify_pool, PoolKey | Seed, chemical system, per-system pull index, generator configuration and raw CIF bytes. | No in replay |
| screen_candidates | Archive.search_record / select_signed | Full saved screening rows, frozen score and ordered survivor IDs. | No in replay |
| evaluate_candidates | Archive.physical_rows, V3Runner.annotate | CHGNet raw/relaxed input identity, backend-specific reference and EOS, fresh session registry. | No in replay |
| inspect_evidence | Session's published operation records | Current execution and released evidence only. | No |
| seal_and_validate | Archive.physical_rows for mattersim, V3Runner.annotate | Search seal precedes independent data access. Join on selected original CIF. Separate backend registry. | No in replay |
| Authorized live calculation | scripts/v3_crn_dev.py execute_stage, CRNPhysicalAdapter.generate_reserved, V3PhysicalPipeline.screen/evaluate and CheckedPhysics | MatterGen reserved pool, signed single-point funnel, backend-specific relaxation and Birch–Murnaghan EOS. CUDA models and cache-writing code belong only in an explicitly authorized live process. | Yes |

Archive.search_record validates the recorded screening internally before exposing a pool. The tool publishes its measurements only at screen time. The legacy Replay.advance selects an arm via V3Policy and is excluded from this adapter. Archive checks original identities and reads frozen files. Its temporary outputs and registry artifacts belong under the current session. This integration is independent of the frozen workflow benchmark executor.
