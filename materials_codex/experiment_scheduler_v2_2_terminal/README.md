# Codex + Materials Skill

M4, M5 and M8 run native Codex with a ChatGPT subscription, `gpt-6.2-sol` and medium reasoning effort. The M4 turn has no materials Skill. The M5 turn explicitly mounts the pinned [Materials Skill](../made_plus_v2/skill/materials-discovery/SKILL.md). M8 mounts the [versioned Materials Skill](../../.agents/skills/materials-discovery-v2-1/SKILL.md). All three use the same Candidate Buffer, MatterGen and Chemeleon generators, and CHGNet search tools. The scientific service evaluates the sealed original CIFs with MatterSim. The [Skill drafts](../skills_draft) can be reviewed independently of the pinned M5 comparison.

The @16 phase refers to the original M1–M5 archive and adds R-MG, R-CH, M7 and M8. The @50 queue includes M1–M5, R-MG, R-CH, M7 and M8. M7 keeps its own private Responses transport with DSPy 3.2.1 and a separate smoke action. The native subscription runner accepts no API key.

## Inspect the release

In the repository root, use the science Python from the sibling `../.venvs/mattergen` environment.

```bash
runner=materials_codex/experiment_scheduler_v2_2_terminal/run.sh
"$runner" inspect
```

This prints the method list, budget caps and Skill location. For offline scheduler tests, install the science dependencies and DSPy 3.2.1 in that environment, or use the existing pinned DSPy dependency directory as shown below.

## Reproduce on an equipped host

Point this independent checkout to the original immutable scientific inputs. The command creates ignored links in the release checkout only. It expects the existing frozen source manifest, reference phases, matched generator records, weights and a compatible science environment. The checkpoint paths are part of the original runtime protocol.

```bash
../.venvs/mattergen/bin/python -B -m \
  materials_codex.experiment_scheduler_v2_2_terminal.link_runtime /path/to/asset-checkout

run="$PWD/results/codex_materials_skills_release/prep_reproduction"
mkdir -p "$run"
"$runner" prepare "$run"
"$runner" dry-run "$run"
"$runner" status "$run"
```

The release keeps the existing per-GPU lease. On a host shared with another scheduler checkout, set `MATERIALS_GPU_LEASE_ROOT` to the existing scheduler's lease directory before starting or resuming. The release writes trajectories only under its own `results/codex_materials_skills_release/`.

For an authorized run, `smoke` and `start` each require the prepared configuration SHA-256. `start` also requires the allocated GPU UUID. Credentials for M7 belong in locally ignored files or the invoking shell. The M7 channel uses local `.env.llm-agent` for route metadata and the actor header and accepts the API key from the shell, a local 0600 key file or the dotenv file. See `"$runner" --help` for scheduler actions.

The [paper and slides evidence package](../../results/final_research_paper_slides_package/v2_evidence/00_START_HERE.md) uses the previously captured archive rows. Its tables and figures can be rebuilt without the runtime assets.
