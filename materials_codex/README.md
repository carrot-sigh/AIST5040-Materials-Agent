# Codex-native materials discovery

For the current dual-generator release, see the [V2 terminal scheduler and Materials Skill](experiment_scheduler_v2_2_terminal/README.md). The workflow below describes the earlier replay interface.
Start in the repository root with the account's existing Codex CLI.

```sh
sh materials_codex/start.sh -m gpt-6.2-sol
```

In Codex, request `$materials-discovery`, supply a scientific goal, element constraints and a budget, and specify **replay**. For example, ask for near-stable, stiff novel candidates within two rounds, CHGNet evidence and independent MatterSim results. Codex chooses a covered chemical system after inspecting the current capabilities. It can change arms or seal early. Set `MATERIALS_ROUND_LIMIT=2` when launching the client to enforce a two-round host cap (accepted values 1–4). Confirm the native MCP prompts for the calls you authorize. One stdio server instance owns one execution.

The project [.codex/config.toml](../.codex/config.toml) registers the stdio service for trusted workspaces. The installed CLI recognized the repo Skill but did not load this project's configuration layer under the current trust settings. The launcher supplies only the named materials MCP registration for its own process. The installed account's trust settings, approval policy and sandbox remain in force. Noninteractive `codex exec` with approval policy `never` cannot answer the initial MCP approval request on this installation.

## Tools and scientific evidence

| Tool | Input from the current session | Released information |
|---|---|---|
| inspect_capabilities | none | Run ID, generation configuration, model and reference coverage, currently covered next actions, remaining logical slots |
| generate_candidates | run, admitted system, generation configuration | 16 raw CIF identities, pool key and manifest hash |
| screen_candidates | run and current pool | Saved or calculated signed single-point distances, maximum forces, frozen funnel scores, flags and ordered Top-4 |
| evaluate_candidates | run, pool and ordered selection | CHGNet relaxed hull, Birch–Murnaghan EOS modulus, missingness, qualifications and freshly assigned trajectory discovery credits |
| inspect_evidence | run, released view, optional pool or evidence reference | Run-scoped receipts, measurements, provenance or operation history |
| seal_and_validate | run and stop reason | Durable seal, same-input independent MatterSim results, separate backend credit totals |

Replay uses actual Phase 8 records. At each seed the adapter uses a contiguous archived same-system history so the history-dependent screening input is preserved. Different systems can be interleaved in a new order. Ties between witnesses use a fixed method order. Unavailable arms return `replay_unavailable`. Model-specific physical rows and the sealed annotation must agree. Archived reference-relative novelty collision lists belong to their exact relaxed structure. Structural uniqueness and discovery credit are recalculated separately for each backend in this execution.

The two property thresholds are strict: relaxed signed local hull below 0.10 eV/atom, EOS modulus above 200 GPa. A failed EOS has a null value and an unknown modulus verdict. The hull is relative to a backend-compatible, bounded reference. Search evidence is CHGNet-only until the raw selection has been sealed. These are MLIP predictions.

Default limits are 4 rounds, 64 generated slots, 16 complete CHGNet slots and 16 independent MatterSim slots. Every request carries the current run ID where applicable. A started round reserves its allocation, including failed evaluations. Archived attempts cost logical slots and consume zero new scientific compute. A blocked execution retains its evidence and charges. The server starts a new replay session per connection. Live allocation names are single-use and ambiguous work is never automatically restarted.

## Authorized live operation

The installed project launcher defaults to replay. Live needs separate operator authorization, one allocated GPU, a new seed, allowed systems, local pinned weights, matching per-backend reference/model identities and writable execution space. To attach the same stdio server to Codex after receiving that authorization, use a process-scoped MCP registration like the one below. Replace the allocation, seed and system with the approved values; supply only the scheduler-assigned GPU variable. Keep the normal MCP confirmation prompts.

```text
/usr/local/bin/codex \
  -c 'mcp_servers.materials.command="/bin/sh"' \
  -c 'mcp_servers.materials.args=["materials_codex/serve.sh","--mode","live","--authorized-live-run","ALLOCATION","--seed","SEED","--system","SYSTEM"]' \
  -c 'mcp_servers.materials.cwd="/home/user/gxq/5040/AIST5040-Materials-Agent"' \
  -c 'mcp_servers.materials.env_vars=["CUDA_VISIBLE_DEVICES"]' \
  -c 'mcp_servers.materials.tool_timeout_sec=86400'
```

The host constructs the frozen V3 stage pipeline and the CRN MatterGen adapter. Energy cache, raw pools, backend registries and output are session-local. The independent calculator is only constructed after the seal. The live scientific path is wired but has no new GPU integration test in this delivery. Actual live compute is not inferred from logical receipts. The live host journal and calculator initialization files record attempted stages. An MCP client's ability to call these six tools does not grant it a general filesystem API. Separately enabled shell/file tools in a general-purpose Codex client have that client's own permissions.

## Reproduce and inspect

```sh
python -B -m unittest discover -s materials_codex/tests -v
sh materials_codex/serve.sh --export-schema
sh materials_codex/start.sh mcp get materials --json
python -B materials_codex/tests/discovery.py
```

Tool input and receipt schemas are exported from [contracts.py](contracts.py). [legacy_adapter_map.md](legacy_adapter_map.md) identifies the scientific code. The stdio server uses the installed scientific environment and JSON-RPC framing. It needs no additional MCP SDK. Six scientific tools are exposed through a single interface.

Outputs are in [results/codex_materials_agent_mvp](../results/codex_materials_agent_mvp). Each run has an ordered event log, logical ledger, released results, a source index with record pointers and hashes, and a seal when completed. The replay compute guard intercepts physical model construction, model loading, GPU initialization, process launches and network connections. The CLI engineering test's separate records are in `verification/`. Each real model test is an engineering check outside the frozen experiments.

