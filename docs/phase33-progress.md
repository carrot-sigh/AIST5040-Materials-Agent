# Phase 3.3 — final integration validation, 2026-11-29

Status: **blocked, not benchmark-ready**. No resource-download approval or paid
API approval was received during this task. No download, generation request,
new physical calculation, reference recalculation, commit or push was performed.
EXP-006 was not requested again. Existing Random/LinUCB experiments were not rerun.

## Actual verification

- The official `ml_bulk_modulus` local file remains a 134-byte Git LFS pointer.
  Expected weights: 511,777,406 bytes, SHA256
  `67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6`.
  Repository `microsoft/mattergen`, revision
  `5244495dd9a979ff71abc7548a0b14b9deb0069a`. These are the pinned identity and
  expected integrity values; actual weights have **not** been downloaded or verified.
- Two RTX 5090 GPUs were present, each 32,607 MiB, observed utilization 0%,
  memory 15 and 148 MiB. This is a point-in-time resource check, not a reservation.
- DNS resolves OpenAI. Port 17897 listens, but an HTTP CONNECT to OpenAI resets
  after about 0.049s. CONNECT to example.com also resets after about 0.041s.
  Authenticated non-generation GET `/v1/models` through the required HTTP/1.1
  client returned `ReadError` after 0.050s. No generation request was issued.
- Direct TCP/TLS attempt failed with OSError after 10.007s; no successful direct
  TLS handshake was established. The institutional HTTPS proxy accepted CONNECT,
  but unauthenticated HTTPS GET `/v1/models` returned HTTP403. This does not prove
  an OpenAI-origin response or working API access. The application proxy was not changed.
- `sshd` processes exist; no `ssh`/`autossh` forwarding client was visible. The
  loopback listener owner and external forward topology remain unconfirmed.
  Evidence supports a broken local-forward/upstream path, not a model error.
  Remote proxy health and SSH lifecycle cannot be repaired without their actual
  operator/topology. No unrelated service or network setting was modified.
- Existing API configuration remains HTTP/1.1, explicit `OPENAI_PROXY_URL`, SDK
  retries 0, request timeout 120s, connect timeout 10s; application limits remain
  two attempts per clean decision. The standalone reliability trial uses one
  attempt each. No timeout increase or retry-counter reset was used as a workaround.

Sanitized observations and dependency versions are under
`results/phase33_20261129/`. Keys, authorization headers and arbitrary network
response bodies were not saved.

## Narrow integration correction

`search/api_reliability.py` previously continued its 20-request loop after a
failed trial. It now stops at the first failed trial, replays that failure without
another call, and saves latency, token, failure and known/unknown cost accounting.
An interrupted request with an intent but no durable result remains ambiguous;
resume fails closed and records unknown cost. Before any paid request, the run
command now repeats the authenticated read-only connectivity/model check and
requires HTTP200 with configured-model availability.

This changes only the standalone reliability harness. GPT V2/V3 planners,
prompts, Runner, physics, references, matching, thresholds and historical
artifacts were not changed. Four new mocked CPU tests cover failure-stop/replay,
20-valid success, ambiguous-request handling and failed-preflight dispatch prevention.

CPU suite: **179 passed, 30 warnings, 5.03s**, no skips or failures. No GPU
inference or paid API call was used by the tests. Warnings are upstream
deprecation, fixture/uncertainty and scientific-input warnings, as in Phase 3.2.

## Six-method integration status

| Method | Real validation | Remaining gate |
|---|---|---|
| Random System | Phase3.2 real16→4 complete, CHGNet/MatterSim operational0/0 | Formal approval/protocol freeze |
| LinUCB | Phase3.2 real16→4 complete, operational0/0 | Formal approval/protocol freeze |
| MatterGen Direct | Adapter/mock tests pass; real generation not run | Download approval, actual hash verification, real16→4 |
| GPT One-Shot | Complete-sequence persistence/replay mocked tests pass | API reliability, approval, real planning and16→4 |
| GPT Scalar | EXP-006 engineering workflow complete with fallback | Clean EXP-006B |
| GPT Diagnostic | EXP-006 engineering workflow complete with fallback | Clean EXP-006B |

EXP-006 remains excluded from the primary scientific ablation. Its physical
outcomes do not supply a clean feedback comparison. Reliability trials, One-Shot
and EXP-006B have **not** been executed in Phase3.3: results are unavailable,
not zero successes/hits. New physical/API expenditure and logical charges are zero.
No request was dispatched whose Phase3.3 cost is unknown; invoice data remain unavailable.

## Freeze proposal

`configs/benchmark-freeze-proposal-phase33.json` is a **proposal**, not a runtime
configuration change. It records explicit46-element whitelist/72-element
blacklist, both source-policy hashes, training evidence caveats, four-system
pool/hash/reference manifests, matcher, EOS, endpoints, reward, registry,
Direct restrictions, request policy, metrics and proposed formal seeds101–105
with64→16 per method. Those seeds/budgets are unapproved and were not executed.

The runtime elemental file and reviewed proposal have identical allowed/forbidden
sets. Architecture/sampling-mask support is not verified checkpoint-specific
training coverage. Original designated blacklist fidelity still requires the
missing proposal document and project-owner approval. Historical per-system
bounded reference manifests differ by their staged admission/remediation; retain
their exact hashes and disclose that limitation rather than silently claiming a
uniform exhaustive hull. No formal full-reference thermodynamic claim is supported.

Readiness requires actual Direct validation, 20/20 reliability, real One-Shot,
clean EXP-006B, explicit elemental/protocol approval and acceptance of approximate
reference-hull limitations. If Direct rejects every candidate, its rejection path
is validated but its end-to-end candidate evaluation remains unvalidated.

## Reproduction and conditional execution

From the repository root, CPU tests and free connectivity check:

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ../.venvs/mattergen/bin/python -m pytest -q tests
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.api_reliability --stage preflight \
  --output-dir results/phase33_20261129/api_reliability
```

The tunnel operator should check the upstream HTTP proxy on its actual host,
confirm whether the existing listener is a reverse forward, inspect its SSH
session logs and reconnect the existing forward. Use the operator-confirmed
topology/keepalive instructions in `phase32-api-reliability.md`; do not start an
unknown competing forward or substitute another API route silently. Require
the authenticated model check above to succeed before paid testing.

Only after explicit approval, download to a new asset directory:

```bash
HF_HUB_OFFLINE=0 ../.venvs/mattergen/bin/python - <<'PY'
from pathlib import Path
from hashlib import sha256
from huggingface_hub import hf_hub_download
for name in ['config.yaml', 'checkpoints/last.ckpt']:
    result = hf_hub_download(
        repo_id='microsoft/mattergen',
        revision='5244495dd9a979ff71abc7548a0b14b9deb0069a',
        filename='checkpoints/ml_bulk_modulus/' + name,
        local_dir=Path('results/phase33_assets'))
    if name.endswith('last.ckpt'):
        path = Path(result)
        assert path.stat().st_size == 511777406
        assert sha256(path.read_bytes()).hexdigest() == \
            '67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6'
PY
```

Then approved Direct real16→4, fresh development seed48 (round seeds48,49),
preserving the Phase3.2 blocked preparation:

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ../.venvs/mattergen/bin/python -m materials_agent.search.baseline_experiment \
  --policy direct --seed 48 --output-dir results/phase33_20261129/direct \
  --direct-checkpoint-dir results/phase33_assets/checkpoints/ml_bulk_modulus
```

Only after connectivity and paid approval, reliability (max20 requests, one
attempt each; stop on first failure):

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.api_reliability --stage run --approved-paid-test \
  --output-dir results/phase33_20261129/api_reliability
```

A failure blocks subsequent paid experiments. Real One-Shot remains an interface
and mocked test, not a completed real smoke or a new validated CLI. Its guarded
real-run orchestration must persist the entire plan before physical work and
export usage/latency before claiming Task D complete. Do not label the existing
mocked policy test a real integration test.

After20/20 plus separate clean-run approval, the existing prepared seed45 command is:

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ../.venvs/mattergen/bin/python -m materials_agent.search.clean_experiment \
  --stage all --approved-clean-run \
  --reliability-summary results/phase33_20261129/api_reliability/summary.json
```

Expected seven successful decisions total, at most14 application attempts. No
fallback or selective seed restart; seal both trajectories before MatterSim.
This command was not executed. This report does not authorize any guarded command.
