# Phase 3.2 — API reliability diagnosis and approval gate

No additional request was issued for EXP-006. No paid reliability or EXP-006B
request has been launched. EXP-006 archive status is recorded separately in
`results/phase32_20261128/exp006_archive_status.json`; older experiment files
remain untouched.

## Verified local observations

At inspection the loopback TCP port127.0.0.1:17897 was listening again. Process
inspection showed an incoming SSH session, but no local `ssh -N`/`autossh`
supervisor. The owner of the listening port was not visible to the current user.
An externally managed reverse forward is a plausible explanation, **not a
verified tunnel configuration**. No credentials, SSH keys, remote forwarding
settings or SSH server configuration were changed. No persistent tunnel service
was found/configured by this task.

An authenticated, read-only HTTP/1.1 GET `/v1/models` through the configured proxy
failed with `httpx.ReadTimeout` after15.0315s. TCP listening is therefore not proof
of working upstream connectivity. The sanitized result is persisted as
`results/phase32_20261128/api_reliability/preflight.json` and contains no request
headers or key. In Phase3.1R the same port disappeared entirely; these are two
observed failure modes: missing local listener, and listener with no timely
upstream response. Neither observation proves an OpenAI model-generation failure.
The exact external SSH lifecycle and upstream proxy failure remain unconfirmed.

The existing client uses explicit `httpx.Client(http2=False, proxy=...)` and
`OpenAI(max_retries=0)`. Thus SDK retries are disabled; application planning has
at most2 attempts. The source does not explicitly set a request timeout; the
installed SDK/default interaction produced a recorded600.699s timeout in
EXP-006. Shell HTTP_PROXY/HTTPS_PROXY use the institutional proxy, while the
explicit configured client uses `OPENAI_PROXY_URL` from dotenv. Keys were never
printed. Official SDK timeout/retry documentation:
https://developers.openai.com/api/reference/python

The new standalone reliability client explicitly records a120s request timeout,
10s connection timeout, HTTP/1.1 and SDK retries0. Each of20 trials has **one**
client attempt, allowing direct reliability measurement without hidden retries.
Scalar and Diagnostic alternate10 times. All inputs are fixed, real historical
CHGNet prompt payloads copied into a new reliability preparation artifact; results
are not new EXP-006 decisions. No generation, physics, fallback substitution or
search budget is involved. Invalid outputs and errors are failed trials. Raw API
records retain usage, latency, model ID and estimated costs where available;
missing usage and invoice costs remain unknown. An interrupted trial leaves an
intent and cannot automatically issue another request on resume.

## Restore the externally managed tunnel first

The project owner/operator should identify the machine providing the HTTP proxy
and the SSH forward. Check the proxy's own health and establish the existing
forward under a persistent service, independent of an interactive editor/session.
For an **operator-confirmed reverse-forward topology**, an example on the proxy
host is:

```bash
ssh -N -T -o ExitOnForwardFailure=yes -o ServerAliveInterval=30 \
  -o ServerAliveCountMax=3 \
  -R 127.0.0.1:17897:127.0.0.1:LOCAL_HTTP_PROXY_PORT USER@RESEARCH_SERVER
```

Replace placeholders with the actual deployment; do not run this blindly or
start a second listener on an occupied port. A user service or autossh can manage
lifecycle once topology/ownership are established. TCP keepalives detect SSH
failure; they do not guarantee that the HTTP proxy or OpenAI upstream is healthy.
This task does not install services or claim the tunnel has been repaired.

Then repeat the non-generation check:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.api_reliability --stage preflight
```

Require HTTP200 and configured model availability before the paid test. A single
successful GET still does not establish sustained generation reliability.

## Prepared paid test — explicit approval required

Preparation is safe and does not call the API:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.api_reliability --stage prepare
```

Only **after explicit project-owner approval**, run:

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.api_reliability --stage run --approved-paid-test
```

There are20 proposed paid calls, with at most2600 output tokens each. Do not
launch automatically. Prepared inputs, configuration and pricing are in
`results/phase32_20261128/api_reliability/prepared.json`. Success requires20/20
valid responses with no fallback for the subsequent clean-run gate. Reliability
can only be measured after connectivity is restored and the test is approved.

## EXP-006B preparation

`configs/exp006b-clean-paired.json` and
`results/exp006b_seed45/prepared.json` fix seed45, four rounds,64/16 slots per
method, shared no-feedback first decision, three real feedback-conditioned
choices per method, original prompt/schema, four-system pool, references,
checkpoints and physical settings. No fallback is allowed in the primary clean
pair. The boundary adapter `NoFallbackPlanner` leaves the GPT implementation
unchanged but raises when its bounded attempts cannot return a valid GPT action.
The partial pair is persisted as incomplete and cannot be selectively restarted
on the same seed. Ambiguous pending requests fail closed. No real launch occurred.

```bash
PYTHONPATH=src ../.venvs/mattergen/bin/python \
  -m materials_agent.search.clean_experiment --stage prepare
```

A future launch additionally requires a passing20/20 reliability summary and
separate explicit approval:

```bash
PYTHONPATH=src OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1 \
  ../.venvs/mattergen/bin/python -m materials_agent.search.clean_experiment \
  --stage all --approved-clean-run \
  --reliability-summary results/phase32_20261128/api_reliability/summary.json
```

Do not use the older fallback-capable entry point for EXP-006B.
