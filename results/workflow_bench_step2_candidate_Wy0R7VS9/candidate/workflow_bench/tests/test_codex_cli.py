import errno
import json
import sys

import pytest
from pydantic import ValidationError

from workflow_bench import codex_cli as adapter


def test_probe_requires_real_read_and_denial():
    outcome = {"exit_code": 0, "error": None}
    observed = {"public": {"opened": True}}
    for key in ("absolute", "traversal", "symlink", "repository"):
        observed[key] = {"opened": False, "errno": errno.EACCES}
    assert adapter.probe_passes(outcome, observed)
    assert not adapter.probe_passes({**outcome, "exit_code": 1}, observed)
    assert not adapter.probe_passes(outcome, {})
    assert not adapter.probe_passes(outcome, {**observed, "symlink": {"opened": True}})
    assert not adapter.probe_passes(outcome, {**observed, "public": {"opened": False}})


def test_gate_failure_does_not_start_model(tmp_path, monkeypatch):
    monkeypatch.setattr(adapter, "probe", lambda *_, **__: False)
    def refused(*args, **kwargs):
        pytest.fail("subprocess attempted after failed isolation")
    monkeypatch.setattr(adapter, "run_process", refused)
    config = adapter.Config(model="test", reasoning_effort="medium", decision_timeout_seconds=1,
                            task_timeout_seconds=2)
    backend = adapter.CodexDecisionBackend("test-version", config, tmp_path)
    assert backend.decide({"instructions": "public only"}, 1, 1) == (None, "sandbox_canary_unproven", False)


def test_probe_and_model_share_the_same_launch_configuration(tmp_path, monkeypatch):
    helpers = {"codex": adapter.CODEX, "bwrap": adapter.BWRAP}
    monkeypatch.setattr(adapter.shutil, "which", lambda name, *, path: (
        helpers[name] if path == adapter.SYSTEM_PATH else None))
    monkeypatch.setenv("CODEX_HOME", str(tmp_path / "state"))
    monkeypatch.setenv("PATH", "/untrusted")
    monkeypatch.setenv("OPENAI_API_KEY", "test-placeholder")
    monkeypatch.setenv("HTTPS_PROXY", "http://localhost:9")
    monkeypatch.setenv("MIXROUTE_KEY", "excluded-placeholder")
    config = adapter.Config(model="test", reasoning_effort="medium", decision_timeout_seconds=1,
                            task_timeout_seconds=2)
    public = tmp_path / "visible"
    probe, probe_env = adapter.invocation(public, config, command=["/usr/bin/true"])
    model, model_env = adapter.invocation(public, config, schema=public / "schema.json")
    probe_overrides = {probe[i + 1] for i, arg in enumerate(probe) if arg == "-c"}
    model_overrides = {model[i + 1] for i, arg in enumerate(model) if arg == "-c"}
    assert probe[0] == model[0] == "/usr/local/bin/codex"
    assert probe[probe.index("-C") + 1] == model[model.index("-C") + 1] == str(public)
    assert probe_overrides == model_overrides
    assert {
        'default_permissions="workflow_bench"',
        'permissions.workflow_bench.filesystem={":minimal" = "read", '
        + json.dumps(str(public)) + ' = "read"}',
        "permissions.workflow_bench.network.enabled=false",
        'shell_environment_policy.inherit="none"',
        'shell_environment_policy.set.PATH="/usr/local/bin:/usr/bin:/bin"',
    } <= probe_overrides
    assert f'default_permissions="{probe[probe.index("-P") + 1]}"' in model_overrides
    assert "--include-managed-config" in probe
    assert not {"--ignore-user-config", "--sandbox"} & set(probe + model)
    assert probe_env == model_env
    assert probe_env["PATH"] == "/usr/local/bin:/usr/bin:/bin"
    assert probe_env["OPENAI_API_KEY"] == "test-placeholder"
    assert probe_env["HTTPS_PROXY"] == "http://localhost:9"
    assert "MIXROUTE_KEY" not in probe_env


def test_timeout_and_raw_output(tmp_path):
    argv = [sys.executable, "-B", "-c", "import time; print('started', flush=True); time.sleep(60)"]
    result = adapter.run_process(argv, tmp_path, tmp_path, timeout=1)
    assert result["timed_out"] and result["exit_code"] is not None
    assert (tmp_path / "stdout.jsonl").read_text() == "started\n"


def test_telemetry_retains_uncertainty(tmp_path):
    raw = tmp_path / "stdout.jsonl"
    raw.write_text("non-event\n" + json.dumps({"type": "turn.completed", "usage": {
        "input_tokens": 81, "cached_input_tokens": 0, "output_tokens": 5}}) + "\n")
    data = adapter.telemetry(raw)
    assert data["token_fields"] == {"input_tokens": 81, "cached_input_tokens": 0,
                                    "output_tokens": 5, "reasoning_output_tokens": None}
    assert data["returned_model"] is data["price"] is data["api_requests"] is None


def test_transport_envelope_rejects_extra_keys():
    with pytest.raises(ValidationError):
        adapter.PlanEnvelope.model_validate({"plan_json": "{}", "why": "extra"})
