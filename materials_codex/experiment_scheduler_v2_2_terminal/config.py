"""Allocation definitions and content pins. This module never constructs a model."""
import hashlib
import json
import os
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PACKAGE = Path(__file__).resolve().parent
GPU_LEASE_ROOT = Path(os.environ.get("MATERIALS_GPU_LEASE_ROOT", ROOT / "results/codex_made_plus_v2_extension")).resolve()
SCOPE = ROOT / "results/codex_materials_skills_release"
OLD = ROOT / "results/codex_made_plus_v2/run_5voKGNpX"
RANDOM = ROOT / "results/codex_made_plus_random_selectors/run_v2_matched_selectors"
DSPY = ROOT / "results/codex_made_react_integration/20261202_v1/dspy_deps"
PY = ROOT.parent / ".venvs/mattergen/bin/python"
CLI = "/usr/local/bin/codex"
MODEL = "gpt-6.2-sol"
BASE = "http://127.0.0.1:28766/v1"
SEEDS = tuple(range(79601, 79606))
ORDER = {16: ("R-MG", "R-CH", "M8", "M7"), 50: ("M1","M2","M3","R-MG","R-CH","M4","M5","M8","M7")}
TERMINAL = {"COMPLETED","INCOMPLETE","FAILED","SKIPPED"}

def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for data in iter(lambda: handle.read(1048576), b""):
            h.update(data)
    return h.hexdigest()

def read(path):
    return json.loads(Path(path).read_text())

def atomic(path, value, *, raw=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as tmp:
        if raw:
            tmp.write(value)
        else:
            json.dump(value, tmp, indent=2, sort_keys=True, allow_nan=False)
            tmp.write("\n")
        tmp.flush()
        os.fsync(tmp.fileno())
    os.replace(tmp.name, path)
    fd = os.open(path.parent, os.O_DIRECTORY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)

def jobs():
    return [(b,m,s) for b,methods in ORDER.items() for m in methods for s in SEEDS]

def limits(b):
    if b not in ORDER:
        raise ValueError("INVALID_PHASE")
    return dict(generation=b*4, spe=b*4, chgnet=b, mattersim=b)

def jobpath(root,b,m,s):
    if (b,m,s) not in jobs():
        raise ValueError("UNKNOWN_ALLOCATION")
    return root/f"budget{b}"/f"{m}-{s}"

REVISION = "two-phase-v2.2-materials-skills-release"
EFFORT = "medium"
CAMPAIGN = "two_phases_separate_m7_smoke"
SMOKE = "one_cpu_only_m7_readonly_react_smoke"
SKILL_PATH = Path("materials_codex/made_plus_v2/skill/materials-discovery/SKILL.md")
SKILL_SHA = "ad02f7eb9139da8fb1c68130510f64b8394cd138bba56cd31c07e3d46daf61ac"
M8_NAME = "materials-discovery-v2-1"
M8_SKILL_PATH = Path(".agents", "skills", M8_NAME, "SKILL.md")
M8_SKILL_SHA = "ac6d57076eafd64b78397a97d7cf31bf1c2eca0d592be5f7b142d04da2dc32c6"
NATIVE_SKILLS = {"M5": ("materials-discovery", SKILL_PATH, SKILL_SHA),
                 "M8": (M8_NAME, M8_SKILL_PATH, M8_SKILL_SHA)}
SYSTEMS = ("Al-B-C", "B-N-V")


def approval(scope, config_sha):
    if scope not in (CAMPAIGN, SMOKE):
        raise ValueError("UNKNOWN_APPROVAL_SCOPE")
    return dict(scope=scope, config_sha256=config_sha, model=MODEL, reasoning_effort=EFFORT)


def runtime_pins():
    assets = [
        *(OLD / name for name in ("protocol_frozen.json", "gpu_preflight.json", "protocol.json", "method_results.csv")),
        *(RANDOM / name for name in ("execution_manifest.json", "method_configs.json", "generation_streams.json")),
    ]
    if set(read(OLD/"protocol_frozen.json")["systems"]) != set(SYSTEMS):
        raise ValueError("CHEMICAL_SYSTEM_IDENTITY")
    return {str(p.relative_to(ROOT)): sha(p) for p in assets}


def plan():
    for method, (_, path, digest) in NATIVE_SKILLS.items():
        if sha(ROOT/path) != digest:
            raise ValueError(f"{method}_SKILL_IDENTITY_MISMATCH")
    sources = [*PACKAGE.rglob("*.py"), PACKAGE/"run.sh", *(ROOT/path for _, path, _ in NATIVE_SKILLS.values()),
               ROOT/"src/materials_agent/agent/remote_responses.py",
               *(ROOT/"materials_codex/baselines").rglob("*.py")]
    pins = {str(p.relative_to(ROOT)): sha(p) for p in sorted(sources)}
    pins.update(runtime_pins())
    return {
        "revision": REVISION, "seeds": list(SEEDS),
        "phases": {str(b): {"methods": list(ms), "limits": limits(b)} for b, ms in ORDER.items()},
        "config_source_sha256": pins,
        "native": {"model": MODEL, "effort": EFFORT, "auth": "chatgpt", "max_turns": 1, "max_scoped_grants": 150},
        "m7": {"model": MODEL, "base": BASE, "reasoning_effort": EFFORT, "dspy": "3.2.1",
               "credential_sources": ["invoking_terminal", "registered_key_file", "registered_m7_dotenv"],
               "http_attempts_per_decision": 3, "tcp_checks": 3, "max_scoped_tools": 150,
               "authorization_scope": SMOKE, "campaign_scope": CAMPAIGN},
        "native_skills": {method: {"name": name, "source": path.as_posix(), "sha256": digest}
                          for method, (name, path, digest) in NATIVE_SKILLS.items()},
        "timing": {"trajectory_seconds": 7200, "tool_seconds": 3600, "gpu_checks": 3,
                   "gpu_check_interval_seconds": 15, "minimum_free_gpu_mib": 26000, "minimum_disk_gib": 16},
    }


def check_config(root):
    cfg = read(root/"scheduler_config.json")
    if read(root/"config_identity.json")["sha256"] != sha(root/"scheduler_config.json"):
        raise ValueError("CONFIG_IDENTITY")
    if cfg != plan():
        raise ValueError("RELEASE_CONFIGURATION_DRIFT")
    return cfg
