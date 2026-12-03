"""Mount the pinned materials Skill explicitly in the isolated Codex turn."""
from hashlib import sha256
from pathlib import Path

from .config import NATIVE_SKILLS, ROOT, sha

NAME = "materials-discovery"


def stage(room, method):
    if method == "M4":
        return None
    if method not in NATIVE_SKILLS:
        raise ValueError("UNKNOWN_NATIVE_METHOD")
    name, source, digest = NATIVE_SKILLS[method]
    if not (room/".git").is_dir() or (room/".agents").exists() or (room/".agents").is_symlink():
        raise ValueError("EXPECTED_FRESH_SKILL_ROOM")
    raw = (ROOT/source).read_bytes()
    if sha256(raw).hexdigest() != digest:
        raise ValueError(f"{method}_SKILL_IDENTITY_MISMATCH")
    dest = room/".agents"/"skills"/name/"SKILL.md"
    dest.parent.mkdir(parents=True)
    with dest.open("xb") as stream:
        stream.write(raw)
    return method, name, dest.resolve(), digest


def turn_payload(room, skill, discovery, prompt, effort):
    groups = discovery["data"]
    if len(groups) != 1 or Path(groups[0]["cwd"]).resolve() != room.resolve() or groups[0].get("errors"):
        raise ValueError("INVALID_SKILL_DISCOVERY")
    active = [s for s in groups[0]["skills"] if s["enabled"]]
    domain = [s for s in active if s["name"].startswith(NAME)]
    repo = [s for s in active if s["scope"] == "repo"]
    expected = []
    if skill is not None:
        method, name, path, digest = skill
        expected = [(name, str(path), "repo")]
    for observed in (domain, repo):
        if [(s["name"], s["path"], s["scope"]) for s in observed] != expected:
            raise ValueError("SKILL_DISCOVERY_DRIFT")
    inputs = []
    if skill is not None:
        if sha(path) != digest:
            raise ValueError(f"{method}_SKILL_IDENTITY_MISMATCH")
        inputs.append({"type": "skill", "name": name, "path": str(path)})
    inputs.append({"type": "text", "text": prompt})
    return domain, {"effort": effort, "input": inputs}
