"""Read-only Phase 4 evidence capture. No inference, generation, or paid API calls."""
import ast
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
from importlib.metadata import distributions

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "benchmark/phase4-v1"


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def save(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, sort_keys=True, indent=2, allow_nan=False) + "\n")


def main():
    if (OUT / "evidence.json").exists():
        raise SystemExit("Evidence already captured; do not overwrite a freeze.")
    # Capture every existing project artifact, including untracked historical work.
    preserved = {}
    for p in sorted(ROOT.rglob("*")):
        rel = p.relative_to(ROOT)
        if (p.is_file() and not any(x in rel.parts for x in
                (".git", "__pycache__", ".pytest_cache", "benchmark")) and p.name != ".env"):
            preserved[str(rel)] = sha(p)
    save(OUT / "preservation-before.json", preserved)

    previous = json.loads((ROOT / "results/exp006_20261128/prepared.json").read_text())
    paths = previous["paths"]
    direct = ROOT / "results/phase33_assets/checkpoints/ml_bulk_modulus"
    files = {
        "conditional_weights": Path(paths["mattergen"]) / "checkpoints/last.ckpt",
        "conditional_config": Path(paths["mattergen"]) / "config.yaml",
        "direct_weights": direct / "checkpoints/last.ckpt",
        "direct_config": direct / "config.yaml",
        "chgnet_weights": ROOT / paths["chgnet"],
        "mattersim_weights": ROOT / paths["mattersim"],
        "novelty_dataset": ROOT / paths["novelty_reference"],
    }
    evidence = {"date": "2026-11-29", "files": {
        k: {"path": str(p.resolve()), "bytes": p.stat().st_size, "sha256": sha(p)}
        for k, p in files.items()}}
    # Deserialization on CPU only: inspect parameters, do NOT instantiate predictors.
    import torch
    inspected = {}
    for key, state_key, names in [
        ("conditional_weights", "state_dict", [
            "diffusion_module.model.gemnet.atom_emb.embeddings.weight",
            "diffusion_module.model.property_embeddings_adapt.chemical_system.conditional_embedding_module.embedding.weight"]),
        ("direct_weights", "state_dict", [
            "diffusion_module.model.gemnet.atom_emb.embeddings.weight"]),
        ("chgnet_weights", None, ["atom_embedding.embedding.weight"]),
        ("mattersim_weights", "model", ["atom_embedding.mlp.0.linear.weight"]),
    ]:
        checkpoint = torch.load(files[key], map_location="cpu", weights_only=False)
        state = checkpoint["model"]["state_dict"] if state_key is None else checkpoint[state_key]
        inspected[key] = {n: list(state[n].shape) for n in names}
        if key == "mattersim_weights":
            inspected[key]["model_args"] = checkpoint["model_args"]
        del checkpoint, state
    evidence["checkpoint_tensor_shapes_cpu_only"] = inspected
    mg = ROOT.parent / "mattergen"
    tree = ast.parse((mg / "mattergen/common/utils/globals.py").read_text())
    mask = next(ast.literal_eval(n.value) for n in tree.body
                if isinstance(n, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "SELECTED_ATOMIC_NUMBERS" for t in n.targets))
    evidence["mattergen_sampling_atomic_numbers"] = mask
    evidence["dependencies"] = {
        d.metadata["Name"]: d.version for d in distributions() if d.metadata.get("Name")}
    evidence["python"] = {"version": platform.python_version(), "executable": sys.executable}
    evidence["git"] = {}
    for label, directory in [("project", ROOT), ("mattergen", mg)]:
        evidence["git"][label] = {
            "head": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=directory, text=True).strip(),
            "status": subprocess.check_output(["git", "status", "--short"], cwd=directory, text=True).splitlines()}
    evidence["external_source_files"] = {}
    for base in [mg / "mattergen",
                 ROOT.parent / ".venvs/mattergen/lib/python3.10/site-packages/chgnet",
                 ROOT.parent / ".venvs/mattergen/lib/python3.10/site-packages/mattersim"]:
        for p in sorted(base.rglob("*")):
            if p.is_file() and p.suffix in (".py", ".yaml", ".json"):
                evidence["external_source_files"][str(p.resolve())] = sha(p)

    # Only public documentation GETs and the official authenticated models GET.
    import httpx
    from dotenv import load_dotenv
    import os
    load_dotenv(ROOT / ".env")
    proxy = previous["planner_config"]["proxy_url"]
    urls = {
        "gpt-model": "https://developers.openai.com/api/docs/models/gpt-4.1-mini.md",
        "gpt-responses": "https://developers.openai.com/api/reference/resources/responses/methods/create.md",
        "mattersim-card": "https://raw.githubusercontent.com/microsoft/mattersim/main/MODEL_CARD.md",
        "mattersim-paper": "https://arxiv.org/html/2405.04967v1",
        "chgnet": "https://chgnet.lbl.gov/",
        "mattergen-readme": "https://raw.githubusercontent.com/microsoft/mattergen/main/README.md",
    }
    evidence["documentation"] = {}
    with httpx.Client(proxy=proxy, timeout=60, follow_redirects=True, http2=False) as client:
        for name, url in urls.items():
            try:
                r = client.get(url)
                r.raise_for_status()
                p = OUT / "evidence" / (name + ".txt")
                p.parent.mkdir(parents=True, exist_ok=True)
                p.write_bytes(r.content)
                evidence["documentation"][name] = {
                    "url": url, "http_status": r.status_code, "path": str(p.relative_to(ROOT)), "sha256": sha(p)}
            except Exception as exc:
                evidence["documentation"][name] = {"url": url, "error_type": type(exc).__name__}
        try:
            r = client.get("https://api.openai.com/v1/models",
                           headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"]})
            ids = {d["id"] for d in r.json().get("data", [])} if r.status_code == 200 else set()
            evidence["gpt_availability"] = {
                "endpoint": "GET https://api.openai.com/v1/models", "http_status": r.status_code,
                "alias_available": "gpt-4.1-mini" in ids,
                "snapshot_available": "gpt-4.1-mini-2025-04-14" in ids,
                "paid_requests": 0, "durable_availability_guarantee": False}
        except Exception as exc:
            evidence["gpt_availability"] = {"error_type": type(exc).__name__, "paid_requests": 0}
    save(OUT / "evidence.json", evidence)
    print(json.dumps({"files": evidence["files"], "gpt_availability": evidence["gpt_availability"],
                      "documentation": evidence["documentation"]}, indent=2))


if __name__ == "__main__":
    main()
