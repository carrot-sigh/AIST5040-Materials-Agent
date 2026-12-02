"""Time-budgeted energy preselection of the cached, geometrically screened GLASS pool."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

STARTED = perf_counter()

from ase.io import iread
from chgnet.model import CHGNet
import numpy as np
from pymatgen.analysis.phase_diagram import PDEntry, PhaseDiagram
from pymatgen.io.ase import AseAtomsAdaptor
from pymatgen.io.cif import CifWriter
import torch

PROJECT = Path(__file__).resolve().parents[1]
POOL = PROJECT / "candidates/glass-guided-pool1024"
ARM = "glass-guided-pool1024-spe"
SYSTEMS = ("B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V")
SPE_LIMIT = 256
KEEP = 16
CHECKPOINT = PROJECT / "python_deps/chgnet/pretrained/0.3.0/chgnet_0.3.0_e29f68s314m37.pth.tar"
CHECKPOINT_SHA = "d14ab7c0f093efe64b60a7bcd540bca10e74fb7f46c86108a079af60524659d1"


def load(path):
    return json.loads(path.read_text())


def write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")


def select_diverse(rows):
    ordered = sorted(rows, key=lambda r: (r["spe_signed_hull_distance_ev_atom"],
                                           r["quality_penalty"], r["source_generation_index"]))
    preferred, deferred = [], []
    counts = Counter()
    for row in ordered:
        key = row["reduced_formula"]
        destination = preferred if counts[key] < 2 else deferred
        destination.append(row)
        counts[key] += 1
    return (preferred + deferred)[:KEEP]


def run_round(model, number, system, destination):
    tick = perf_counter()
    source = POOL / f"round-{number}"
    original = load(source / "generation_metadata.json")
    pool_path = source / "pool/samples.extxyz"
    audit_path = source / "pool/attempts.json"
    rows = load(audit_path)
    assert original["config"]["chemical_system"] == system
    assert original["config"]["seed"] == 102999 + number
    assert [r["source_generation_index"] for r in rows] == list(range(1024))
    eligible = [r for r in rows if r.get("exclusion_reason") in (None, "not_shortlisted")
                and r.get("quality_penalty") is not None and r.get("parse_status") == "success"]
    eligible.sort(key=lambda r: (r["quality_penalty"], r["source_generation_index"]))
    subset = eligible[:SPE_LIMIT]
    requested = {r["source_generation_index"] for r in subset}
    by_index = {}
    for atoms in iread(pool_path, index=":", format="extxyz"):
        idx = int(atoms.info["sample_index"])
        if idx in requested:
            if idx in by_index:
                raise ValueError("Duplicate source sample")
            crystal = AseAtomsAdaptor.get_structure(atoms)
            if crystal.composition.chemical_system != system:
                raise ValueError("Unexpected selected chemical system")
            by_index[idx] = crystal
    if set(by_index) != requested:
        raise ValueError("Missing geometry-screened sample")
    energies_path = PROJECT / "upstream/benchmark/phase4-v1/references" / system / "chgnet_references.json"
    reference = load(energies_path)
    pd = PhaseDiagram([PDEntry(row["composition"], row["total_energy_ev"])
                       for row in reference["records"] if row["status"] == "success"])
    crystals = [by_index[row["source_generation_index"]] for row in subset]
    with torch.no_grad():
        predictions = model.predict_structure(crystals, task="e", batch_size=32)
    if isinstance(predictions, dict):
        predictions = [predictions]
    if len(predictions) != len(subset):
        raise ValueError("Unexpected single-point prediction count")
    scored = []
    for candidate, crystal, prediction in zip(subset, crystals, predictions, strict=True):
        per_atom = float(prediction["e"])
        if not np.isfinite(per_atom):
            raise ValueError("CHGNet returned a nonfinite energy for a geometry-screened candidate")
        _, hull = pd.get_decomp_and_e_above_hull(
            PDEntry(crystal.composition, per_atom * len(crystal)),
            allow_negative=True, check_stable=False,
        )
        scored.append({"source_generation_index": candidate["source_generation_index"],
                       "quality_penalty": candidate["quality_penalty"],
                       "reduced_formula": crystal.composition.reduced_formula,
                       "spe_eV_atom": per_atom, "spe_signed_hull_distance_ev_atom": float(hull)})
    selected = select_diverse(scored)
    if len(selected) != KEEP:
        raise ValueError("Too few candidates for the fixed 16-slot pool")
    raw = destination / "raw"
    raw.mkdir(parents=True)
    manifest = []
    for index, row in enumerate(selected):
        crystal = by_index[row["source_generation_index"]]
        body = str(CifWriter(crystal)).encode()
        cif = raw / f"gen_{index}.cif"
        cif.write_bytes(body)
        manifest.append({**row, "generation_index": index, "cif_path": f"raw/{cif.name}",
                         "cif_sha256": sha256(body).hexdigest(),
                         "cached_projection_cif_sha256": rows[row["source_generation_index"]]["projected_cif_sha256"]})
    write(destination / "candidate_manifest.json", manifest)
    write(destination / "prefilter_scores.json", scored)
    torch.cuda.synchronize()
    seconds = perf_counter() - tick
    write(destination / "generation_metadata.json", {
        **original,
        "config": {**original["config"], "generation_budget": KEEP,
                   "prefilter": "top 256 by locked geometry/confidence penalty, CHGNet signed local hull, preferred max 2 per formula"},
        "actual_generated_count": KEEP,
        "valid_cif_count": KEEP,
        "prefilter_spe_count": len(scored),
        "prefilter_seconds": seconds,
        "source_pool_sha256": sha256(pool_path.read_bytes()).hexdigest(),
        "source_attempts_sha256": sha256(audit_path.read_bytes()).hexdigest(),
        "reference_energy_sha256": sha256(energies_path.read_bytes()).hexdigest(),
        "prefilter_checkpoint_sha256": CHECKPOINT_SHA,
        "source_round_seconds": original["wall_seconds"],
        "wall_seconds": original["wall_seconds"] + seconds,
    })
    print(system, "SPE", len(scored), "selected", len(selected),
          "best", round(min(row["spe_signed_hull_distance_ev_atom"] for row in selected), 4),
          "seconds", round(seconds, 3), flush=True)
    return len(scored)


def main():
    destination = PROJECT / "candidates" / ARM
    if destination.exists():
        raise FileExistsError(destination)
    if sha256(CHECKPOINT.read_bytes()).hexdigest() != CHECKPOINT_SHA:
        raise ValueError("Frozen CHGNet checkpoint mismatch")
    model = CHGNet.from_file(str(CHECKPOINT), version="0.3.0").to("cuda").eval()
    with TemporaryDirectory(prefix=".glass-spe-", dir=destination.parent) as temp:
        staged = Path(temp) / ARM
        counts = [run_round(model, i, system, staged / f"round-{i}") for i, system in enumerate(SYSTEMS, 1)]
        elapsed = perf_counter() - STARTED
        write(staged / "timings.json", {"measured_prefilter_seconds": elapsed,
                                      "total_extra_spe_attempts": sum(counts),
                                      "previous_pool_seconds_external": 17.89,
                                      "proposals": 4096, "admitted": 64,
                                      "end_to_end_seconds": 17.89 + elapsed})
        staged.replace(destination)


if __name__ == "__main__":
    main()
