"""Generate one reproducible native MatterGen chemical-system round for AIST5040."""

import argparse
import fcntl
import hashlib
import json
import tempfile
from collections import Counter
from importlib.metadata import version
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
from zipfile import ZipFile


COUNT = 16
CONFIG_SHA256 = "41dd8cdbeed13c13b2dcfa9d6657b79be3bf9c738bad75c57a6b40f9c948e73d"
CHECKPOINT_SHA256 = "50d4a51b109b178db98de82849d0ad14397b663526b2387caee3a643f27e326a"
REVISION = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
CHECKPOINT = "chemical_system_energy_above_hull"
GUIDANCE = 2.0
TARGET_HULL = 0.05
SYSTEMS = ("B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V")


def digest(path):
    result = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            result.update(block)
    return result.hexdigest()


def save_local(output, structures):
    """Serialize the native output without using global temporary CIF filenames."""
    from ase.io import write
    from pymatgen.io.ase import AseAtomsAdaptor

    if len(structures) != COUNT:
        raise ValueError(f"Native MatterGen returned {len(structures)} of {COUNT} attempts")
    atoms = [AseAtomsAdaptor.get_atoms(structure) for structure in structures]
    write(output / "generated_crystals.extxyz", atoms, format="extxyz")
    with ZipFile(output / "generated_crystals_cif.zip", "w") as archive:
        for index, structure in enumerate(atoms):
            path = output / f"gen_{index}.cif"
            write(path, structure, format="cif")
            archive.write(path, arcname=path.name)


def candidate_records(output, system):
    from pymatgen.core import Structure

    files = list(output.glob("*.cif"))
    expected = {f"gen_{index}.cif" for index in range(COUNT)}
    if len(files) != COUNT or {file.name for file in files} != expected:
        raise ValueError("Native sampling did not write the required indexed CIF pool")
    records = []
    for index in range(COUNT):
        path = output / f"gen_{index}.cif"
        row = {"generation_index": index, "cif": f"raw/{path.name}", "sha256": digest(path)}
        try:
            crystal = Structure.from_file(path)
            chemical_system = crystal.composition.chemical_system
            row.update(parse_status="success", chemical_system=chemical_system,
                       exact_system=chemical_system == system)
        except (ValueError, TypeError, OSError) as error:
            row.update(parse_status="failed", error=str(error), exact_system=False)
        records.append(row)
    return records


def generate(checkpoint, output, sampling_config, system, seed):
    from mattergen.scripts.generate import main as native_generate
    from pytorch_lightning import seed_everything

    if digest(checkpoint / "config.yaml") != CONFIG_SHA256 or (
        digest(checkpoint / "checkpoints/last.ckpt") != CHECKPOINT_SHA256
    ):
        raise ValueError("Native conditioned checkpoint or config does not match the pinned artifact")
    condition = {"chemical_system": system, "energy_above_hull": TARGET_HULL}
    identity = {
        "method": "mattergen", "checkpoint": CHECKPOINT, "checkpoint_sha256": CHECKPOINT_SHA256,
        "config_sha256": CONFIG_SHA256, "checkpoint_repo_revision": REVISION,
        "chemical_system": system, "properties_to_condition_on": condition,
        "seed": seed, "generation_budget": COUNT, "batch_size": COUNT, "num_batches": 1,
        "diffusion_guidance_factor": GUIDANCE,
        "sampling_config_sha256": digest(sampling_config / "default.yaml"),
        "mattergen_version": version("mattergen"),
    }
    if output.exists():
        saved = json.loads((output / "generation_metadata.json").read_text())
        if any(saved[key] != value for key, value in identity.items()) or (
            saved["candidates"] != candidate_records(output / "raw", system)
        ):
            raise ValueError(f"Existing results have a different provenance or content: {output}")
        print(f"Reused verified native pool {output}", flush=True)
        return

    output.parent.mkdir(parents=True, exist_ok=True)
    start = perf_counter()
    with tempfile.TemporaryDirectory(prefix=".native-condition-", dir=output.parent) as scratch:
        staging = Path(scratch) / output.name
        raw = staging / "raw"
        raw.mkdir(parents=True)
        seed_everything(seed, workers=True)
        # Installed MatterGen v1.0.3 predates the CLI seed option. Seeding the
        # local process and replacing only the writer preserves native sampling.
        with patch("mattergen.generator.save_structures", save_local):
            native_generate(
                output_path=str(raw), model_path=str(checkpoint), batch_size=COUNT, num_batches=1,
                properties_to_condition_on=condition, sampling_config_path=str(sampling_config),
                record_trajectories=False, diffusion_guidance_factor=GUIDANCE,
            )
        rows = candidate_records(raw, system)
        metadata = {
            **identity, "status": "success", "actual_generated_count": len(rows),
            "exact_system_count": sum(row["exact_system"] for row in rows),
            "generated_chemical_systems": dict(Counter(row.get("chemical_system", "invalid") for row in rows)),
            "wall_seconds": perf_counter() - start, "candidates": rows,
        }
        (staging / "generation_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        staging.replace(output)
    print(f"{system}: {metadata['exact_system_count']}/{COUNT} exact systems, {metadata['wall_seconds']:.2f} s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--sampling-config", type=Path, required=True)
    parser.add_argument("--chemical-system", choices=SYSTEMS, required=True)
    parser.add_argument("--seed", type=int, required=True)
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("seed must be an unsigned 32-bit integer")
    output = args.output.resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    with (output.parent / f".{output.name}.generation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        generate(args.checkpoint.resolve(strict=True), output,
                 args.sampling_config.resolve(strict=True), args.chemical_system, args.seed)


if __name__ == "__main__":
    main()
