"""Generate the fixed Phase 4.3 GLASS pools using element-set decoder constraints."""

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter


SYSTEMS = ("B-C-Ti", "B-C-V", "B-N-Ti", "B-N-V")
ATTEMPTS = 16
MIDPOINT_STEPS = 32
CHECKPOINT_SHA256 = "31b66dfb5418cb872ac398759027c27aa7a4f58f66da13a0d0b45f6ed2880a76"


def project_types(logits, required):
    """Maximize total slot log probability subject to presence of every element."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    if len(logits) < len(required) or not np.isfinite(logits).all():
        raise ValueError("Too few atom slots or nonfinite atom type logits")
    allowed = np.array([0, *sorted(required)])
    per_slot = np.arange(len(logits))
    preferred = allowed[logits[:, allowed].argmax(axis=1)]
    best_scores = logits[per_slot, preferred]
    # Reserve one distinct slot for each element. Remaining slots retain their
    # independently optimal token, including padding. Per-slot softmax terms cancel.
    species, slots = linear_sum_assignment((best_scores[:, None] - logits[:, required]).T)
    preferred[slots] = np.asarray(required)[species]
    return preferred


def chemical_system(numbers):
    from ase.data import chemical_symbols

    return "-".join(sorted({chemical_symbols[number] for number in numbers if number}))


def decode_round(model, system, seed):
    import numpy as np
    import torch
    from ase.data import atomic_numbers
    from glass.data import structure_from_tokens
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.cif import CifWriter

    from evaluate import invalid_geometry

    required = [atomic_numbers[element] for element in system.split("-")]
    generator = torch.Generator(device=model.device).manual_seed(seed)
    with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
        latent = model.policy.sample(ATTEMPTS, MIDPOINT_STEPS, generator)
        coords, logits, cells = model.autoencoder.decoder(latent * model._latent_std + model._latent_mean)
    samples, raw_cifs, rows = [], [], []
    for index, (xyz, scores, cell) in enumerate(zip(coords.cpu(), logits.cpu(), cells.cpu(), strict=True)):
        raw_types = scores.argmax(dim=-1).numpy()
        row = {"generation_index": index, "raw_chemical_system": chemical_system(raw_types),
               "requested_chemical_system": system, "projected_chemical_system": None,
               "retokenized_slots": None, "raw_occupied_slots": int(np.count_nonzero(raw_types)),
               "projected_occupied_slots": None, "projection_cost_nats": None}
        try:
            values = scores.numpy().astype(np.float64)
            types = project_types(values, required)
            row.update(projected_chemical_system=chemical_system(types),
                       retokenized_slots=int(np.count_nonzero(types != raw_types)),
                       projected_occupied_slots=int(np.count_nonzero(types)),
                       projection_cost_nats=float((values.max(axis=1) - values[np.arange(len(types)), types]).sum()))
            crystal = structure_from_tokens(torch.from_numpy(types), xyz, cell)
            atoms = AseAtomsAdaptor.get_atoms(crystal)
            issue = invalid_geometry(atoms)
            if issue:
                raise ValueError(issue)
            if chemical_system(atoms.numbers) != system:
                raise RuntimeError("Projected atom types failed exact chemical-system coverage")
            cif = str(CifWriter(crystal)).encode()
        except (ValueError, np.linalg.LinAlgError) as error:
            row.update(parse_status="failed", error=str(error), formula=None)
            cif = None
            samples.append(str(error))
        else:
            row.update(parse_status="success", error=None, formula=crystal.composition.reduced_formula)
            samples.append(atoms)
        rows.append(row)
        raw_cifs.append(cif)
    return samples, raw_cifs, rows


def write_json(path, payload):
    path.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def write_round(destination, model, number, system, checkpoint):
    from adapters.sampling_output import write_samples

    seed = 103000 + number - 1
    config = {"chemical_system": system, "seed": seed, "generation_budget": ATTEMPTS,
              "batch_size": ATTEMPTS, "candidate_prefix": f"glass5k_r{number:02d}",
              "checkpoint_name": checkpoint.name, "sampler": "midpoint", "steps": MIDPOINT_STEPS,
              "conditioning": "exact_element_set_decoder_projection", "target_hull_ev_atom": None}
    if destination.exists():
        saved = json.loads((destination / "generation_metadata.json").read_text())
        if saved["config"] != config or saved["checkpoint_sha256"] != CHECKPOINT_SHA256:
            raise ValueError(f"Different generation already exists at {destination}")
        return saved

    started = perf_counter()
    samples, raw_cifs, rows = decode_round(model, system, seed)
    if len(rows) != ATTEMPTS:
        raise RuntimeError("GLASS did not return one output for every attempted slot")
    with TemporaryDirectory(prefix=".glass-round-", dir=destination.parent) as directory:
        stage = Path(directory) / destination.name
        raw = stage / "raw"
        raw.mkdir(parents=True)
        for row, body in zip(rows, raw_cifs, strict=True):
            index = row["generation_index"]
            member = f"gen_{index}.cif"
            digest = hashlib.sha256(body).hexdigest() if body is not None else None
            if body is not None:
                (raw / member).write_bytes(body)
            row.update(candidate_id=f"{config['candidate_prefix']}_{index:03d}",
                       cif_path=f"raw/{member}" if body is not None else None, cif_sha256=digest)
        write_samples(raw / "samples.extxyz", samples, requested=ATTEMPTS, seed=seed, settings=config)
        write_json(stage / "candidate_manifest.json", rows)
        valid = sum(row["parse_status"] == "success" for row in rows)
        report = json.loads((raw / "samples.extxyz.json").read_text())
        if report["written"] != valid:
            raise RuntimeError("CIF and extxyz export counts differ")
        metadata = {
            "config": config, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": CHECKPOINT_SHA256,
            "status": "success", "actual_generated_count": valid, "logical_attempts": ATTEMPTS,
            "valid_cif_count": valid,
            "raw_exact_chemical_system_count": sum(row["raw_chemical_system"] == system for row in rows),
            "projected_exact_valid_count": sum(row["parse_status"] == "success" and
                                                row["projected_chemical_system"] == system for row in rows),
            "synthetic": False, "effective_batch_size": ATTEMPTS, "num_batches": 1,
            "wall_seconds": perf_counter() - started, "gpu_compute_seconds": None,
        }
        write_json(stage / "generation_metadata.json", metadata)
        stage.replace(destination)
    return metadata


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    with args.checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Expected the specific GLASS 5,000-update checkpoint")

    from glass_grpo.glass_model import load_glass

    model = load_glass(args.checkpoint, args.device)
    model.policy.eval().requires_grad_(False)
    destination = args.output_dir / "candidates/glass"
    destination.mkdir(parents=True, exist_ok=True)
    for number, system in enumerate(SYSTEMS, 1):
        target = destination / f"round-{number}"
        metadata = write_round(target, model, number, system, args.checkpoint)
        print(json.dumps({"round": number, "directory": str(target), **metadata}, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
