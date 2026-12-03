"""Retain every native GLASS draw and prove the same initial noise is used in each arm."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def run(args):
    import numpy as np
    import torch
    from ase.io import read
    from glass.data import structure_from_tokens
    from glass.models import Autoencoder, LatentFlow
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.cif import CifWriter

    # Use the release exporter and its exact structural export guard.
    sys.path.insert(0, str(args.release / "adapters"))
    from sampling_output import write_samples

    assert torch.cuda.is_available() and torch.cuda.device_count() == 1
    props = torch.cuda.get_device_properties(0)
    assert str(props.uuid).lower().removeprefix("gpu-") == args.gpu_uuid.lower().removeprefix("gpu-")
    assert sha(args.checkpoint) == args.checkpoint_sha256
    gate = torch.device("cuda:0")
    payload = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    flow = LatentFlow(**payload["flow_config"])
    flow.load_state_dict(payload["model"], strict=True)
    flow.to(gate).eval().requires_grad_(False)
    ae_data = payload["autoencoder"]
    decoder = Autoencoder(**ae_data["model_config"])
    decoder.load_state_dict(ae_data["model"], strict=True)
    decoder.to(gate).eval().requires_grad_(False)
    mean, std = (payload[name].to(gate) for name in ("mean", "std"))
    rows = []
    args.output.mkdir(parents=True, exist_ok=False)
    with torch.no_grad(), torch.autocast("cuda", enabled=False):
        rng = torch.Generator(device=gate).manual_seed(args.seed)
        cloned = torch.Generator(device=gate)
        cloned.set_state(rng.get_state())
        noise = torch.randn(args.count, flow.latent_dim, device=gate, generator=cloned).cpu()
        latent = flow.sample(args.count, 32, rng)
        # Verify the underlying sampler consumed just this Gaussian draw.
        assert torch.equal(rng.get_state(), cloned.get_state())
        coords, logits, cells = decoder.decoder(latent * std + mean)
        types = logits.argmax(-1).cpu()
    torch.save({"types": types, "coords": coords.cpu(), "cells": cells.cpu(), "initial_noise": noise},
               args.output / "native_tensors.pt")

    def decoded():
        for i, (tokens, xyz, cell) in enumerate(zip(types, coords.cpu(), cells.cpu(), strict=True)):
            row = {"attempt_index": i, "seed": args.seed, "arm": args.arm, "checkpoint_sha256": args.checkpoint_sha256,
                   "noise_sha256": hashlib.sha256(noise[i].numpy().tobytes()).hexdigest()}
            rows.append(row)
            try:
                structure = structure_from_tokens(tokens, xyz, cell)
                atoms = AseAtomsAdaptor.get_atoms(structure)
            except (ValueError, IndexError, np.linalg.LinAlgError) as exc:
                yield str(exc)
            else:
                yield atoms
    extxyz = args.output / "samples.extxyz"
    write_samples(extxyz, decoded(), requested=args.count, seed=args.seed,
                  settings={"steps": 32, "sampler": "midpoint", "batch_size": args.count, "projection": False})
    export = json.loads(extxyz.with_suffix(".extxyz.json").read_text())
    failures = {r["sample_index"]: r["reason"] for r in export["invalid_samples"]}
    valid_frames = read(extxyz, index=":", format="extxyz") if export["written"] else []
    assert len(valid_frames) == export["written"]
    for row in rows:
        idx = row["attempt_index"]
        row.update(valid=idx not in failures, failure=failures.get(idx))
    for frame_index, atoms in enumerate(valid_frames):
        idx = int(atoms.info["sample_index"])
        cif = args.output / f"attempt-{idx:04}.cif"
        CifWriter(AseAtomsAdaptor.get_structure(atoms)).write_file(cif)
        elements = sorted(set(atoms.get_chemical_symbols()))
        rows[idx].update(frame_index=frame_index, cif=cif.name, cif_sha256=sha(cif),
                         elements="-".join(elements), element_count=len(elements), atom_count=len(atoms),
                         formula=AseAtomsAdaptor.get_structure(atoms).composition.reduced_formula)
    (args.output / "attempts.json").write_text(json.dumps(rows, indent=2) + "\n")

if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("checkpoint", "output", "release"):
        p.add_argument(f"--{key}", type=Path, required=True)
    for key in ("seed", "count"):
        p.add_argument(f"--{key}", type=int, required=True)
    p.add_argument("--arm", required=True, choices=("base","grpo"))
    p.add_argument("--checkpoint-sha256", required=True)
    p.add_argument("--gpu-uuid", required=True)
    run(p.parse_args())
