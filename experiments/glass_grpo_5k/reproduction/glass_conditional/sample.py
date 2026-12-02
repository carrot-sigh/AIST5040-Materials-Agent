"""Export paired unconditional and chemical-system-conditioned GLASS samples."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from adapters.sampling_output import positive_int, write_samples


NUM_ELEMENTS = 94
ARMS = ("base", "residual")


def chemical_system(symbols):
    return "-".join(sorted(set(symbols)))


def read_targets(path):
    from ase.data import atomic_numbers

    source = path.read_bytes()
    manifest = json.loads(source)
    rows = manifest["conditions"]
    test_split = manifest["dataset"] == "MP-20" and manifest["split"] == "test"
    explicit_targets = (
        manifest["dataset"] is None and manifest["split"] is None
        and manifest.get("construction") == "balanced_explicit_chemical_system_targets"
    )
    if (not (test_split or explicit_targets) or not isinstance(rows, list)
            or not rows or len(rows) != manifest["requested"]):
        raise ValueError("Expected a nonempty ordered test or explicit chemical-system condition manifest")
    targets = []
    for index, row in enumerate(rows):
        material_id = row.get("material_id")
        valid_material_id = (isinstance(material_id, str) and bool(material_id)
                             or explicit_targets and material_id is None)
        if row["sample_index"] != index or not valid_material_id:
            raise ValueError(f"Invalid condition index or material ID at row {index}")
        target = row["chemical_system"]
        elements = target.split("-")
        if target != chemical_system(elements) or any(
            not 1 <= atomic_numbers.get(element, 0) <= NUM_ELEMENTS for element in elements
        ):
            raise ValueError(f"Target {index} is not a canonical GLASS chemical system: {target!r}")
        targets.append((target, [atomic_numbers[element] for element in elements], material_id))
    return targets, hashlib.sha256(source).hexdigest()


def midpoint(initial, velocity, steps):
    """Use the same midpoint schedule as GLASS LatentFlow.sample."""
    import torch

    z = initial
    dt = 1 / steps
    for step in range(steps):
        time = torch.full((len(z), 1), step * dt, device=z.device, dtype=z.dtype)
        mid = velocity(z, time)
        z = z + dt * velocity(z + 0.5 * dt * mid, time + 0.5 * dt)
    return z


def sample_arm(directory, model, residual, targets, conditions_sha256, args):
    import torch

    condition = torch.zeros((len(targets), NUM_ELEMENTS), dtype=torch.float32, device=model.device)
    for row, (_, numbers, _) in enumerate(targets):
        condition[row, [number - 1 for number in numbers]] = 1

    generator = torch.Generator(device=model.device).manual_seed(args.seed)
    noise_hash = hashlib.sha256()
    attempts = []

    def generated():
        with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
            for start in range(0, len(targets), args.batch_size):
                stop = min(start + args.batch_size, len(targets))
                initial = torch.randn(stop - start, model.latent_dim, device=model.device,
                                      dtype=torch.float32, generator=generator)
                noise_hash.update(initial.cpu().contiguous().numpy().tobytes())
                batch_condition = condition[start:stop]

                def velocity(z, time):
                    base = model.policy(z, time)
                    return base if residual is None else base + residual(z, time, batch_condition)

                atoms_batch = model.decode(midpoint(initial, velocity, args.steps))
                for index, atoms in zip(range(start, stop), atoms_batch, strict=True):
                    target, _, material_id = targets[index]
                    produced = chemical_system(atoms.get_chemical_symbols()) if atoms is not None else None
                    if atoms is not None:
                        atoms.info.update(target_chemsys=target, generated_chemsys=produced)
                    attempts.append({"attempt_index": index, "target_chemsys": target, "material_id": material_id,
                                     "generated_chemsys": produced})
                    yield atoms

    output = directory / "samples.extxyz"
    checkpoint = args.base_checkpoint if residual is None else args.residual_checkpoint
    write_samples(output, generated(), requested=len(targets), seed=args.seed,
                  settings={"checkpoint": checkpoint.name, "base_checkpoint": args.base_checkpoint.name,
                            "sampler": "midpoint", "steps": args.steps, "batch_size": args.batch_size,
                            "arm": directory.name, "conditions_sha256": conditions_sha256})
    report = json.loads(output.with_suffix(".extxyz.json").read_text(encoding="utf-8"))
    invalid = {entry["sample_index"]: entry["reason"] for entry in report["invalid_samples"]}
    exported_index = 0
    for attempt in attempts:
        reason = invalid.get(attempt["attempt_index"])
        attempt["invalid_reason"] = reason
        attempt["benchmark_input_index"] = exported_index if reason is None else None
        if reason is None:
            exported_index += 1
    if exported_index != report["written"]:
        raise RuntimeError("The attempted-to-exported index map does not match the extxyz report")
    (directory / "attempts.json").write_text(json.dumps({
        "requested": len(targets), "written": exported_index, "seed": args.seed,
        "initial_noise_sha256": noise_hash.hexdigest(), "attempts": attempts,
    }, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return noise_hash.hexdigest()


def hash_file(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--residual-checkpoint", type=Path, required=True)
    parser.add_argument("--targets", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--steps", type=positive_int, default=32)
    parser.add_argument("--batch-size", type=positive_int, default=512)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 4294967295")

    import torch
    from glass_grpo.glass_model import load_glass
    from .model import load_residual

    targets, conditions_sha256 = read_targets(args.targets)
    output = args.output_dir.resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        raise FileExistsError(f"Paired sample output already exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    base_sha256 = hash_file(args.base_checkpoint)
    residual_sha256 = hash_file(args.residual_checkpoint)
    residual_source = torch.load(args.residual_checkpoint, map_location="cpu", weights_only=True)
    trained_base_sha256 = residual_source.get("base_sha256")
    del residual_source
    if trained_base_sha256 != base_sha256:
        raise ValueError("The residual checkpoint was trained against a different base checkpoint")
    model = load_glass(args.base_checkpoint, args.device)
    model.policy.eval().requires_grad_(False)
    residual = load_residual(args.residual_checkpoint, latent_dim=model.latent_dim, device=args.device)
    residual.eval().requires_grad_(False)

    with TemporaryDirectory(prefix=".conditional-sampling-", dir=output.parent) as directory:
        staged = Path(directory) / output.name
        noise_hashes = [sample_arm(staged / name, model, correction, targets, conditions_sha256, args)
                        for name, correction in zip(ARMS, (None, residual), strict=True)]
        if noise_hashes[0] != noise_hashes[1]:
            raise RuntimeError("Base and residual arms did not receive the same initial latent draws")
        manifest = {"attempts_per_arm": len(targets), "seed": args.seed, "steps": args.steps,
                    "batch_size": args.batch_size, "initial_noise_sha256": noise_hashes[0],
                    "target_manifest": str(args.targets.resolve()), "target_manifest_sha256": conditions_sha256,
                    "base_checkpoint_sha256": base_sha256, "residual_checkpoint_sha256": residual_sha256}
        (staged / "pair.json").write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        staged.replace(output)
    print(f"Published paired samples and attempt maps in {output}", flush=True)


if __name__ == "__main__":
    main()
