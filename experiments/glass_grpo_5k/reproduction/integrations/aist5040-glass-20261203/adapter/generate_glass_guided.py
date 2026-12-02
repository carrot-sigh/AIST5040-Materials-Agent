"""Generate Phase 4.3 GLASS candidates with frozen-decoder latent guidance."""

import argparse
import hashlib
import json
import re
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from generate_glass import ATTEMPTS, CHECKPOINT_SHA256, MIDPOINT_STEPS, SYSTEMS, chemical_system, write_json


GUIDANCE_LR = 0.05
TRUST_RADIUS = 0.35


def sync(device):
    if device.type == "cuda":
        import torch

        torch.cuda.synchronize(device)


def assign_occupied(logits, occupied, required):
    """Maximize slot logits while preserving the declared occupied slots and element set."""
    import numpy as np
    from scipy.optimize import linear_sum_assignment

    positions = np.flatnonzero(occupied)
    if len(positions) < len(required) or not np.isfinite(logits).all():
        raise ValueError("Too few occupied atom slots or nonfinite atom type logits")
    allowed = np.asarray(required)
    values = logits[np.ix_(positions, allowed)]
    preferred = allowed[values.argmax(axis=1)]
    elements, selected = linear_sum_assignment((values.max(axis=1)[:, None] - values).T)
    preferred[selected] = allowed[elements]
    types = np.zeros(len(logits), dtype=np.int64)
    types[positions] = preferred
    return types, positions[selected]


def initial_plan(logits, required):
    import numpy as np

    if not np.isfinite(logits).all() or len(logits) < len(required):
        raise ValueError("Too few decoder slots or nonfinite initial logits")
    raw = logits.argmax(axis=1)
    active = raw != 0
    missing = max(0, len(required) - int(active.sum()))
    if missing:
        free = np.flatnonzero(~active)
        margin = logits[np.ix_(free, required)].max(axis=1) - logits[free, 0]
        # Largest target-over-padding logit margin first, breaking ties by slot index.
        chosen = free[np.lexsort((free, -margin))[:missing]]
        active[chosen] = True
    _, mandatory = assign_occupied(logits, active, required)
    return raw, active, mandatory, missing


def decoded(model, z):
    return model.autoencoder.decoder(z * model._latent_std + model._latent_mean)


def guide(model, start, active, mandatory, required, steps):
    import torch

    initial = start.detach()
    latent = initial.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([latent], lr=GUIDANCE_LR)
    active = torch.as_tensor(active, device=latent.device)
    mandatory = torch.as_tensor(mandatory, device=latent.device)
    required = torch.as_tensor(required, device=latent.device)
    permitted = torch.cat((required.new_zeros(1), required))
    batch = torch.arange(len(latent), device=latent.device)[:, None]

    with torch.enable_grad(), torch.autocast(latent.device.type, enabled=False):
        for _ in range(steps):
            optimizer.zero_grad(set_to_none=True)
            _, logits, _ = decoded(model, latent)
            logp = logits.float().log_softmax(dim=-1)
            coverage = -logp[batch, mandatory, required].mean()
            foreign = -torch.logsumexp(logp.index_select(-1, permitted), dim=-1).mean()
            occupancy = -torch.where(active, torch.logsumexp(logp[..., 1:], dim=-1), logp[..., 0]).mean()
            drift = (latent - initial).square().mean()
            (coverage + 0.5 * foreign + 0.5 * occupancy + 0.1 * drift).backward()
            optimizer.step()
            with torch.no_grad():
                displacement = latent - initial
                rms = displacement.square().mean(dim=-1, keepdim=True).sqrt()
                latent.copy_(initial + displacement / (rms / TRUST_RADIUS).clamp_min(1))
    return latent.detach()


def decode_batch(model, latent, required, system, guidance_steps, start_index=0):
    """Decode an existing latent batch into ordered samples, CIF bytes, and diagnostics."""
    import numpy as np
    import torch
    from glass.data import structure_from_tokens
    from pymatgen.io.ase import AseAtomsAdaptor
    from pymatgen.io.cif import CifWriter
    from scipy.special import logsumexp

    from evaluate import invalid_geometry

    start = perf_counter()
    with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
        original = decoded(model, latent)
    initial_logits = original[1].cpu().numpy().astype(np.float64)
    plans = []
    for values in initial_logits:
        try:
            plans.append(initial_plan(values, required))
        except ValueError:
            plans.append(None)
    initial_at = perf_counter()

    guided = latent
    valid = [i for i, plan in enumerate(plans) if plan is not None]
    if guidance_steps and valid:
        active = np.stack([plans[i][1] for i in valid])
        mandatory = np.stack([plans[i][2] for i in valid])
        subset = guide(model, latent[valid], active, mandatory, required, guidance_steps)
        guided = latent.clone()
        guided[valid] = subset
    sync(model.device)
    guided_at = perf_counter()
    if guidance_steps and valid:
        with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
            tensors = decoded(model, guided)
    else:
        tensors = original
    coords, logits, cells = (value.cpu() for value in tensors)
    displacement = (guided - latent).square().mean(dim=-1).sqrt().cpu().tolist()
    decoded_at = perf_counter()

    samples, raw_cifs, rows = [], [], []
    for offset, (xyz, scores, cell, plan, shift) in enumerate(zip(coords, logits, cells, plans, displacement, strict=True)):
        index = start_index + offset
        row = {"generation_index": index, "source_generation_index": index, "requested_chemical_system": system,
               "raw_chemical_system": None, "projected_chemical_system": None, "retokenized_slots": None,
               "raw_occupied_slots": None, "projected_occupied_slots": None, "added_fallback_slots": None,
               "projection_cost_nats": None, "latent_shift_rms": shift if np.isfinite(shift) else None,
               "mean_occupied_log_probability": None, "mandatory_species_min_log_probability": None}
        try:
            if plan is None:
                raise ValueError("Invalid initial decoder logits")
            native, occupied, _, added = plan
            row.update(raw_chemical_system=chemical_system(native), raw_occupied_slots=int(np.count_nonzero(native)),
                       added_fallback_slots=added)
            values = scores.numpy().astype(np.float64)
            types, _ = assign_occupied(values, occupied, required)
            logp = values - logsumexp(values, axis=-1, keepdims=True)
            chosen = logp[np.arange(len(types)), types]
            row.update(projected_chemical_system=chemical_system(types),
                       retokenized_slots=int(np.count_nonzero(types != native)),
                       projected_occupied_slots=int(np.count_nonzero(types)),
                       projection_cost_nats=float((values.max(axis=1) - values[np.arange(len(types)), types]).sum()),
                       mean_occupied_log_probability=float(chosen[occupied].mean()),
                       mandatory_species_min_log_probability=float(min(chosen[types == z].max() for z in required)))
            crystal = structure_from_tokens(torch.from_numpy(types), xyz, cell)
            atoms = AseAtomsAdaptor.get_atoms(crystal)
            issue = invalid_geometry(atoms)
            if issue:
                raise ValueError(issue)
            if chemical_system(atoms.numbers) != system:
                raise RuntimeError("Projected atom types failed exact chemical-system coverage")
            body = str(CifWriter(crystal)).encode()
        except (ValueError, np.linalg.LinAlgError) as error:
            row.update(parse_status="failed", error=str(error), formula=None)
            body = None
            samples.append(str(error))
        else:
            row.update(parse_status="success", error=None, formula=crystal.composition.reduced_formula)
            samples.append(atoms)
        raw_cifs.append(body)
        rows.append(row)
    return samples, raw_cifs, rows, {
        "initial_decode_and_occupancy": initial_at - start, "guidance": guided_at - initial_at,
        "final_decode_and_transfer": decoded_at - guided_at, "projection_and_serialization": perf_counter() - decoded_at,
    }


def generate_batch(model, generator, required, system, count, guidance_steps, start_index=0):
    """Draw a fixed batch and return ordered samples, CIFs, metadata, and wall-time phases."""
    import torch

    sync(model.device)
    start = perf_counter()
    with torch.no_grad(), torch.autocast(model.device.type, enabled=False):
        latent = model.policy.sample(count, MIDPOINT_STEPS, generator)
    sync(model.device)
    flow = perf_counter() - start
    samples, raw_cifs, rows, timings = decode_batch(model, latent, required, system, guidance_steps, start_index)
    timings.update(flow=flow, total=perf_counter() - start, start_index=start_index, count=count)
    return samples, raw_cifs, rows, timings


def write_round(destination, model, checkpoint, system, number, args):
    import torch
    from ase.data import atomic_numbers

    from adapters.sampling_output import write_samples

    started = perf_counter()
    seed = 103000 + number - 1
    required = [atomic_numbers[element] for element in system.split("-")]
    generator = torch.Generator(device=model.device).manual_seed(seed)
    prefix = f"{args.arm.replace('-', '_')}_r{number:02d}"
    config = {"chemical_system": system, "seed": seed, "generation_budget": args.attempts,
              "batch_size": args.batch_size, "candidate_prefix": prefix, "checkpoint_name": checkpoint.name,
              "sampler": "midpoint", "steps": MIDPOINT_STEPS, "target_hull_ev_atom": None,
              "conditioning": "frozen_decoder_latent_guidance_then_exact_occupied_projection"
                              if args.guidance_steps else "exact_occupied_projection",
              "guidance_steps": args.guidance_steps, "guidance_learning_rate": GUIDANCE_LR,
              "trust_radius_latent_rms": TRUST_RADIUS,
              "guidance_loss_weights": {"assigned_species": 1, "forbidden_mass": 0.5, "occupancy": 0.5, "latent_mse": 0.1},
              "occupancy_fallback": "minimum added slots, descending initial target-vs-padding logit margin, slot-index ties"}
    samples, raw_cifs, rows, batches = [], [], [], []
    for start in range(0, args.attempts, args.batch_size):
        count = min(args.batch_size, args.attempts - start)
        structures, cifs, manifest, timings = generate_batch(model, generator, required, system, count,
                                                            args.guidance_steps, start)
        samples.extend(structures)
        raw_cifs.extend(cifs)
        rows.extend(manifest)
        batches.append(timings)
    if [row["generation_index"] for row in rows] != list(range(args.attempts)):
        raise RuntimeError("GLASS attempts are missing or reordered")
    generated_at = perf_counter()

    with TemporaryDirectory(prefix=".glass-guided-round-", dir=destination.parent) as directory:
        stage = Path(directory) / destination.name
        raw = stage / "raw"
        raw.mkdir(parents=True)
        for row, body in zip(rows, raw_cifs, strict=True):
            index = row["generation_index"]
            path = raw / f"gen_{index}.cif"
            if body is not None:
                path.write_bytes(body)
            row.update(candidate_id=f"{prefix}_{index:03d}", cif_path=f"raw/{path.name}" if body is not None else None,
                       cif_sha256=hashlib.sha256(body).hexdigest() if body is not None else None)
        write_samples(raw / "samples.extxyz", samples, requested=args.attempts, seed=seed, settings=config)
        write_json(stage / "candidate_manifest.json", rows)
        valid = sum(row["parse_status"] == "success" for row in rows)
        if json.loads((raw / "samples.extxyz.json").read_text())["written"] != valid:
            raise RuntimeError("CIF and extxyz export counts differ")
        exported_at = perf_counter()
        metadata = {"config": config, "checkpoint": str(checkpoint.resolve()), "checkpoint_sha256": CHECKPOINT_SHA256,
                    "status": "success", "actual_generated_count": valid, "logical_attempts": args.attempts,
                    "valid_cif_count": valid, "projected_exact_valid_count": valid,
                    "raw_exact_chemical_system_count": sum(row["raw_chemical_system"] == system for row in rows),
                    "fallback_attempts": sum(bool(row["added_fallback_slots"]) for row in rows),
                    "synthetic": False, "effective_batch_size": min(args.attempts, args.batch_size),
                    "num_batches": len(batches), "batch_timings_seconds": batches,
                    "generation_and_decode_seconds": generated_at - started, "export_seconds": exported_at - generated_at,
                    "wall_seconds": exported_at - started, "gpu_compute_seconds": None}
        write_json(stage / "generation_metadata.json", metadata)
        stage.replace(destination)
    return metadata


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--guidance-steps", type=int, default=16)
    parser.add_argument("--arm", help="Output subdirectory under candidates")
    parser.add_argument("--attempts", type=int, default=ATTEMPTS, help="Attempts for each of the four chemical systems")
    parser.add_argument("--batch-size", type=int, default=ATTEMPTS)
    args = parser.parse_args()
    if min(args.attempts, args.batch_size) < 1 or args.guidance_steps < 0:
        parser.error("Invalid attempts, batch size or guidance steps")
    args.arm = args.arm or ("glass-guided" if args.guidance_steps else "glass-fixed-occupancy")
    if not re.fullmatch(r"glass-[a-z0-9]+(?:-[a-z0-9]+)*", args.arm):
        parser.error("Use a GLASS experiment arm name such as glass-guided")
    destination = args.output_dir / "candidates" / args.arm
    if destination.exists():
        raise FileExistsError(destination)
    with args.checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Expected the specific GLASS 5,000-update checkpoint")
    verified_at = perf_counter()

    from glass_grpo.glass_model import load_glass

    imported_at = perf_counter()
    model = load_glass(args.checkpoint, args.device)
    model.policy.eval().requires_grad_(False)
    sync(model.device)
    loaded_at = perf_counter()
    destination.mkdir(parents=True)
    rounds = []
    for number, system in enumerate(SYSTEMS, 1):
        metadata = write_round(destination / f"round-{number}", model, args.checkpoint, system, number, args)
        rounds.append(metadata)
        print(json.dumps({"arm": args.arm, "round": number, **metadata}, allow_nan=False), flush=True)
    finished_at = perf_counter()
    timing = {"arm": args.arm, "checkpoint_validation_seconds": verified_at - started,
              "model_import_seconds": imported_at - verified_at, "model_load_seconds": loaded_at - imported_at,
              "model_import_and_load_seconds": loaded_at - verified_at,
              "generate_decode_export_seconds": finished_at - loaded_at, "end_to_end_seconds": finished_at - started,
              "attempts": sum(row["logical_attempts"] for row in rounds), "exported": sum(row["valid_cif_count"] for row in rounds)}
    write_json(destination / "timings.json", timing)
    print(json.dumps(timing, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
