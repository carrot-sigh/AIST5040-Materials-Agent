"""Generate a bounded GLASS pool and shortlist without energy calculations."""

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

from generate_glass import ATTEMPTS, CHECKPOINT_SHA256, MIDPOINT_STEPS, SYSTEMS, write_json
from generate_glass_guided import GUIDANCE_LR, TRUST_RADIUS, generate_batch, sync


def check_deadline(deadline):
    if perf_counter() > deadline:
        raise TimeoutError("The fixed GLASS pool exceeded its wall-time cap")


def generate_round(destination, model, args, number, system, selector, selector_sha256, deadline):
    import torch
    from ase.data import atomic_numbers

    from adapters.sampling_output import write_samples

    started = perf_counter()
    seed = 103000 + number - 1
    elements = [atomic_numbers[element] for element in system.split("-")]
    generator = torch.Generator(device=model.device).manual_seed(seed)
    prefix = f"{args.arm.replace('-', '_')}_r{number:02d}"
    config = {
        "chemical_system": system, "seed": seed, "generation_budget": ATTEMPTS,
        "pool_attempts": args.pool_attempts, "batch_size": args.batch_size,
        "candidate_prefix": prefix, "checkpoint_name": args.checkpoint.name,
        "sampler": "midpoint", "steps": MIDPOINT_STEPS, "target_hull_ev_atom": None,
        "conditioning": "latent_composition_guidance_with_occupied_projection"
                        if args.guidance_steps else "exact_occupied_projection",
        "guidance_steps": args.guidance_steps, "guidance_learning_rate": GUIDANCE_LR,
        "trust_radius_latent_rms": TRUST_RADIUS, "selector": selector.RULES,
        "selector_sha256": selector_sha256, "wall_limit_seconds": args.time_limit_seconds,
    }
    samples, raw_cifs, rows, batches = [], [], [], []
    for start in range(0, args.pool_attempts, args.batch_size):
        check_deadline(deadline)
        count = min(args.batch_size, args.pool_attempts - start)
        structures, cifs, manifest, timings = generate_batch(model, generator, elements, system, count,
                                                            args.guidance_steps, start)
        samples.extend(structures)
        raw_cifs.extend(cifs)
        rows.extend(manifest)
        batches.append(timings)
    if [row["source_generation_index"] for row in rows] != list(range(args.pool_attempts)):
        raise RuntimeError("GLASS pool attempts are missing or reordered")
    generated_at = perf_counter()
    check_deadline(deadline)
    selected, decisions = selector.select_candidates(samples, rows, required=elements, count=ATTEMPTS)
    for row, decision, body in zip(rows, decisions, raw_cifs, strict=True):
        row.update(decision, projected_cif_sha256=None if body is None else hashlib.sha256(body).hexdigest())
    selected_at = perf_counter()
    check_deadline(deadline)

    raw, pool = destination / "raw", destination / "pool"
    raw.mkdir(parents=True)
    pool.mkdir()
    write_samples(pool / "samples.extxyz", samples, requested=args.pool_attempts, seed=seed, settings=config)
    write_json(pool / "attempts.json", rows)
    shortlisted, shortlisted_samples = [], []
    for index, source in enumerate(selected):
        row, body = rows[source], raw_cifs[source]
        if body is None or row["selection_rank"] != index + 1:
            raise RuntimeError("Shortlisted GLASS output is missing or out of order")
        member = f"gen_{index}.cif"
        (raw / member).write_bytes(body)
        shortlisted.append({**row, "generation_index": index, "candidate_id": f"{prefix}_{index:03d}",
                            "cif_path": f"raw/{member}", "cif_sha256": row["projected_cif_sha256"]})
        shortlisted_samples.append(samples[source])
    for index in range(len(selected), ATTEMPTS):
        reason = "fewer structures passed the frozen shortlist criteria"
        shortlisted_samples.append(reason)
        shortlisted.append({"generation_index": index, "source_generation_index": None,
                            "candidate_id": f"{prefix}_{index:03d}", "requested_chemical_system": system,
                            "selection_rank": None, "parse_status": "failed", "error": reason,
                            "cif_path": None, "cif_sha256": None})
    write_samples(raw / "samples.extxyz", shortlisted_samples, requested=ATTEMPTS, seed=seed, settings=config)
    write_json(destination / "candidate_manifest.json", shortlisted)
    decoded_count = sum(body is not None for body in raw_cifs)
    for xyz, count in ((raw, len(selected)), (pool, decoded_count)):
        if json.loads((xyz / "samples.extxyz.json").read_text())["written"] != count:
            raise RuntimeError("CIF and extxyz counts differ")
    exported_at = perf_counter()
    metadata = {
        "config": config, "checkpoint": str(args.checkpoint.resolve()), "checkpoint_sha256": CHECKPOINT_SHA256,
        "status": "success", "logical_attempts": args.pool_attempts, "actual_generated_count": decoded_count,
        "valid_cif_count": len(selected), "projected_exact_valid_count": len(selected),
        "pool_projected_exact_valid_count": decoded_count,
        "raw_exact_chemical_system_count": sum(row["raw_chemical_system"] == system for row in rows),
        "fallback_attempts": sum(bool(row["added_fallback_slots"]) for row in rows),
        "exclusion_counts": dict(Counter(row["exclusion_reason"] for row in rows if row["exclusion_reason"])),
        "selected_source_indices": selected, "synthetic": False, "num_batches": len(batches),
        "effective_batch_size": min(args.pool_attempts, args.batch_size), "batch_timings_seconds": batches,
        "generation_and_decode_seconds": generated_at - started, "shortlist_seconds": selected_at - generated_at,
        "export_seconds": exported_at - selected_at, "wall_seconds": exported_at - started, "gpu_compute_seconds": None,
    }
    write_json(destination / "generation_metadata.json", metadata)
    return metadata


def main():
    started = perf_counter()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--pool-attempts", type=int, default=1024, help="Candidate attempts per chemical system")
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--guidance-steps", type=int, choices=(0, 16), default=16)
    parser.add_argument("--time-limit-seconds", type=int, default=180)
    parser.add_argument("--arm")
    args = parser.parse_args()
    if args.pool_attempts < ATTEMPTS or min(args.batch_size, args.time_limit_seconds) < 1:
        parser.error("Pool size must cover the shortlist and batch size and time limit must be positive")
    mode = "guided" if args.guidance_steps else "fixed-occupancy"
    args.arm = args.arm or f"glass-{mode}-pool{args.pool_attempts}"
    if not re.fullmatch(r"glass-[a-z0-9]+(?:-[a-z0-9]+)*-pool[0-9]+", args.arm):
        parser.error("Use a separate GLASS pool arm such as glass-guided-pool1024")
    destination = args.output_dir / "candidates" / args.arm
    if destination.exists():
        raise FileExistsError(destination)
    deadline = started + args.time_limit_seconds
    with args.checkpoint.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != CHECKPOINT_SHA256:
            raise ValueError("Expected the specific GLASS 5,000-update checkpoint")
    verified_at = perf_counter()

    import select_glass
    from glass_grpo.glass_model import load_glass

    selector_sha256 = hashlib.sha256(Path(select_glass.__file__).read_bytes()).hexdigest()
    imported_at = perf_counter()
    model = load_glass(args.checkpoint, args.device)
    model.policy.eval().requires_grad_(False)
    sync(model.device)
    loaded_at = perf_counter()
    check_deadline(deadline)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".glass-pool-", dir=destination.parent) as directory:
        staged = Path(directory) / destination.name
        rounds = []
        for number, system in enumerate(SYSTEMS, 1):
            metadata = generate_round(staged / f"round-{number}", model, args, number, system, select_glass,
                                      selector_sha256, deadline)
            rounds.append(metadata)
            print(json.dumps({"arm": args.arm, "round": number, **metadata}, allow_nan=False), flush=True)
        committed_at = perf_counter()
        timing = {
            "arm": args.arm, "wall_limit_seconds": args.time_limit_seconds,
            "pool_attempts": sum(row["logical_attempts"] for row in rounds),
            "pool_decoded": sum(row["actual_generated_count"] for row in rounds),
            "shortlisted": sum(row["valid_cif_count"] for row in rounds),
            "checkpoint_validation_seconds": verified_at - started, "model_import_seconds": imported_at - verified_at,
            "model_load_seconds": loaded_at - imported_at, "generate_select_export_seconds": committed_at - loaded_at,
            "end_to_end_seconds": committed_at - started,
        }
        write_json(staged / "timings.json", timing)
        check_deadline(deadline)
        staged.rename(destination)
    print(json.dumps(timing, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
