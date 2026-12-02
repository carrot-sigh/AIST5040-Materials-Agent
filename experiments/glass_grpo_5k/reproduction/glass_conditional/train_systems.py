"""Fit GLASS velocity residuals using exactly the requested MP-20 systems."""

import argparse
import hashlib
import json
from pathlib import Path
import time

from ase.data import atomic_numbers
import torch
from torch.nn import functional as F

from glass_grpo.glass_model import load_glass

from .model import NUM_ELEMENTS, ResidualVelocity
from .sample import midpoint
from .train import composition_loss, rollout_validation


def read_systems(path):
    names = json.loads(path.read_text())
    if not isinstance(names, list) or not names or len(names) != len(set(names)):
        raise ValueError("Expected a nonempty JSON list of distinct chemical systems")
    masks = torch.zeros((len(names), NUM_ELEMENTS), dtype=torch.bool)
    for i, name in enumerate(names):
        symbols = name.split("-")
        numbers = [atomic_numbers[symbol] for symbol in symbols]
        if name != "-".join(sorted(set(symbols))) or not all(1 <= n <= NUM_ELEMENTS for n in numbers):
            raise ValueError(f"Invalid canonical system: {name}")
        masks[i, [n - 1 for n in numbers]] = True
    return names, masks


@torch.no_grad()
def match_splits(data_dir, pinned_ids, target_masks, names, include_nearby):
    summary = {}
    examples = {}
    for split in ("train", "val", "test"):
        data = torch.load(data_dir / f"{split}.pt", map_location="cpu", weights_only=True)
        types = data["types"]
        if data["ids"] != pinned_ids[split] or not torch.equal(data["padding"], types == 0):
            raise ValueError(f"Invalid or misaligned pinned split {split}")
        masks = torch.zeros((len(types), NUM_ELEMENTS + 1), dtype=torch.bool)
        masks.scatter_(1, types, True)
        matched = (masks[:, None, 1:] == target_masks).all(dim=-1)
        summary[split] = {
            name: [data["ids"][i] for i in matched[:, j].nonzero().flatten().tolist()]
            for j, name in enumerate(names)
        }
        if split == "train":
            exact = matched.any(dim=1)
            relevant = exact
            if include_nearby:
                overlap = masks[:, 1:].float() @ target_masks.float().T
                relevant = exact | (overlap >= 2).any(dim=1)
            ix = relevant.nonzero().flatten()
            examples = {key: data[key][ix] for key in ("types", "coords", "padding", "cells")}
            examples["exact"] = exact[ix]
            examples["masks"] = masks[ix, 1:]
            examples["systems"] = matched[ix].int().argmax(dim=1)
    return examples, summary


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    names, masks = read_systems(args.systems)
    pinned_ids = json.loads(args.splits.read_text())["mp20"]
    examples, summary = match_splits(args.data, pinned_ids, masks, names, args.nearby_fraction > 0)
    exact_rows = examples["exact"].nonzero().flatten().to(device)
    nearby_rows = (~examples["exact"]).nonzero().flatten().to(device)
    labels = examples["systems"].to(device)[exact_rows]
    if not len(labels):
        raise ValueError("The requested systems have no MP-20 training examples")
    if args.nearby_fraction and not len(nearby_rows):
        raise ValueError("No auxiliary MP-20 structures share at least two target elements")
    seen = torch.bincount(labels, minlength=len(names)) > 0
    example_weights = torch.bincount(labels)[labels].float().reciprocal()
    example_masks = examples["masks"].to(device, dtype=torch.float32)
    masks = masks.to(device, dtype=torch.float32)
    args.output.mkdir(parents=True, exist_ok=False)

    checkpoint = args.base_checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        base_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    glass = load_glass(checkpoint, str(device))
    base = glass.policy.eval().requires_grad_(False)
    with torch.no_grad():
        tokens = [examples[key].to(device) for key in ("types", "coords", "padding", "cells")]
        z = glass.autoencoder.encoder(*tokens).float()
        z = (z - glass._latent_mean) / glass._latent_std
    if not torch.isfinite(z).all():
        raise ValueError("Non-finite GLASS train latent")
    adapter = ResidualVelocity(glass.latent_dim).to(device)
    if args.init_residual:
        initial = torch.load(args.init_residual, map_location="cpu", weights_only=True)
        if initial["base_sha256"] != base_digest:
            raise ValueError("Initial residual was trained with a different GLASS base")
        adapter.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(args.seed)
    diagnostic_rng = torch.Generator(device=device).manual_seed(args.seed + 31415)
    repeats = args.diagnostic_draws_per_system
    diagnostic_masks = masks.repeat_interleave(repeats, dim=0)
    diagnostic_noise = torch.randn(len(diagnostic_masks), glass.latent_dim, generator=diagnostic_rng, device=device)
    diagnostic_seen = seen.repeat_interleave(repeats)
    config = {
        **{key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "base_sha256": base_digest,
        "mp20_ids": summary,
        "training_example_count": len(z),
        "exact_training_examples": len(exact_rows),
        "nearby_training_examples": len(nearby_rows),
        "trainable_parameters": sum(p.numel() for p in adapter.parameters()),
        "diagnostic_draws_per_system": repeats,
    }
    (args.output / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    print(json.dumps({"stage": "training", **config}), flush=True)
    best = (-float("inf"),)
    start = time.monotonic()
    checkpoint_steps = set(args.checkpoint_steps)

    def base_velocity(x, t):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return base(x, t).float()

    n_nearby = int(args.nearby_fraction * args.batch_size)
    n_exact = args.batch_size - n_nearby
    for step in range(1, args.steps + 1):
        selected = torch.multinomial(example_weights, n_exact, replacement=True, generator=generator)
        ix = exact_rows[selected]
        if n_nearby:
            selected = torch.randint(len(nearby_rows), (n_nearby,), device=device, generator=generator)
            ix = torch.cat((ix, nearby_rows[selected]))
        x1 = z[ix]
        x0 = torch.randn(x1.shape, device=device, generator=generator)
        t = torch.rand((len(x1), 1), device=device, generator=generator)
        xt = torch.lerp(x0, x1, t)
        with torch.no_grad():
            target = x1 - x0 - base_velocity(xt, t)
        velocity_error = F.mse_loss(adapter(xt, t, example_masks[ix]), target)
        loss = velocity_error
        if args.composition_weight:
            if args.single_step_composition:
                selected = torch.randint(len(exact_rows), (args.composition_batch,), device=device, generator=generator)
                rows = exact_rows[selected]
                conditional = example_masks[rows]
                noise = torch.randn(z[rows].shape, device=device, generator=generator)
                timepoint = torch.rand((len(rows), 1), device=device, generator=generator).square()
                xt_comp = torch.lerp(noise, z[rows], timepoint)
                with torch.no_grad():
                    prior = base_velocity(xt_comp, timepoint)
                endpoint = xt_comp + (1 - timepoint) * (prior + adapter(xt_comp, timepoint, conditional))
            else:
                chosen = torch.randint(len(masks), (args.composition_batch,), device=device, generator=generator)
                conditional = masks[chosen]
                noise = torch.randn(len(conditional), glass.latent_dim, generator=generator, device=device)

                def velocity(x, s):
                    base_input = x.detach() if args.detach_base_rollout else x
                    return base_velocity(base_input, s) + adapter(x, s, conditional)

                endpoint = midpoint(noise, velocity, args.rollout_steps)
            composition_error = composition_loss(glass, endpoint, conditional)
            loss = loss + args.composition_weight * composition_error

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(adapter.parameters(), 5.0)
        optimizer.step()
        save_at_step = step in checkpoint_steps
        if step != 1 and step % args.log_every != 0 and step != args.steps and not save_at_step:
            continue

        if not torch.isfinite(loss):
            raise RuntimeError(f"Non-finite loss at step {step}")
        exact, jaccard = rollout_validation(glass, adapter, diagnostic_masks, diagnostic_noise)
        seen_exact, seen_jaccard = rollout_validation(
            glass, adapter, diagnostic_masks[diagnostic_seen], diagnostic_noise[diagnostic_seen]
        )
        row = {
            "step": step,
            "velocity_mse": velocity_error.item(),
            "diagnostic_p": exact,
            "diagnostic_jaccard": jaccard,
            "diagnostic_seen_p": seen_exact,
            "diagnostic_seen_jaccard": seen_jaccard,
            "elapsed_seconds": time.monotonic() - start,
        }
        if args.composition_weight:
            row["composition_loss"] = composition_error.item()
        print(json.dumps(row), flush=True)
        with (args.output / "metrics.jsonl").open("a") as stream:
            stream.write(json.dumps(row) + "\n")
        score = (exact, jaccard) if args.composition_weight else (seen_exact, seen_jaccard)
        if save_at_step or score > best:
            bundle = {
                "model": adapter.state_dict(), "config": adapter.config,
                "base_sha256": base_digest, "step": step, "metrics": row,
            }
            if save_at_step:
                save_checkpoint(bundle, args.output / f"residual-step-{step:05d}.pt")
            if score > best:
                best = score
                save_checkpoint(bundle, args.output / "residual-best.pt")


def save_checkpoint(bundle, path):
    temporary = path.with_suffix(".tmp")
    torch.save(bundle, temporary)
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--systems", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--data", type=Path, default=Path("data/mp20-glass"))
    parser.add_argument("--splits", type=Path, default=Path("sources/glass/glass/splits.json"))
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--seed", type=int, default=20261203)
    parser.add_argument("--steps", type=int, default=4000)
    parser.add_argument("--checkpoint-steps", type=int, nargs="+", default=[])
    parser.add_argument("--log-every", type=int, default=250)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--init-residual", type=Path)
    parser.add_argument("--nearby-fraction", type=float, default=0)
    parser.add_argument("--detach-base-rollout", action="store_true")
    parser.add_argument("--composition-weight", type=float, default=0.0)
    parser.add_argument("--single-step-composition", action="store_true")
    parser.add_argument("--diagnostic-draws-per-system", type=int, default=24)
    parser.add_argument("--composition-batch", type=int, default=80)
    parser.add_argument("--rollout-steps", type=int, default=8)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.log_every, args.composition_batch, args.rollout_steps, args.diagnostic_draws_per_system) < 1:
        parser.error("Step counts and batch sizes must be positive")
    if any(not 1 <= step <= args.steps for step in args.checkpoint_steps):
        parser.error("Checkpoint steps must be within the training run")
    if not 0 <= args.nearby_fraction < 1:
        parser.error("Nearby fraction must be in [0, 1)")
    if args.composition_weight < 0:
        parser.error("Composition weight must be nonnegative")
    train(args)


if __name__ == "__main__":
    main()
