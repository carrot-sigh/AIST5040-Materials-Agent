"""Fit a residual velocity on official MP-20 train latents with frozen GLASS."""

import argparse
import hashlib
import json
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from glass_grpo.glass_model import load_glass

from .model import NUM_ELEMENTS, ResidualVelocity


@torch.no_grad()
def encode_split(glass, path, expected_ids, device, batch_size=512):
    data = torch.load(path, map_location="cpu", weights_only=True)
    types = data["types"]
    if data["ids"] != expected_ids or not torch.equal(data["padding"], types == 0):
        raise ValueError(f"Unexpected pinned MP-20 ordering or padding in {path}")
    if types.min() < 0 or types.max() > NUM_ELEMENTS or not (types > 0).any(dim=1).all():
        raise ValueError(f"Invalid element types in {path}")
    conditions = torch.zeros((len(types), NUM_ELEMENTS + 1), dtype=torch.bool)
    conditions.scatter_(1, types, True)
    latents = []
    for start in range(0, len(types), batch_size):
        end = start + batch_size
        tokens = [data[name][start:end].to(device) for name in ("types", "coords", "padding", "cells")]
        latents.append(glass.autoencoder.encoder(*tokens).float())
    z = (torch.cat(latents) - glass._latent_mean) / glass._latent_std
    if not torch.isfinite(z).all():
        raise ValueError(f"Non-finite normalized latents in {path}")
    return z, conditions[:, 1:].to(device, dtype=torch.float32)


def training_batch(z, conditions, count, generator):
    idx = torch.randint(len(z), (count,), device=z.device, generator=generator)
    x1 = z[idx]
    x0 = torch.randn(x1.shape, device=z.device, generator=generator)
    t = torch.rand((count, 1), device=z.device, generator=generator)
    return torch.lerp(x0, x1, t), t, conditions[idx], x1 - x0


def composition_loss(glass, endpoint, condition):
    z = endpoint * glass._latent_std + glass._latent_mean
    with torch.autocast(z.device.type, dtype=torch.bfloat16, enabled=z.is_cuda):
        _, logits, _ = glass.autoencoder.decoder(z)
    log_probs = logits.float().log_softmax(dim=-1)
    # Require each target element to dominate at least one slot.
    best = log_probs[..., 1:NUM_ELEMENTS + 1].amax(dim=1)
    coverage = (F.relu(-0.3 - best) * condition).sum(dim=1) / condition.sum(dim=1)
    # Padding may occupy any unused slot. All other slots should use target elements.
    allowed = F.pad(condition.bool(), (1, logits.shape[-1] - NUM_ELEMENTS - 1), value=False)
    allowed[:, 0] = True
    foreign = -torch.logsumexp(log_probs.masked_fill(~allowed[:, None, :], -torch.inf), dim=-1).mean()
    return coverage.mean() + foreign


@torch.no_grad()
def rollout_validation(glass, adapter, condition, noise):
    from .sample import midpoint

    def velocity(x, t):
        return glass.policy(x, t) + adapter(x, t, condition)

    endpoint = midpoint(noise, velocity, 32)
    _, logits, _ = glass.autoencoder.decoder(endpoint * glass._latent_std + glass._latent_mean)
    labels = logits.argmax(dim=-1).clamp_max(NUM_ELEMENTS + 1)
    decoded = torch.zeros((len(labels), NUM_ELEMENTS + 2), dtype=torch.bool, device=labels.device)
    decoded.scatter_(1, labels, True)
    produced = decoded[:, 1:NUM_ELEMENTS + 1]
    expected = condition.bool()
    exact = ((produced == expected).all(dim=1) & ~decoded[:, -1]).float().mean().item()
    jaccard = ((produced & expected).sum(dim=1) / ((produced | expected).sum(dim=1) + decoded[:, -1])).mean().item()
    return exact, jaccard


def train(args):
    torch.manual_seed(args.seed)
    device = torch.device(args.device)
    torch.set_float32_matmul_precision("high")
    args.output.mkdir(parents=True, exist_ok=False)
    checkpoint = args.base_checkpoint.resolve(strict=True)
    with checkpoint.open("rb") as stream:
        base_digest = hashlib.file_digest(stream, "sha256").hexdigest()
    glass = load_glass(checkpoint, str(device))
    base = glass.policy.eval().requires_grad_(False)
    split_ids = json.loads(args.splits.read_text())
    ids = split_ids["mp20"] if "mp20" in split_ids else split_ids
    train_z, train_c = encode_split(glass, args.data / "train.pt", ids["train"], device)
    val_z, val_c = encode_split(glass, args.data / "val.pt", ids["val"], device)
    adapter = ResidualVelocity(glass.latent_dim).to(device)
    if args.init_residual:
        initial = torch.load(args.init_residual, map_location="cpu", weights_only=True)
        if initial["base_sha256"] != base_digest:
            raise ValueError("Initial residual was trained with a different GLASS base")
        adapter.load_state_dict(initial["model"])
    optimizer = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=1e-4)
    generator = torch.Generator(device=device).manual_seed(args.seed + 1)
    validation_generator = torch.Generator(device=device).manual_seed(args.seed + 2)

    @torch.no_grad()
    def base_velocity(x, t):
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
            return base(x, t).float()

    validation = []
    for _ in range(8):
        x, t, c, target = training_batch(val_z, val_c, args.batch_size, validation_generator)
        validation.append((x, t, c, target - base_velocity(x, t)))
    rollout_conditions = val_c[torch.randperm(len(val_c), device=device, generator=validation_generator)[:256]]
    rollout_noise = torch.randn((len(rollout_conditions), glass.latent_dim), device=device, generator=validation_generator)
    baseloss = torch.stack([target.square().mean() for _, _, _, target in validation]).mean().item()
    params = sum(p.numel() for p in adapter.parameters())
    run_config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    run_config.update(base_sha256=base_digest, train_examples=len(train_z), val_examples=len(val_z), trainable_parameters=params)
    (args.output / "config.json").write_text(json.dumps(run_config, indent=2) + "\n")
    print(json.dumps({"stage": "training", **run_config, "val_base_mse": baseloss}), flush=True)
    best_score = (-float("inf"),)
    since = time.monotonic()
    metrics_path = args.output / "metrics.jsonl"

    for step in range(1, args.steps + 1):
        x, t, c, target = training_batch(train_z, train_c, args.batch_size, generator)
        residual_target = target - base_velocity(x, t)
        prediction = adapter(x, t, c)
        velocity_loss = F.mse_loss(prediction, residual_target)
        loss = velocity_loss
        if args.composition_weight:
            n = min(args.composition_batch, args.batch_size)
            idx = torch.randint(len(train_z), (n,), device=device, generator=generator)
            x1, cc = train_z[idx], train_c[idx]
            x0 = torch.randn(x1.shape, device=device, generator=generator)
            if args.composition_rollout_steps:
                endpoint = x0
                dt = 1 / args.composition_rollout_steps
                for index in range(args.composition_rollout_steps):
                    tc = torch.full((n, 1), index * dt, device=device)
                    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        vc = base(endpoint, tc).float()
                    endpoint = endpoint + dt * (vc + adapter(endpoint, tc, cc))
            else:
                # Include early times where the noisy input carries little composition signal.
                tc = torch.rand((n, 1), device=device, generator=generator).square()
                xc = torch.lerp(x0, x1, tc)
                endpoint = xc + (1 - tc) * (base_velocity(xc, tc) + adapter(xc, tc, cc))
            loss = loss + args.composition_weight * composition_loss(glass, endpoint, cc)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

        if step == 1 or step % args.log_every == 0 or step == args.steps:
            with torch.no_grad():
                val_loss = torch.stack([
                    F.mse_loss(adapter(vx, vt, vc), target) for vx, vt, vc, target in validation
                ]).mean().item()
            row = {
                "step": step,
                "train_mse": loss.item(),
                "val_mse": val_loss,
                "val_base_mse": baseloss,
                "elapsed_seconds": time.monotonic() - since,
            }
            score = (-val_loss,)
            if args.composition_weight:
                exact, jaccard = rollout_validation(glass, adapter, rollout_conditions, rollout_noise)
                row.update(val_exact=exact, val_jaccard=jaccard)
                score = (exact, jaccard, -val_loss)
            if not torch.isfinite(torch.tensor([row["train_mse"], val_loss])).all():
                raise RuntimeError(f"Non-finite loss at step {step}")
            print(json.dumps(row), flush=True)
            with metrics_path.open("a") as stream:
                stream.write(json.dumps(row) + "\n")
            if score > best_score:
                best_score = score
                destination = args.output / "residual-best.pt"
                temporary = destination.with_suffix(".tmp")
                torch.save({
                    "model": adapter.state_dict(),
                    "config": adapter.config,
                    "base_sha256": base_digest,
                    "step": step,
                    "metrics": row,
                }, temporary)
                temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-checkpoint", type=Path, required=True)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--splits", type=Path, default=Path("sources/glass/glass/splits.json"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--batch-size", type=int, default=512)
    parser.add_argument("--steps", type=int, default=12000)
    parser.add_argument("--log-every", type=int, default=500)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--init-residual", type=Path)
    parser.add_argument("--composition-weight", type=float, default=0)
    parser.add_argument("--composition-rollout-steps", type=int, default=0)
    parser.add_argument("--composition-batch", type=int, default=128)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.log_every, args.composition_batch) < 1:
        parser.error("Training steps, batch size and log interval must be positive")
    train(args)


if __name__ == "__main__":
    main()
