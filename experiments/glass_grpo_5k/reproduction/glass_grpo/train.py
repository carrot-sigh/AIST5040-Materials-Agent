"""Online Flow-GRPO on the pretrained GLASS latent flow."""

import argparse
import copy
import json
import math
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from .reward_process import ChemeleonRewardPool, RewardPool


def write_json(path, value):
    with NamedTemporaryFile(mode="w", dir=path.parent, suffix=".tmp", delete=False) as stream:
        temporary = Path(stream.name)
        json.dump(value, stream, indent=2, allow_nan=False)
        stream.write("\n")
    temporary.replace(path)


def rates(flags, scored):
    stable = sum(item[0] for item in flags)
    novel = sum(item[1] for item in flags)
    attempted = len(flags)
    return {
        "attempted": attempted, "scored": scored, "stable_count": stable, "novel_count": novel,
        "stable": stable / attempted, "novel": novel / scored if scored else 0.0,
        "novel_yield": novel / attempted, "reward": (stable + novel) / attempted,
    }


def screening(model, policy, pool, num_samples, seed):
    start = perf_counter()
    samples = model.sample_native(policy, num_samples=num_samples, seed=seed)
    if isinstance(pool, ChemeleonRewardPool):
        _, diagnostics = pool.evaluate(samples)
        scores = {**diagnostics, "reward": diagnostics["reward_mean"]}
    else:
        flags, scored = pool.evaluate(samples)
        scores = rates(flags, scored)
    return {**scores, "seed": seed, "seconds": perf_counter() - start}


def train(args, root):
    import torch

    from .flow_grpo import group_advantages, rollout, update_policy
    from .glass_model import load_glass

    torch.manual_seed(args.seed)
    device = "cuda:0"
    if not torch.cuda.is_available():
        raise RuntimeError("GLASS Flow-GRPO requires an H100 CUDA device")
    model = load_glass(args.checkpoint, device)
    policy = model.policy.eval()
    reference = copy.deepcopy(policy).eval().requires_grad_(False)
    starting_update = 0
    training_state = None
    if args.start_checkpoint is not None:
        checkpoint = torch.load(args.start_checkpoint, map_location="cpu", weights_only=True)
        policy.load_state_dict(checkpoint["model"])
        if args.continue_training:
            previous = checkpoint["flow_grpo"]
            if Path(previous["training"]["checkpoint"]).resolve() != args.checkpoint.resolve():
                raise ValueError("Continuation requires the original pretrained KL reference")
            starting_update = previous["step"]
            training_state = checkpoint.get("flow_grpo_state")
            if training_state is None:
                raise ValueError("Continuation requires saved AdamW and random generator state")
            if args.lr is None:
                args.lr = training_state["optimizer"]["param_groups"][0]["lr"]
        del checkpoint
    if any(tensor.requires_grad for tensor in model.autoencoder.parameters()):
        raise RuntimeError("The GLASS encoder and decoder must remain frozen")
    optimizer = torch.optim.AdamW(policy.parameters(), lr=args.lr, weight_decay=0.0)
    generator = torch.Generator(device=device)
    if training_state is None:
        generator.manual_seed(args.seed)
    else:
        optimizer.load_state_dict(training_state["optimizer"])
        for group in optimizer.param_groups:
            group["lr"] = args.lr
        generator.set_state(training_state["generator"])
        del training_state
    diversity_reference = None
    if args.diversity_reference is not None:
        from .dng_reward import chemeleon_reward

        diversity_reference = torch.load(args.diversity_reference, map_location=device, weights_only=True)
    batch = args.group_size * args.groups
    directory = args.output.resolve()
    directory.mkdir(parents=True, exist_ok=True)
    steps = directory / "updates"
    steps.mkdir(exist_ok=True)
    config = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    if args.continue_training:
        config.update(starting_update=starting_update, optimizer_and_generator_restored=True)
    write_json(directory / "config.json", config)
    candidates = []

    use_chemeleon = args.reward_backend == "chemeleon2"
    if use_chemeleon:
        reward_pool = ChemeleonRewardPool(root, directory, args.gpus, reward_term=args.chemeleon_reward_term)
    else:
        reward_pool = RewardPool(
            root, directory, args.gpus, workers_per_gpu=args.reward_workers_per_gpu,
            phase_diagram_cache_size=args.phase_diagram_cache_size, profile=args.profile_timings,
            return_details=diversity_reference is not None,
        )
    with reward_pool as pool:
        baseline = None
        if args.validation_samples:
            if args.baseline_metrics is None:
                baseline = screening(model, reference, pool, args.validation_samples, args.validation_seed)
            else:
                baseline = json.loads(args.baseline_metrics.read_text())
                if baseline["attempted"] != args.validation_samples or baseline["seed"] != args.validation_seed:
                    raise ValueError("The baseline must be measured with the shared validation seed and sample count")
            write_json(directory / "validation_base.json", baseline)
            print(json.dumps({"stage": "baseline", **baseline}), flush=True)

        last_update = starting_update + args.updates
        for step in range(starting_update + 1, last_update + 1):
            if args.profile_timings:
                torch.cuda.synchronize()
            start = perf_counter()
            initial = torch.randn((batch, model.latent_dim), generator=generator, device=device)
            trajectory = rollout(policy, initial, num_steps=args.rollout_steps,
                                 noise_level=args.noise_level, generator=generator)
            if args.profile_timings:
                torch.cuda.synchronize()
            rollout_end = perf_counter()
            structures = model.decode(trajectory.states[-1])
            decode_end = perf_counter()
            flags = None
            if use_chemeleon:
                values, reward_stats = pool.evaluate(structures)
                rewards = torch.tensor(values, device=device, dtype=torch.float32)
                scores = {"attempted": reward_stats["attempted"], "scored": reward_stats["scored"],
                          "reward": reward_stats["reward_mean"], "reward_components": reward_stats}
            else:
                flags, scored = pool.evaluate(structures)
                scores = rates(flags, scored)
                if diversity_reference is None:
                    rewards = torch.tensor(flags, device=device, dtype=torch.float32).sum(dim=1)
                else:
                    rewards, scores["reward_components"] = chemeleon_reward(
                        flags, *pool.last_details, model, diversity_reference, args.composition_weight,
                    )
            reward_end = perf_counter()
            advantages = group_advantages(rewards, args.group_size)
            informative_groups = int((advantages.reshape(-1, args.group_size).abs().sum(dim=1) > 0).sum().item())
            optimization = {} if not informative_groups else update_policy(
                policy, reference, optimizer, trajectory, advantages,
                clip_range=args.clip_range, kl_beta=args.kl_beta, epochs=args.epochs,
                transition_batch_size=args.transition_batch_size, generator=generator,
            )
            if any(not math.isfinite(value) for value in optimization.values()):
                raise RuntimeError(f"Nonfinite policy statistics at update {step}")
            if args.profile_timings:
                torch.cuda.synchronize()
            end = perf_counter()
            record = {"step": step, "seconds": end - start, "informative_groups": informative_groups,
                      **scores, **optimization}
            if args.profile_timings:
                record.update({
                    "timings_sec": {"rollout": rollout_end - start, "decode": decode_end - rollout_end,
                                    "reward": reward_end - decode_end, "ppo": end - reward_end},
                    "reward_diagnostics": pool.last_diagnostics,
                })
                if flags is not None:
                    record["reward_flags"] = flags
            write_json(steps / f"{step:04d}.json", record)
            print(json.dumps({"stage": "update", **record}), flush=True)

            validate = baseline and (step == last_update or step % args.validation_interval == 0)
            save = args.checkpoint_interval and step % args.checkpoint_interval == 0
            if step == last_update or validate or save:
                validation = screening(model, policy, pool, args.validation_samples, args.validation_seed) if validate else None
                checkpoint = directory / f"checkpoint-{step:04d}.pt"
                candidate = {"step": step, "checkpoint": str(checkpoint), "validation": validation}
                state = {"optimizer": optimizer.state_dict(), "generator": generator.get_state()}
                model.export(policy, checkpoint, {"training": config, **candidate}, training_state=state)
                candidates.append(candidate)
                write_json(directory / "candidates.json", candidates)
                print(json.dumps({"stage": "checkpoint", **candidate}), flush=True)

    write_json(directory / "completed.json", {"config": config, "baseline": baseline, "candidates": candidates})


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path, default=root / "weights/glass/flow_50k.pt")
    parser.add_argument("--start-checkpoint", type=Path)
    parser.add_argument("--continue-training", action="store_true",
                        help="Continue from --start-checkpoint with cumulative update numbers and saved training state")
    parser.add_argument("--baseline-metrics", type=Path)
    parser.add_argument("--gpus", type=lambda value: [int(id_) for id_ in value.split(",")], required=True)
    parser.add_argument("--updates", type=int, required=True)
    parser.add_argument("--groups", type=int, default=8)
    parser.add_argument("--group-size", type=int, default=8)
    parser.add_argument("--rollout-steps", type=int, default=24)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--transition-batch-size", type=int, default=256)
    parser.add_argument("--noise-level", type=float, default=0.3)
    parser.add_argument("--lr", type=float, help="Learning rate (default 1e-5 for fresh training, saved rate for continuation)")
    parser.add_argument("--kl-beta", type=float, default=0.04)
    parser.add_argument("--clip-range", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261123)
    parser.add_argument("--validation-samples", type=int, default=256)
    parser.add_argument("--validation-seed", type=int, default=314159)
    parser.add_argument("--validation-interval", type=int, default=8)
    parser.add_argument("--reward-workers-per-gpu", type=int, default=1)
    parser.add_argument("--phase-diagram-cache-size", type=int, default=0)
    parser.add_argument("--profile-timings", action="store_true")
    parser.add_argument("--reward-backend", choices=("mattersim", "chemeleon2"), default="mattersim")
    parser.add_argument("--chemeleon-reward-term", choices=("all", "energy", "creativity", "creativity-energy"),
                        default="all", help="Select which DNG reward components to use")
    parser.add_argument("--diversity-reference", type=Path, help="Enable the Chemeleon2-inspired reward using this feature bank")
    parser.add_argument("--composition-weight", type=float, default=0.25)
    parser.add_argument("--checkpoint-interval", type=int, default=0, help="Also export a checkpoint every N updates")
    args = parser.parse_args()
    if args.continue_training and args.start_checkpoint is None:
        parser.error("--continue-training requires --start-checkpoint")
    if args.lr is None and not args.continue_training:
        args.lr = 1e-5
    if not 1 <= len(args.gpus) <= 2 or len(set(args.gpus)) != len(args.gpus) or min(args.gpus) < 0:
        parser.error("Provide one or two distinct GPU indices")
    if min(args.updates, args.groups, args.epochs, args.transition_batch_size, args.validation_interval) < 1:
        parser.error("Training counts must be positive")
    if min(args.group_size, args.rollout_steps) < 2 or args.validation_samples < 0:
        parser.error("Group size and rollout steps must be at least two, validation sample count may be zero")
    if args.reward_workers_per_gpu < 1 or args.phase_diagram_cache_size < 0:
        parser.error("Reward workers must be positive and the phase-diagram cache size must be nonnegative")
    if args.reward_backend == "chemeleon2":
        if len(args.gpus) != 1 or args.reward_workers_per_gpu != 1:
            parser.error("Chemeleon2 scores the complete rollout in one reward worker per trial")
        if args.diversity_reference is not None:
            parser.error("Chemeleon2 uses its own diversity reference")
    elif args.chemeleon_reward_term != "all":
        parser.error("--chemeleon-reward-term requires --reward-backend chemeleon2")
    if args.checkpoint_interval < 0 or not math.isfinite(args.composition_weight) or args.composition_weight < 0:
        parser.error("Checkpoint interval and finite composition weight must be nonnegative")
    if not (args.noise_level > 0 and (args.lr is None or args.lr > 0) and args.kl_beta >= 0 and 0 < args.clip_range < 1):
        parser.error("Invalid SDE noise, learning rate, KL coefficient, or PPO clipping parameter")

    os.environ["CUDA_VISIBLE_DEVICES"] = str(args.gpus[0])
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HOME"] = str(root / "cache/huggingface")
    os.environ["XDG_CACHE_HOME"] = str(root / "cache")
    os.environ["TMPDIR"] = str(root / "cache/tmp")
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "2"
    train(args, root)


if __name__ == "__main__":
    main()
