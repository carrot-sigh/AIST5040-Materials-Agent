"""Flow-GRPO rollouts and policy updates in standardized GLASS latent space."""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
from torch import Tensor, nn
from torch.optim import Optimizer


@dataclass(frozen=True)
class Trajectory:
    states: Tensor
    log_probs: Tensor
    times: Tensor
    noise_level: float


def _transition(
    policy: nn.Module,
    state: Tensor,
    time: Tensor,
    next_time: Tensor,
    noise_level: float,
) -> tuple[Tensor, Tensor]:
    velocity = policy(state, time).float()
    dt = next_time - time
    # The author's endpoint correction applies only to the diffusion scale.
    noise_time = torch.where(time == 0, next_time, time)
    noise_squared = noise_level**2 / noise_time
    drift = velocity - 0.5 * noise_squared * (state - time * velocity)
    mean = state + dt * drift
    variance = noise_squared * (1 - time) * dt
    return mean, variance


def _log_prob(action: Tensor, mean: Tensor, variance: Tensor) -> Tensor:
    """Average the coordinate log densities as in the authors' implementation."""
    residual = action.detach() - mean
    log_density = -0.5 * (residual.square() / variance + variance.log() + math.log(2 * math.pi))
    return log_density.mean(dim=-1)


@torch.no_grad()
def rollout(
    policy: nn.Module,
    initial_latents: Tensor,
    *,
    num_steps: int,
    noise_level: float,
    generator: torch.Generator,
) -> Trajectory:
    """Sample all transitions from an unchanged policy with Euler–Maruyama."""
    if initial_latents.ndim != 2 or 0 in initial_latents.shape:
        raise ValueError("initial_latents must have nonempty shape [batch, latent_dim]")
    if num_steps < 1:
        raise ValueError("num_steps must be positive")
    if not math.isfinite(noise_level) or noise_level <= 0:
        raise ValueError("noise_level must be finite and positive for stochastic rollouts")

    state = initial_latents.detach().float()
    batch_size = state.shape[0]
    times = torch.linspace(0, 1, num_steps + 1, device=state.device, dtype=torch.float32)
    states = [state]
    log_probs = []
    was_training = policy.training
    policy.eval()
    try:
        for step in range(num_steps):
            time = times[step].expand(batch_size, 1)
            next_time = times[step + 1].expand(batch_size, 1)
            mean, variance = _transition(policy, state, time, next_time, noise_level)
            noise = torch.randn(state.shape, device=state.device, dtype=state.dtype, generator=generator)
            state = mean + variance.sqrt() * noise
            log_probs.append(_log_prob(state, mean, variance))
            states.append(state)
    finally:
        policy.train(was_training)

    log_probs = torch.stack(log_probs)
    if not torch.isfinite(log_probs).all():
        raise FloatingPointError("Rollout produced a nonfinite transition log probability")
    return Trajectory(torch.stack(states), log_probs, times, noise_level)


def group_advantages(rewards: Tensor, group_size: int) -> Tensor:
    """Standardize terminal rewards within contiguous groups of independent samples."""
    if rewards.ndim != 1 or not rewards.numel() or group_size < 2 or rewards.numel() % group_size:
        raise ValueError("rewards must be a nonempty vector divisible into groups of at least two")
    grouped = rewards.detach().float().reshape(-1, group_size)
    if not torch.isfinite(grouped).all():
        raise ValueError("Rewards must be finite")
    centered = grouped - grouped.mean(dim=-1, keepdim=True)
    std = grouped.std(dim=-1, correction=0, keepdim=True)
    return (centered / (std + 1e-4)).flatten()


def update_policy(
    policy: nn.Module,
    reference: nn.Module | None,
    optimizer: Optimizer,
    trajectory: Trajectory,
    advantages: Tensor,
    *,
    clip_range: float,
    kl_beta: float,
    epochs: int,
    transition_batch_size: int,
    generator: torch.Generator,
) -> dict[str, float | int]:
    """Take clipped policy-gradient updates with exact per-coordinate Gaussian KL."""
    num_steps, batch_size = trajectory.log_probs.shape
    if advantages.shape != (batch_size,):
        raise ValueError("advantages must contain one value per rollout")
    if epochs < 1 or transition_batch_size < 1:
        raise ValueError("epochs and transition_batch_size must be positive")
    if not 0 <= clip_range < 1:
        raise ValueError("clip_range must be in [0, 1)")
    if not math.isfinite(kl_beta) or kl_beta < 0:
        raise ValueError("kl_beta must be finite and nonnegative")
    if reference is policy or (reference is None and kl_beta > 0):
        raise ValueError("KL regularization requires a separate frozen reference policy")

    states = trajectory.states.detach()
    previous_log_probs = trajectory.log_probs.detach()
    times = trajectory.times.detach()
    advantages = advantages.detach().to(device=states.device, dtype=torch.float32)
    transition_count = num_steps * batch_size
    keys = ("loss", "policy_loss", "kl", "approx_kl", "ratio_mean", "clip_fraction")
    totals = torch.zeros(len(keys), device=states.device, dtype=torch.float32)
    optimizer_steps = 0
    was_training = policy.training
    policy.eval()
    if reference is not None:
        reference_was_training = reference.training
        reference.eval()
    try:
        for _ in range(epochs):
            order = torch.randperm(transition_count, generator=generator, device=states.device)
            for indices in order.split(transition_batch_size):
                steps = indices // batch_size
                samples = indices % batch_size
                state = states[steps, samples]
                action = states[steps + 1, samples]
                time = times[steps, None]
                next_time = times[steps + 1, None]
                mean, variance = _transition(policy, state, time, next_time, trajectory.noise_level)
                log_ratio = _log_prob(action, mean, variance) - previous_log_probs[steps, samples]
                ratio = log_ratio.exp()
                advantage = advantages[samples]
                policy_loss = torch.maximum(
                    -advantage * ratio,
                    -advantage * ratio.clamp(1 - clip_range, 1 + clip_range),
                ).mean()

                kl = mean.new_zeros(())
                if reference is not None:
                    with torch.no_grad():
                        reference_mean, _ = _transition(
                            reference, state, time, next_time, trajectory.noise_level
                        )
                    kl = ((mean - reference_mean).square() / (2 * variance)).mean()
                loss = policy_loss + kl_beta * kl
                minibatch_stats = torch.stack((
                    loss.detach(),
                    policy_loss.detach(),
                    kl.detach(),
                    0.5 * log_ratio.detach().square().mean(),
                    ratio.detach().mean(),
                    ((ratio.detach() - 1).abs() > clip_range).float().mean(),
                ))
                if not torch.isfinite(minibatch_stats).all():
                    raise FloatingPointError("Nonfinite Flow-GRPO loss or policy ratio")

                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                optimizer.step()
                optimizer_steps += 1
                totals += minibatch_stats * indices.numel()
    finally:
        optimizer.zero_grad(set_to_none=True)
        policy.train(was_training)
        if reference is not None:
            reference.train(reference_was_training)

    means = (totals / (transition_count * epochs)).tolist()
    return dict(zip(keys, means), optimizer_steps=optimizer_steps, transitions=transition_count)
