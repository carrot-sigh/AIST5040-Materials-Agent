"""Chemeleon2-style reward for unconditional GLASS rollouts.

Use relaxed MatterSim structures and the existing MatterGen stability and novelty
flags. Creativity uses ordered matching within the rollout and a fixed 0.25 for
exactly one of uniqueness and novelty in place of the upstream AMD distance.
Stability combines the MatterGen flag with scaled MatterSim hull energies.
Diversity uses upstream leave-one-out MMD with frozen GLASS features and a
configurable composition weight, which defaults to 0.25. Atomic fractions are
scaled by the square root of their feature count so that the polynomial kernel
uses the stoichiometric dot product for composition similarity.
"""

from collections import defaultdict
from math import isfinite, sqrt

import numpy as np
import torch


_EPSILON = 1e-4


def _normalize(values):
    normalized = torch.zeros_like(values)
    finite = torch.isfinite(values)
    valid = values[finite]
    if len(valid):
        low, high = torch.aminmax(valid)
        span = high - low
        normalized[finite] = torch.where(
            torch.isfinite(span) & (span >= _EPSILON), (valid - low) / (span + _EPSILON), 0.0
        )
    return normalized


def _mmd_rewards(features, reference, *, feature_scale=1.0):
    """Return scaled per-row MMD²(drop row) minus MMD²(full batch)."""
    features = features.to(dtype=torch.float64) * feature_scale
    reference = torch.as_tensor(reference, device=features.device, dtype=features.dtype) * feature_scale
    if (features.ndim != 2 or reference.ndim != 2
            or features.shape[1] == 0 or features.shape[1] != reference.shape[1]):
        raise ValueError("Generated and reference feature matrices must have matching dimensions")
    finite = torch.isfinite(features).all(dim=1)
    generated = features[finite]
    reference = reference[torch.isfinite(reference).all(dim=1)]
    m, dimensions = generated.shape
    n = len(reference)
    scores = torch.zeros(len(features), device=features.device, dtype=features.dtype)
    if m < 3 or n < 2:
        return scores

    generated_kernel = (generated @ generated.T / dimensions + 1).pow_(3)
    cross_kernel = (generated @ reference.T / dimensions + 1).pow_(3)
    generated_rows = generated_kernel.sum(dim=1) - generated_kernel.diagonal()
    cross_rows = cross_kernel.sum(dim=1)
    generated_sum = generated_rows.sum()
    cross_sum = cross_rows.sum()

    # The reference-only term is identical in the two MMD estimates and cancels.
    full = generated_sum / (m * (m - 1)) - 2 * cross_sum / (m * n)
    drop = ((generated_sum - 2 * generated_rows) / ((m - 1) * (m - 2))
            - 2 * (cross_sum - cross_rows) / ((m - 1) * n))
    scores[finite] = _normalize(drop - full)
    return scores


def _unique_scored_frames(relaxed_atoms, hull_energies):
    from pymatgen.analysis.structure_matcher import StructureMatcher
    from pymatgen.io.ase import AseAtomsAdaptor

    # MatterGen's ordered matcher parameters and first-representative comparison.
    matcher = StructureMatcher(
        ltol=0.2, stol=0.3, angle_tol=5, primitive_cell=True, scale=True,
        attempt_supercell=False, allow_subset=False,
    )
    representatives = defaultdict(list)
    indices, unique = [], []
    for index, (atoms, energy) in enumerate(zip(relaxed_atoms, hull_energies, strict=True)):
        if atoms is None or energy is None or not isfinite(energy):
            continue
        try:
            structure = AseAtomsAdaptor.get_structure(atoms)
            formula = structure.composition.reduced_formula
            first = not any(matcher.fit(structure, earlier) for earlier in representatives[formula])
        except (ValueError, np.linalg.LinAlgError):
            continue
        if first:
            representatives[formula].append(structure)
        indices.append(index)
        unique.append(first)
    return indices, unique


@torch.no_grad()
def chemeleon_reward(flags, hull_energies, relaxed_atoms, model, reference, composition_weight=0.25):
    """Return sample-aligned rewards and JSON-ready whole-batch summaries."""
    size = len(relaxed_atoms)
    if len(hull_energies) != size:
        raise ValueError("Hull energies and relaxed structures must be aligned")
    if not isfinite(composition_weight) or composition_weight < 0:
        raise ValueError("Composition reward weight must be finite and nonnegative")
    flags = torch.as_tensor(flags, device=model.device, dtype=torch.bool)
    if not size and not flags.numel():
        flags = flags.reshape(0, 2)
    if flags.shape != (size, 2):
        raise ValueError("Reward flags must have one (stable, novel) pair per structure")

    indices, unique = _unique_scored_frames(relaxed_atoms, hull_energies)
    scored = torch.tensor(indices, device=model.device, dtype=torch.long)
    unique = torch.tensor(unique, device=model.device, dtype=torch.bool)
    stable, novel = flags[scored].T
    hull = torch.tensor([hull_energies[i] for i in indices], device=model.device, dtype=torch.float64)

    creativity = (unique & novel).float() + 0.25 * (unique ^ novel).float()
    stability = 0.5 * stable.float() + 0.5 * _normalize(-hull.clamp(0, 1)).float()
    structural = torch.zeros_like(creativity)
    compositional = torch.zeros_like(creativity)
    if len(indices) >= 3:
        from .diversity_reference import encode_features

        structure_features, composition_features = encode_features(model, [relaxed_atoms[i] for i in indices])
        if len(structure_features) != len(indices) or len(composition_features) != len(indices):
            raise ValueError("GLASS features must remain aligned with the scored structures")
        structural = _mmd_rewards(structure_features, reference["structure"]).float()
        compositional = _mmd_rewards(
            composition_features, reference["composition"], feature_scale=sqrt(composition_features.shape[1]),
        ).float()

    rewards = torch.zeros(size, device=model.device, dtype=torch.float32)
    rewards[scored] = creativity + stability + 0.1 * structural + composition_weight * compositional
    denominator = max(size, 1)
    diagnostics = {
        "attempted": size,
        "scored": len(indices),
        "failed": size - len(indices),
        "stable_count": int(stable.sum().item()),
        "novel_count": int(novel.sum().item()),
        "unique_count": int(unique.sum().item()),
        "unique_novel_count": int((unique & novel).sum().item()),
        "component_means": {
            "creativity": float(creativity.sum().item()) / denominator,
            "stability": float(stability.sum().item()) / denominator,
            "structural_mmd": float(structural.sum().item()) / denominator,
            "composition_mmd": float(compositional.sum().item()) / denominator,
        },
        "reward_mean": float(rewards.sum().item()) / denominator,
        "composition_weight": float(composition_weight),
    }
    return rewards, diagnostics
