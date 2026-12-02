"""Shortlist projected GLASS crystals using only geometry and decoder scores."""

from collections import Counter
from functools import reduce
from itertools import product
from math import gcd

import numpy as np
from ase.data import covalent_radii
from ase.geometry import minkowski_reduce


RULES = {
    "version": 1,
    "volume_per_atom_ang3": [4.0, 60.0],
    "minimum_normalized_contact": 0.50,
    "maximum_normalized_nearest_other_site": 1.65,
    "short_contact_soft_threshold": 0.78,
    "long_contact_soft_threshold": 1.15,
    "coordination_contact_threshold": 1.20,
    "preferred_reduced_composition_cap": 2,
    "percentile_rank_weights": {
        "short_contact_penalty": 0.20,
        "long_contact_penalty": 0.15,
        "coordination_deficit": 0.15,
        "occupied_token_nll": 0.15,
        "mandatory_species_nll": 0.15,
        "projection_cost_per_occupied_slot": 0.10,
        "occupancy_change_fraction": 0.10,
    },
}
CELL_IMAGES = np.array(list(product((-1, 0, 1), repeat=3)))


def decoder_features(row, count):
    def value(name):
        number = row.get(name)
        return float(number) if number is not None and np.isfinite(number) else None

    occupied = value("mean_occupied_log_probability")
    mandatory = value("mandatory_species_min_log_probability")
    projection = value("projection_cost_nats")
    raw_slots = value("raw_occupied_slots")
    return {
        "occupied_token_nll": None if occupied is None else -occupied,
        "mandatory_species_nll": None if mandatory is None else -mandatory,
        "projection_cost_per_occupied_slot": None if projection is None else projection / count,
        "occupancy_change_fraction": None if raw_slots is None else abs(raw_slots - count) / max(1, raw_slots),
    }


def geometry(atoms, required):
    numbers = np.asarray(atoms.numbers)
    cell = np.asarray(atoms.cell)
    positions = np.asarray(atoms.positions)
    if not np.all(atoms.pbc) or not np.isfinite(cell).all() or not np.isfinite(positions).all():
        raise ValueError("invalid_periodic_geometry")
    if set(numbers) != required:
        raise ValueError("incorrect_chemical_system")
    volume_per_atom = abs(np.linalg.det(cell)) / len(numbers)
    lower, upper = RULES["volume_per_atom_ang3"]
    if not lower <= volume_per_atom <= upper:
        raise ValueError("volume_per_atom_out_of_range")

    # Searching neighboring images of a Minkowski-reduced cell gives the
    # minimum image distance even for a skewed lattice.
    reduced_cell, _ = minkowski_reduce(cell)
    fractional = np.linalg.solve(reduced_cell.T, positions.T).T
    i, j = np.triu_indices(len(numbers), k=1)
    offsets = fractional[i] - fractional[j]
    offsets -= np.rint(offsets)
    images = (offsets[:, None] + CELL_IMAGES) @ reduced_cell
    pair_distances = np.sqrt(np.einsum("ijk,ijk->ij", images, images).min(axis=1))
    radii = covalent_radii[numbers]
    normalized = pair_distances / (radii[i] + radii[j])
    distinct_site = np.full((len(numbers), len(numbers)), np.inf)
    distinct_site[i, j] = distinct_site[j, i] = normalized
    nearest = distinct_site.min(axis=1)
    shortest_translation = np.linalg.norm(reduced_cell, axis=1).min()
    periodic_nearest = np.minimum(nearest, shortest_translation / (2 * radii))
    short_contacts = np.maximum(RULES["short_contact_soft_threshold"] - periodic_nearest, 0)
    long_contacts = np.maximum(nearest - RULES["long_contact_soft_threshold"], 0)
    coordination = (distinct_site < RULES["coordination_contact_threshold"]).sum(axis=1)
    features = {
        "volume_per_atom_ang3": float(volume_per_atom),
        "minimum_normalized_contact": float(periodic_nearest.min()),
        "maximum_normalized_nearest_other_site": float(nearest.max()),
        "short_contact_penalty": float(short_contacts.mean()),
        "long_contact_penalty": float(long_contacts.mean()),
        "coordination_deficit": float(np.maximum(3 - coordination, 0).mean()),
    }
    count_by_element = Counter(map(int, numbers))
    divisor = reduce(gcd, count_by_element.values())
    composition = tuple(count_by_element[element] // divisor for element in sorted(required))
    sorted_pairs = sorted(zip(np.minimum(numbers[i], numbers[j]), np.maximum(numbers[i], numbers[j]),
                              np.rint(pair_distances * 100).astype(int)))
    metric = reduced_cell @ reduced_cell.T
    axis_metrics = sorted(np.rint(metric.diagonal() * 100).astype(int))
    cross_metrics = sorted(np.rint(abs(metric[np.triu_indices(3, k=1)]) * 100).astype(int))
    signature = (tuple(sorted(count_by_element.items())), round(volume_per_atom, 2),
                 tuple(axis_metrics), tuple(cross_metrics), tuple(sorted_pairs))
    return features, composition, signature


def rank_scores(valid):
    if not valid:
        return np.empty(0)
    scores = np.zeros(len(valid))
    for feature, weight in RULES["percentile_rank_weights"].items():
        values = np.array([item["features"][feature] for item in valid], dtype=float)
        available = np.isfinite(values)
        sorted_values = np.sort(values[available])
        ranks = np.full(len(valid), 0.5)
        if len(sorted_values):
            lower = np.searchsorted(sorted_values, values[available], side="left")
            upper = np.searchsorted(sorted_values, values[available], side="right")
            ranks[available] = (lower + upper) / (2 * len(sorted_values))
        scores += ranks * weight
    return scores


def select_candidates(samples, rows, *, required, count=16):
    """Return shortlisted input indices and one diagnostic record per attempted sample."""
    required = frozenset(required)
    if len(required) < 2 or min(required) < 1 or max(required) >= len(covalent_radii):
        raise ValueError("Expected two or more valid target atomic numbers")
    if count < 1 or len(samples) != len(rows):
        raise ValueError("Expected aligned samples and rows and a positive shortlist size")

    diagnostics = []
    valid = []
    signatures = {}
    for index, (atoms, row) in enumerate(zip(samples, rows, strict=True)):
        info = {"source_generation_index": index, "selection_rank": None,
                "exclusion_reason": None, "features": None}
        diagnostics.append(info)
        if atoms is None or isinstance(atoms, str):
            info["exclusion_reason"] = "decode_failed"
            continue
        try:
            features, composition, signature = geometry(atoms, required)
        except ValueError as exc:
            info["exclusion_reason"] = str(exc)
            continue
        except (np.linalg.LinAlgError, RuntimeError):
            info["exclusion_reason"] = "invalid_lattice"
            continue
        info.update(features={**features, **decoder_features(row, len(atoms))}, reduced_composition=list(composition))
        if features["minimum_normalized_contact"] < RULES["minimum_normalized_contact"]:
            info["exclusion_reason"] = "overlapping_periodic_contacts"
            continue
        if features["maximum_normalized_nearest_other_site"] > RULES["maximum_normalized_nearest_other_site"]:
            info["exclusion_reason"] = "isolated_site"
            continue
        valid.append(info)
        signatures[index] = signature

    for info, score in zip(valid, rank_scores(valid), strict=True):
        info["quality_penalty"] = float(score)
    valid.sort(key=lambda item: (item["quality_penalty"], item["source_generation_index"]))

    distinct = []
    seen = set()
    for item in valid:
        signature = signatures[item["source_generation_index"]]
        if signature in seen:
            item["exclusion_reason"] = "duplicate_geometry"
            continue
        seen.add(signature)
        distinct.append(item)

    preferred = []
    backfill = []
    by_composition = Counter()
    for item in distinct:
        composition = tuple(item["reduced_composition"])
        if by_composition[composition] < RULES["preferred_reduced_composition_cap"]:
            preferred.append(item)
            by_composition[composition] += 1
        else:
            backfill.append(item)

    ordered = preferred + backfill
    selected = ordered[:count]
    for rank, item in enumerate(selected, start=1):
        item["selection_rank"] = rank
    for item in ordered[count:]:
        item["exclusion_reason"] = "not_shortlisted"
    return [item["source_generation_index"] for item in selected], diagnostics
