"""Signed CHGNet evidence and stability-weighted V3 reward."""
from math import isfinite
from statistics import median

from .margin_reward import require_chgnet


def _finite(value):
    return type(value) in (int, float) and isfinite(value)


def smoothstep(value):
    ratio = min(1., max(0., value))
    return ratio ** 2 * (3. - 2. * ratio)


def signed_distance(row):
    require_chgnet(row)
    hull = row["hull_sensitivity"]["expanded_all"]
    distance = hull.get("signed_reference_hull_distance_ev_atom")
    return distance if row["energy_record"]["status"] == "success" and hull.get("valid") and _finite(distance) else None


def margin_reward_v3(row):
    distance = signed_distance(row)
    eos = row.get("eos") or {}
    modulus = eos.get("bulk_modulus_gpa") if eos.get("status") == "success" else None
    eligible = all(row["components"].get(k) is True for k in ("element", "unique", "novel"))
    if prefilter := row.get("v3_prefilter"):
        eligible = eligible and prefilter["pass"]
    if registry := row.get("registry"):
        eligible = eligible and registry["structurally_first"]
    stability = 0.
    if distance is not None:
        if distance < .07:
            stability = 1. - .45 * smoothstep((distance - .03) / .04)
        else:
            stability = .55 * (1. - smoothstep((distance - .07) / .03)) if distance < .10 else 0.
    stiffness = smoothstep((modulus - 200.) / 30.) if _finite(modulus) else 0.
    value = .8 * stability + .2 * stiffness if eligible else 0.
    return dict(candidate_id=row["candidate_id"], eligible=eligible, reward=value, base_reward=value,
                stability_margin=stability, bulk_modulus_margin=stiffness, reward_mode="margin_aware_v3")


def depth_summary(rows):
    distances = [distance for row in rows if (distance := signed_distance(row)) is not None]
    deep = sum(distance < .04 for distance in distances)
    return dict(median_signed_hull_ev_atom=median(distances) if distances else None,
                min_signed_hull_ev_atom=min(distances) if distances else None, deep_hull_count=deep,
                deep_hull_fraction=deep / len(distances) if distances else None,
                observed_hull_count=len(distances))
