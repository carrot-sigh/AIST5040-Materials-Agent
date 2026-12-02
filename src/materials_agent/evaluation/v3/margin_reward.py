"""Margin-aware auxiliary reward. The official endpoint is not modified."""
from dataclasses import asdict, dataclass
import math


@dataclass(frozen=True)
class MarginRewardConfig:
    reward_mode: str = "legacy"
    hull_saturation_ev_atom: float = .04
    modulus_saturation_gpa: float = 250.
    enable_sanity_penalty: bool = False
    sanity_multiplier: float = .5
    sanity_max_force_ev_ang: float = .025
    sanity_max_eos_rmse_ev_atom: float = .005

    def __post_init__(self):
        if (self.reward_mode not in ("legacy", "margin_aware")
                or not 0 <= self.hull_saturation_ev_atom < .1
                or not math.isfinite(self.modulus_saturation_gpa) or self.modulus_saturation_gpa <= 200
                or type(self.enable_sanity_penalty) is not bool
                or not 0 <= self.sanity_multiplier <= 1
                or any(not math.isfinite(v) or v <= 0 for v in (
                    self.sanity_max_force_ev_ang, self.sanity_max_eos_rmse_ev_atom))
                or (self.enable_sanity_penalty and self.reward_mode != "margin_aware")):
            raise ValueError("invalid margin reward settings")


def require_chgnet(row):
    if (row["backend"] != "chgnet" or
            row["energy_record"]["calculation_identity"]["model"]["backend"] != "chgnet"):
        raise ValueError("search records must originate from CHGNet")


def _finite(v):
    return type(v) in (int, float) and math.isfinite(v)


def _smoothstep(v):
    t = min(1., max(0., v))
    return t * t * (3 - 2 * t)


def margin_reward(row, config):
    require_chgnet(row)
    energy = row["energy_record"]
    hull = row["hull_sensitivity"]["expanded_all"]
    eos = row.get("eos") or {}
    distance, modulus = hull.get("signed_reference_hull_distance_ev_atom"), eos.get("bulk_modulus_gpa")
    valid = (energy["status"] == "success" and hull.get("valid") and _finite(distance)
             and eos.get("status") == "success" and _finite(modulus))
    eligible = valid and all(row["components"].get(k) is True for k in ("element", "unique", "novel"))
    stability = _smoothstep((.1 - distance) / (.1 - config.hull_saturation_ev_atom)) if valid else 0.
    stiffness = _smoothstep((modulus - 200) / (config.modulus_saturation_gpa - 200)) if valid else 0.
    base = stability * stiffness if eligible else 0.
    flags = []
    if config.enable_sanity_penalty:
        relax = energy.get("relaxation_result") or {}
        force, rmse = relax.get("max_atomic_force_ev_ang"), eos.get("fit_rmse_ev_atom")
        if relax.get("converged") is False or (_finite(force) and force > config.sanity_max_force_ev_ang):
            flags.append("relaxation_quality")
        if (eos.get("fit_quality_pass") is False or any(v is False for v in eos.get("ionic_converged") or [])
                or (_finite(rmse) and rmse > config.sanity_max_eos_rmse_ev_atom)):
            flags.append("eos_quality")
    multiplier = config.sanity_multiplier if flags else 1.
    return dict(candidate_id=row["candidate_id"], eligible=bool(eligible), base_reward=base,
                reward=base * multiplier, stability_margin=stability, bulk_modulus_margin=stiffness,
                sanity_multiplier=multiplier, sanity_flags=flags, config=asdict(config))
