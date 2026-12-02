"""Opt-in acquisition extensions shared by all four development bandits."""
from dataclasses import dataclass
from math import isfinite
from random import Random

import numpy as np

from .hybrid_bandit import Acquisition, acquire, coverage_prior, normalize
from .hybrid_worker import HybridPolicy


@dataclass(frozen=True)
class AcquisitionV25(Acquisition):
    prior_decay_mode: str = "global_round"
    lambda_0: float = .08
    gamma: float = 2.
    prior_scope: str = "all_arms"
    novelty_depletion_penalty: float = 0.

    def __post_init__(self):
        super().__post_init__()
        if (self.prior_decay_mode not in ("global_round", "per_arm_visit")
                or self.prior_scope not in ("all_arms", "unvisited_only")
                or not 0 <= self.lambda_0 <= .5 or not isfinite(self.gamma) or self.gamma <= 0
                or not 0 <= self.novelty_depletion_penalty <= 1):
            raise ValueError("invalid V2.5 acquisition settings")

    @property
    def prior_scale(self):
        return self.lambda_0 if self.prior_decay_mode == "per_arm_visit" else self.initial_weight

    def arm_weight(self, observed_rounds, visits):
        if self.prior_scope == "unvisited_only" and visits:
            return 0.
        if self.prior_decay_mode == "per_arm_visit":
            return self.lambda_0 / (1 + self.gamma * visits)
        return self.weight(observed_rounds)


def acquire_v25(payload, seed, config, prior=None):
    if (config.prior_decay_mode == "global_round" and config.prior_scope == "all_arms"
            and not config.novelty_depletion_penalty):
        return acquire(payload, seed, config, prior)
    result = acquire(payload, seed, config)
    rows = result["action_scores"]
    normalize(prior, rows)  # Validate even scores ignored by unvisited-only mode.
    # Center the active subset; ignored scores cannot shift its center.
    centered = dict.fromkeys(rows, 0.)
    if prior is not None and config.prior_scope == "unvisited_only":
        active = {a: prior[a] for a, r in rows.items() if not r["visits"]}
        if len(set(active.values())) > 1:
            centered.update(normalize(active, active))
    else:
        centered = normalize(prior, rows)
    for a, r in rows.items():
        visits = r["visits"]
        penalty = config.novelty_depletion_penalty * visits / (1 + visits)
        weight = config.arm_weight(result["rounds_with_observations"], visits)
        term = weight * centered[a]
        r.update(prior_raw=None if prior is None else prior[a], prior_centered=centered[a],
                 prior_weight=weight, prior_contribution=term, novelty_depletion_penalty=penalty,
                 adjusted_base_score=r["base_score"] - penalty,
                 prior_score=r["base_score"] - penalty + term)

    history = payload["round_summaries"]

    def choose(field):
        maximum = max(r[field] for r in rows.values())
        tied = [a for a, r in rows.items() if np.isclose(r[field], maximum, rtol=0, atol=1e-12)]
        return Random(seed + len(history)).choice(tied)

    baseline, nominee = choose("adjusted_base_score"), choose("prior_score")
    for a, r in rows.items():
        r["would_extend_streak"] = len(history) >= 2 and a != baseline and all(
            visit["chemical_system"] == a for visit in history[-2:])
    guard = rows[nominee]["would_extend_streak"]
    for r in rows.values():
        r["applied_prior_contribution"] = 0. if guard else r["prior_contribution"]
        r["acquisition"] = r["adjusted_base_score"] + r["applied_prior_contribution"]
    return {**result, "selected_chemical_system": baseline if guard else nominee,
            "prior_nominee": nominee, "streak_guard": guard, "prior_changed_action": not guard and nominee != baseline,
            "no_prior_action_same_history": baseline, "prior_weight": None,
            "prior_decay_mode": config.prior_decay_mode, "prior_scope": config.prior_scope}


class HybridPolicyV25(HybridPolicy):
    def select_system(self, payload):
        assessments, prior = [], None
        if self.config.prior_scale:
            if self.reasoner is not None:
                assessments = self.reasoner.assess(payload["prior_context"], self.log_key)
                prior = {r["chemical_system"]: r["prior_score"] for r in assessments}
            elif self.conventional:
                prior = coverage_prior(payload)
        return {**acquire_v25(payload, self.seed, self.config, prior), "scientific_assessments": assessments,
                "prior_source": "llm" if assessments else "reference_coverage" if prior else "none"}
