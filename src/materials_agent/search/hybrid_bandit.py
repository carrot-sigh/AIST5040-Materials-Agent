"""Phase 7 acquisition. The language model proposes scores, never actions."""
from dataclasses import dataclass
from math import isfinite
import random

import numpy as np

from .baseline_policies import LinUCB


@dataclass(frozen=True)
class Acquisition:
    beta: float = 1.0
    initial_weight: float = 0.20
    decay: float = 0.5

    def __post_init__(self):
        if not (isfinite(self.beta) and self.beta >= 0 and
                isfinite(self.initial_weight) and 0 <= self.initial_weight <= .5 and
                isfinite(self.decay) and self.decay > 0):
            raise ValueError("invalid acquisition settings")

    def weight(self, observed_rounds):
        if type(observed_rounds) is not int or observed_rounds < 0:
            raise ValueError("invalid observation count")
        return self.initial_weight / (1 + self.decay * observed_rounds)


def normalize(prior, actions):
    """Center bounded scores; never amplify weak differences by min–max scaling."""
    if prior is None:
        return dict.fromkeys(actions, 0.)
    if set(prior) != set(actions) or any(type(v) not in (int, float) or not 0 <= v <= 1 for v in prior.values()):
        raise ValueError("expected one finite [0,1] prior per action")
    center = sum(prior[a] for a in actions) / len(actions)
    return {a: prior[a] - center for a in actions}


def acquire(payload, seed, config, prior=None):
    base = LinUCB(config.beta, seed).select_system(payload)
    estimate = LinUCB(0., seed).select_system(payload)["scores"]
    unit = LinUCB(1., seed).select_system(payload)["scores"]
    actions = sorted(base["scores"])
    history = payload["round_summaries"]
    observed = sum(r.get("evaluated_slots", 1) > 0 for r in history)
    weight = config.weight(observed)
    centered = normalize(prior, actions)
    components = {}
    for action in actions:
        bonus = unit[action] - estimate[action]
        blocked = (len(history) >= 2 and action != base["selected_chemical_system"] and
                   all(r["chemical_system"] == action for r in history[-2:]))
        # Suppress all prior contributions if the prior would prolong an
        # otherwise unsupported streak (not just the favorite's contribution).
        contribution = weight * centered[action]
        components[action] = dict(estimated_reward=estimate[action], exploration_bonus=bonus,
                                  exploration_contribution=config.beta * bonus, base_score=base["scores"][action],
                                  prior_raw=None if prior is None else prior[action], prior_centered=centered[action],
                                  prior_contribution=contribution, prior_score=base["scores"][action] + contribution,
                                  would_extend_streak=blocked, visits=sum(r["chemical_system"] == action for r in history))
    scores = {a: r["prior_score"] for a, r in components.items()}
    tied = [a for a in actions if np.isclose(scores[a], max(scores.values()), rtol=0, atol=1e-12)]
    nominee = random.Random(seed + len(history)).choice(tied)
    guard = components[nominee]["would_extend_streak"]
    chosen = base["selected_chemical_system"] if guard or weight == 0 else nominee
    for row in components.values():
        row["applied_prior_contribution"] = 0. if guard else row["prior_contribution"]
        row["acquisition"] = row["base_score"] + row["applied_prior_contribution"]
    return dict(selected_chemical_system=chosen, decision_source="hybrid_linucb",
                linucb_action_same_history=base["selected_chemical_system"], prior_nominee=nominee,
                prior_changed_action=chosen != base["selected_chemical_system"], streak_guard=guard,
                beta=config.beta, prior_weight=weight, rounds_with_observations=observed,
                remaining_generation_budget=payload.get("remaining_generation_budget"),
                remaining_evaluation_budget=payload.get("remaining_evaluation_budget"), action_scores=components)


def coverage_prior(payload):
    """Predefined conventional prior: fraction of frozen references scored on CHGNet."""
    return {r["chemical_system"]: r["successful_reference_count"] / r["full_reference_count"]
            if r["full_reference_count"] else 0. for r in payload["action_reference_coverage"]}
