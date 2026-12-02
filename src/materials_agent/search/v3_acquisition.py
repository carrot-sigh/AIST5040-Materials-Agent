"""V3 acquisition with shared z-scores and identical LinUCB baselines."""
from collections import Counter
from dataclasses import dataclass
from math import fsum, isfinite, sqrt
from random import Random

from .baseline_policies import LinUCB
from .hybrid_bandit import coverage_prior


@dataclass(frozen=True)
class V3Acquisition:
    beta: float = 1.
    lambda_0: float = .03
    gamma: float = 2.
    prior_normalization: str = "zscore_clip"
    prior_scope: str = "all_arms"

    def __post_init__(self):
        if (self.prior_normalization != "zscore_clip" or self.prior_scope != "all_arms"
                or any(not isfinite(value) or value < 0 for value in (self.beta, self.lambda_0, self.gamma))):
            raise ValueError("invalid V3 acquisition configuration")


def standardize_prior(prior, arms):
    if not arms or len(set(arms)) != len(arms):
        raise ValueError("expected a nonempty set of distinct arms")
    if prior is None:
        return dict.fromkeys(arms, 0.)
    if set(prior) != set(arms) or any(type(value) not in (float, int) or not isfinite(value)
                                     for value in prior.values()):
        raise ValueError("expected one finite score per arm")
    mean = fsum(prior.values()) / len(arms)
    centered = {arm: prior[arm] - mean for arm in arms}
    sigma = sqrt(fsum(value * value for value in centered.values()) / len(arms))
    if sigma < 1e-9:
        return dict.fromkeys(arms, 0.)
    return {arm: max(-2., min(2., value / sigma)) for arm, value in centered.items()}


def arm_order(arms, seed, round_number):
    order = sorted(arms)
    Random(f"{seed}:{round_number}").shuffle(order)
    return order


def choose_tied(scores, order):
    maximum = max(scores.values())
    return next(arm for arm in order if maximum - scores[arm] <= 1e-12)


class V3Policy:
    def __init__(self, method, seed, config, reasoner=None):
        self.method, self.seed, self.config, self.reasoner = method, seed, config, reasoner

    def select_system(self, payload):
        if payload["source_backend"] != "chgnet":
            raise ValueError("V3 policies require CHGNet-only history")
        arms = payload["allowed_action_pool"]
        history = payload["round_summaries"]
        order = arm_order(arms, self.seed, len(history))
        if self.method == "random":
            return dict(selected_chemical_system=order[0], decision_source="random_system")
        if self.method == "direct_llm_diagnostic":
            return self.reasoner.select(payload["prior_context"], self.log_key)

        prior = None
        assessments = []
        if self.method == "non_llm_prior":
            prior = coverage_prior(payload)
        elif self.method in ("llm_scalar", "llm_diagnostic"):
            assessments = self.reasoner.assess(payload["prior_context"], self.log_key)
            prior = {row["chemical_system"]: row["prior_score"] for row in assessments}
        elif self.method != "linucb":
            raise ValueError("unknown V3 policy")

        # No observations support a preference for any arm at cold start.
        base = (LinUCB(self.config.beta, self.seed).select_system(payload)["scores"] if history
                else dict.fromkeys(arms, self.config.beta))
        visits = Counter(row["chemical_system"] for row in history)
        standardized = standardize_prior(prior, arms)
        scores = {}
        for arm in arms:
            weight = self.config.lambda_0 / (1. + self.config.gamma * visits[arm])
            term = weight * standardized[arm]
            scores[arm] = dict(base_score=base[arm], visits=visits[arm], prior_weight=weight,
                               prior_raw=None if prior is None else prior[arm],
                               prior_standardized=standardized[arm], prior_contribution=term,
                               acquisition=base[arm] + term)
        baseline = choose_tied(base, order)
        chosen = choose_tied({arm: score["acquisition"] for arm, score in scores.items()}, order)
        return dict(selected_chemical_system=chosen, decision_source="v3_linucb",
                    linucb_action_same_history=baseline, prior_changed_action=chosen != baseline,
                    prior_source="llm" if assessments else "reference_coverage" if prior else "none",
                    action_scores=scores, scientific_assessments=assessments)
