"""Phase 7 policy adapters; physical operations still use the checked worker."""
from .hybrid_bandit import acquire, coverage_prior
from .hybrid_reasoner import context_for
from .worker_v2 import MethodRunner


class HybridRunner(MethodRunner):
    def payload(self, variant, rounds):
        mode = self.config.get("phase7_feedback")
        # Use the inherited scalar payload for both variants. Add diagnostic
        # detail explicitly and only to the selected protocol view.
        result = super().payload("diagnostic" if mode == "v1" else "scalar", rounds)
        if mode in ("scalar", "diagnostic", "conventional"):
            result["round_summaries"] = [
                {**r, "evaluated_slots": len(rd["candidates"])}
                for r, rd in zip(result["round_summaries"], rounds)
            ]
        if mode in ("scalar", "diagnostic"):
            result["prior_context"] = context_for(result, rounds, mode)
        return result


class HybridPolicy:
    def __init__(self, seed, config, reasoner=None, *, conventional=False):
        if reasoner is not None and conventional:
            raise ValueError("choose one source of priors")
        self.seed, self.config, self.reasoner = seed, config, reasoner
        self.conventional = conventional

    def select_system(self, payload):
        assessments = []
        prior = None
        if self.config.initial_weight:
            if self.reasoner is not None:
                assessments = self.reasoner.assess(payload["prior_context"], self.log_key)
                prior = {r["chemical_system"]: r["prior_score"] for r in assessments}
            elif self.conventional:
                prior = coverage_prior(payload)
        acquisition = acquire(payload, self.seed, self.config, prior)
        return {**acquisition, "scientific_assessments": assessments,
                "prior_source": ("llm" if assessments else "reference_coverage" if prior else "none")}
