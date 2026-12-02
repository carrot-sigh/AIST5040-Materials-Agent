"""Reuses trajectory, reservation and oracle seal logic without changing V2."""
from materials_agent.evaluation.v3.margin_reward import MarginRewardConfig, margin_reward, require_chgnet
from .hybrid_diagnostic_v25 import VERSION, add_latest_failure
from .hybrid_worker import HybridRunner


class HybridRunnerV25(HybridRunner):
    def __init__(self, root, config, pool, planner, pipeline, journal):
        super().__init__(root, config, pool, planner, pipeline, journal)
        self.reward_config = MarginRewardConfig(**config.get("search_reward", {}))
        self.prompt_version = config.get("diagnostic_prompt_version", "legacy")
        if self.prompt_version not in ("legacy", VERSION):
            raise ValueError("unknown diagnostic prompt version")

    def annotate(self, rows, variant, round_number, backend):
        if backend == "chgnet":
            for row in rows:
                require_chgnet(row)
        results = super().annotate(rows, variant, round_number, backend)
        if backend == "chgnet" and self.reward_config.reward_mode == "margin_aware":
            for row in results:
                row["reward"] = margin_reward(row, self.reward_config)
        return results

    def payload(self, variant, rounds):
        for rd in rounds:
            for row in rd["candidates"]:
                require_chgnet(row)
        # V2 constructs a curated prompt context from search trajectories only.
        payload = super().payload(variant, rounds)
        if self.prompt_version == VERSION and self.config.get("phase7_feedback") == "diagnostic":
            payload["prior_context"] = add_latest_failure(payload["prior_context"], rounds)
        return payload
