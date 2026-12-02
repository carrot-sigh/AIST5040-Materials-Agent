"""V3 extension of the immutable CRN trajectory and oracle barrier."""
from materials_agent.evaluation.v3.margin_reward import MarginRewardConfig
from materials_agent.evaluation.v3.search_feedback_v3 import depth_summary, margin_reward_v3

from .crn_pool import POOL_SIZE
from .hybrid_diagnostic_v25 import VERSION as WIRE_V1
from .hybrid_diagnostic_v26 import VERSION
from .hybrid_reasoner import publish_evidence
from .hybrid_runner_crn import CRNRunner
from .hybrid_worker import HybridRunner


class V3Runner(CRNRunner):
    def __init__(self, root, config, pool, planner, pipeline, journal):
        if (config.get("crn_enabled") is not True or config["diagnostic_prompt_version"] != VERSION
                or config["search_reward"]["reward_mode"] != "margin_aware_v3"
                or config["funnel_mode"] != "signed_sp_hull_v3"
                or len(set(pool["executable_systems"])) != 10):
            raise ValueError("expected the explicit ten-system V3 CRN protocol")
        HybridRunner.__init__(self, root, config, pool, planner, pipeline, journal)
        if (self.rounds, self.generation_slots, self.evaluation_slots) != (4, POOL_SIZE, 4):
            raise ValueError("unexpected V3 CRN logical budget")
        self.reward_config = MarginRewardConfig()
        self.prompt_version = WIRE_V1

    def annotate(self, rows, variant, round_number, backend):
        result = super().annotate(rows, variant, round_number, backend)
        if backend == "chgnet":
            for row in result:
                row["reward"] = margin_reward_v3(row)
        return result

    def payload(self, variant, rounds):
        result = super().payload(variant, rounds)
        if "prior_context" in result:
            evidence = publish_evidence([
                ("chgnet_signed_hull_depth", rd["chemical_system"], rd["round"], "model_prediction",
                 depth_summary(rd["candidates"])) for rd in rounds
            ])
            result["prior_context"]["evidence_catalog"].extend(evidence.values())
        return result
