"""GPT V2 planner with explicit physics-feedback reflection and exploration mode."""
from typing import Any

from materials_agent.contracts import State

from .openai_planner import ACTION_SCHEMA, OpenAIPlanner
from .prompts import serialize_state
from .prompts_v2 import ACTION_SCHEMA_V2, SYSTEM_PROMPT_V2, prompt_v2


class OpenAIPlannerV2(OpenAIPlanner):
    """V2 uses the same request, validation, retry and accounting path as V1."""

    PROMPT = SYSTEM_PROMPT_V2
    RESPONSE_SCHEMA = ACTION_SCHEMA_V2
    REQUIRED_RESPONSE_FIELDS = frozenset(ACTION_SCHEMA_V2["required"])

    def __init__(self, *args, feedback_enabled: bool = True, exploration_enabled: bool = True, **kwargs):
        self.feedback_enabled = feedback_enabled
        self.exploration_enabled = exploration_enabled
        self.PROMPT = prompt_v2(exploration_enabled=exploration_enabled)
        super().__init__(*args, **kwargs)

    def _serialize_state(self, state: State) -> str:
        if self.feedback_enabled:
            return serialize_state(state)
        evaluated = state.evaluated_candidate_ids
        available = [candidate for candidate in state.candidates if candidate.candidate_id not in evaluated]
        return serialize_state(State(available, [], state.remaining_relaxations))

    def _parameters(self, available_ids: list[str]) -> dict[str, Any]:
        params = super()._parameters(available_ids)
        if not self.exploration_enabled:
            params['text']['format']['schema']['properties']['decision_mode']['enum'] = ['exploit', 'balanced']
        return params

    def _format_rationale(self, parsed: dict[str, Any]) -> str:
        pieces = (
            f"Mode: {parsed['decision_mode']}",
            f"Feedback reflection: {' '.join(parsed['feedback_reflection'].split())}",
            f"Uncertainty: {' '.join(parsed['uncertainty'].split())}",
            f"Selection: {' '.join(parsed['justification'].split())}",
        )
        return " ".join(pieces)[:1000]

    def _decision_details(self, parsed: dict[str, Any]) -> dict[str, Any]:
        return {
            "decision_mode": parsed["decision_mode"],
            "feedback_reflection": parsed["feedback_reflection"],
            "uncertainty": parsed["uncertainty"],
        }
