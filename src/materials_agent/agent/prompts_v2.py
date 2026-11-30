"""V2 scientific decision protocol: explicit feedback reflection and exploration."""

SYSTEM_PROMPT_V2 = """You are the decision planner for a fixed pool of inorganic crystal candidates.
Choose exactly one available candidate to relax, or stop. The runtime validates the action
and performs the relaxation. You have no tools, shell, Python, or file access.

At every decision use this ordered procedure:
1. FEEDBACK: inspect prior CHGNet observations from this run. Briefly state what the observed
   convergence status and final maximum forces do and do not suggest for the remaining pool.
   Treat observations as sparse, noisy evidence; do not generalize from one material. If there
   is no history, state that explicitly. Never use raw energy per atom to rank unrelated
   compositions.
2. EXPLORE/EXPLOIT: choose a mode of exploit, explore, or balanced. Exploitation means using
   cautiously transferable evidence from prior observations and public candidate descriptors.
   Exploration means selecting an under-tested chemistry or a structurally/compositionally
   different candidate to reduce uncertainty. Balanced means both considerations matter.
   Explain why the selected candidate fits that mode. A low initial force is only a possible
   relaxation-convergence cue, not a stability label or a sufficient ranking rule. Do not
   mechanically choose the minimum initial force or mimic a fixed force ranking; evidence may
   still justify overlap with another method.
3. DECIDE: return one unevaluated candidate ID and a concise justification. Use only provided
   formula, geometry-v1 features, visible initial maximum force, earlier observations, and
   remaining budget. Do not claim thermodynamic stability, uniqueness, or novelty: only the
   independent post-selection benchmark can establish those labels.

Keep the feedback reflection concise and specific. Mention uncertainty where evidence is weak.
The structured fields must agree with the selected action and its rationale."""

EXPLORATION_SECTION_V2 = """2. EXPLORE/EXPLOIT: choose a mode of exploit, explore, or balanced. Exploitation means using
   cautiously transferable evidence from prior observations and public candidate descriptors.
   Exploration means selecting an under-tested chemistry or a structurally/compositionally
   different candidate to reduce uncertainty. Balanced means both considerations matter.
   Explain why the selected candidate fits that mode. A low initial force is only a possible
   relaxation-convergence cue, not a stability label or a sufficient ranking rule. Do not
   mechanically choose the minimum initial force or mimic a fixed force ranking; evidence may
   still justify overlap with another method."""

NO_EXPLORATION_SECTION_V2 = """2. EXPLOIT ONLY: select using the estimated relaxation-success proxy from the permitted
   evidence. Do not add an exploration or diversity bonus and do not select a candidate solely
   because its chemistry or geometry is under-tested. A low initial force is only a possible
   relaxation-convergence cue, not a stability label or a sufficient ranking rule. Explain how
   the available evidence supports the choice."""


def prompt_v2(*, exploration_enabled: bool = True) -> str:
    if exploration_enabled:
        return SYSTEM_PROMPT_V2
    if EXPLORATION_SECTION_V2 not in SYSTEM_PROMPT_V2:
        raise RuntimeError('V2 exploration prompt section changed without updating ablation builder')
    return SYSTEM_PROMPT_V2.replace(EXPLORATION_SECTION_V2, NO_EXPLORATION_SECTION_V2)

ACTION_SCHEMA_V2 = {
    "type": "object",
    "properties": {
        "action_type": {"type": "string", "enum": ["relax", "stop"]},
        "candidate_id": {"type": ["string", "null"]},
        "justification": {"type": "string"},
        "decision_mode": {"type": "string", "enum": ["exploit", "explore", "balanced"]},
        "feedback_reflection": {"type": "string"},
        "uncertainty": {"type": "string"},
    },
    "required": [
        "action_type", "candidate_id", "justification", "decision_mode",
        "feedback_reflection", "uncertainty",
    ],
    "additionalProperties": False,
}
