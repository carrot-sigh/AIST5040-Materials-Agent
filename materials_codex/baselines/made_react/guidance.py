"""Host-selected prompt variants. Every method shares the same scientific task."""
from pathlib import Path

NAME = "MADE-style ReAct (V2 adapted)"
TASK = (
    "Maximize independently validated novel and unique materials meeting signed relaxed "
    "local hull < 0.10 eV/atom and valid EOS bulk modulus > 200 GPa. Use only the six "
    "Materials tools. Inspect capabilities for the registered generators, systems and "
    "scientific budgets. Use explicit original candidate IDs. Treat unavailable physics "
    "and missing fits as unknown. Independent MatterSim evidence is available upon sealing. "
    "Seal the search when finished and report the returned evidence."
)
GUIDANCE = Path(__file__).with_name("guidance_v1.md")


def react_instructions(method):
    if method not in ("R1", "R2"):
        raise ValueError("invalid ReAct method")
    if method == "R2":
        return TASK + "\n\n" + GUIDANCE.read_text(encoding="utf-8")
    return TASK
