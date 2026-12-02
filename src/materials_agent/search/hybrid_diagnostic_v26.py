"""Opt-in correction of the V2.5 diagnostic wire; historical v1 stays frozen."""
from copy import deepcopy
from dataclasses import replace
import re

from .correction_v2 import correct
from .hybrid_diagnostic_v25 import (INSTRUCTIONS_V25, FalsificationReasoner, MECHANISMS, diagnostic_schema,
                                    validate_diagnostic)
from .journal import save


VERSION = "falsification_v2"
INSTRUCTIONS = INSTRUCTIONS_V25 + """
Follow transfer_eligibility exactly. If an arm's list is empty, return null;
do not substitute older observations, aggregate metrics, or a different target.
If a list is nonempty, use one of its listed ID/mechanism pairs. A genuinely
unknown comparison is allowed. Never invent rank differences to break a tie.
Compare scores within the unvisited arms when evidence supports a distinction;
scores on visited arms cannot break a tie among unvisited arms. Keep each
evidence_id at most once per arm. During correction, explicitly apply each
path-specific fix, including replacing a disabled transfer with JSON null.
"""


def context_v2(context):
    history = context["previous_selected_chemical_systems"]
    allowed = []
    for r in context["evidence_catalog"]:
        if (history and r["scope"]["chemical_system"] == history[-1] and
                r["scope"]["round"] == len(history) and r["kind"] == "model_prediction"):
            for mechanism in MECHANISMS:
                if r["metric"] == f"latest_failure_{mechanism}":
                    allowed.append({"source_evidence_id": r["evidence_id"], "mechanism": mechanism})
    return {**context, "diagnostic_prompt_version": VERSION,
            "transfer_eligibility": {a: [] if a in history else allowed for a in context["allowed_action_pool"]}}


def schema_v2(context):
    schema = diagnostic_schema(context)
    if not any(context["transfer_eligibility"].values()):
        schema["properties"]["action_priors"]["items"]["properties"]["transfer"] = {"type": "null"}
    return schema


def validate_v2(value, context, catalog):
    """Treat exact citation repetitions as redundant, not as additional evidence."""
    normalized = deepcopy(value)
    if isinstance(normalized, dict) and isinstance(normalized.get("action_priors"), list):
        for row in normalized["action_priors"]:
            if isinstance(row, dict):
                ids = row.get("evidence_ids")
                # Do not turn malformed, invented or out-of-scope IDs into valid evidence.
                if isinstance(ids, list) and len(ids) <= 4 and all(isinstance(k, str) for k in ids):
                    row["evidence_ids"] = list(dict.fromkeys(ids))
    result = validate_diagnostic(normalized, context, catalog)
    if result.diagnostics:
        rewritten = []
        for d in result.diagnostics:
            match = re.fullmatch(r"/action_priors/(\d+)/transfer", d.offending_span)
            if match and d.error_code == "transfer_not_applicable":
                arm = normalized["action_priors"][int(match[1])]["chemical_system"]
                reason = ("this target was already visited" if arm in context["previous_selected_chemical_systems"]
                          else "the latest tested round has no qualifying failure evidence")
                d = replace(d, suggested_fix_direction=f"For {arm}, set transfer to JSON null: {reason}. "
                            "Do not use a historical or aggregate evidence ID as a replacement.")
            rewritten.append(d)
        result = replace(result, diagnostics=tuple(rewritten))
    return normalized, result


class FalsificationReasonerV2(FalsificationReasoner):
    def assess(self, context, key):
        if context["feedback_mode"] != "diagnostic" or context.get("diagnostic_prompt_version") not in (
                "falsification_v1", VERSION):
            raise ValueError("missing falsification diagnostic context")
        context = context_v2(context)
        catalog = {r["evidence_id"]: r for r in context["evidence_catalog"]}
        params = dict(model=self.config.model, temperature=self.config.temperature,
                      max_output_tokens=self.config.max_output_tokens, instructions=INSTRUCTIONS,
                      text={"format": {"type": "json_schema", "name": "phase7_falsification_v2",
                                       "strict": True, "schema": schema_v2(context)}})

        def record(row):
            save(self.root / "validation" / key / f"{row['attempt']}.json", row)

        def check(value):
            return validate_v2(value, context, catalog)[1]

        result = correct(self.client.responses.create, params, context, check, record, attempts=self.config.max_attempts)
        normalized, _ = validate_v2(result, context, catalog)
        return sorted(({**r, "claims": [catalog[k] for k in r["evidence_ids"]]}
                       for r in normalized["action_priors"]), key=lambda r: r["chemical_system"])
