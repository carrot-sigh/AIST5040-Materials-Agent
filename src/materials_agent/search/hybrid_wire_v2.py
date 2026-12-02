"""Versioned Phase 7 hybrid wire repair; no change to acquisition or evidence semantics."""
from time import monotonic

from .correction_v2 import correct
from .evidence_v2 import LIMITATIONS, enum
from .hybrid_reasoner import INSTRUCTIONS, prior_schema, validate_prior
from .journal import save


WIRE_VERSION = "phase7_action_priors_v2"
WIRE_RULES = """
For EVERY action use at most four distinct evidence IDs, all scoped to that action.
An unvisited action needs no candidate evidence: cite its coverage or visit record
if useful, or leave evidence_ids empty. Its prior reflects judgment under limited
evidence, not an observed result. A visited action must include a scoped citation.
Use no_prior_search_observations only when the ENTIRE search history is empty;
for an unvisited action later in the search use uncertainty=no_action_observations
and an applicable limitation such as limited_sample. Scores need not sum to one.
When correcting, satisfy all wire rules at once and do not reintroduce earlier
errors. The allowed limitation vocabulary in the schema applies to all actions.
"""


def schema_v2(context):
    pool = context["allowed_action_pool"]
    schema = prior_schema(pool)
    rows = schema["properties"]["action_priors"]
    rows.update(minItems=len(pool), maxItems=len(pool))
    props = rows["items"]["properties"]
    props["evidence_ids"]["maxItems"] = 4
    props["prior_score"].update(minimum=0, maximum=1)
    props["limitations"]["minItems"] = 1
    if context["previous_selected_chemical_systems"]:
        props["limitations"]["items"] = enum(*(v for v in LIMITATIONS if v != "no_prior_search_observations"))
    # The old local validator still checks score bounds, coverage, provenance,
    # limitations and the same nontrivial diagnostic hypothesis semantics.
    return schema


class RepairedPriorReasoner:
    def __init__(self, client, config, root):
        self.client, self.config, self.root = client, config, root

    def assess(self, context, key):
        catalog = {r["evidence_id"]: r for r in context["evidence_catalog"]}
        params = dict(model=self.config.model, temperature=self.config.temperature,
                      max_output_tokens=self.config.max_output_tokens, instructions=INSTRUCTIONS + WIRE_RULES,
                      text={"format": {"type": "json_schema", "name": WIRE_VERSION,
                                       "strict": True, "schema": schema_v2(context)}})
        dispatch_index = 0

        def send(**request):
            nonlocal dispatch_index
            dispatch_index += 1
            start = monotonic()
            event = {}
            try:
                response = self.client.responses.create(**request)
                event.update(response_status=response.status)
                return response
            except Exception as exc:
                event.update(error_type=type(exc).__name__, classified_error=getattr(exc, "code", None))
                raise
            finally:
                save(self.root / "dispatch-timing" / key / f"{dispatch_index}.json",
                     {**event, "elapsed_seconds": monotonic() - start})

        def record(row):
            save(self.root / "validation" / key / f"{row['attempt']}.json", row)

        parsed = correct(send, params, context, lambda value: validate_prior(value, context, catalog),
                         record, attempts=self.config.max_attempts)
        return sorted(({**row, "claims": [catalog[k] for k in row["evidence_ids"]]}
                       for row in parsed["action_priors"]), key=lambda r: r["chemical_system"])
